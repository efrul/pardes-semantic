"""Training pairs from the private collection (TRAINING_PLAN.md, רישוי): a question, or the topic of a responsum, as
the query, and the line of the library that answers it as the passage to find. Its queries are a reader's own way of
asking ("מה הדין..."), which the links' pairs lack, and each points at a line of ours by its reference.

    python build_collection_pairs.py --db seforim.db --dir build/collection --out build/train/collection-pairs.jsonl \
        [--take qa=40000,topics=10000] [--test 3000] [--hold pool.json ...] [--seed 5811]
        [--keep-test build/train/collection-pairs-test.jsonl]    # pairs of another file, the first run's test kept out
        [--avoid-in-test build/train/collection-pairs.jsonl]     # and its test clear of the lines the first run learns
        [--avoid-texts build/seen/*/*.jsonl]                     # and of every text these files hold

The files themselves are not in this repository and are not passed on (CLAUDE.md): they are read from --dir, and what
this writes stays under build/. Only the two files the user chose are read by default (2026-11-24): the questions with
their answers (the question alone is the query) and the responsa's topics.

A row's passage is found by its Hebrew reference, compared with ours without spaces and commas (the files' book ids are
Otzaria's own); a questions' row that names the best line of its passage is given that line. A line gives at most
PER_LINE queries, a query is used once.

Nothing an evaluation measures is touched, as in build_chavruta_pairs.py: no line of the benchmark's books or of
crfh1672/search-queries' tractates, none an evaluation judges or targets, nor linked to one or near one, none near a
dev question's target, no copy of a held book's line; and with --hold, no line a pool's searches rank (the judged
searches, the feedback) and no query that is one of those searches word for word. --test keeps that many pairs out,
whole: their lines, the lines near them and their queries are not learnt from, and they are written beside --out
(-test.jsonl) to measure a model on questions it did not see.

--avoid-texts: pair files of any kind (the links', the questions', Chavruta's: anchor, positive, negatives) whose texts
no test pair may hold, its line nor its query, compared by their first words without points, accents and a line's
number: a test clear of every line a training saw, whatever the file names it by (the encyclopedia's test, 2026-11-29,
for measuring only: the user allowed no learning from that file).

--take micropedia-headings=..,topics-headings=..: the same two files read by their headings (HEADINGS), not by their
statements: the entry and the heading a statement stands under, the index entry of a responsum's topic. Such a query
is four or five words in the median, as a reader's search is and as no other training query is (the questions' median
is 9 words, the statements' 14: eval-pool/results-material.md), and a heading stands over several lines, so it is the
query of PER_HEADING lines at most.
"""

import argparse
import csv
import json
import random
import re
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "train-v2"))
from build_pairs import DEV_BATCHES, read_tsv  # noqa: E402
from build_train_pairs import MAX_PASSAGE_WORDS, MIN_WORDS, benchmark_held  # noqa: E402
from embed_corpus import strip_number  # noqa: E402
from pardes_semantic.clean import clean  # noqa: E402
from sample_targets import NEAR, held_book_texts, held_out, neighbors, outside_set_books  # noqa: E402

PER_LINE = 2
QUERY_WORDS = (3, 60)
# The field of a row that is its query, and the name its pairs carry
FILES = {"qa": ("question", "TORAH-QA"), "topics": ("query", "TORAH-SHUT"),
         "micropedia": ("query", "TORAH-MICROPEDIA"), "encyclopedia": ("query", "TORAH-ET")}
CONFIDENT = {"high", "exact", "strong"}
MARKS = re.compile(r"[֑-ׇ]")
# A heading as a query: the lines it may point at, its words, and what a reader does not type
PER_HEADING = 6
HEADING_WORDS = (2, 12)
ASKED_ALONE = 5
BRACKETS = re.compile(r"\([^()]*\)|\[[^\[\]]*\]")
PUNCTUATION = re.compile(r"[,.;:!?]| [-–—] ")


def lines_at(con, ids):
    """(line id, book id, line index) of [ids]."""
    ids = sorted(ids)
    for i in range(0, len(ids), 900):
        chunk = ids[i:i + 900]
        yield from con.execute(f"SELECT id, bookId, lineIndex FROM line WHERE id IN ({','.join('?' * len(chunk))})", chunk)


def ref_key(ref: str | None) -> str:
    return re.sub(r"[ ,]", "", ref or "")


def plain(text: str) -> str:
    return " ".join(MARKS.sub("", text or "").replace("־", " ").split())


def text_key(text: str, words: int = 30) -> str:
    """A text compared by its first [words] words, cleaned, without points, accents and a line's number at its start: a
    line and a pair's truncated passage of it give one key."""
    return " ".join(plain(strip_number(clean(text or ""))).split()[:words])


def tidy(heading: str) -> str:
    """A heading as a reader would type it: no brackets, no punctuation, no list of other entries to see."""
    heading = re.split(r"\. ?ראה גם", heading)[0]
    return " ".join(PUNCTUATION.sub(" ", BRACKETS.sub(" ", heading)).split())


def micropedia_heading(row: dict) -> str | None:
    """The entry and the last heading a statement stands under (an entry שבת with הכנות לשבת > טעימת התבשילים over
    the statement gives "שבת טעימת התבשילים"): four words in the median, as a reader's search. A statement right under
    the entry's name has none: the name alone is too wide."""
    sections = [tidy(x) for x in row.get("section") or [] if x and x.strip()]
    if not sections:
        return None
    article = tidy(row.get("article") or "")
    # A heading that names its entry already (קידוש > "מקום הקידוש") does not get it twice
    return sections[-1] if article in sections[-1] else f"{article} {sections[-1]}"


def topics_heading(row: dict) -> str | None:
    """The index entry a responsum's topic stands under, "<subject> - <what is asked>": both, or what is asked alone
    when it is a sentence of its own (ASKED_ALONE words or more)."""
    heading = [x for x in row.get("heading") or [] if x and x.strip()]
    if not heading:
        return None
    subject, _, asked = re.split(r"\. ?ראה גם", heading[-1])[0].partition(" - ")
    asked = tidy(asked)
    return asked if len(asked.split()) >= ASKED_ALONE else tidy(f"{subject} {asked}")


# A file read again by its headings: the name --take gives it, the file, the heading of a row, the name its pairs carry
HEADINGS = {"micropedia-headings": ("micropedia", micropedia_heading, "heading-micropedia"),
            "topics-headings": ("topics", topics_heading, "heading-topics")}


def texts_of(paths) -> set[str]:
    """The keys of every text the pair files [paths] hold: anchors, positives and negatives."""
    keys = set()
    for path in paths:
        with path.open(encoding="utf-8") as f:
            for raw in f:
                pair = json.loads(raw)
                for t in [pair.get("anchor"), pair.get("positive")] + list(pair.get("negatives") or []):
                    if isinstance(t, str) and t.strip():
                        keys.add(text_key(t))
    keys.discard("")
    return keys


class Guard:
    """What an evaluation measures, which no pair may touch (build_chavruta_pairs.py's rules): a line of the benchmark's
    books or of crfh1672/search-queries' tractates, one an evaluation judges or targets, linked to one or near one, near
    a dev question's target, a copy of a held book's line, a quote's source; with [hold], a line a pool's searches rank
    and a query that is one of its searches word for word (a heading can be: [searched]), and with [hold_grades], a
    line a grades.tsv grades."""

    def __init__(self, con, hold=(), hold_grades=()):
        self.held_books, self.held_lines = benchmark_held(con)
        self.held_books |= outside_set_books(con)
        self.held_texts = held_book_texts(con, self.held_books)
        judged, self.patterns, quotes = held_out(con)
        for path in hold_grades:
            judged |= {int(r["lineId"]) for r in csv.DictReader(path.open(encoding="utf-8"), delimiter="\t",
                                                               quoting=csv.QUOTE_NONE)}
        self.linked, self.near = neighbors(con, judged)
        dev = {int(q["target_line"]) for q in read_tsv(HERE / "train-v2" / "questions.tsv") if q["batch"] in DEV_BATCHES}
        self.dev_linked, self.dev_near = neighbors(con, dev)
        self.quotes = [q for q in quotes if q]
        self.ranked, self.searched = set(), set()
        for path in hold:
            for s in json.loads(path.read_text("utf-8"))["searches"]:
                self.ranked.update(s["candidates"])
                self.searched.add(plain(clean(s["query"])))
        print(f"{len(self.held_books)} books held out, {len(self.linked)} lines judged or linked to one, "
              f"{len(self.ranked)} lines a pool ranks", file=sys.stderr)

    def left_out(self, lid: int, row) -> str | None:
        """Why the line [lid] ([row]: its book, index, reference and content) stays out, or None when it may be used."""
        book, index, ref, content = row
        if (lid in self.held_lines or book in self.held_books or lid in self.linked or (book, index) in self.near
                or lid in self.dev_linked or (book, index) in self.dev_near or lid in self.ranked
                or (ref and any(pt.search(ref) for pt in self.patterns))):
            return "near what an evaluation measures"
        if clean(content) in self.held_texts:
            return "a copy of a held book's line"
        bare = " ".join(re.sub(r"[^א-ת ]", " ", MARKS.sub("", content.replace("־", " "))).split())
        if any(q in bare for q in self.quotes):
            return "holds a quote's source"
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, required=True)
    ap.add_argument("--dir", type=Path, required=True, help="the folder of the private collection's .jsonl files")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--take", default="qa=40000,topics=10000",
                    help="comma separated: <file>=<pairs at most>")
    ap.add_argument("--test", type=int, default=3000, help="pairs kept out whole, written beside --out")
    ap.add_argument("--hold", type=Path, action="append", default=[],
                    help="a pool spec (eval-pool/pool_spec.py's): no line its searches rank; repeatable")
    ap.add_argument("--hold-grades", type=Path, action="append", default=[],
                    help="a grades.tsv (qid, lineId, ...): no line it grades; repeatable")
    ap.add_argument("--keep-test", type=Path, action="append", default=[],
                    help="an earlier run's -test.jsonl: its queries, its lines and the lines near them stay out; repeatable")
    ap.add_argument("--avoid-in-test", type=Path, action="append", default=[],
                    help="pairs another run learns: no line of them, nor one near, is a test pair here; repeatable")
    ap.add_argument("--avoid-texts", type=Path, action="append", default=[],
                    help="pair files of any kind: no test pair holds a text of theirs, as its line or its query; repeatable")
    ap.add_argument("--seed", type=int, default=5811)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    take = {name: int(n) for name, n in (part.split("=") for part in args.take.split(","))}
    con = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)

    guard = Guard(con, args.hold, args.hold_grades)
    ours = {}
    for line_id, ref in con.execute("SELECT id, heRef FROM line WHERE heRef IS NOT NULL"):
        ours.setdefault(ref_key(ref), line_id)
    print(f"{len(ours)} references of ours", file=sys.stderr)
    def near_of(paths):
        """The queries, the lines and the places near the lines of [paths]' pairs."""
        queries, lines, near = set(), set(), set()
        for path in paths:
            for raw in path.open(encoding="utf-8"):
                pair = json.loads(raw)
                queries.add(pair["anchor"])
                lines.add(pair["line"])
        for lid, book, index in lines_at(con, lines):
            near |= {(book, index + d) for d in range(-NEAR, NEAR + 1)}
        return queries, lines, near

    kept_queries, kept_lines, kept_near = near_of(args.keep_test)   # an earlier run's test: out of these pairs too
    _, _, learnt_near = near_of(args.avoid_in_test)                  # pairs learnt elsewhere: out of this test
    seen = texts_of(args.avoid_texts)                                # every text a training read: out of this test
    if args.avoid_texts:
        print(f"{len(seen)} texts of {len(args.avoid_texts)} training files kept out of the test", file=sys.stderr)

    def line(lid):
        return con.execute("SELECT bookId, lineIndex, heRef, content FROM line WHERE id = ?", (lid,)).fetchone()

    usable = {}                # file -> [(query, line id, book id, line index, passage)]
    why = Counter()
    kinds = {name: (HEADINGS[name][2] if name in HEADINGS else FILES[name][1]) for name in take}
    for name in take:
        stem, heading_of, _ = HEADINGS[name] if name in HEADINGS else (name, None, None)
        field = None if heading_of else FILES[name][0]
        low, high = HEADING_WORDS if heading_of else QUERY_WORDS
        rows = []
        with (args.dir / f"{stem}.jsonl").open(encoding="utf-8") as f:
            for raw in f:
                d = json.loads(raw)
                p = d.get("passage") if isinstance(d.get("passage"), dict) else {}
                lid = ours.get(ref_key(p.get("he_ref")))
                if lid is None:
                    why["not a line of ours"] += 1
                    continue
                if p.get("confidence") not in CONFIDENT:
                    why["a weak match"] += 1
                    continue
                row = line(lid)
                best, first = p.get("best_line"), p.get("line_index")
                if isinstance(best, int) and isinstance(first, int) and best != first:   # the passage's best line
                    other = con.execute("SELECT id FROM line WHERE bookId = ? AND lineIndex = ?",
                                        (row[0], row[1] + best - first)).fetchone()
                    if other:
                        lid, row = other[0], line(other[0])
                query = plain(clean((heading_of(d) if heading_of else d.get(field)) or ""))
                if not low <= len(query.split()) <= high:
                    why["a query too short or too long"] += 1
                    continue
                if query in kept_queries or lid in kept_lines or (row[0], row[1]) in kept_near:
                    why["kept for an earlier test"] += 1
                    continue
                if query in guard.searched:
                    why["a search of an evaluation"] += 1
                    continue
                reason = guard.left_out(lid, row)
                if reason:
                    why[reason] += 1
                    continue
                text = clean(row[3])
                passage = " ".join(text.split()[:MAX_PASSAGE_WORDS])
                if len(passage.split()) < MIN_WORDS:
                    why["a line too short"] += 1
                    continue
                rows.append((query, lid, row[0], row[1], passage, text_key(row[3]) in seen or text_key(query) in seen))
        usable[name] = rows
        print(f"{name}: {len(rows)} usable rows", file=sys.stderr)
    print("left out: " + ", ".join(f"{k} {v}" for k, v in why.most_common()), file=sys.stderr)

    # The test pairs first: a query once, a line once, from every file by its share of --take
    everything = [(name, r) for name, rows in usable.items() for r in rows]
    rng.shuffle(everything)
    total = sum(take.values())
    test, test_queries, test_lines, test_near = [], set(), set(), set()
    quota = {name: round(args.test * n / total) for name, n in take.items()}
    for name, (query, lid, book, index, passage, read) in everything:
        if (quota[name] <= 0 or query in test_queries or lid in test_lines or (book, index) in test_near
                or (book, index) in learnt_near or read):
            continue
        quota[name] -= 1
        test.append({"anchor": query, "line": lid, "type": kinds[name]})
        test_queries.add(query)
        test_lines.add(lid)
        test_near |= {(book, index + d) for d in range(-NEAR, NEAR + 1)}

    pairs, used = [], Counter()
    for name, rows in usable.items():
        per_query = PER_HEADING if name in HEADINGS else 1   # a heading stands over several lines, a question over one
        by_line = defaultdict(list)
        for query, lid, book, index, passage, _ in rows:
            if query in test_queries or used[query] >= per_query or (book, index) in test_near:
                continue
            if name not in HEADINGS or (query, passage) not in by_line[lid]:   # a heading's statements share a line
                by_line[lid].append((query, passage))
        got = []
        lines = sorted(by_line)
        if name in HEADINGS:   # not by line id: a heading's first lines would all be of the first books
            rng.shuffle(lines)
        for lid in lines:
            for query, passage in rng.sample(by_line[lid], min(PER_LINE, len(by_line[lid]))):
                if used[query] < per_query:
                    used[query] += 1
                    got.append({"anchor": query, "positive": passage, "type": kinds[name], "line": lid})
        rng.shuffle(got)
        pairs += got[:take[name]]
        print(f"{name}: {len(by_line)} lines, {len(got)} pairs, {min(len(got), take[name])} taken", file=sys.stderr)
    rng.shuffle(pairs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    test_path = args.out.with_name(args.out.stem + "-test.jsonl")
    with test_path.open("w", encoding="utf-8") as f:
        for p in test:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"{len(pairs)} pairs -> {args.out}; {len(test)} kept out -> {test_path}")


if __name__ == "__main__":
    main()
