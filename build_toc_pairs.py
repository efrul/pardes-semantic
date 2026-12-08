"""Training pairs from the library's own headings: a heading of a book's table of contents as the query, and a line
that stands under it as the passage to find. A heading names a subject in a few words ("דיני הדלקת נר"), as a reader's
search does and as the questions and statements a model learnt from do not (eval-pool/results-material.md), and it
needs no permission and no model to write it.

    python build_toc_pairs.py --db seforim.db --out build/train/toc-pairs.jsonl [--take 40000] [--test 2000]
        [--skip-books "מיקרופדיה"] [--hold pool.json ...] [--hold-grades grades.tsv ...]
        [--keep-test build/train/headings-pairs-test.jsonl] [--avoid-in-test build/train/headings-pairs.jsonl]

A heading is build_distill_queries.py's: its numbering off, two words or more, and without the words that open most
of its book's headings (running_title: the book's own name over every chapter, "על פרשת"). Left out:
- a heading that more than REPEATED entries of the library carry: the name of an author or of a source over every
  chapter of an anthology ("פסקי הרי"ד", 7,123 times), "תשובה א";
- every heading of a book where most are such: an anthology's other headings name its sources too;
- a heading that is its book's title (a title page, the author's name under it);
- the books of --skip-books, by the start of their titles: a book another builder reads by its headings.

The passage is one of the first PER_ENTRY lines of MIN_WORDS words or more that stand directly under the heading
(line_toc: before its first sub-heading), never the heading's own line, nor a line that is little more than the
heading again. A heading is the query of PER_HEADING lines at most, and a book gives PER_BOOK pairs at most.

Nothing an evaluation measures is touched, as in build_collection_pairs.py (its Guard, --hold, --hold-grades,
--keep-test, --avoid-in-test), and as in build_distill_queries.py no heading of a held book (the benchmark's concept
task searches the Shulchan Aruch's headings) and no text that is an evaluation's query or a dev question. --test keeps
that many headings out whole: their lines and the lines near them are not learnt from, and they are written beside
--out (-test.jsonl) to measure a model on headings it did not see.
"""

import argparse
import json
import random
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "train-v2"))
from build_collection_pairs import Guard, lines_at  # noqa: E402
from build_distill_queries import heading, words  # noqa: E402
from build_pairs import DEV_BATCHES, EVAL_QUERIES, letters, read_tsv  # noqa: E402
from build_train_pairs import MAX_PASSAGE_WORDS, MIN_WORDS  # noqa: E402
from pardes_semantic.clean import clean  # noqa: E402
from sample_targets import NEAR  # noqa: E402

REPEATED = 3
PER_ENTRY = 2
PER_HEADING = 6
PER_BOOK = 500
HEADING_WORDS = (2, 12)
# The lines read under an entry to find PER_ENTRY long enough, and the words a passage holds beyond its heading's
READ = 6
BEYOND = 5
# The words that open at least RUNNING_SHARE of a book's headings (of RUNNING_MIN or more) are its running title
RUNNING_SHARE = 0.6
RUNNING_MIN = 5
KIND = "heading-toc"


def running_title(headings: list[str]) -> list[str]:
    """A book's [headings] without the words that open most of them: its own name over every chapter ("אברהם יגל על
    מגילת רות"), "על פרשת". A heading that was only those words comes back empty."""
    for _ in range(HEADING_WORDS[1]):
        firsts = Counter(h.split()[0] for h in headings if h)
        total = sum(firsts.values())
        if total < RUNNING_MIN:
            break
        word, count = firsts.most_common(1)[0]
        if count < total * RUNNING_SHARE:
            break
        headings = [" ".join(h.split()[1:]) if h.split()[:1] == [word] else h for h in headings]
    return headings


def near_of(con, paths):
    """The queries, the lines and the places near the lines of [paths]' pairs."""
    queries, lines, near = set(), set(), set()
    for path in paths:
        for raw in path.open(encoding="utf-8"):
            pair = json.loads(raw)
            queries.add(letters(pair["anchor"]))
            lines.add(pair["line"])
    for _, book, index in lines_at(con, lines):
        near |= {(book, index + d) for d in range(-NEAR, NEAR + 1)}
    return queries, lines, near


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--take", type=int, default=40_000, help="pairs at most")
    ap.add_argument("--test", type=int, default=2000, help="headings kept out whole, written beside --out")
    ap.add_argument("--skip-books", action="append", default=[], help="the start of a title: no heading of such a book")
    ap.add_argument("--hold", type=Path, action="append", default=[],
                    help="a pool spec (eval-pool/pool_spec.py's): no line its searches rank; repeatable")
    ap.add_argument("--hold-grades", type=Path, action="append", default=[],
                    help="a grades.tsv (qid, lineId, ...): no line it grades; repeatable")
    ap.add_argument("--keep-test", type=Path, action="append", default=[],
                    help="another builder's -test.jsonl: its queries, its lines and the lines near them stay out; repeatable")
    ap.add_argument("--avoid-in-test", type=Path, action="append", default=[],
                    help="pairs another run learns: no line of them, nor one near, is a test pair here; repeatable")
    ap.add_argument("--seed", type=int, default=5812)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    con = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)

    guard = Guard(con, args.hold, args.hold_grades)
    banned = {letters(r["query"]) for path in EVAL_QUERIES for r in read_tsv(path)}
    banned |= {letters(q["query"]) for q in read_tsv(HERE / "train-v2" / "questions.tsv") if q["batch"] in DEV_BATCHES}
    banned |= {letters(q) for q in guard.searched}
    marks = ",".join("?" * len(guard.held_books))
    banned |= {letters(" ".join(words(t))) for (t,) in con.execute(
        f"SELECT DISTINCT x.text FROM tocEntry e JOIN tocText x ON x.id = e.textId WHERE e.bookId IN ({marks})",
        sorted(guard.held_books))}
    kept_queries, kept_lines, kept_near = near_of(con, args.keep_test)
    _, _, learnt_near = near_of(con, args.avoid_in_test)

    headings = {i: h for i, t in con.execute("SELECT id, text FROM tocText")
                if (h := heading(t)) and HEADING_WORDS[0] <= len(h.split()) <= HEADING_WORDS[1]}
    titles = dict(con.execute("SELECT id, title FROM book"))
    entries = [(e, book, headings[text], own) for e, book, text, own in
               con.execute("SELECT id, bookId, textId, lineId FROM tocEntry") if text in headings]
    by_book = defaultdict(list)
    for i, (_, book, _, _) in enumerate(entries):
        by_book[book].append(i)
    for at in by_book.values():
        for i, h in zip(at, running_title([entries[i][2] for i in at])):
            # heading() again: a number that the running title stood before now opens the heading
            entries[i] = (*entries[i][:2], heading(h) or "", entries[i][3])
    entries = [x for x in entries if len(x[2].split()) >= HEADING_WORDS[0]]
    carried = Counter(h for _, _, h, _ in entries)
    of_book, repeated_of_book = Counter(), Counter()
    for _, book, h, _ in entries:
        of_book[book] += 1
        repeated_of_book[book] += carried[h] > REPEATED
    why = Counter()
    kept = {}                  # entry -> (book, heading, its own line)
    for e, book, h, own in entries:
        if any(titles[book].startswith(start) for start in args.skip_books):
            why["a book of --skip-books"] += 1
        elif carried[h] > REPEATED:
            why["a heading many entries carry"] += 1
        elif repeated_of_book[book] * 2 > of_book[book]:
            why["an anthology's heading"] += 1
        elif letters(h) == letters(heading(titles[book]) or titles[book]):
            why["its book's title"] += 1
        elif letters(h) in banned:
            why["a search of an evaluation, or a held book's heading"] += 1
        elif letters(h) in kept_queries:
            why["kept for another test"] += 1
        else:
            kept[e] = (book, h, own)
    print(f"{len(headings)} headings in {len(entries)} entries, {len(kept)} entries kept", file=sys.stderr)

    # The lines that stand directly under each kept entry, its first READ by their place in the book
    under = defaultdict(list)
    for lid, e in con.execute("SELECT lineId, tocEntryId FROM line_toc"):
        if e in kept and lid != kept[e][2]:
            under[e].append(lid)
    place = {}
    for lid, book, index in lines_at(con, {lid for lids in under.values() for lid in lids}):
        place[lid] = (book, index)
    rows = []                  # (heading, line id, book id, line index, passage)
    for e, lids in under.items():
        book, h, _ = kept[e]
        got = 0
        for lid in sorted(lids, key=lambda x: place[x][1])[:READ]:
            if got >= PER_ENTRY:
                break
            row = con.execute("SELECT bookId, lineIndex, heRef, content FROM line WHERE id = ?", (lid,)).fetchone()
            if lid in kept_lines or (row[0], row[1]) in kept_near:
                why["kept for another test"] += 1
                continue
            reason = guard.left_out(lid, row)
            if reason:
                why[reason] += 1
                continue
            passage = " ".join(clean(row[3]).split()[:MAX_PASSAGE_WORDS])
            if len(passage.split()) < max(MIN_WORDS, len(h.split()) + BEYOND):
                why["a line too short"] += 1
                continue
            got += 1
            rows.append((h, lid, row[0], row[1], passage))
    print(f"{len(rows)} usable rows; left out: " + ", ".join(f"{k} {v}" for k, v in why.most_common()), file=sys.stderr)

    rng.shuffle(rows)
    test, test_queries, test_near = [], set(), set()
    for h, lid, book, index, _ in rows:
        if len(test) >= args.test:
            break
        if h in test_queries or (book, index) in test_near or (book, index) in learnt_near:
            continue
        test.append({"anchor": h, "line": lid, "type": KIND})
        test_queries.add(h)
        test_near |= {(book, index + d) for d in range(-NEAR, NEAR + 1)}

    pairs, used, of = [], Counter(), Counter()
    for h, lid, book, index, passage in rows:
        if h in test_queries or (book, index) in test_near or used[h] >= PER_HEADING or of[book] >= PER_BOOK:
            continue
        used[h] += 1
        of[book] += 1
        pairs.append({"anchor": h, "positive": passage, "type": KIND, "line": lid})
    pairs = pairs[:args.take]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    test_path = args.out.with_name(args.out.stem + "-test.jsonl")
    with test_path.open("w", encoding="utf-8") as f:
        for p in test:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"{len(pairs)} pairs on {len({p['anchor'] for p in pairs})} headings of {len({p['line'] for p in pairs})} "
          f"lines -> {args.out}; {len(test)} kept out -> {test_path}")


if __name__ == "__main__":
    main()
