"""Training pairs from the lines themselves: a few words in a row from a line as the query, the line as the passage to
find. A reader often searches by words he remembers from the text: a quarter of the judged searches the model fails
are a quote or a part of one (eval-pool/results-material.md), and no query a model learnt from is such a one. They are
whole passages (the links), questions and statements.

    python build_fragment_pairs.py --db seforim.db --out build/train/fragment-pairs.jsonl [--take 40000] [--test 2000]
        [--hold pool.json ...] [--hold-grades grades.tsv ...] [--keep-test build/train/toc-pairs-test.jsonl]

Lines are drawn as build_distill_queries.py draws them: half over the whole library, books by their length, and half
from the halacha families. A line of LINE_WORDS words or more gives one fragment: FRAGMENT_WORDS words in a row from
anywhere in what the model reads of it, written as a search holds them (build_distill_queries.words: no points,
accents, tags, brackets or numbering). A fragment of words that are all among the COMMON most frequent ("אמר רבי
יוחנן") names no line and is not taken, nor is a fragment that another pair has.

Nothing an evaluation measures is touched, as in build_collection_pairs.py (its Guard, --hold, --hold-grades,
--keep-test). --test keeps that many pairs out, their lines and the lines near them, written beside --out
(-test.jsonl) to measure a model on fragments of lines it did not learn.
"""

import argparse
import itertools
import json
import random
import sqlite3
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "train-v2"))
from build_collection_pairs import Guard  # noqa: E402
from build_distill_queries import HALACHA, words  # noqa: E402
from build_toc_pairs import near_of  # noqa: E402
from build_train_pairs import MAX_PASSAGE_WORDS  # noqa: E402
from pardes_semantic.clean import clean  # noqa: E402
from sample_targets import FAMILIES, NEAR  # noqa: E402

LINE_WORDS = 12
FRAGMENT_WORDS = (3, 7)
COMMON = 300
# A fragment holds this many words that are not common ones, and is looked for this many times in a line
TELLING = 2
TRIES = 4
KIND = "fragment"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--take", type=int, default=40_000, help="pairs, half over the library and half of halacha")
    ap.add_argument("--test", type=int, default=2000, help="pairs kept out whole, written beside --out")
    ap.add_argument("--hold", type=Path, action="append", default=[],
                    help="a pool spec (eval-pool/pool_spec.py's): no line its searches rank; repeatable")
    ap.add_argument("--hold-grades", type=Path, action="append", default=[],
                    help="a grades.tsv (qid, lineId, ...): no line it grades; repeatable")
    ap.add_argument("--keep-test", type=Path, action="append", default=[],
                    help="another builder's -test.jsonl: its lines and the lines near them stay out; repeatable")
    ap.add_argument("--seed", type=int, default=5813)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    con = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)

    guard = Guard(con, args.hold, args.hold_grades)
    _, kept_lines, kept_near = near_of(con, args.keep_test)

    def books(where):
        return [b for b in con.execute(f"SELECT b.id, b.totalLines FROM book b WHERE {where} AND b.totalLines > 0")
                if b[0] not in guard.held_books]

    def draw(pool, cumulative):
        book, n = rng.choices(pool, cum_weights=cumulative)[0]
        index = rng.randrange(n)
        row = con.execute("SELECT id, heRef, content FROM line WHERE bookId = ? AND lineIndex = ?", (book, index)).fetchone()
        return (row[0], book, index, row[1], row[2]) if row else None

    pools = [(pool, list(itertools.accumulate(n for _, n in pool)))
             for pool in (books("1 = 1"), books(" OR ".join(f"({FAMILIES[f]})" for f in HALACHA)))]
    # The words every line has: counted on lines drawn as the pairs' are
    counts = Counter()
    for pool, cumulative in pools:
        for _ in range(10_000):
            row = draw(pool, cumulative)
            if row:
                counts.update(words(row[4]))
    common = {w for w, _ in counts.most_common(COMMON)}

    total = args.take + args.test
    rows, seen_lines, seen_fragments, why = [], set(), set(), Counter()
    for pool, cumulative in pools:
        drawn = tries = 0
        while drawn < total // 2 and tries < total * 20:
            tries += 1
            row = draw(pool, cumulative)
            if row is None or row[0] in seen_lines:
                continue
            lid, book, index, ref, content = row
            if lid in kept_lines or (book, index) in kept_near:
                why["kept for another test"] += 1
                continue
            reason = guard.left_out(lid, (book, index, ref, content))
            if reason:
                why[reason] += 1
                continue
            w = words(content)[:MAX_PASSAGE_WORDS]
            if len(w) < LINE_WORDS:
                why["a line too short"] += 1
                continue
            for _ in range(TRIES):
                k = rng.randint(*FRAGMENT_WORDS)
                start = rng.randrange(0, len(w) - k + 1)
                fragment = w[start:start + k]
                if sum(1 for x in fragment if x not in common) >= TELLING and " ".join(fragment) not in seen_fragments:
                    break
            else:
                why["no telling fragment"] += 1
                continue
            seen_lines.add(lid)
            seen_fragments.add(" ".join(fragment))
            drawn += 1
            rows.append((" ".join(fragment), lid, book, index, " ".join(clean(content).split()[:MAX_PASSAGE_WORDS])))
    print(f"{len(rows)} lines drawn; left out: " + ", ".join(f"{k} {v}" for k, v in why.most_common()), file=sys.stderr)

    rng.shuffle(rows)
    test, test_near = [], set()
    for fragment, lid, book, index, _ in rows:
        if len(test) >= args.test:
            break
        if (book, index) in test_near:
            continue
        test.append({"anchor": fragment, "line": lid, "type": KIND})
        test_near |= {(book, index + d) for d in range(-NEAR, NEAR + 1)}
    pairs = [{"anchor": fragment, "positive": passage, "type": KIND, "line": lid}
             for fragment, lid, book, index, passage in rows if (book, index) not in test_near][:args.take]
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
