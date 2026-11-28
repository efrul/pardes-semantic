"""The queries of the index check (eval-100/harness/IndexCheck.kt, then check_index.py; BENCHMARK.md, sections 7 and 8):
eval-real's 155 searches (group real), eval-100's 100 (e100) and 200 runs of 40 words from the start of random lines
of 40 words or more (rand40, the line's id as expected), as IndexCheck.kt reads them: id, group, query, expected.

    python check_index_queries.py seforim.db build/index-check/queries.tsv

The random lines' words are the library's text: the file stays in build/, out of the repository (CLAUDE.md).
"""

import csv
import random
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pardes_semantic.clean import clean  # noqa: E402

HERE = Path(__file__).resolve().parent
RANDOM, WORDS, SEED = 200, 40, 455


def main() -> None:
    db, out = Path(sys.argv[1]), Path(sys.argv[2])
    rows = []
    for r in csv.DictReader(open(HERE / "eval-real" / "queries.tsv", encoding="utf-8"), delimiter="\t"):
        rows.append((f"real-{r['id']}", "real", r["query"], ""))
    for r in csv.DictReader(open(HERE / "eval-100" / "queries.tsv", encoding="utf-8"), delimiter="\t"):
        rows.append((f"e100-{r['id']}", "e100", r["query"], ""))
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    top = con.execute("SELECT max(id) FROM line").fetchone()[0]
    rng = random.Random(SEED)
    taken = set()
    while sum(1 for r in rows if r[1] == "rand40") < RANDOM:
        lid = rng.randint(1, top)
        if lid in taken:
            continue
        taken.add(lid)
        row = con.execute("SELECT content FROM line WHERE id = ?", (lid,)).fetchone()
        words = clean(row[0]).split() if row else []
        if len(words) >= WORDS:
            rows.append((f"rand40-{lid}", "rand40", " ".join(words[:WORDS]), str(lid)))
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        f.write("id\tgroup\tquery\texpected\n")
        for r in rows:
            f.write("\t".join(x.replace("\t", " ") for x in r) + "\n")
    print(f"{len(rows)} queries -> {out}")


if __name__ == "__main__":
    main()
