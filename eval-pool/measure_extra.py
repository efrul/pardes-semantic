"""What the pool's ranks files give beyond eval-pool/judged_measure.py and eval-crfh/measure.py, for the judged-pairs test:

    python eval-pool/measure_extra.py dev    --pool pool.json --out dev.jsonl          # rows for dev_measure.py
    python eval-pool/measure_extra.py quotes --db seforim.db ranks-a.json ranks-b.json # the quote's source first
    python eval-pool/measure_extra.py clean  --pairs pairs.jsonl --searches searches.json --grades grades.tsv \
        --db seforim.db ranks-a.json ranks-b.json            # the judged evaluation, by overlap with training

quotes: in each of eval-real/quotes/'s searches (a run of the Gemara, the Mishna and the verses, ga to vb in pool.json),
the place of the first line among a model's first ten that is in the quote's source books and holds its words: the
dense side alone (README.md, "the quotes, the source first"). It imports eval-real/level_order.py and train-v2's letters.
"""

import argparse
import csv
import json
import math
import re
import sqlite3
import sys
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval-real"))
sys.path.insert(0, str(ROOT / "train-v2"))
sys.path.insert(0, str(ROOT))


def name_of(path: Path) -> str:
    return path.stem.removeprefix("ranks-")


def dev(args) -> None:
    pool = json.loads(args.pool.read_text("utf-8"))["searches"]
    rows = {r["id"]: r for r in csv.DictReader(open(ROOT / "train-v2" / "questions.tsv", encoding="utf-8"), delimiter="\t")}
    n = 0
    with args.out.open("w", encoding="utf-8") as f:
        for s in pool:
            name, _, i = s["key"].partition("/")
            if name != "dev":
                continue
            q = rows[f"t2-{int(i):04d}"]
            assert q["query"] == s["query"], i
            # No lexical side here: only dev_measure.py's "dense alone" column means anything for these rows
            f.write(json.dumps({"id": i, "expected": int(q["target_line"]), "group": q["style"], "lexCand": [],
                                "denseCand": s["candidates"]}) + "\n")
            n += 1
    print(f"{n} dev questions -> {args.out}")


def quotes(args) -> None:
    from level_order import book_levels, fetch_lines
    con = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
    level, about = book_levels(con)
    kinds = {"g": ("gemara", "bavli"), "m": ("mishna", "mishna"), "v": ("verses", "tanakh")}
    roots = {"bavli": ("תלמוד > בבלי",), "mishna": ("משנה", "תלמוד > בבלי", "תלמוד > ירושלמי"), "tanakh": ("תנ״ך",)}
    expected, sources = {}, {}
    for letter, (file, kind) in kinds.items():
        for r in csv.DictReader(open(ROOT / "eval-real" / "quotes" / f"{file}.tsv", encoding="utf-8"), delimiter="\t"):
            expected[(letter, r["id"])] = r["expected"]
        source_level = "מקרא" if kind == "tanakh" else 'חז"ל'
        sources[letter] = {b for b, (_, p) in about.items() if p.startswith(roots[kind]) and level[b] == source_level}
    models = {name_of(p): json.loads(p.read_text("utf-8")) for p in args.ranks}
    keys = sorted(k for k in next(iter(models.values())) if k.split("/")[0] in ("ga", "gb", "ma", "mb", "va", "vb"))
    need = {d for ranks in models.values() for k in keys for d in ranks[k]["ids"][:10]}
    lines = fetch_lines(con, need, None)
    plain = re.compile(r"[^א-ת ]")

    def is_source(d, letter, words):
        text = lines[d][2]
        key = " ".join(plain.sub(" ", re.sub(r"[֑-ׇ]", "", re.sub(r"<[^>]+>", "", text).replace("־", " "))).split())
        return lines[d][0] in sources[letter] and words in key

    first = {}
    for name, ranks in models.items():
        places = {}
        for k in keys:
            group, i = k.split("/")
            words = expected[(group[0], i)]
            places[k] = next((n + 1 for n, d in enumerate(ranks[k]["ids"][:10]) if is_source(d, group[0], words)), None)
        first[name] = {k for k, p in places.items() if p == 1}
        by = {g: sum(1 for k, p in places.items() if p == 1 and k.startswith(g + "/")) for g in ("ga", "gb", "ma", "mb", "va", "vb")}
        print(f"{name}: {len(keys)} quote searches; the source first {len(first[name])}, in 3 "
              f"{sum(1 for p in places.values() if p and p <= 3)}, in 10 {sum(1 for p in places.values() if p)} | first, by run: {by}")
    for a, b in combinations(models, 2):
        only_a, only_b = len(first[a] - first[b]), len(first[b] - first[a])
        print(f"{a} / {b}: only the first {only_a}, only the second {only_b}, noise bar {2 * math.sqrt(only_a + only_b):.1f}")


def clean(args) -> None:
    """The judged evaluation's searches split by what the training pairs hold: a search one of whose good lines is a
    positive of a training pair (the same need asked again, in other words), and the others."""
    from build_pairs import letters
    from pardes_semantic.clean import clean as clean_text
    from build_train_pairs import MAX_PASSAGE_WORDS
    con = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
    positives = {json.loads(line)["positive"] for line in args.pairs.open(encoding="utf-8")}
    anchors = [set(letters(json.loads(line)["anchor"]).split()) for line in args.pairs.open(encoding="utf-8")]
    grades = {}
    for r in csv.DictReader(args.grades.open(encoding="utf-8"), delimiter="\t"):
        grades.setdefault(r["qid"], {})[int(r["lineId"])] = int(r["grade"])
    searches = {s["key"]: s for s in json.loads(args.searches.read_text("utf-8"))["searches"]}

    def passage(d):
        (content,) = con.execute("SELECT content FROM line WHERE id = ?", (d,)).fetchone()
        return " ".join(clean_text(content or "").split()[:MAX_PASSAGE_WORDS])

    shared, close = set(), set()
    for key, s in searches.items():
        good = [d for d, g in grades[key].items() if g >= 2]
        if any(passage(d) in positives for d in good):
            shared.add(key)
        words = set(letters(s["query"]).split())
        if any(len(words & a) / len(words | a) >= 0.5 for a in anchors if a):
            close.add(key)
    print(f"{len(searches)} judged evaluation searches: {len(shared)} have a good line that is a training positive; "
          f"{len(close)} share half their words or more with a training search; {len(shared | close)} either")
    models = {name_of(p): json.loads(p.read_text("utf-8")) for p in args.ranks}
    for label, keys in (("all", set(searches)), ("apart from training", set(searches) - shared - close),
                        ("near training", shared | close)):
        got = {}
        for name, ranks in models.items():
            got[name] = {}
            for key in keys:
                order = [grades[key][d] for d in ranks[key]["ids"] if d in grades[key]]
                if order:
                    got[name][key] = (order[0] >= 2, any(g >= 2 for g in order[:3]), any(g >= 3 for g in order[:3]))
            v = got[name].values()
            print(f"{label:20s} {name:28s} {len(v):4d} searches: first good {sum(x[0] for x in v):3d}, good in 3 "
                  f"{sum(x[1] for x in v):3d}, source in 3 {sum(x[2] for x in v):3d}")
        for a, b in combinations(models, 2):
            common = got[a].keys() & got[b].keys()
            only_a = sum(1 for k in common if got[a][k][0] and not got[b][k][0])
            only_b = sum(1 for k in common if got[b][k][0] and not got[a][k][0])
            print(f"{label:20s} {a} / {b}: only the first {only_a}, only the second {only_b}, "
                  f"noise bar {2 * math.sqrt(only_a + only_b):.1f}")
    if args.list:
        print("near training:", " ".join(sorted(k.split("/")[1] for k in shared | close)))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="what", required=True)
    d = sub.add_parser("dev")
    d.add_argument("--pool", type=Path, required=True)
    d.add_argument("--out", type=Path, required=True)
    q = sub.add_parser("quotes")
    q.add_argument("--db", type=Path, required=True)
    q.add_argument("ranks", nargs="+", type=Path)
    c = sub.add_parser("clean")
    c.add_argument("--pairs", type=Path, required=True)
    c.add_argument("--searches", type=Path, required=True)
    c.add_argument("--grades", type=Path, required=True)
    c.add_argument("--db", type=Path, required=True)
    c.add_argument("--list", action="store_true")
    c.add_argument("ranks", nargs="*", type=Path)
    args = ap.parse_args()
    {"dev": dev, "quotes": quotes, "clean": clean}[args.what](args)


if __name__ == "__main__":
    main()
