"""Review: the app's page (the first ten lines of the fused list, as eval-100/harness/Eval.kt's `hybrid` gives them)
on the 229 judged searches of judge/k, with pack 5 as released and with the joint index at several weights of the dense
side (pardes-model.json's hybridDenseWeight). pages.json holds each run's page by line ids, the scope the app ran the
search in, and nothing else: the searches are users', the lines' text the library's.

    python eval-pool/review-2026-11-30/page_measure.py [--judges-only]

First good, good in three, the source in three; a line no one judged counts 0. The grades are judge/k's, and
page-grades.tsv's for the lines of the joint pages' first three that judge/k had not read (weights 2, 3 and 4; judged
here, blind, with 60 lines judge/k had read mixed in: page-grades-known.tsv, compared below). --judges-only leaves
page-grades.tsv out.
"""
import collections
import csv
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent


def read(path):
    grades = collections.defaultdict(dict)
    for r in csv.DictReader(open(path, encoding="utf-8"), delimiter="\t"):
        grades[r["qid"]][int(r["lineId"])] = int(r["grade"])
    return grades


def main() -> None:
    judges = read(ROOT / "judge/k/grades.tsv")
    grades = collections.defaultdict(dict, {q: dict(g) for q, g in judges.items()})
    if "--judges-only" not in sys.argv:
        for q, g in read(HERE / "page-grades.tsv").items():
            grades[q].update(g)
    pages = json.loads((HERE / "pages.json").read_text("utf-8"))
    print("run\tsearches\tin the base books\tfirst good\tgood in 3\tsource in 3\tunjudged: first\tin the first 3")
    firsts = {}
    for name, page in pages.items():
        first = in3 = src3 = u1 = u3 = 0
        firsts[name] = set()
        for qid, p in page.items():
            top = [grades[qid].get(line) for line in p["lines"][:3]]
            u1 += bool(top) and top[0] is None
            u3 += sum(g is None for g in top)
            top = [g or 0 for g in top]
            if top and top[0] >= 2:
                first += 1
                firsts[name].add(qid)
            in3 += any(g >= 2 for g in top)
            src3 += any(g == 3 for g in top)
        base = sum(p["scope"] == "base" for p in page.values())
        print(f"{name}\t{len(page)}\t{base}\t{first}\t{in3}\t{src3}\t{u1}\t{u3}")
    names = list(pages)
    for other in names[1:]:
        a, b = len(firsts[names[0]] - firsts[other]), len(firsts[other] - firsts[names[0]])
        print(f"first good: only {names[0]} {a}, only {other} {b}, noise {2 * math.sqrt(a + b):.1f}")
    pairs = [(g, judges[q][line]) for q, lines in read(HERE / "page-grades-known.tsv").items() for line, g in lines.items()]
    agree = sum((a >= 2) == (b >= 2) for a, b in pairs)
    p1, p2 = sum(a >= 2 for a, _ in pairs) / len(pairs), sum(b >= 2 for _, b in pairs) / len(pairs)
    chance = p1 * p2 + (1 - p1) * (1 - p2)
    print(f"the lines judge/k had read: {len(pairs)}; good or not, the same {agree} "
          f"(kappa {(agree / len(pairs) - chance) / (1 - chance):.2f}); good only here "
          f"{sum(a >= 2 > b for a, b in pairs)}, only for judge/k {sum(b >= 2 > a for a, b in pairs)}")


if __name__ == "__main__":
    main()
