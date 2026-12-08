"""The real searches that have grades, all together, for several models' ranks (../results-material.md): the 229 a
judge graded from several models' lines (judge/k/), the 451 of judge/, eval-real and eval-v1's batch 2, and with
--grades the feedback's. A question about the training (more material, another kind of it) is decided by these
searches, and each evaluation alone is too small to tell two trainings apart.

    python eval-pool/probes/graded_measure.py berel2=build/work/ranks-berel2.json+build/work/judge2-ranks-berel2.json \
        berelh1=build/material/ranks-berelh1.json [--base berel2] [--grades fbeval=build/feedback/grades.tsv]

A model is <name>=<ranks.json>[+<ranks.json>...], ../../pool_rank.py's files over one spec or several; a search's key is
<evaluation>/<qid>, and --grades adds an evaluation by the first part of its searches' keys. Each model orders a
search's graded lines only, as ../judged_measure.py does. Per evaluation and for all of them together: the searches
whose first line is good (graded 2 or 3), those with a good line in the first three, and the mean NDCG@10 of the
graded lines (a line's gain 2^grade - 1). Each pair of models, or with --base each model against that one, search by
search: the first good line against twice its noise (2 * sqrt(b + c), as ../judged_measure.py), and the mean difference
of NDCG@10 against twice its standard error. The second reads every graded line and not only the first, and tells
smaller differences apart.
"""
import argparse
import csv
import json
import math
from collections import defaultdict
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).resolve().parents[2]
GOOD = 2
# The grades of each evaluation, by the first part of its searches' keys, and what a table calls it
GRADES = {"judged": "judge/k/grades.tsv", "j": "judge/grades.tsv", "real": "eval-real/grades.tsv", "v1": "eval-v1/grades.tsv"}
NAMES = {"judged": "the 229 of judge/k", "j": "the 451 of judge", "real": "eval-real", "v1": "eval-v1, batch 2"}


def grades_of(path: Path) -> dict[str, dict[int, int]]:
    graded = defaultdict(dict)
    for r in csv.DictReader(path.open(encoding="utf-8"), delimiter="\t"):
        graded[r["qid"]][int(r["lineId"])] = int(r["grade"])
    return graded


def ndcg(order: list[int], k: int = 10) -> float | None:
    """NDCG@k of the graded lines in a model's [order]; None when none of them has a gain."""
    def dcg(grades):
        return sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(grades[:k]))
    ideal = dcg(sorted(order, reverse=True))
    return dcg(order) / ideal if ideal else None


def outcomes(ranks: dict, grades: dict[str, dict]) -> dict[str, tuple]:
    """{search key: (first line good, a good line in three, NDCG@10)} for every search the model ranked a graded line of."""
    out = {}
    for prefix, graded in grades.items():
        for qid, lines in graded.items():
            r = ranks.get(f"{prefix}/{qid}")
            order = [lines[i] for i in r["ids"] if i in lines] if r else []
            if order:
                out[f"{prefix}/{qid}"] = (order[0] >= GOOD, any(g >= GOOD for g in order[:3]), ndcg(order))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+", help="<name>=<ranks.json>[+<ranks.json>...]")
    ap.add_argument("--base", help="compare every model with this one only")
    ap.add_argument("--grades", action="append", default=[],
                    help="<the first part of the searches' keys>=<grades.tsv>: one more evaluation; repeatable")
    args = ap.parse_args()
    grades = {prefix: grades_of(HERE / path) for prefix, path in GRADES.items()}
    names = dict(NAMES)
    for spec in args.grades:
        prefix, _, path = spec.partition("=")
        grades[prefix] = grades_of(Path(path))
        names[prefix] = prefix
    models = {}
    for spec in args.models:
        name, _, paths = spec.partition("=")
        ranks = {}
        for path in paths.split("+"):
            ranks.update(json.loads(Path(path).read_text("utf-8")))
        models[name] = outcomes(ranks, grades)
    common = set.intersection(*(set(of) for of in models.values()))
    pairs = [(args.base, n) for n in models if n != args.base] if args.base else list(combinations(models, 2))
    for group in list(grades) + ["all"]:
        keys = sorted(k for k in common if group == "all" or k.split("/")[0] == group)
        if not keys:
            continue
        print(f"{names.get(group, 'all of them together')}: {len(keys)} searches")
        for name, of in models.items():
            scored = [of[k][2] for k in keys if of[k][2] is not None]
            print(f"  {name}: first good {sum(of[k][0] for k in keys)}, good in three {sum(of[k][1] for k in keys)}, "
                  f"NDCG@10 {sum(scored) / len(scored):.4f}")
        for a, b in pairs:
            A, B = models[a], models[b]
            only_a = sum(1 for k in keys if A[k][0] and not B[k][0])
            only_b = sum(1 for k in keys if B[k][0] and not A[k][0])
            bar = 2 * math.sqrt(only_a + only_b)
            verdict = "within the noise" if abs(only_a - only_b) < bar or only_a == only_b else f"{a if only_a > only_b else b} better"
            d = [B[k][2] - A[k][2] for k in keys if A[k][2] is not None and B[k][2] is not None]
            mean = sum(d) / len(d)
            error = 2 * math.sqrt(sum((v - mean) ** 2 for v in d) / (len(d) - 1) / len(d)) if len(d) > 1 else 0.0
            verdict2 = "within the noise" if abs(mean) < error or mean == 0 else f"{b if mean > 0 else a} better"
            print(f"    {a} / {b}: first good only {a} {only_a}, only {b} {only_b}, bar {bar:.1f}: {verdict} | "
                  f"NDCG@10 {b} - {a} {mean:+.4f}, twice its error {error:.4f}: {verdict2}")


if __name__ == "__main__":
    main()
