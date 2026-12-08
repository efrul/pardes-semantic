"""The app's page under several weights of the dense side (../search-order/harness/Weights.kt's pages.jsonl), on the
graded real searches (results-dense-weight.md): how many of a page's first lines have a grade, and the measures twice,
a line no one graded counted 0, and left out of the page (a condensed list). Each weight against --base, search by
search: the first good line against twice its noise (2 * sqrt(b + c)), and the mean difference of NDCG@10 against twice
its standard error. NDCG's ideal is of all the search's graded lines, on the page or not.

    python eval-real/weight_pages.py pages.jsonl keys.json [--base w3] [--grades fbeval=build/feedback/grades.tsv ...]

keys.json gives each id of the harness's queries.tsv its search's key, <evaluation>/<qid>, as a pool's spec names it;
--grades adds an evaluation by the first part of its searches' keys, as ../eval-pool/probes/graded_measure.py's.
Prints numbers alone, never a search's text.
"""
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
GOOD = 2
GRADES = {"judged": "judge/k/grades.tsv", "j": "judge/grades.tsv", "real": "eval-real/grades.tsv", "v1": "eval-v1/grades.tsv"}
NAMES = {"judged": "the 229 of judge/k", "j": "the 451 of judge", "real": "eval-real", "v1": "eval-v1, batch 2"}


def grades_of(path: Path) -> dict[str, dict[int, int]]:
    graded = defaultdict(dict)
    for r in csv.DictReader(path.open(encoding="utf-8"), delimiter="\t"):
        graded[r["qid"]][int(r["lineId"])] = int(r["grade"])
    return graded


def dcg(grades: list[int], k: int = 10) -> float:
    return sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(grades[:k]))


def measures(page: list[int], lines: dict[int, int]) -> dict:
    """One page against one search's graded [lines]: "0" counts a line no one graded 0, "out" leaves it out."""
    ideal = dcg(sorted(lines.values(), reverse=True))
    zero = [lines.get(d, 0) for d in page]
    out = [lines[d] for d in page if d in lines]
    return {"graded3": sum(d in lines for d in page[:3]), "of3": len(page[:3]),
            "graded10": sum(d in lines for d in page[:10]), "of10": len(page[:10]),
            "first0": bool(zero) and zero[0] >= GOOD, "three0": any(g >= GOOD for g in zero[:3]), "ndcg0": dcg(zero) / ideal,
            "firstOut": bool(out) and out[0] >= GOOD, "threeOut": any(g >= GOOD for g in out[:3]), "ndcgOut": dcg(out) / ideal}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pages", type=Path)
    ap.add_argument("keys", type=Path)
    ap.add_argument("--base", default="w3")
    ap.add_argument("--grades", action="append", default=[], help="<prefix>=<grades.tsv>, an evaluation outside the repository")
    args = ap.parse_args()
    files = {p: HERE / f for p, f in GRADES.items()}
    for spec in args.grades:
        prefix, _, path = spec.partition("=")
        files[prefix] = Path(path)
    graded = {p: grades_of(f) for p, f in files.items()}
    keys = json.loads(args.keys.read_text("utf-8"))
    scopes, per = Counter(), defaultdict(dict)   # per: weight -> search key -> its measures
    for raw in args.pages.open(encoding="utf-8"):
        r = json.loads(raw)
        key = keys[str(r["id"])]
        prefix, _, qid = key.partition("/")
        lines = graded.get(prefix, {}).get(qid)
        if not lines or not any(g > 0 for g in lines.values()):
            continue
        scopes[r["scope"]] += 1
        for name, page in r["pages"].items():
            if name != "error":
                per[name][key] = measures(page, lines)
    names = list(per)
    common = sorted(set.intersection(*(set(v) for v in per.values())))
    print(f"{len(common)} graded searches; " + ", ".join(f"{v} in {k} books" for k, v in scopes.items()))
    groups = [(NAMES.get(p, p), [k for k in common if k.split("/")[0] == p]) for p in files] + [("all of them together", common)]
    for label, ks in groups:
        if not ks:
            continue
        print(f"\n{label}: {len(ks)} searches")
        print("  weight | graded of the first 3, 10 | ungraded as 0: first good, good in 3, NDCG@10 | left out: the same")
        for n in names:
            m = per[n]

            def total(field, m=m):
                return sum(m[k][field] for k in ks)
            print(f"  {n:6s} | {total('graded3') / max(1, total('of3')):.0%}, {total('graded10') / max(1, total('of10')):.0%} | "
                  f"{total('first0')}, {total('three0')}, {total('ndcg0') / len(ks):.4f} | "
                  f"{total('firstOut')}, {total('threeOut')}, {total('ndcgOut') / len(ks):.4f}")
        for n in names:
            if n == args.base or args.base not in per:
                continue
            a, b = per[args.base], per[n]
            parts = []
            for first, nd in (("first0", "ndcg0"), ("firstOut", "ndcgOut")):
                x = sum(1 for k in ks if a[k][first] and not b[k][first])
                y = sum(1 for k in ks if b[k][first] and not a[k][first])
                d = [b[k][nd] - a[k][nd] for k in ks]
                mean = sum(d) / len(d)
                se = math.sqrt(sum((v - mean) ** 2 for v in d) / (len(d) - 1) / len(d)) if len(d) > 1 else 0.0
                parts.append(f"only {args.base} {x}, only {n} {y}, noise {2 * math.sqrt(x + y):.1f}; NDCG@10 {mean:+.4f}, twice its error {2 * se:.4f}")
            print(f"    {n} against {args.base}, ungraded as 0: {parts[0]} | left out: {parts[1]}")


if __name__ == "__main__":
    main()
