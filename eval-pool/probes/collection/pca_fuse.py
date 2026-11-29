"""A probe: how much of a fusion survives in fewer dimensions, on the held-out tests (test_rank.py --vectors).

    python eval-pool/probes/collection/pca_fuse.py tune14 berel1 [--dim 384] [--test <-test.jsonl>]

From two models' vectors of the test's lines and questions, three rankings beside the two models and their fusion
(test_rank.py --fuse, half of each one's cosine):
- the fusion's PCA to --dim: the targets a student of both learns (distill_model.py --teachers), so the most of the
  fusion such a student can keep;
- the second model's PCA to --dim, fused with the first: the second at --dim dimensions without training (BEREL's
  index at 384 instead of 768);
- the second model's first --dim dimensions, renormalized, fused with the first: what Matryoshka keeps, before training
  (a model not trained for it loses more).
The PCA is fitted on the test's lines alone (documents, as the index holds them), and the questions projected by it;
--fit <another -test.jsonl>: on that test's lines instead (the same models' vectors), so that no line it ranks fitted it.
Writes each as test_rank.py's places (<test>-<name>.npz), for test_rank.py --compare: <first>+<second>,
<first>+<second>-pca384 (the fusion's PCA), <first>+<second>pca384 and <first>+<second>d384. Prints numbers only.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent)]
from test_rank import TEST, report, result, vectors  # noqa: E402


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def pca(docs: np.ndarray, dim: int) -> tuple[np.ndarray, float]:
    """The first [dim] principal directions of [docs] (rows), and the share of the variance they keep."""
    centred = docs - docs.mean(axis=0)
    values, vecs = np.linalg.eigh(centred.T @ centred / len(docs))
    return vecs[:, ::-1][:, :dim].T, float(values[::-1][:dim].sum() / values.sum())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("first")
    ap.add_argument("second")
    ap.add_argument("--dim", type=int, default=384)
    ap.add_argument("--test", type=Path, default=TEST)
    ap.add_argument("--fit", type=Path, help="fit the PCA on this other test's lines (its vectors of the two models)")
    args = ap.parse_args()
    a, b = (np.load(vectors(args.test, name)) for name in (args.first, args.second))
    assert (a["docs"] == b["docs"]).all() and (a["lines"] == b["lines"]).all(), "not the same lines"
    docs, lines = a["docs"], a["lines"]
    pos = {int(d): k for k, d in enumerate(docs)}
    rows = np.array([pos[int(line)] for line in lines])
    kept = [r for r in map(json.loads, args.test.open(encoding="utf-8")) if r["line"] in pos]
    kinds = [r["type"] for r in kept]
    Ma, Qa, Mb, Qb = (z[k].astype(np.float32) for z in (a, b) for k in ("M", "Q"))

    def place(M: np.ndarray, Q: np.ndarray, name: str) -> None:
        score = unit(M) @ unit(Q).T
        true = score[rows, np.arange(len(lines))]
        places = (score > true[None, :]).sum(0) + 1
        np.savez(result(args.test, name), place=places, type=np.array(kinds), line=lines)
        report(f"{name}, among {len(docs)} lines", places, kinds)

    # The fusion: each model's normalized vector, side by side, over the square root of two
    fused_m = np.concatenate([unit(Ma), unit(Mb)], axis=1) / np.sqrt(2)
    fused_q = np.concatenate([unit(Qa), unit(Qb)], axis=1) / np.sqrt(2)
    fusion = f"{args.first}+{args.second}"
    place(fused_m, fused_q, fusion)
    # The lines the PCA is fitted on: this test's, or another's (--fit)
    fit_a, fit_b = Ma, Mb
    if args.fit:
        fit_a, fit_b = (np.load(vectors(args.fit, name))["M"].astype(np.float32) for name in (args.first, args.second))
        fusion += "-fit"
        print(f"the PCA fitted on {len(fit_a)} lines of {args.fit.name}")
    comp, kept_share = pca(np.concatenate([unit(fit_a), unit(fit_b)], axis=1) / np.sqrt(2), args.dim)
    print(f"the fusion's PCA to {args.dim} keeps {kept_share:.1%} of its variance (over the lines)")
    place(fused_m @ comp.T, fused_q @ comp.T, f"{fusion}-pca{args.dim}")
    comp, kept_share = pca(unit(fit_b), args.dim)
    print(f"{args.second}'s PCA to {args.dim} keeps {kept_share:.1%} of its variance (over the lines)")
    for label, mb, qb in ((f"pca{args.dim}", unit(Mb) @ comp.T, unit(Qb) @ comp.T),
                          (f"d{args.dim}", Mb[:, :args.dim], Qb[:, :args.dim])):
        m = np.concatenate([unit(Ma), unit(mb)], axis=1) / np.sqrt(2)
        q = np.concatenate([unit(Qa), unit(qb)], axis=1) / np.sqrt(2)
        place(m, q, f"{args.first}+{args.second}{label}{'-fit' if args.fit else ''}")


if __name__ == "__main__":
    main()
