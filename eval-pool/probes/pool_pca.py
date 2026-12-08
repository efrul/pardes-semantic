"""A probe: two models' frozen vectors of a pool spec (vectors.py), fused and projected to fewer dimensions, as ranks
files for the pool's measures (probes/judged_pairs.py, judged_measure.py, ../eval-crfh/measure.py, outside_judged.py
score), as collection/pca_fuse.py does on the held-out tests.

    python eval-pool/probes/pool_pca.py <spec.json> <vec-a.npz> <vec-b.npz> --fit-a <a's test_rank vectors> \
        --fit-b <b's test_rank vectors> --out <prefix> [--dim 384]

Writes <prefix>-a.json and <prefix>-b.json (each model alone, as pool_rank.py ranks it, but for ties between identical
lines, whose vectors differ in their last bits from one embedding to the next: compare within these files),
<prefix>.json (the fusion: half of each one's cosine, fuse_ranks.py --raw), <prefix>-pca384.json (the fusion's PCA:
one index of 384 dimensions for both models, both run on the query), <prefix>pca384.json (the second model's PCA to
384, fused with the first: its index at 384 dimensions, without training) and <prefix>-b-pca384.json (the second model
alone at its PCA's 384 dimensions: one model in an index of today's size; give the same model twice to measure only
that). The PCA is fitted on other lines than the pool's: a held-out test's (collection/test_rank.py --vectors of the
same two models), so no line it ranks fitted it.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def pca(docs: np.ndarray, dim: int) -> np.ndarray:
    """The first [dim] principal directions of [docs] (rows)."""
    centred = docs - docs.mean(axis=0)
    values, vecs = np.linalg.eigh(centred.T @ centred / len(docs))
    return vecs[:, ::-1][:, :dim].T


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("spec", type=Path)
    ap.add_argument("a", type=Path)
    ap.add_argument("b", type=Path)
    ap.add_argument("--fit-a", type=Path, required=True)
    ap.add_argument("--fit-b", type=Path, required=True)
    ap.add_argument("--out", required=True, help="the ranks files' prefix (build/rerank/ranks-tune14+berel1)")
    ap.add_argument("--dim", type=int, default=384)
    args = ap.parse_args()
    a, b = np.load(args.a), np.load(args.b)
    assert (a["doc_ids"] == b["doc_ids"]).all() and (a["keys"] == b["keys"]).all(), "not the same lines and searches"
    row = {int(d): k for k, d in enumerate(a["doc_ids"])}
    da, db = unit(a["docs"].astype(np.float32)), unit(b["docs"].astype(np.float32))
    qa, qb = unit(a["queries"].astype(np.float32)), unit(b["queries"].astype(np.float32))
    fa, fb = (unit(np.load(p)["M"].astype(np.float32)) for p in (args.fit_a, args.fit_b))
    joint = pca(np.concatenate([fa, fb], axis=1) / np.sqrt(2), args.dim)
    single = pca(fb, args.dim)
    # Each variant as (documents, queries) whose dot products are its scores
    fused_d, fused_q = np.concatenate([da, db], axis=1) / np.sqrt(2), np.concatenate([qa, qb], axis=1) / np.sqrt(2)
    db_p, qb_p = unit(db @ single.T), unit(qb @ single.T)
    variants = {
        "-a": (da, qa), "-b": (db, qb), "": (fused_d, fused_q),
        f"-pca{args.dim}": (unit(fused_d @ joint.T), unit(fused_q @ joint.T)),
        f"pca{args.dim}": (np.concatenate([da, db_p], axis=1) / np.sqrt(2),
                           np.concatenate([qa, qb_p], axis=1) / np.sqrt(2)),
        f"-b-pca{args.dim}": (db_p, qb_p),
    }
    searches = json.loads(args.spec.read_text("utf-8"))["searches"]
    key_row = {str(k): i for i, k in enumerate(a["keys"])}
    for suffix, (docs, queries) in variants.items():
        ranks = {}
        for s in searches:
            ids = [d for d in dict.fromkeys(s["candidates"]) if d in row]   # as pool_rank.py's write_ranks
            if not ids:
                ranks[s["key"]] = {"ids": [], "scores": []}
                continue
            scores = docs[[row[d] for d in ids]] @ queries[key_row[s["key"]]]
            order = np.argsort(-scores, kind="stable")
            ranks[s["key"]] = {"ids": [ids[i] for i in order], "scores": [round(float(scores[i]), 6) for i in order]}
        out = Path(f"{args.out}{suffix}.json")
        out.write_text(json.dumps(ranks), "utf-8")
        print(f"-> {out}")


if __name__ == "__main__":
    main()
