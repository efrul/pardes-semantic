"""Two models' vectors of the library as one index (eval-pool/results-berel384.md: one index of 384 dimensions for
tune14 and BEREL, the user's choice of 2026-11-29). Each line's vector of each model normalized, the two side by side
over the square root of two, so that the cosine of two such vectors is the mean of the models' cosines (the fusion
eval-pool/probes/fuse_ranks.py --raw measures), then projected on the first --dim principal directions of those
vectors, fitted on --fit of the index's own lines, and normalized again.

    python joint_vectors.py --a build/kaggle-output/embed/vectors --b build/kaggle-output/embedb/vectors \
        --out build/vectors-joint [--dim 384] [--fit 200000]

The inputs are embed_corpus.py's (vecs.f32) or quantize_vectors.py's (vecs.i8) folders of the same lines: each model
orders its lines by its own token lengths, so the two are matched by line id. Writes what quantize_vectors.py writes,
which VectorIndexBuilder reads (ids.i64, vecs.i8 as the app quantizes, meta.txt, embed-info.json), and beside it
projection.f32 (--dim rows of the joined dimensions, float32 little-endian: the query's two vectors, joined the same
way, are projected by it) and joint-info.json. The joint model's id names both models and the projection: an index and
a query model agree on it, as the app requires.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from pardes_semantic.model import quantize_int8

# Rows projected at a time: 100k x 1,152 x 4 = 460 MB
ROWS = 100_000


def open_vectors(folder: Path) -> tuple[np.ndarray, np.ndarray, dict]:
    """A folder's line ids, its vectors (memory-mapped: float32, or int8 as the index stores them) and embed-info."""
    count, dim = (int(x) for x in (folder / "meta.txt").read_text().split())
    ids = np.fromfile(folder / "ids.i64", dtype="<i8")
    if len(ids) != count:
        raise SystemExit(f"{folder}: {len(ids)} ids, meta.txt says {count}")
    if (folder / "vecs.f32").exists():
        vecs = np.memmap(folder / "vecs.f32", dtype="<f4", mode="r", shape=(count, dim))
    else:
        vecs = np.memmap(folder / "vecs.i8", dtype=np.int8, mode="r", shape=(count, dim))
    info = json.loads((folder / "embed-info.json").read_text("utf-8")) if (folder / "embed-info.json").exists() else {}
    return ids, vecs, info


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)


def rows_of(vecs: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """[vecs] at [rows], read in the file's order (a memory map reads forward fastest), returned in [rows]' order."""
    order = np.argsort(rows, kind="stable")
    out = np.empty((len(rows), vecs.shape[1]), dtype=np.float32)
    out[order] = vecs[rows[order]].astype(np.float32)
    return out


def joined(va: np.ndarray, vb: np.ndarray, ra: np.ndarray, rb: np.ndarray) -> np.ndarray:
    """The two models' vectors at their rows, each normalized, side by side over the square root of two."""
    return np.hstack([unit(rows_of(va, ra)), unit(rows_of(vb, rb))]) / np.float32(np.sqrt(2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", type=Path, required=True, help="the first model's vectors (tune14)")
    ap.add_argument("--b", type=Path, required=True, help="the second model's vectors (BEREL)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dim", type=int, default=384)
    ap.add_argument("--fit", type=int, default=200_000, help="lines of the index the PCA is fitted on")
    ap.add_argument("--seed", type=int, default=5811)
    args = ap.parse_args()
    ids_a, va, info_a = open_vectors(args.a)
    ids_b, vb, info_b = open_vectors(args.b)
    # The same lines, matched by id: each model's rows in the order of the sorted ids
    order_a, order_b = np.argsort(ids_a, kind="stable"), np.argsort(ids_b, kind="stable")
    ids = ids_a[order_a]
    if len(ids) != len(ids_b) or not np.array_equal(ids, ids_b[order_b]):
        raise SystemExit(f"{args.a} and {args.b} do not hold the same lines ({len(ids_a)} and {len(ids_b)})")
    width = va.shape[1] + vb.shape[1]
    print(f"{len(ids)} lines; {va.shape[1]} + {vb.shape[1]} dimensions -> {args.dim}", flush=True)

    # The PCA of the joined vectors of --fit lines drawn from the index's own
    fit = np.sort(np.random.default_rng(args.seed).choice(len(ids), size=min(args.fit, len(ids)), replace=False))
    sample = joined(va, vb, order_a[fit], order_b[fit]).astype(np.float64)
    centred = sample - sample.mean(axis=0)
    values, vectors = np.linalg.eigh(centred.T @ centred / len(sample))
    projection = vectors[:, ::-1][:, :args.dim].T.astype(np.float32)        # (dim, width)
    explained = float(values[::-1][:args.dim].sum() / values.sum())
    print(f"PCA of {len(fit)} lines to {args.dim} dimensions keeps {explained:.1%} of the variance", flush=True)
    del sample, centred

    # Every line projected, normalized, quantized as the app quantizes. No centring, as distill_model.py's projections:
    # a cosine is not kept by a shift, but the mean is short here (0.07 of a line's squared length) and taking it off
    # the lines and the queries was measured no better, and worse on the kept-out questions
    # (eval-pool/review-2026-11-30.md)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "vecs.i8").open("wb") as f:
        for start in range(0, len(ids), ROWS):
            part = slice(start, start + ROWS)
            f.write(quantize_int8(unit(joined(va, vb, order_a[part], order_b[part]) @ projection.T)).tobytes())
            if (start // ROWS) % 10 == 0:
                print(f"{min(start + ROWS, len(ids))} of {len(ids)}", flush=True)
    ids.astype("<i8").tofile(args.out / "ids.i64")
    (args.out / "meta.txt").write_text(f"{len(ids)} {args.dim}\n")
    projection.astype("<f4").tofile(args.out / "projection.f32")
    digest = hashlib.sha256(projection.astype("<f4").tobytes()).hexdigest()[:8]
    model = f"joint({info_a.get('model', args.a.name)}+{info_b.get('model', args.b.name)})@{digest}"
    (args.out / "embed-info.json").write_text(json.dumps(
        {**{k: v for k, v in info_a.items() if k not in ("model", "dimension")}, "model": model,
         "dimension": args.dim, "parts": [info_a, info_b]}, indent=2) + "\n", "utf-8")
    (args.out / "joint-info.json").write_text(json.dumps(
        {"model": model, "dimension": args.dim, "joined": width, "weights": [0.5, 0.5], "fit": len(fit),
         "pcaExplained": explained, "projection": "projection.f32", "projectionSha256": digest}, indent=2) + "\n",
        "utf-8")
    print(f"{model}: {len(ids)} vectors -> {args.out}")


if __name__ == "__main__":
    main()
