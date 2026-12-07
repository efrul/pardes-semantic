"""A model's vectors in fewer dimensions, without training: the first --dim principal directions of its own vectors
of the library's lines, as a Dense at the model's end (eval-pool/results-berel384.md, eval-pool/results-single.md:
BEREL's 768 dimensions at 384 lose nothing on the real searches). One model of 768 dimensions then fits an index of
today's size, and the app runs it as any model of one part: the projection is inside its ONNX graph.

    python project_model.py --source build/kaggle-output/berel2/tuned --db build/library/seforim.db \
        --short-merge 8 --strip-number --out build/berel2-p384 [--dim 384] [--fit 200000] [--device cuda --dtype float16]
    python project_model.py --source <model> --vectors <the model's vectors of some of the lines> --out <folder>
    python project_model.py --source <model> --dense build/berel2-p384/2_Dense --expect <id> --out <folder>

The lines are the index's own: embed_corpus.py's, read with the same --short-merge and --strip-number, --fit of them
drawn at random and embedded here; or --vectors, a folder of the model's vectors as embed_corpus.py writes them. With
--dense nothing is fitted: a Dense this script made elsewhere is put at the end of the same model in another place
(the kernel that embeds the library gets the Dense of the model checked here: kaggle_run.py push embed --project),
and --expect refuses a folder that is not the model of that id. The
directions are those of the centred unit vectors, applied without centring and without a bias, as joint_vectors.py's
projection and distill_model.py's Dense: the model normalizes after its Dense, so the pooled vector's length does not
matter, and the result is the unit vector's projection, normalized.

Writes the source's files as they are and a Dense beside them as sentence-transformers saves one (the model ends at
its pooling: Transformer, Pooling, Dense, as distill_model.py's students), with projection-info.json. The model's id
(pardes_semantic/model.py, model_id) covers the Dense's weights: an index of the projected vectors and the query model
exported from this folder agree on it. The folder's vectors of some of the lines are checked against the projection
before the script ends.
"""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def directions(vectors: np.ndarray, dim: int) -> tuple[np.ndarray, float]:
    """The first [dim] principal directions of the unit [vectors] (rows), and the share of the variance they keep."""
    sample = unit(vectors.astype(np.float64))
    centred = sample - sample.mean(axis=0)
    values, eigen = np.linalg.eigh(centred.T @ centred / len(sample))
    return eigen[:, ::-1][:, :dim].T.astype(np.float32), float(values[::-1][:dim].sum() / values.sum())


def embed_sorted(backend, texts: list[str], batch_tokens: int) -> np.ndarray:
    """[texts]' vectors, embedded by length as embed_corpus.py embeds the library, returned in [texts]' order."""
    lengths = backend.lengths(texts)
    order = sorted(range(len(texts)), key=lambda i: lengths[i])
    out = np.empty((len(texts), backend.dimension), dtype=np.float32)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and (j - i + 1) * lengths[order[j]] <= batch_tokens:
            j += 1
        out[order[i:j]] = backend.embed([texts[k] for k in order[i:j]])
        if j // 5000 != i // 5000:
            print(f"{j}/{len(order)}", flush=True)
        i = j
    return out


def write_dense(source: Path, out: Path, projection: np.ndarray | Path) -> None:
    """[source]'s files in [out], and [projection] as a Dense after its pooling: the directions fitted here, or the
    folder of a Dense made from them elsewhere, copied as it is."""
    modules = json.loads((source / "modules.json").read_text("utf-8"))
    if not modules[-1]["type"].endswith("Pooling"):
        raise SystemExit(f"{source} ends in {modules[-1]['type']}, not at its pooling as train_model.py's models do")
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(source, out, ignore=shutil.ignore_patterns("checkpoints"))
    idx = len(modules)
    path = f"{idx}_Dense"
    if isinstance(projection, Path):
        shutil.copytree(projection, out / path)
    else:
        import torch
        from sentence_transformers.models import Dense

        dense = Dense(projection.shape[1], projection.shape[0], bias=False, activation_function=torch.nn.Identity())
        with torch.no_grad():
            dense.linear.weight.copy_(torch.from_numpy(projection))
        (out / path).mkdir()
        dense.save(str(out / path))
    modules.append({"idx": idx, "name": str(idx), "path": path, "type": "sentence_transformers.models.Dense"})
    (out / "modules.json").write_text(json.dumps(modules, indent=2) + "\n", "utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, required=True, help="the model (train_model.py's: it ends at its pooling)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dim", type=int, default=384)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--db", type=Path, help="seforim.db: --fit of its lines are embedded here")
    src.add_argument("--vectors", type=Path, help="the model's vectors of lines, as embed_corpus.py writes them")
    src.add_argument("--dense", type=Path, help="a Dense this script made for the same model elsewhere: its folder")
    ap.add_argument("--expect", help="--dense: the id the model must have (projection-info.json's of the folder "
                                     "the Dense came from)")
    ap.add_argument("--fit", type=int, default=200_000, help="lines the directions are fitted on")
    ap.add_argument("--seed", type=int, default=5811)
    ap.add_argument("--short-merge", type=int, default=0, help="--db: as embed_corpus.py's, the index's own")
    ap.add_argument("--strip-number", action="store_true", help="--db: as embed_corpus.py's")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--batch-tokens", type=int, default=8192)
    args = ap.parse_args()
    import embed_corpus as ec
    from pardes_semantic import model as m

    if args.dense:
        write_dense(args.source, args.out, args.dense)
        made = m.model_id(str(args.out))
        if args.expect and made != args.expect:
            raise SystemExit(f"{args.out} is {made}, not {args.expect}: another model than the Dense was fitted to, "
                             "or another folder name")
        info = args.dense.parent / "projection-info.json"
        if info.exists():
            shutil.copy2(info, args.out / info.name)
        print(f"{made} -> {args.out}")
        return
    rng = np.random.default_rng(args.seed)
    if args.vectors:
        count, width = (int(x) for x in (args.vectors / "meta.txt").read_text().split())
        vectors = np.memmap(args.vectors / "vecs.f32", dtype="<f4", mode="r", shape=(count, width))
        rows = np.sort(rng.choice(count, size=min(args.fit, count), replace=False))
        sample, texts = np.asarray(vectors[rows]), None
        lines = f"{args.vectors.name}, {count} vectors"
    else:
        if args.short_merge:
            ids, texts = ec.lines_from_db_merged(args.db, ec.MIN_WORDS, args.short_merge, False, None, args.strip_number)
        else:
            ids, texts = ec.lines_from_db(args.db, ec.MIN_WORDS)
        rows = np.sort(rng.choice(len(ids), size=min(args.fit, len(ids)), replace=False))
        texts = [m.DOCUMENT_PREFIX + texts[i] for i in rows]
        print(f"{len(ids)} lines, {len(rows)} of them embedded", flush=True)
        backend = ec.TorchBackend(args.device, args.dtype, str(args.source))
        sample = embed_sorted(backend, texts, args.batch_tokens)
        del backend
        lines = f"{args.db.name}, shortMerge {args.short_merge}, stripNumber {args.strip_number}"
    if sample.shape[1] <= args.dim:
        raise SystemExit(f"{args.source} gives {sample.shape[1]} dimensions: nothing to project to {args.dim}")
    projection, explained = directions(sample, args.dim)
    print(f"PCA of {len(sample)} lines to {args.dim} dimensions keeps {explained:.1%} of the variance", flush=True)
    write_dense(args.source, args.out, projection)
    info = {"source": m.model_id(str(args.source)), "model": m.model_id(str(args.out)), "dimension": args.dim,
            "from": int(sample.shape[1]), "fit": len(sample), "seed": args.seed, "lines": lines,
            "pcaExplained": explained, "projectionSha256": hashlib.sha256(projection.astype("<f4").tobytes()).hexdigest()}
    (args.out / "projection-info.json").write_text(json.dumps(info, indent=2) + "\n", "utf-8")

    # The folder as the pipeline loads it gives the projection of the model's own vectors
    if texts:
        check = list(range(0, len(texts), max(1, len(texts) // 64)))[:64]
        made = ec.TorchBackend(args.device, args.dtype, str(args.out))
        got = made.embed([texts[i] for i in check])
        want = unit(unit(sample[check]) @ projection.T)
        cosine = np.sum(unit(got) * want, axis=1)
        print(f"The folder's vectors of {len(check)} lines against the projection: cosine {cosine.min():.4f} at least")
        if got.shape[1] != args.dim or cosine.min() < 0.99:
            raise SystemExit(f"{args.out} does not give the projection: {got.shape[1]} dimensions, cosine {cosine.min():.4f}")
    print(f"{info['model']} -> {args.out}")


if __name__ == "__main__":
    main()
