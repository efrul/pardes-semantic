"""A probe: a model's frozen vectors of a pool spec (vectors.py) under the Dense of ../../project_model.py's folder of
the same model, without embedding again (../results-single.md): the spec's ranks as that folder would give them, and
a pack's vectors of the spec's candidates alone, for ../pack_ranks.py.

    python eval-pool/probes/dense_vectors.py ranks <spec.json> <vectors.npz> <model folder> <out ranks.json>
    python eval-pool/probes/dense_vectors.py pack <model folder> <out dir> <vectors.npz> [<vectors.npz> ...]

ranks: each search's candidates by the cosine of the projected vectors, as pool_rank.py writes them. A projection
fitted on other lines, or on fewer, is measured in seconds this way (the folder itself gives the same order:
pool_rank.py on it, results-single.md, section 2). pack: ids.i64, vecs.i8 and meta.txt as ../../quantize_vectors.py
writes them, each candidate's projected vector quantized as the index quantizes it; ../pack_ranks.py then ranks the
spec as the app would, with the folder's int8 query model, before the library is embedded. The vectors are PyTorch's
on the CPU, where a pack's are the GPU's in float16.
"""
import json
import sys
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pardes_semantic.model import quantize_int8  # noqa: E402


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def dense_of(folder: Path) -> np.ndarray:
    """The weight of the Dense at the end of [folder]'s model: rows are the directions."""
    modules = json.loads((folder / "modules.json").read_text("utf-8"))
    path = next(m["path"] for m in modules if m["type"].endswith(".Dense"))
    return load_file(str(folder / path / "model.safetensors"))["linear.weight"].astype(np.float32)


def projected(vectors: np.ndarray, weight: np.ndarray) -> np.ndarray:
    return unit(unit(vectors.astype(np.float32)) @ weight.T)


def ranks(spec: Path, vectors: Path, folder: Path, out: Path) -> None:
    z, weight = np.load(vectors), dense_of(folder)
    docs, queries = projected(z["docs"], weight), projected(z["queries"], weight)
    row = {int(d): k for k, d in enumerate(z["doc_ids"])}
    of_key = {str(k): i for i, k in enumerate(z["keys"])}
    result = {}
    for s in json.loads(spec.read_text("utf-8"))["searches"]:
        ids = [d for d in dict.fromkeys(s["candidates"]) if d in row]
        scores = docs[[row[d] for d in ids]] @ queries[of_key[s["key"]]] if ids else np.zeros(0, dtype=np.float32)
        order = np.argsort(-scores, kind="stable")
        result[s["key"]] = {"ids": [ids[i] for i in order], "scores": [round(float(scores[i]), 6) for i in order]}
    out.write_text(json.dumps(result), "utf-8")
    print(f"{len(result)} searches -> {out}")


def pack(folder: Path, out: Path, vectors: list[Path]) -> None:
    weight, rows = dense_of(folder), {}
    for f in vectors:
        z = np.load(f)
        docs = projected(z["docs"], weight)
        for i, d in enumerate(z["doc_ids"]):
            rows.setdefault(int(d), docs[i])
    ids = np.array(sorted(rows), dtype="<i8")
    out.mkdir(parents=True, exist_ok=True)
    ids.tofile(out / "ids.i64")
    quantize_int8(np.stack([rows[int(d)] for d in ids])).tofile(out / "vecs.i8")
    (out / "meta.txt").write_text(f"{len(ids)} {weight.shape[0]}\n", "utf-8")
    print(f"{len(ids)} vectors of {weight.shape[0]} -> {out}")


if __name__ == "__main__":
    if len(sys.argv) >= 6 and sys.argv[1] == "ranks":
        ranks(*(Path(a) for a in sys.argv[2:6]))
    elif len(sys.argv) >= 5 and sys.argv[1] == "pack":
        pack(Path(sys.argv[2]), Path(sys.argv[3]), [Path(a) for a in sys.argv[4:]])
    else:
        sys.exit(__doc__)
