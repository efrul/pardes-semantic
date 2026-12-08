"""The pool's searches ranked as the app's dense side ranks them with a pack (README.md): the query embedded by the
pack's int8 ONNX model (its prefix, the app's clean, its truncation), each candidate by its own vector in the pack's
vecs.i8, as the index holds it. The candidates the index has no vector for (fewer than three words, short lines merged
into the next) are left out, as ../pool_rank.py --short-context merge leaves them. Beside the same model's ranks by
pool_rank.py (PyTorch on both sides), the same measures show what the pack loses to int8, in its query model and in its
vectors. No GPU: 20 s for the 1,617 searches of pool v13.

    python pack_ranks.py --spec pool.json --vectors vectors-int8 --model model-tuned --out ranks-pack4.json

A model of two parts (../joint_model.py, format 2: one index for two models) embeds the query with each part, joins
their normalized vectors with the square roots of its weights and projects them by its projection, as
../joint_vectors.py made the index; a part of Hebrew alone (hebrewOnly) gives zeros for a query without a Hebrew
letter, as the app's JointEmbeddingProvider.

A pack with windows (../embed_corpus.py --windows) holds several vectors for a line longer than the model reads: the
line is ranked by the closest of them, as the app's search keeps a line's closest vector; --lines-only ranks it by its
own row, the vector of its start, as a pack without windows would.
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pardes_semantic.clean import clean  # noqa: E402

HEBREW_LETTER = re.compile("[\u05d0-\u05ea]")


def query_model(folder: Path, spec: dict):
    """The query's normalized vector by one model (format 1): its prefix, the app's clean, its truncation."""
    tok = Tokenizer.from_file(str(folder / spec["tokenizer"]))
    tok.enable_truncation(spec["queryMaxTokens"])
    sess = ort.InferenceSession(str(folder / spec["onnx"]), providers=["CPUExecutionProvider"])
    names = {i.name for i in sess.get_inputs()}

    def embed(text):
        e = tok.encode(spec["queryPrefix"] + clean(text))
        feed = {"input_ids": np.array([e.ids], dtype=np.int64),
                "attention_mask": np.array([e.attention_mask], dtype=np.int64),
                "token_type_ids": np.zeros((1, len(e.ids)), dtype=np.int64)}
        v = sess.run([spec["output"]], {k: x for k, x in feed.items() if k in names})[0][0]
        return v / np.linalg.norm(v)
    return embed


def query_embedder(model: Path):
    """The query's normalized vector by a pack's query model, of one part or of two (format 2): each part's vector
    normalized, joined with the square roots of the weights, projected, normalized."""
    spec = json.loads((model / "pardes-model.json").read_text(encoding="utf-8"))
    if spec.get("format", 1) < 2:
        return query_model(model, spec)
    parts = [query_model(model / name, json.loads((model / name / "pardes-model.json").read_text("utf-8")))
             for name in spec["parts"]]
    rows, cols = spec["projectionShape"]
    projection = np.fromfile(model / spec["projection"], dtype="<f4").reshape(rows, cols)
    weights = np.sqrt(np.asarray(spec["weights"], dtype=np.float32))
    hebrew_only = spec.get("hebrewOnly") or [False] * len(parts)
    sizes = [json.loads((model / name / "pardes-model.json").read_text("utf-8"))["dimension"] for name in spec["parts"]]

    def embed(text):
        # A part of Hebrew alone is left out (zeros) of a query without a Hebrew letter, as the app does
        hebrew = HEBREW_LETTER.search(text) is not None
        v = projection @ np.concatenate([w * part(text) if hebrew or not only else np.zeros(size, dtype=np.float32)
                                         for w, part, only, size in zip(weights, parts, hebrew_only, sizes)])
        return v / np.linalg.norm(v)
    return embed


class LineRows:
    """Where the lines' vectors are in a pack's rows ([ids]: each row's line). A line has one row, or with windows
    (../embed_corpus.py --windows) its own and, after every line's own, one for each of its later windows: all of them
    here, or with [lines_only] its own alone."""

    def __init__(self, ids: np.ndarray, lines_only: bool = False):
        # A stable sort: a line's own row stays the first of its rows
        self.order = np.argsort(ids, kind="stable")
        self.sorted = ids[self.order]
        self.lines_only = lines_only

    def of(self, lines: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Which of [lines] the pack has a vector for, the rows of those, line after line, and where each line's rows
        start among them."""
        first = np.searchsorted(self.sorted, lines, side="left")
        end = np.searchsorted(self.sorted, lines, side="right")
        found = end > first
        first, end = first[found], end[found]
        if self.lines_only:
            end = first + 1
        rows = self.order[np.concatenate([np.arange(a, b) for a, b in zip(first, end)])] if len(first) \
            else np.zeros(0, dtype=np.int64)
        return found, rows, np.concatenate([[0], np.cumsum(end - first)[:-1]]).astype(np.int64)


def unit_rows(vecs: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """[vecs] at [rows] as unit float vectors: read in the file's order, then put back in [rows]'."""
    v = vecs[np.sort(rows)].astype(np.float32)[np.argsort(np.argsort(rows))]
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def app_embedder(queries: Path, vectors: Path):
    """The query's vector as the app searched with it: search-order/harness/QueryVectors.kt's int8 search vectors
    (`<model> queries.txt vectors.txt search`) of the queries of [queries], a line each (a line break written as a
    space), in order. The app's ONNX Runtime (1.17 on the desktop) differs a little from Python's."""
    lines = queries.read_text("utf-8").split("\n")
    rows = [np.array(r.split(), dtype=np.float32) for r in vectors.read_text("utf-8").splitlines()]
    table = {q: v / np.linalg.norm(v) for q, v in zip(lines, rows)}

    def embed(text):
        return table[text.replace("\n", " ")]
    return embed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", type=Path, required=True, help="pool_spec.py's pool.json")
    ap.add_argument("--vectors", type=Path, required=True, help="the pack's vectors: int8's vectors-int8")
    ap.add_argument("--model", type=Path, required=True, help="the pack's query model (pardes-model.json)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--app-queries", type=Path, help="with --app-vectors: the queries the app's vectors are of")
    ap.add_argument("--app-vectors", type=Path, help="the app's search vectors of --app-queries (app_embedder)")
    ap.add_argument("--lines-only", action="store_true",
                    help="a pack with windows: each line by its own row, not by the closest of its windows")
    args = ap.parse_args()
    searches = json.loads(args.spec.read_text("utf-8"))["searches"]
    count, dim = (int(x) for x in (args.vectors / "meta.txt").read_text().split())
    ids = np.fromfile(args.vectors / "ids.i64", dtype="<i8")
    vecs = np.memmap(args.vectors / "vecs.i8", dtype=np.int8, mode="r", shape=(count, dim))
    line_rows = LineRows(ids, args.lines_only)

    embed = app_embedder(args.app_queries, args.app_vectors) if args.app_vectors else query_embedder(args.model)

    ranks, total, missing = {}, 0, 0
    for s in searches:
        cands = np.array(list(dict.fromkeys(s["candidates"])), dtype=np.int64)
        found, rows, starts = line_rows.of(cands)
        total += len(cands)
        missing += int((~found).sum())
        kept = cands[found]
        scores = np.zeros(0, dtype=np.float32)
        if len(kept):
            # A line's score is its closest row's
            scores = np.maximum.reduceat(unit_rows(vecs, rows) @ embed(s["query"]).astype(np.float32), starts)
        k = np.argsort(-scores, kind="stable")
        ranks[s["key"]] = {"ids": [int(kept[i]) for i in k], "scores": [round(float(scores[i]), 5) for i in k]}
    args.out.write_text(json.dumps(ranks) + "\n", "utf-8")
    print(f"{len(searches)} searches, {total} candidates, {missing} without a vector in the pack -> {args.out}")


if __name__ == "__main__":
    main()
