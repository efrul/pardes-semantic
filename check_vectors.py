"""The library's vectors against their lines (BENCHMARK.md, section 4): N random rows of vecs.i8 against their line's
text embedded again by the int8 ONNX model (cosine), and against the next row's line (what a shifted id would give).
Vectors whose embed-info.json says shortMerge (embed_corpus.py --short-merge, merge_vectors.py) are checked against the
text they were embedded from, the short lines just before the line and the line, and none of their lines may be short;
with stripNumber too, without a number in parentheses at a line's start.

    python check_vectors.py build/vectors-int8 build/model-student seforim.db [N]

The vectors of one index for two models (joint_vectors.py) are checked with their query model of two parts
(joint_model.py, format 2): the text embedded by each part as a document, the two vectors joined with the square roots
of the weights and projected, as joint_vectors.py made them.

Vectors with windows (embed_corpus.py --windows: embed-info.json's `windows`) hold, after the lines' rows, a row for
each later window of a line longer than the model reads. The rows above are then drawn among the lines' own, and N / 10
long lines are checked too: each must have a row for every window pardes_semantic/windows.py cuts it into, each row
closest to a window of its own.
"""

import json
import random
import sqlite3
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from embed_corpus import strip_number  # noqa: E402
from pardes_semantic.clean import clean  # noqa: E402
from pardes_semantic.windows import later_windows  # noqa: E402


def document_model(folder: Path, spec: dict):
    """A document's normalized vector by one model (format 1): its prefix, its truncation."""
    tok = Tokenizer.from_file(str(folder / spec["tokenizer"]))
    tok.enable_truncation(spec["documentMaxTokens"])
    sess = ort.InferenceSession(str(folder / spec["onnx"]), providers=["CPUExecutionProvider"])
    names = {i.name for i in sess.get_inputs()}

    def embed(text):
        e = tok.encode(spec["documentPrefix"] + text)
        feed = {"input_ids": np.array([e.ids], dtype=np.int64), "attention_mask": np.array([e.attention_mask], dtype=np.int64),
                "token_type_ids": np.zeros((1, len(e.ids)), dtype=np.int64)}
        out = sess.run([spec["output"]], {k: v for k, v in feed.items() if k in names})[0][0]
        return out / np.linalg.norm(out)
    return embed


def document_embedder(model: Path):
    """A document's normalized vector by a pack's model, of one part or of two (format 2): each part's vector joined
    with the square roots of the weights, projected, normalized. No part is left out of a document (hebrewOnly is the
    query's)."""
    spec = json.loads((model / "pardes-model.json").read_text(encoding="utf-8"))
    if spec.get("format", 1) < 2:
        return document_model(model, spec)
    parts = [document_model(model / name, json.loads((model / name / "pardes-model.json").read_text("utf-8")))
             for name in spec["parts"]]
    projection = np.fromfile(model / spec["projection"], dtype="<f4").reshape(*spec["projectionShape"])
    weights = np.sqrt(np.asarray(spec["weights"], dtype=np.float32))

    def embed(text):
        v = projection @ np.concatenate([w * part(text) for w, part in zip(weights, parts)])
        return v / np.linalg.norm(v)
    return embed


def check_windows(ids: np.ndarray, vecs: np.ndarray, lines: int, stride: int, model: Path, text_of, embed,
                  rng: random.Random, n: int) -> None:
    """[n] of the long lines whose later windows are the rows from [lines] on: each line's rows against its windows,
    cut and embedded again."""
    spec = json.loads((model / "pardes-model.json").read_text(encoding="utf-8"))
    if spec.get("format", 1) > 1:
        sys.exit("Windows are cut by one model's tokenizer: a model of two parts has none")
    tok = Tokenizer.from_file(str(model / spec["tokenizer"]))
    prefix = spec["documentPrefix"]
    room = spec["documentMaxTokens"] - tok.num_special_tokens_to_add(False)
    if prefix:
        room -= len(tok.encode(prefix, add_special_tokens=False).ids)
    of_line: dict[int, list[int]] = {}
    for r, line_id in enumerate(ids[lines:].tolist(), start=lines):
        of_line.setdefault(line_id, []).append(r)
    closest, start, wrong = [], [], []
    for line_id in rng.sample(sorted(of_line), min(n, len(of_line))):
        text = text_of(line_id)
        e = tok.encode(text, add_special_tokens=False)
        parts = [text[a:b] for a, b in later_windows(e.offsets, e.word_ids, room, stride)]
        rows = vecs[of_line[line_id]].astype(np.float32)
        rows /= np.linalg.norm(rows, axis=1, keepdims=True)
        if len(parts) != len(rows):
            wrong.append(f"line {line_id}: {len(rows)} rows for {len(parts)} windows")
            continue
        cosine = rows @ np.stack([embed(part) for part in parts]).T
        if len(set(cosine.argmax(axis=1).tolist())) != len(parts):
            wrong.append(f"line {line_id}: two rows are closest to the same window")
        closest += cosine.max(axis=1).tolist()
        start += (rows @ embed(text)).tolist()
    print(f"{len(ids) - lines} windows of {len(of_line)} long lines, {min(n, len(of_line))} lines checked: cosine of a "
          f"row to its window min {min(closest):.3f} mean {np.mean(closest):.3f}; to its line's start mean "
          f"{np.mean(start):.3f}")
    if wrong:
        sys.exit("\n".join(wrong))


def main() -> None:
    vec_dir, model_dir, db = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 300
    count, dim = (int(x) for x in (vec_dir / "meta.txt").read_text().split())
    ids = np.fromfile(vec_dir / "ids.i64", dtype="<i8")
    vecs = np.memmap(vec_dir / "vecs.i8", dtype=np.int8, mode="r", shape=(count, dim))
    assert len(ids) == count
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    embed = document_embedder(model_dir)
    info_path = vec_dir / "embed-info.json"
    info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}
    merge, lead_max = info.get("shortMerge") or 0, info.get("mergeLead") or 3
    prep = (lambda t: strip_number(clean(t))) if info.get("stripNumber") else clean

    def text_of(line_id):
        """The text the line's vector was embedded from: as embed_corpus.py --short-merge reads the library."""
        book, index, content = con.execute("SELECT bookId, lineIndex, content FROM line WHERE id = ?",
                                           (line_id,)).fetchone()
        text = prep(content)
        if not merge:
            return text
        lead = []
        for k in range(1, lead_max + 1):
            row = con.execute("SELECT content FROM line WHERE bookId = ? AND lineIndex = ?", (book, index - k)).fetchone()
            t = prep(row[0] or "") if row else ""
            if not t or len(t.split()) > merge:
                break
            lead.insert(0, t)
        return " ".join(lead + [text])

    # A line's own row; the rows of the long lines' later windows come after them all
    windows = info.get("windows") or {}
    lines = count - windows.get("rows", 0)
    rng = random.Random(5812)
    same, shifted, short = [], [], 0
    for r in rng.sample(range(lines - 1), n):
        text = text_of(int(ids[r]))
        own = prep(con.execute("SELECT content FROM line WHERE id = ?", (int(ids[r]),)).fetchone()[0])
        short += merge > 0 and len(own.split()) <= merge
        v = embed(text)
        a, b = vecs[r].astype(np.float32), vecs[r + 1].astype(np.float32)
        same.append(float(a @ v / np.linalg.norm(a)))
        shifted.append(float(b @ v / np.linalg.norm(b)))
    print(f"{n} rows: cosine to their line min {min(same):.3f} mean {np.mean(same):.3f}; "
          f"to the next row's line mean {np.mean(shifted):.3f}"
          + (f"; short lines merged ({merge} words or fewer): {short} of the rows are short lines" if merge else ""))
    if windows:
        check_windows(ids, vecs, lines, windows["stride"], model_dir, text_of, embed, rng, max(1, n // 10))


if __name__ == "__main__":
    main()
