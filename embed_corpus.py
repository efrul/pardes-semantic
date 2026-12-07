"""Embeds the corpus into the vectors of the Pardes semantic index.

    # the whole library, on a GPU (the production run; ~3.5M lines)
    python embed_corpus.py --db seforim.db --backend torch --device cuda --dtype float16 --out build/vectors
    # a benchmark corpus (build_eval_set.py), on a CPU, with the app's int8 model
    python embed_corpus.py --corpus build/eval/corpus.jsonl --backend onnx --model build/model --out build/eval/vectors

Writes the format SeforimLibrary's generator reads (`-PvectorsBin=`, BuildLuceneIndex.loadVectorProvider) and the
app's VectorIndexBuilder too: ids.i64 (line ids, int64 LE), vecs.f32 (float32 LE, one row per id, L2-normalised),
meta.txt ("<count> <dimension>"), plus embed-info.json (model, cleaner, backend, db release). An interrupted run picks
up where it stopped: the order is deterministic (by length, then id) and the files are appended batch by batch.

    # a line longer than the model reads also gets a vector for each later window of it, 384 tokens apart
    python embed_corpus.py --db seforim.db --backend torch --device cuda --dtype float16 --windows 384 --out build/vectors

With --windows the rows of the lines come first, as without it, and the windows' rows after them, each under its
line's id: the index then holds several vectors for a long line, and the app's search keeps the closest
(eval-pool/results-long-lines.md). embed-info.json's `windows` says how many rows they are.
"""

import argparse
import json
import re
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np

from pardes_semantic import model as m
from pardes_semantic.clean import CLEANER_ID, clean
from pardes_semantic.windows import later_windows

MIN_WORDS = 3
# A line's number in parentheses at its start, "(א)" of every verse, "(קיט)": out of its text with --strip-number
# (docs/SEARCH_ORDER_ISSUES.md, 3). A number only: hundreds, tens and units in their order, or digits, not a word
# ("(הגה)", "(שם)")
_LEADING = re.compile(r"^\(([^()\s]{1,6})\)\s*")
_NUMERAL = re.compile(r"^(?:ת{0,2}[קרשת]?)?[יכלמנסעפצ]?(?:טו|טז|[אבגדהוזחט])?$")
_MARKS = re.compile("[\"'\u05F3\u05F4]")


def strip_number(text: str) -> str:
    m = _LEADING.match(text)
    if m:
        token = _MARKS.sub("", m.group(1))
        if token and (token.isdigit() or _NUMERAL.match(token)):
            return text[m.end():]
    return text
# Lengths are measured this many texts at a time: the token lists of 3.5M lines at once are tens of GB of Python ints
LENGTH_CHUNK = 20_000
# The long lines are cut into windows this many at a time: each one's tokens are kept whole, with their places
WINDOW_CHUNK = 2_000


def lines_from_db(db: Path, min_words: int) -> tuple[list[int], list[str]]:
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    ids, texts = [], []
    for line_id, content in con.execute("SELECT id, content FROM line"):
        text = clean(content)
        # Headings ("סימן א", "דף ב.") and empty lines: nothing for a meaning to be found in
        if len(text.split()) >= min_words:
            ids.append(line_id)
            texts.append(text)
    return ids, texts


strip_numbers = strip_number  # for lines_from_db_merged, whose flag has the same name

# The short lines merged into the next one: at most this many of them before a longer line, in the same book
MERGE_LEAD = 3


def lines_from_db_merged(db: Path, min_words: int, short_words: int, changed_only: bool,
                         short_ids: list[int] | None = None, strip_number: bool = False) -> tuple[list[int], list[str]]:
    """The library's lines with its short lines merged into the next one (eval-pool/results-run3.md, short lines, as
    pool_rank.py --short-context merge measured them): a line of [short_words] words or fewer gets no vector, and the
    next longer line of the same book begins with up to MERGE_LEAD such lines just before it, an empty line breaking
    the run. With [strip_number], a number in parentheses at a line's start is left out of its text. With [changed_only],
    only the lines whose text changed from the index of every line as it is; [short_ids] gets the lines that index held
    (min_words or more as they are) and this one leaves out."""
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    ids, texts = [], []
    book, lead = None, []
    for line_id, book_id, content in con.execute("SELECT id, bookId, content FROM line ORDER BY bookId, lineIndex"):
        if book_id != book:
            book, lead = book_id, []
        raw = clean(content)
        text = strip_numbers(raw) if strip_number else raw
        words = len(text.split())
        held = len(raw.split()) >= min_words  # in the index of every line as it is
        if words == 0:
            lead = []
            if short_ids is not None and held:
                short_ids.append(line_id)
            continue
        if words <= short_words:
            lead = (lead + [text])[-MERGE_LEAD:]
            if short_ids is not None and held:
                short_ids.append(line_id)
            continue
        if words >= min_words and (lead or text != raw or not changed_only):
            ids.append(line_id)
            texts.append(" ".join(lead + [text]))
        lead = []
    return ids, texts


def lines_from_corpus(path: Path) -> tuple[list[int], list[str]]:
    ids, texts = [], []
    with path.open(encoding="utf-8") as f:
        for line in f:
            doc = json.loads(line)
            ids.append(int(doc["id"]))
            texts.append(doc["text"])
    return ids, texts


def windows_of(backend, ids: list[int], texts: list[str], prefix: str, stride: int) -> tuple[list[int], list[str]]:
    """The windows after the first of each of [texts] (a line's text after the model's [prefix]) that is longer than
    the model reads, [stride] tokens apart (pardes_semantic/windows.py): each window's line id and its text, the prefix
    before it. A line's first window is what its own vector is of."""
    # The tokens of a window's text: the model's, less its special tokens and the prefix's
    room = backend.manifest["documentMaxTokens"] - backend.special_tokens
    if prefix:
        room -= len(backend.tokens([prefix])[0][1])
    if not 0 < stride <= room:
        sys.exit(f"--windows {stride}: from 1 to the {room} tokens of a window")
    w_ids, w_texts = [], []
    for i in range(0, len(texts), WINDOW_CHUNK):
        for line_id, text, (spans, word_ids) in zip(ids[i:i + WINDOW_CHUNK], texts[i:i + WINDOW_CHUNK],
                                                     backend.tokens(texts[i:i + WINDOW_CHUNK])):
            for start, end in later_windows(spans, word_ids, room, stride):
                w_ids.append(line_id)
                w_texts.append(prefix + text[start:end])
    return w_ids, w_texts


class OnnxBackend:
    def __init__(self, model_dir: Path, threads: int):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.manifest = json.loads((model_dir / "pardes-model.json").read_text("utf-8"))
        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(model_dir / self.manifest["onnx"]), opts,
                                            providers=["CPUExecutionProvider"])
        self.tokenizer = Tokenizer.from_file(str(model_dir / self.manifest["tokenizer"]))
        self.dimension = self.manifest["dimension"]
        self.model_id = self.manifest["id"]
        self.tokenizer.enable_truncation(self.manifest["documentMaxTokens"])
        self.tokenizer.enable_padding(pad_id=self.tokenizer.token_to_id("[PAD]"), pad_token="[PAD]")
        self.special_tokens = self.tokenizer.num_special_tokens_to_add(False)

    def lengths(self, texts: list[str]) -> list[int]:
        self.tokenizer.no_padding()
        out = []
        for i in range(0, len(texts), LENGTH_CHUNK):
            out += [len(e.ids) for e in self.tokenizer.encode_batch(texts[i:i + LENGTH_CHUNK])]
        self.tokenizer.enable_padding(pad_id=self.tokenizer.token_to_id("[PAD]"), pad_token="[PAD]")
        return out

    def tokens(self, texts: list[str]) -> list[tuple[list[tuple[int, int]], list[int]]]:
        """All the tokens of each text, none cut off: where each is in the text, and each one's word."""
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()
        enc = self.tokenizer.encode_batch(texts, add_special_tokens=False)
        self.tokenizer.enable_truncation(self.manifest["documentMaxTokens"])
        self.tokenizer.enable_padding(pad_id=self.tokenizer.token_to_id("[PAD]"), pad_token="[PAD]")
        return [(e.offsets, e.word_ids) for e in enc]

    def embed(self, texts: list[str]) -> np.ndarray:
        enc = self.tokenizer.encode_batch(texts)
        ids = np.array([e.ids for e in enc], dtype=np.int64)
        mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
        return self.session.run(["sentence_embedding"], {"input_ids": ids, "attention_mask": mask})[0]


class TorchBackend:
    def __init__(self, device: str, dtype: str, source: str | None):
        import torch

        self.loaded = m.load(device, getattr(torch, dtype), source)
        self.dimension = self.loaded.embedder.dimension
        self.model_id = self.loaded.model_id
        self.manifest = {"documentMaxTokens": m.DOCUMENT_MAX_TOKENS, "documentPrefix": m.DOCUMENT_PREFIX}
        self.special_tokens = self.loaded.tokenizer.num_special_tokens_to_add()

    def lengths(self, texts: list[str]) -> list[int]:
        out = []
        for i in range(0, len(texts), LENGTH_CHUNK):
            enc = self.loaded.tokenizer(texts[i:i + LENGTH_CHUNK], truncation=True, max_length=m.DOCUMENT_MAX_TOKENS)
            out += [len(x) for x in enc["input_ids"]]
        return out

    def tokens(self, texts: list[str]) -> list[tuple[list[tuple[int, int]], list[int]]]:
        """All the tokens of each text, none cut off: where each is in the text, and each one's word."""
        enc = self.loaded.tokenizer(texts, add_special_tokens=False, truncation=False, return_offsets_mapping=True)
        return [(enc["offset_mapping"][i], enc.word_ids(i)) for i in range(len(texts))]

    def embed(self, texts: list[str]) -> np.ndarray:
        return m.embed(self.loaded, texts, m.DOCUMENT_MAX_TOKENS)


def main() -> int:
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--db", type=Path, help="seforim.db: every line of at least --min-words words")
    src.add_argument("--corpus", type=Path, help="a corpus.jsonl of build_eval_set.py")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--backend", choices=("onnx", "torch"), default="onnx")
    ap.add_argument("--model", type=Path, help="onnx: the directory of export_onnx.py")
    ap.add_argument("--device", default="cpu", help="torch: cpu, cuda, cuda:1...")
    ap.add_argument("--dtype", default="float32", help="torch: float32, float16, bfloat16")
    ap.add_argument("--source", help="torch: a local model (train_model.py, distill_model.py), not the Dicta one")
    ap.add_argument("--threads", type=int, default=0, help="onnx: CPU threads (0: all)")
    ap.add_argument("--batch-tokens", type=int, default=8192, help="padded tokens per batch")
    ap.add_argument("--min-words", type=int, default=MIN_WORDS)
    ap.add_argument("--limit", type=int, default=0, help="embed only the first N lines (a dry run)")
    ap.add_argument("--short-merge", type=int, default=0,
                    help="--db: lines of this many words or fewer get no vector, and begin the next longer line's text "
                         "(0: every line as it is)")
    ap.add_argument("--strip-number", action="store_true",
                    help="--short-merge: a number in parentheses at a line's start (\"(א)\" of every verse) left out")
    ap.add_argument("--changed-only", action="store_true",
                    help="--short-merge: only the lines whose text the merging changed, to patch an index's vectors")
    ap.add_argument("--windows", type=int, default=0,
                    help="a line longer than the model reads also gets a vector for each window of that length after its "
                         "first, this many tokens apart, the last ending with the line; their rows follow the lines' "
                         "(0: a line's start alone)")
    ap.add_argument("--deadline", type=float, default=0,
                    help="--windows: past this time (seconds since the epoch) no more windows are embedded, and the "
                         "vectors are left without windows, a row for each line (a GPU session's hours)")
    args = ap.parse_args()

    backend = OnnxBackend(args.model, args.threads) if args.backend == "onnx" \
        else TorchBackend(args.device, args.dtype, args.source)
    dim = backend.dimension
    t0 = time.time()
    short_ids: list[int] = []
    if args.db and args.short_merge:
        ids, texts = lines_from_db_merged(args.db, args.min_words, args.short_merge, args.changed_only, short_ids,
                                          args.strip_number)
    else:
        ids, texts = lines_from_db(args.db, args.min_words) if args.db else lines_from_corpus(args.corpus)
    prefix = backend.manifest.get("documentPrefix", "")
    texts = [prefix + t for t in texts]
    print(f"{len(ids)} lines read in {time.time() - t0:.0f}s", flush=True)

    lengths = backend.lengths(texts)
    order = sorted(range(len(ids)), key=lambda i: (lengths[i], ids[i]))
    if args.limit:
        order = order[:args.limit]
    # The rows of the lines themselves; the windows' come after them
    line_rows = len(order)
    windows = {}
    if args.windows:
        # The lines that fill what the model reads may go on past it: their later windows, after every line's own row
        full = [i for i in order if lengths[i] >= backend.manifest["documentMaxTokens"]]
        w_ids, w_texts = windows_of(backend, [ids[i] for i in full], [texts[i][len(prefix):] for i in full], prefix,
                                    args.windows)
        windows = {"stride": args.windows, "lines": len(set(w_ids)), "rows": len(w_ids)}
        lines = len(ids)
        ids, texts, lengths = ids + w_ids, texts + w_texts, lengths + backend.lengths(w_texts)
        order += sorted(range(lines, len(ids)), key=lambda i: (lengths[i], ids[i]))
        print(f"{windows['lines']} lines longer than the model reads: {len(w_ids)} windows after their first", flush=True)

    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    ids_path, vecs_path = out / "ids.i64", out / "vecs.f32"
    done = ids_path.stat().st_size // 8 if ids_path.exists() else 0
    if done:
        # Both files cut to the last complete row, in case the run stopped between the two writes
        rows = min(done, vecs_path.stat().st_size // (4 * dim))
        with ids_path.open("r+b") as f:
            f.truncate(rows * 8)
        with vecs_path.open("r+b") as f:
            f.truncate(rows * 4 * dim)
        done = rows
        print(f"Resuming after {done} lines", flush=True)

    info = {
        "model": backend.model_id,
        "cleaner": CLEANER_ID,
        "documentPrefix": prefix,
        "documentMaxTokens": backend.manifest["documentMaxTokens"],
        "backend": args.backend if args.backend == "onnx" else f"torch-{args.dtype}",
        "minWords": args.min_words,
        "source": str(args.db or args.corpus),
    }
    if args.short_merge:
        info |= {"shortMerge": args.short_merge, "mergeLead": MERGE_LEAD, "changedOnly": args.changed_only,
                 "shortLinesLeftOut": len(short_ids), "stripNumber": args.strip_number}
        # The lines that get no vector, for whoever patches an index with these vectors (merge_vectors.py)
        np.array(sorted(short_ids), dtype="<i8").tofile(out / "short-ids.i64")
    if windows:
        # The file's last rows: a consumer that wants a row for each line stops before them
        info["windows"] = windows
    if args.db and (args.db.parent / "release_info.txt").exists():
        info["dbRelease"] = (args.db.parent / "release_info.txt").read_text().strip()
    (out / "embed-info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", "utf-8")

    t0 = time.time()
    written = done
    with ids_path.open("ab") as fi, vecs_path.open("ab") as fv:
        i = done
        while i < len(order):
            if args.deadline and i >= line_rows and time.time() > args.deadline:
                break
            # As many lines as fit in the token budget once padded to the longest (the order is by length)
            j = i + 1
            while j < len(order) and (j - i + 1) * lengths[order[j]] <= args.batch_tokens:
                j += 1
            batch = order[i:j]
            vecs = backend.embed([texts[k] for k in batch]).astype("<f4")
            fv.write(vecs.tobytes())
            fi.write(np.array([ids[k] for k in batch], dtype="<i8").tobytes())
            written += len(batch)
            i = j
            if written // 2000 != (written - len(batch)) // 2000:
                fi.flush()
                fv.flush()
                rate = (written - done) / (time.time() - t0)
                left = (len(order) - written) / rate if rate else 0
                print(f"{written}/{len(order)}  {rate:.1f} lines/s  ~{left / 60:.0f} min left", flush=True)
    if written < len(order):
        # Out of time among the windows: a row for each line is what an index needs, and some lines' windows alone
        # would be an index of neither kind
        print(f"The deadline came after {written - line_rows} of {windows['rows']} windows: the vectors are left "
              f"without windows", flush=True)
        written = line_rows
        with ids_path.open("r+b") as f:
            f.truncate(written * 8)
        with vecs_path.open("r+b") as f:
            f.truncate(written * 4 * dim)
        info["windowsCutOff"] = info.pop("windows")
        (out / "embed-info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", "utf-8")
    (out / "meta.txt").write_text(f"{written} {dim}\n")
    print(f"Done: {written} vectors in {out} ({(time.time() - t0) / 60:.1f} min)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
