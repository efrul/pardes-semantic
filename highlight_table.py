"""The passage table of a model: meaning highlights without a run of the model (pardes_semantic/passage_table.py has
the method and the file's format; eval-pool/results-static-highlights.md the measurements). The app highlights the
passage of a found line closest in meaning to the query. With a table in the pack, every line of a page gets its
highlight at once from the table, and the model reads only the passages the table holds close to its first, a third
of them: where the table is not sure, the model picks.

    python highlight_table.py passages --model build/model/a --lines 100000 --out build/highlights/train
    python highlight_table.py train --dir build/highlights/train
    python highlight_table.py cases --model build/model/a --spec build/review/judge2-measure-order.json \
        --out build/highlights/judge2
    python highlight_table.py measure --dir build/highlights/train --cases build/highlights/judge2
    python highlight_table.py export --dir build/highlights/train --model build/model/a
    python highlight_table.py measure --model build/model/a --cases build/highlights/judge2
    python highlight_table.py fixtures --model build/model/a --out <Pardes>/SeforimApp/src/jvmTest/resources/semantic

--model is a model's folder as export_onnx.py writes it (of a model of two parts, its first part's: the app weighs
passages by it alone). Everything is embedded by its int8 ONNX model, as the app embeds a passage and a query: the
table learns the model the app runs.

passages: lines of the library drawn at random, cut as the app cuts them (eval-passages/passages.py, Passages.kt's
port), each passage embedded as a document. train: the table starts as the model's vector of each piece alone, then
is fitted so that the sum of a passage's pieces points where the model's vector of the passage does, on 95% of the
lines, the rest kept to measure. export: the table as the app reads it, beside the model, named in its
pardes-model.json with its sha256 and the rule's two numbers (the installer checks the file, the app refuses a table
of another model). cases: the lines of real searches (a pool spec), with the model's vectors of their queries and
passages. measure: how often the table, and the table with the model, pick the passage the model alone picks, and how
much of the model's work is left. fixtures: a cut of the table and what it gives for lines of the base books the
tokenizer's parity fixtures draw from, each against a query of a few of its own words, for the app's
PassageTableParityTest.

The texts (library lines, searches) stay in build/: only numbers are printed.
"""

import argparse
import gzip
import json
import re
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / "eval-passages")]

import passages as cutter  # noqa: E402
from pardes_semantic import passage_table  # noqa: E402
from pardes_semantic.clean import clean  # noqa: E402

LIBRARY = HERE / "build" / "library" / "seforim.db"
# The app's: OnnxEmbeddingProvider's PASSAGE_MAX_TOKENS and PASSAGE_BATCH_TOKENS, IndependentSemanticSearch's
# MAX_PASSAGES
PASSAGE_MAX_TOKENS = 128
PASSAGE_BATCH_TOKENS = 4096
MAX_PASSAGES = 32
CHUNK = 50_000
# The rule measured (eval-pool/results-static-highlights.md): the app's PassagePicks has the same two numbers for a
# model that names none
GAP = 0.15
TOP = 5
SPECIAL = ("[CLS]", "[SEP]", "[PAD]", "[MASK]", "<s>", "</s>", "<pad>", "<mask>")


def plain_line(content: str) -> str:
    """A line as a results snippet holds it: its text without tags (the app highlights the snippet's text)."""
    return " ".join(re.sub(r"<[^>]+>", " ", content or "").split())


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


class Model:
    """A model's folder: its int8 ONNX model and its tokenizer, embedding as the app does."""

    def __init__(self, folder: Path, threads: int = 4):
        from tokenizers import Tokenizer
        self.folder = folder
        self.spec = json.loads((folder / "pardes-model.json").read_text("utf-8"))
        if self.spec.get("format", 1) != 1:
            sys.exit(f"{folder} is a model of several parts: give its first part's folder")
        self.tokenizer = Tokenizer.from_file(str(folder / self.spec["tokenizer"]))
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()
        self.threads = threads
        self._session = None
        self.pad = self.tokenizer.token_to_id("[PAD]") or 0
        self.special = {i for i in map(self.tokenizer.token_to_id, SPECIAL) if i is not None}

    @property
    def session(self):
        """The ONNX model, loaded when first run: measuring a table needs the tokenizer alone."""
        if self._session is None:
            import onnxruntime as ort
            options = ort.SessionOptions()
            options.intra_op_num_threads = self.threads
            self._session = ort.InferenceSession(str(self.folder / self.spec["onnx"]), options,
                                                 providers=["CPUExecutionProvider"])
        return self._session

    def pieces(self, texts: list[str]) -> list[list[int]]:
        """The tokenizer's pieces of each cleaned text, nothing around them and nothing cut: HfTokenizer.pieces."""
        encoded = self.tokenizer.encode_batch([clean(t) for t in texts], add_special_tokens=False)
        return [[i for i in e.ids if i not in self.special] for e in encoded]

    def _run(self, sequences: list[list[int]]) -> np.ndarray:
        length = max(len(s) for s in sequences)
        ids = np.full((len(sequences), length), self.pad, np.int64)
        mask = np.zeros((len(sequences), length), np.int64)
        for i, s in enumerate(sequences):
            ids[i, :len(s)] = s
            mask[i, :len(s)] = 1
        return self.session.run([self.spec["output"]], {"input_ids": ids, "attention_mask": mask})[0]

    def embed(self, texts: list[str], prefix: str, max_tokens: int) -> np.ndarray:
        """The model's vectors of [texts]: prefixed, cleaned, cut to [max_tokens] with the special tokens kept, the
        similar lengths run together (OnnxEmbeddingProvider.embedPassages)."""
        encoded = [e.ids for e in self.tokenizer.encode_batch([prefix + clean(t) for t in texts])]
        encoded = [e if len(e) <= max_tokens else e[:max_tokens - 1] + e[-1:] for e in encoded]
        out = np.zeros((len(texts), self.spec["dimension"]), np.float32)
        order = sorted(range(len(encoded)), key=lambda i: len(encoded[i]))
        i = 0
        while i < len(order):
            j = i + 1
            while j < len(order) and (j - i + 1) * len(encoded[order[j]]) <= PASSAGE_BATCH_TOKENS:
                j += 1
            out[order[i:j]] = self._run([encoded[k] for k in order[i:j]])
            i = j
        return out

    def passages(self, texts: list[str]) -> np.ndarray:
        return self.embed(texts, self.spec.get("documentPrefix", ""), PASSAGE_MAX_TOKENS)

    def queries(self, texts: list[str]) -> np.ndarray:
        return self.embed(texts, self.spec.get("queryPrefix", ""), self.spec.get("queryMaxTokens", 128))


def library(path: Path) -> sqlite3.Connection:
    if not path.is_file():
        sys.exit(f"{path} is missing: python fetch_library.py --out {path.parent}")
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True)


def lines_of(con: sqlite3.Connection, ids: list[int]) -> dict[int, str]:
    marks = ",".join("?" * len(ids))
    return dict(con.execute(f"SELECT id, content FROM line WHERE id IN ({marks})", ids).fetchall())


def cmd_passages(args) -> None:
    con = library(args.library)
    top = con.execute("SELECT MAX(id) FROM line").fetchone()[0]
    rng = np.random.default_rng(args.seed)
    # The lines the table is measured on never teach it
    skip = set()
    for cases in args.exclude or []:
        skip |= {c["line"] for c in json.loads((cases / "cases.json").read_text("utf-8"))["cases"]}
    texts: dict[int, str] = {}
    while len(texts) < args.lines:
        ids = [i for i in rng.integers(1, top + 1, size=5000).tolist() if i not in skip and i not in texts]
        for line_id, content in lines_of(con, ids).items():
            line = plain_line(content)
            if len(line.split()) >= cutter.MIN_WORDS and len(texts) < args.lines:
                texts[line_id] = line
    passages, line_of = [], []
    for k, line in enumerate(texts.values()):
        for a, b in cutter.split(line):
            passages.append(line[a:b])
            line_of.append(k)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "passages.json").write_text(json.dumps(passages, ensure_ascii=False), "utf-8")
    np.save(args.out / "lines.npy", np.asarray(line_of, np.int32))
    print(f"{len(texts)} lines, {len(passages)} passages", flush=True)
    model = Model(args.model, args.threads)
    (args.out / "model.txt").write_text(model.spec["id"] + "\n", "utf-8")
    started = time.time()
    # In chunks kept as they are done: a run cut off goes on from the last one
    for at in range(0, len(passages), CHUNK):
        chunk = args.out / f"targets-{at // CHUNK:03d}.npy"
        if not chunk.exists():
            vectors = model.passages(passages[at:at + CHUNK])
            np.save(chunk.with_suffix(".tmp.npy"), unit(vectors).astype(np.float16))
            chunk.with_suffix(".tmp.npy").rename(chunk)
        done = min(at + CHUNK, len(passages))
        print(f"  {done} of {len(passages)} passages, {(time.time() - started) / 60:.1f} min", flush=True)
    print(f"embedded by {model.spec['id']} -> {args.out}")


def training_set(folder: Path) -> tuple[list[str], np.ndarray, np.ndarray]:
    passages = json.loads((folder / "passages.json").read_text("utf-8"))
    targets = np.concatenate([np.load(p) for p in sorted(folder.glob("targets-*.npy"))])
    if len(targets) != len(passages):
        sys.exit(f"{folder}: {len(targets)} vectors of {len(passages)} passages: passages has not finished")
    return passages, targets, np.load(folder / "lines.npy")


def cmd_train(args) -> None:
    import torch
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    model = Model(args.model, args.threads)
    if (args.dir / "model.txt").read_text("utf-8").strip() != model.spec["id"]:
        sys.exit(f"{args.dir} holds the vectors of another model than {model.spec['id']}")
    passages, targets, line_of = training_set(args.dir)
    targets = torch.from_numpy(targets.astype(np.float32))
    # By the largest id, not the count of pieces: BEREL's vocabulary skips two ids (the same piece twice in its list)
    vocabulary = max(model.tokenizer.get_vocab().values()) + 1
    # Every passage's pieces in one array, each passage a slice of it: 12 million of them as lists would not fit
    sizes, chunks = [], []
    for at in range(0, len(passages), CHUNK):
        for ids in model.pieces(passages[at:at + CHUNK]):
            sizes.append(len(ids))
            chunks.append(np.asarray(ids, np.int64))
    del passages
    flat = np.concatenate(chunks)
    starts = np.concatenate([[0], np.cumsum(sizes)])
    counts = np.bincount(flat, minlength=vocabulary)
    used = np.flatnonzero(counts)
    # The start: the model's vector of each piece alone, as Model2Vec starts
    start = np.zeros((vocabulary, targets.shape[1]), np.float32)
    started = time.time()
    start[used] = unit(model.passages([model.tokenizer.id_to_token(int(i)).replace("##", "") for i in used]))
    print(f"{len(used)} of {vocabulary} pieces started from the model in {(time.time() - started) / 60:.1f} min", flush=True)
    table = torch.nn.EmbeddingBag(vocabulary, targets.shape[1], mode="sum", sparse=True)
    with torch.no_grad():
        table.weight.copy_(torch.from_numpy(start))
    del start
    # Whole lines are kept out, not passages: a line's passages are told apart from each other
    lines = np.unique(line_of)
    np.random.default_rng(args.seed).shuffle(lines)
    held_line = np.zeros(int(line_of.max()) + 1, bool)
    held_line[lines[: len(lines) // 20]] = True
    filled = np.diff(starts) > 0
    held = np.flatnonzero(filled & held_line[line_of])
    fit = np.flatnonzero(filled & ~held_line[line_of])

    def sums(rows: np.ndarray):
        ids = np.concatenate([flat[starts[r]:starts[r + 1]] for r in rows])
        offsets = np.concatenate([[0], np.cumsum(starts[rows + 1] - starts[rows])[:-1]])
        return table(torch.from_numpy(ids), torch.from_numpy(offsets))

    def held_cosine() -> float:
        with torch.no_grad():
            cos = [torch.nn.functional.cosine_similarity(sums(held[s:s + 4096]), targets[held[s:s + 4096]])
                   for s in range(0, len(held), 4096)]
        return float(torch.cat(cos).mean())

    print(f"before fitting: held-out cosine {held_cosine():.3f}", flush=True)
    # Sparse: a step moves the rows of its passages' pieces alone, not all 128,000
    optimizer = torch.optim.SparseAdam(list(table.parameters()), lr=args.lr)
    started = time.time()
    for epoch in range(args.epochs):
        np.random.default_rng(args.seed + epoch).shuffle(fit)
        for s in range(0, len(fit), args.batch):
            rows = fit[s:s + args.batch]
            loss = (1 - torch.nn.functional.cosine_similarity(sums(rows), targets[rows])).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        print(f"epoch {epoch + 1}: held-out cosine {held_cosine():.3f}, {(time.time() - started) / 60:.1f} min", flush=True)
    np.save(args.dir / "table.npy", table.weight.detach().numpy().astype(np.float32))
    np.save(args.dir / "counts.npy", counts.astype(np.int64))
    print(f"-> {args.dir / 'table.npy'}")


def cmd_export(args) -> None:
    spec_path = args.model / "pardes-model.json"
    spec = json.loads(spec_path.read_text("utf-8"))
    if spec.get("format", 1) != 1:
        sys.exit(f"{args.model} is a model of several parts: the table goes beside its first part")
    source = args.table or args.dir / "table.npy"
    table = np.load(source).astype(np.float32)
    if table.shape[1] != spec["dimension"]:
        sys.exit(f"{source} has {table.shape[1]} dimensions, the model {spec['dimension']}")
    learnt = args.dir / "model.txt"
    if learnt.exists() and learnt.read_text("utf-8").strip() != spec["id"]:
        sys.exit(f"{args.dir} holds the vectors of another model than {spec['id']}")
    counts = args.counts or args.dir / "counts.npy"
    row_of, rows, scale = passage_table.quantize(table, np.load(counts) if counts.exists() else None)
    if not counts.exists():
        print(f"no {counts}: the rows are in the pieces' order, not the most frequent first")
    sha256 = passage_table.write(args.model / passage_table.FILE_NAME, spec["id"], row_of, rows, scale)
    spec["passageTable"] = {"file": passage_table.FILE_NAME, "sha256": sha256, "rows": int(rows.shape[0]),
                            "gap": args.gap, "top": args.top}
    spec_path.write_text(json.dumps(spec, indent=2, ensure_ascii=False) + "\n", "utf-8")
    size = (args.model / passage_table.FILE_NAME).stat().st_size
    print(f"{rows.shape[0]} of {len(row_of)} pieces, {size / 1e6:.1f} MB, gap {args.gap}, top {args.top} "
          f"-> {args.model / passage_table.FILE_NAME}")


def cmd_cases(args) -> None:
    con = library(args.library)
    searches = json.loads(args.spec.read_text("utf-8"))["searches"]
    cases = []
    for q, search in enumerate(searches):
        ids = list(dict.fromkeys(search["candidates"]))[: args.lines]
        found = lines_of(con, ids)
        for line_id in ids:
            line = plain_line(found.get(line_id, ""))
            ranges = cutter.split(line)
            if len(ranges) > 1:
                cases.append({"q": q, "line": line_id, "text": line, "ranges": ranges[:MAX_PASSAGES]})
    texts = [c["text"][a:b] for c in cases for a, b in c["ranges"]]
    print(f"{len(searches)} searches, {len(cases)} lines of more than one passage, {len(texts)} passages", flush=True)
    model = Model(args.model, args.threads)
    queries = unit(model.queries([s["query"] for s in searches]))
    started = time.time()
    vectors = unit(model.passages(texts))
    seconds = time.time() - started
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "cases.json").write_text(
        json.dumps({"model": model.spec["id"], "seconds": seconds, "queries": [s["query"] for s in searches],
                    "cases": cases}, ensure_ascii=False), "utf-8")
    np.savez(args.out / "model.npz", queries=queries, passages=vectors)
    print(f"the model's vectors in {seconds:.1f} s ({args.threads} threads) -> {args.out}")


def load_cases(folder: Path):
    data = json.loads((folder / "cases.json").read_text("utf-8"))
    vectors = np.load(folder / "model.npz")
    return data, vectors["queries"], vectors["passages"]


def table_of(args, spec: dict) -> tuple[passage_table.PassageTable, float, int]:
    """The table to measure, with its rule: the model's own (export's), or one just learnt, quantized as export does."""
    described = spec.get("passageTable")
    if args.dir is None and described is None:
        sys.exit(f"{args.model} has no passage table: export one, or measure a learnt one with --dir")
    if args.dir is None:
        table = passage_table.read(args.model / described["file"])
        if table.model != spec["id"]:
            sys.exit(f"the table is of {table.model}, the model is {spec['id']}")
        return table, described["gap"], described["top"]
    counts = args.dir / "counts.npy"
    row_of, rows, scale = passage_table.quantize(np.load(args.table or args.dir / "table.npy"),
                                                 np.load(counts) if counts.exists() else None)
    return passage_table.PassageTable(spec["id"], scale, row_of, rows), GAP, TOP


def picks(model_scores: np.ndarray, table_scores: np.ndarray, gap: float, top: int) -> tuple[int, int, int]:
    """One line by the rule: the passage the app ends with, the passage it shows first (the table's), and how many
    passages the model reads."""
    among = passage_table.candidates(table_scores, gap, top)
    if len(among) == 1:
        return among[0], among[0], 0
    return among[int(np.argmax(model_scores[among]))], among[0], len(among)


def cmd_measure(args) -> None:
    model = Model(args.model, args.threads)
    table, gap, top = table_of(args, model.spec)
    data, queries, vectors = load_cases(args.cases)
    if data["model"] != model.spec["id"]:
        sys.exit(f"{args.cases} holds the vectors of {data['model']}, the model is {model.spec['id']}")
    cases = data["cases"]
    texts = [c["text"][a:b] for c in cases for a, b in c["ranges"]]
    started = time.time()
    pieces = model.pieces(texts)
    tokenized = time.time() - started
    started = time.time()
    lines, at = [], 0
    for case in cases:
        n = len(case["ranges"])
        query = queries[case["q"]]
        lines.append((vectors[at:at + n] @ query, table.scores(query, pieces[at:at + n])))
        at += n
    scored = time.time() - started
    total = len(lines)
    alone = sum(int(np.argmax(m)) == passage_table.candidates(t, 0.0, 1)[0] for m, t in lines)
    print(f"{len(data['queries'])} searches, {total} lines of more than one passage, {len(texts)} passages")
    print(f"the table: {table.rows.shape[0]} pieces of {len(table.row_of)}, {table.rows.nbytes / 1e6:.1f} MB")
    print(f"the table alone picks the model's passage in {alone} lines ({100 * alone / total:.1f}%)")
    print(f"the model {data['seconds']:.1f} s; the table {tokenized + scored:.2f} s ({tokenized:.2f} its pieces)")
    print("gap, top: the table alone | all lines with the model's passage | the model reads | the highlight moves")
    rules = [(gap, top)] + [(g, k) for k in (3, 5, 8) for g in (0.08, 0.12, 0.15, 0.20) if (g, k) != (gap, top)]
    for g, k in rules:
        results = [picks(m, t, g, k) + (int(np.argmax(m)),) for m, t in lines]
        decided = sum(read == 0 for _, _, read, _ in results)
        agreed = sum(final == chosen for final, _, _, chosen in results)
        read = sum(read for _, _, read, _ in results)
        moved = sum(final != first for final, first, _, _ in results)
        mark = "  <- the table's rule" if (g, k) == (gap, top) and args.dir is None else ""
        print(f"  {g:.2f}, {k}: {100 * decided / total:.0f}% | {100 * agreed / total:.1f}% | "
              f"{100 * read / len(texts):.1f}% | {100 * moved / total:.1f}%{mark}")


def cmd_fixtures(args) -> None:
    from make_parity_fixtures import BASE_TITLES
    model = Model(args.model, args.threads)
    described = model.spec.get("passageTable")
    if described is None:
        sys.exit(f"{args.model} has no passage table: export one first")
    table = passage_table.read(args.model / described["file"])
    # Lines of the base books the tokenizer's parity fixtures draw from (public-domain texts): they are committed
    con = library(args.library)
    marks = ",".join("?" * len(BASE_TITLES))
    books = [b for (b,) in con.execute(f"SELECT id FROM book WHERE isBaseBook = 1 AND title IN ({marks})", BASE_TITLES)]
    rng = np.random.default_rng(args.seed)
    spans = {b: con.execute("SELECT MIN(id), MAX(id) FROM line WHERE bookId = ?", (b,)).fetchone() for b in books}
    cases, used = [], set()
    # A line of each book in turn; a book of single passages (a verse a line) gives none
    for turn in range(20 * args.lines):
        if len(cases) == args.lines:
            break
        low, high = spans[books[turn % len(books)]]
        found = lines_of(con, rng.integers(low, high + 1, size=40).tolist())
        for line_id in sorted(found):
            line = plain_line(found[line_id])
            ranges = cutter.split(line)[:MAX_PASSAGES]
            if not 2 <= len(ranges) <= args.passages:
                continue
            texts = [line[a:b] for a, b in ranges]
            # A query as one types it: the first words of one of the passages, by the model
            words = " ".join(texts[len(cases) % len(texts)].split()[:5])
            query = unit(model.queries([words]))[0].astype(np.float32)
            pieces = model.pieces(texts)
            scores = table.scores(query, pieces)
            used.update(i for x in pieces for i in x)
            cases.append({"text": line, "passages": texts, "pieces": pieces, "query": [float(x) for x in query],
                          "scores": [float(x) for x in scores],
                          "closest": passage_table.candidates(scores, described["gap"], described["top"])})
            break
    # The table cut to the pieces the cases hold, in its own order of rows
    kept = sorted((int(table.row_of[i]), i) for i in used if table.row_of[i] >= 0)
    row_of = np.full(len(table.row_of), -1, np.int32)
    for row, (_, piece) in enumerate(kept):
        row_of[piece] = row
    args.out.mkdir(parents=True, exist_ok=True)
    cut = args.out / passage_table.FILE_NAME
    passage_table.write(cut, table.model, row_of, table.rows[[row for row, _ in kept]], table.scale)
    packed = cut.with_name(cut.name + ".gz")
    packed.write_bytes(gzip.compress(cut.read_bytes(), 9, mtime=0))
    cut.unlink()
    parity = {"model": table.model, "gap": described["gap"], "top": described["top"], "cases": cases}
    out = args.out / "passage-table-parity.json.gz"
    out.write_bytes(gzip.compress(json.dumps(parity, ensure_ascii=False).encode("utf-8"), 9, mtime=0))
    print(f"{len(cases)} lines, {sum(len(c['passages']) for c in cases)} passages, {len(kept)} pieces of the table "
          f"-> {packed.name} ({packed.stat().st_size} bytes), {out.name} ({out.stat().st_size} bytes)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def command(name: str, run, **arguments):
        p = sub.add_parser(name)
        p.set_defaults(run=run)
        p.add_argument("--model", type=Path, required=True, help="the model's folder (pardes-model.json, its ONNX)")
        p.add_argument("--threads", type=int, default=4)
        for flag, options in arguments.items():
            p.add_argument("--" + flag.replace("_", "-"), **options)
        return p

    folder = {"type": Path, "default": HERE / "build" / "highlights" / "train",
              "help": "passages' output: the passages and the model's vectors of them"}
    db = {"type": Path, "default": LIBRARY, "help": "seforim.db (fetch_library.py)"}
    command("passages", cmd_passages, library=db, out=folder, lines={"type": int, "default": 100_000},
            seed={"type": int, "default": 5811},
            exclude={"type": Path, "action": "append", "help": "cases' output: its lines are left out"})
    command("train", cmd_train, dir=folder, epochs={"type": int, "default": 4}, lr={"type": float, "default": 0.01},
            batch={"type": int, "default": 512}, seed={"type": int, "default": 5811})
    command("export", cmd_export, dir=folder, table={"type": Path, "help": "a learnt table (default: --dir's)"},
            counts={"type": Path, "help": "the pieces' counts in the library (default: --dir's)"},
            gap={"type": float, "default": GAP,
                 "help": "the model reads the passages the table holds within this of its first"},
            top={"type": int, "default": TOP, "help": "...and this many of them at most"})
    command("cases", cmd_cases, library=db, spec={"type": Path, "required": True, "help": "a pool spec of searches"},
            out={"type": Path, "required": True}, lines={"type": int, "default": 12,
                                                         "help": "the first lines of each search's candidates"})
    command("measure", cmd_measure, cases={"type": Path, "required": True, "help": "cases' output"},
            dir={"type": Path, "help": "measure the table learnt there, not the model's own"},
            table={"type": Path, "help": "with --dir: another learnt table than its table.npy"})
    command("fixtures", cmd_fixtures, library=db, out={"type": Path, "required": True},
            lines={"type": int, "default": 16}, seed={"type": int, "default": 5811},
            passages={"type": int, "default": 8, "help": "no line of more passages than this"})
    args = ap.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
