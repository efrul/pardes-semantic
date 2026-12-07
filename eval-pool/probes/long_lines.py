"""A probe: the lines longer than the model reads (../results-long-lines.md). A line is embedded whole, its first 512
tokens (pardes_semantic/model.py, DOCUMENT_MAX_TOKENS), and a model is trained on the first 256: how much of the
library's text is past the cut, how a model places a good line that is long, and what is gained when a long line is
embedded in windows, its score its closest window's.

    python eval-pool/probes/long_lines.py library <model dir> [--sample 60000]
    python eval-pool/probes/long_lines.py graded <model dir> <ranks.json>[+<ranks.json>...] [--grades fbeval=<grades.tsv>]
    python eval-pool/probes/long_lines.py windows <model dir> <spec.json> <vectors.npz> --window 256 --stride 192 \
        --out <prefix>
    python eval-pool/probes/long_lines.py tests <model dir> <name> --test <-test.jsonl> [--test ...] --window 512 \
        --stride 384

library: lines drawn at random from the library, cleaned as the index's (strip_number, clean), by their tokens.
graded: the graded lines of the real searches (graded_measure.py's evaluations) by their length, and the place the
ranks give a good line among its search's graded lines, long against short. windows: the spec's candidates of more
than --window tokens are cut into windows of that many tokens, --stride apart (the last one ends with the line), each
embedded as a document by the model of the frozen vectors (vectors.py: the queries' and the whole lines'); writes
<prefix>-max.json (a long line's score is its closest window's), <prefix>-both.json (or the whole line's, when that
is closer) and <prefix>-mean.json (the line's vector is the mean of its windows': still one vector a line, of all its
text), ranks for graded_measure.py beside the model's own. The windows' vectors are kept in <prefix>-windows.npz and
read from it when it is there. tests: the same on the questions kept out of the training (collection/test_rank.py,
run with --vectors as <name>): the place of each question's own line among the test's lines, whole against windows,
for the questions whose line is long and for the others. There a line has to be found among thousands, where the
graded searches rank the few lines an engine already found.

Only numbers are printed: the lines' texts stay in memory.
"""
import argparse
import json
import random
import sqlite3
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(HERE), str(Path(__file__).resolve().parent)]
import graded_measure  # noqa: E402
from embed_corpus import MIN_WORDS, strip_number  # noqa: E402
from pardes_semantic.clean import clean  # noqa: E402

DB = HERE / "build" / "library" / "seforim.db"
CUTS = (128, 256, 512, 1024, 2048)


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def texts_of(con, ids: list[int]) -> dict[int, str]:
    """The lines as the index embeds them (without the short lines before them), those of three words or more."""
    out = {}
    for i in range(0, len(ids), 900):
        chunk = ids[i:i + 900]
        for line_id, content in con.execute(f"SELECT id, content FROM line WHERE id IN ({','.join('?' * len(chunk))})", chunk):
            t = strip_number(clean(content or ""))
            if len(t.split()) >= MIN_WORDS:
                out[line_id] = t
    return out


def counts(model: Path, texts: list[str]) -> np.ndarray:
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(model / "tokenizer.json"))
    tok.no_truncation()
    tok.no_padding()
    return np.array([len(e.ids) for e in tok.encode_batch(texts)])


def library(args) -> None:
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    lo, hi = con.execute("SELECT min(id), max(id) FROM line").fetchone()
    texts = list(texts_of(con, random.Random(5811).sample(range(lo, hi + 1), args.sample)).values())
    n = counts(args.model, texts)
    print(f"{len(texts)} lines of {MIN_WORDS} words or more: median {int(np.median(n))} tokens, mean {n.mean():.0f}, "
          f"the longest {n.max()}")
    for cut in CUTS:
        over = n > cut
        print(f"over {cut} tokens: {over.mean():.2%} of the lines, with {n[over].sum() / n.sum():.1%} of the text; "
              f"past the cut {np.maximum(n - cut, 0).sum() / n.sum():.1%} of the text")


def graded(args) -> None:
    grades = {prefix: graded_measure.grades_of(HERE / path) for prefix, path in graded_measure.GRADES.items()}
    for spec in args.grades:
        prefix, _, path = spec.partition("=")
        grades[prefix] = graded_measure.grades_of(Path(path))
    ranks = {}
    for path in args.ranks.split("+"):
        ranks.update(json.loads(Path(path).read_text("utf-8")))
    of = {f"{p}/{q}": lines for p, g in grades.items() for q, lines in g.items() if f"{p}/{q}" in ranks}
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    texts = texts_of(con, sorted({line for lines in of.values() for line in lines}))
    ids = sorted(texts)
    n = dict(zip(ids, counts(args.model, [texts[i] for i in ids])))
    rows = [(n[line], g) for lines in of.values() for line, g in lines.items() if line in n]
    print(f"{len(of)} searches, {len(rows)} graded lines, {sum(g >= graded_measure.GOOD for _, g in rows)} of them good")
    for lo, hi in zip((0,) + CUTS, CUTS + (10 ** 9,)):
        sel = [g for t, g in rows if lo < t <= hi]
        if sel:
            print(f"  {lo} to {hi if hi < 10 ** 9 else 'more'} tokens: {len(sel)} graded lines, "
                  f"{np.mean(np.array(sel) >= graded_measure.GOOD):.1%} of them good")
    for cut in (256, 512):
        places = {"short": [], "long": []}
        for key, lines in of.items():
            order = [i for i in ranks[key]["ids"] if i in lines]
            for place, line in enumerate(order, 1):
                if lines[line] >= graded_measure.GOOD and line in n:
                    places["long" if n[line] > cut else "short"].append((place, len(order)))
        for kind, found in places.items():
            print(f"good lines, {kind} (cut {cut}): {placed(found)}")
    bands = {}
    for key, lines in of.items():
        order = [i for i in ranks[key]["ids"] if i in lines]
        for place, line in enumerate(order, 1):
            if lines[line] >= graded_measure.GOOD and line in n:
                bands.setdefault(next(c for c in CUTS + (10 ** 9,) if n[line] <= c), []).append((place, len(order)))
    for cut in sorted(bands):
        print(f"good lines of up to {cut if cut < 10 ** 9 else 'any number of'} tokens: {placed(bands[cut])}")


def placed(found: list[tuple[int, int]]) -> str:
    """Where lines stand among their search's graded lines: [found] is each line's place and how many were graded."""
    a = np.array(found)
    return (f"{len(a)} | first {np.mean(a[:, 0] == 1):.1%} | in three {np.mean(a[:, 0] <= 3):.1%} | in the upper half of "
            f"the graded lines {np.mean(a[:, 0] <= a[:, 1] / 2):.1%}")


def torch_model(folder: Path):
    """[folder]'s model on the CPU and what embeds by it, imported here: library and graded need no torch."""
    import torch

    import pool_rank
    from pardes_semantic import model as m

    torch.set_num_threads(4)
    return m.load("cpu", torch.float32, str(folder)), pool_rank, m


def cut(loaded, prefix: str, texts: dict[int, str], window: int, stride: int) -> tuple[dict[int, list[int]], list[str]]:
    """The lines of [texts] of more than [window] tokens as windows of that many, [stride] apart, the last one ending
    with the line: each such line's rows among the windows, and the windows' texts."""
    inner = window - 2   # the window's tokens between [CLS] and [SEP]
    rows, parts = {}, []
    for line_id, text in texts.items():
        spans = loaded.tokenizer(text, add_special_tokens=False, truncation=False, return_offsets_mapping=True)["offset_mapping"]
        if len(spans) <= inner:
            continue
        starts = list(range(0, len(spans) - inner, stride)) + [len(spans) - inner]
        rows[line_id] = list(range(len(parts), len(parts) + len(starts)))
        parts += [prefix + text[spans[s][0]:spans[s + inner - 1][1]] for s in starts]
    return rows, parts


def embedded(loaded, pool_rank, rows: dict[int, list[int]], parts: list[str], kept: Path) -> np.ndarray:
    """The windows' vectors, read from [kept] when it holds them and kept there otherwise."""
    if kept.exists():
        vectors = np.load(kept)["vectors"]
        assert len(vectors) == len(parts), f"{kept} holds {len(vectors)} windows, not {len(parts)}"
        return vectors
    vec = pool_rank.embed_docs(loaded, dict(enumerate(parts)), 8192)
    vectors = np.stack([vec[k] for k in range(len(parts))]).astype(np.float32)
    np.savez(kept, vectors=vectors, lines=np.array([d for d, r in rows.items() for _ in r], dtype=np.int64))
    return vectors


def windows(args) -> None:
    z = np.load(args.vectors)
    searches = json.loads(args.spec.read_text("utf-8"))["searches"]
    row = {int(d): k for k, d in enumerate(z["doc_ids"])}
    of_key = {str(k): i for i, k in enumerate(z["keys"])}
    docs, queries = unit(z["docs"].astype(np.float32)), unit(z["queries"].astype(np.float32))
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    texts = texts_of(con, sorted(row))
    loaded, pool_rank, m = torch_model(args.model)
    rows, parts = cut(loaded, m.DOCUMENT_PREFIX, texts, args.window, args.stride)
    print(f"{len(rows)} of {len(texts)} lines are over {args.window - 2} tokens: {len(parts)} windows of {args.window}, "
          f"{args.stride} apart", flush=True)
    vectors = embedded(loaded, pool_rank, rows, parts, Path(f"{args.out}-windows.npz"))
    wins = {line_id: unit(vectors[r]) for line_id, r in rows.items()}
    means = {line_id: unit(w.mean(axis=0)) for line_id, w in wins.items()}
    out = {"max": {}, "both": {}, "mean": {}}
    for s in searches:
        ids = [d for d in dict.fromkeys(s["candidates"]) if d in row]
        q = queries[of_key[s["key"]]]
        whole = docs[[row[d] for d in ids]] @ q if ids else np.zeros(0, dtype=np.float32)
        best = np.array([float((wins[d] @ q).max()) if d in wins else float(whole[k]) for k, d in enumerate(ids)])
        mean = np.array([float(means[d] @ q) if d in means else float(whole[k]) for k, d in enumerate(ids)])
        for name, scores in (("max", best), ("both", np.maximum(best, whole)), ("mean", mean)):
            order = np.argsort(-scores, kind="stable")
            out[name][s["key"]] = {"ids": [ids[i] for i in order], "scores": [round(float(scores[i]), 6) for i in order]}
    for name, ranks in out.items():
        path = Path(f"{args.out}-{name}.json")
        path.write_text(json.dumps(ranks), "utf-8")
        print(f"-> {path}")


def tests(args) -> None:
    loaded, pool_rank, m = torch_model(args.model)
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    kinds = ("whole", "max", "both", "mean")
    together = {kind: [] for kind in kinds}
    long_of = []
    for test in args.test:
        z = np.load(test.with_name(f"{test.stem}-{args.name}-vectors.npz"))
        docs, lines = [int(d) for d in z["docs"]], [int(x) for x in z["lines"]]
        M, Q = unit(z["M"].astype(np.float32)), unit(z["Q"].astype(np.float32))
        pos = {d: k for k, d in enumerate(docs)}
        texts = texts_of(con, docs)
        rows, parts = cut(loaded, m.DOCUMENT_PREFIX, {d: texts[d] for d in docs if d in texts}, args.window, args.stride)
        vectors = unit(embedded(loaded, pool_rank, rows, parts,
                                test.with_name(f"{test.stem}-{args.name}-win{args.window}.npz")))
        score = {"whole": M @ Q.T}
        score["max"], score["mean"] = score["whole"].copy(), score["whole"].copy()
        for d, r in rows.items():
            score["max"][pos[d]] = (vectors[r] @ Q.T).max(0)
            score["mean"][pos[d]] = unit(vectors[r].mean(axis=0)) @ Q.T
        score["both"] = np.maximum(score["whole"], score["max"])
        own, col = np.array([pos[x] for x in lines]), np.arange(len(lines))
        place = {kind: (score[kind] > score[kind][own, col][None, :]).sum(0) + 1 for kind in kinds}
        long = np.array([x in rows for x in lines])
        print(f"{test.stem}: {len(lines)} questions among {len(docs)} lines, {len(rows)} of them over {args.window - 2} "
              f"tokens ({len(parts)} windows of {args.window}, {args.stride} apart); {int(long.sum())} questions' lines "
              f"are such", flush=True)
        report(place, long)
        for kind in kinds:
            together[kind].append(place[kind])
        long_of.append(long)
    if len(args.test) > 1:
        print(f"together: {sum(len(x) for x in long_of)} questions, {int(sum(x.sum() for x in long_of))} of them of "
              f"long lines")
        report({kind: np.concatenate(together[kind]) for kind in kinds}, np.concatenate(long_of))


def report(place: dict[str, np.ndarray], long: np.ndarray) -> None:
    """Each way's places of the questions' lines, the long lines' apart, and each way against the whole lines: over all
    the questions, over those whose line is long, and over the others."""
    def counts(p: np.ndarray) -> str:
        return f"first {int((p == 1).sum())}, in ten {int((p <= 10).sum())}"

    for kind, p in place.items():
        print(f"  {kind}: {counts(p)} | the {int(long.sum())} of long lines: {counts(p[long])} | the others: "
              f"{counts(p[~long])}")
    for kind, p in place.items():
        if kind == "whole":
            continue
        for name, among in (("", np.ones(len(long), dtype=bool)), (", long lines", long), (", the others", ~long)):
            found = []
            for label, hit in (("first", lambda v: v == 1), ("in ten", lambda v: v <= 10)):
                a = int((hit(place["whole"]) & ~hit(p) & among).sum())
                b = int((hit(p) & ~hit(place["whole"]) & among).sum())
                bar = 2 * np.sqrt(a + b)
                found.append(f"{label} only whole {a}, only {kind} {b}, bar {bar:.1f}: "
                             f"{'within the noise' if abs(a - b) <= bar else ('whole' if a > b else kind) + ' better'}")
            print(f"    whole / {kind}{name}: {' | '.join(found)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command", required=True)
    lib = sub.add_parser("library")
    lib.add_argument("model", type=Path)
    lib.add_argument("--sample", type=int, default=60_000)
    gr = sub.add_parser("graded")
    gr.add_argument("model", type=Path)
    gr.add_argument("ranks")
    gr.add_argument("--grades", action="append", default=[])
    win = sub.add_parser("windows")
    win.add_argument("model", type=Path)
    win.add_argument("spec", type=Path)
    win.add_argument("vectors", type=Path)
    win.add_argument("--window", type=int, default=256)
    win.add_argument("--stride", type=int, default=192)
    win.add_argument("--out", required=True)
    te = sub.add_parser("tests")
    te.add_argument("model", type=Path)
    te.add_argument("name", help="the name the tests' vectors were kept under (collection/test_rank.py --vectors)")
    te.add_argument("--test", type=Path, action="append", required=True)
    te.add_argument("--window", type=int, default=512)
    te.add_argument("--stride", type=int, default=384)
    args = ap.parse_args()
    {"library": library, "graded": graded, "windows": windows, "tests": tests}[args.command](args)


if __name__ == "__main__":
    main()
