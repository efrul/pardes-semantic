"""A model on the questions build_collection_pairs.py kept out: each question's own line among the kept lines and other
lines of the same books.

    python eval-pool/probes/collection/test_rank.py <model dir> <name> [--others 20000] [--test <-test.jsonl>]
    python eval-pool/probes/collection/test_rank.py --compare <name> <name> [--test <-test.jsonl>]
    python eval-pool/probes/collection/test_rank.py --fuse <name>@0.5 <name>@0.5 --as <name> [--test <-test.jsonl>]

The candidates are chosen once for a test (beside it: build/train/collection-pairs-test-cands.json for the first) and
are the same for every model: the kept lines, and lines drawn from their books, none within three lines of a kept line
(a neighbour may answer too). Writes <test>-<name>.npz beside the test (build/train/collection-pairs-test-<name>.npz),
the place of each question's line; --compare pairs two models question by question, against twice the noise. --test:
another test build_collection_pairs.py kept out (micropedia's, of the second run). --vectors keeps the model's vectors
of the lines and the questions too (<test>-<name>-vectors.npz); --fuse ranks by two or more models' cosines,
weighted and summed (eval-pool/probes/fuse_ranks.py --raw), from their vectors, as one model named by --as. --dims 384:
also the vectors' first 384 dimensions, renormalized (a model trained with Matryoshka), as the model <name>-d384.
--device cuda --dtype float16 --db <seforim.db>: on a GPU, as kaggle_run.py's pool stage runs it (--tests), whose
candidates are chosen here first: --cands-only writes the -cands.json and stops (--others: how many lines of the kept
lines' books beside them).
"""
import argparse, collections, json, math, random, sqlite3, sys, time
from pathlib import Path

import numpy as np

TEST = Path("build/train/collection-pairs-test.jsonl")


def result(test: Path, name: str) -> Path:
    return test.with_name(f"{test.stem}-{name}.npz")


def vectors(test: Path, name: str) -> Path:
    return test.with_name(f"{test.stem}-{name}-vectors.npz")


def places(test, name):
    z = np.load(result(test, name), allow_pickle=True)
    return z["place"], [str(t) for t in z["type"]]


def report(name, place, kinds):
    def line(label, v):
        v = np.sort(np.asarray(v)); n = len(v)
        return (f"{label}: {n} questions | first {int((v == 1).sum())} ({100 * (v == 1).mean():.1f}%) | in ten "
                f"{int((v <= 10).sum())} ({100 * (v <= 10).mean():.1f}%) | in 100 {int((v <= 100).sum())} | median place {int(v[n // 2])}")
    print(line(name, place))
    for kind in sorted(set(kinds)):
        print("  " + line(kind, [p for p, k in zip(place, kinds) if k == kind]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model", nargs="?")
    ap.add_argument("name", nargs="?")
    ap.add_argument("--others", type=int, default=20000)
    ap.add_argument("--compare", nargs=2)
    ap.add_argument("--test", type=Path, default=TEST)
    ap.add_argument("--vectors", action="store_true", help="keep the lines' and the questions' vectors")
    ap.add_argument("--fuse", nargs="+", help="<name>@<weight> of models run with --vectors")
    ap.add_argument("--as", dest="as_", help="--fuse: the name of the fused model")
    ap.add_argument("--dims", help="comma separated: also the ranking by the vectors' first N dimensions, renormalized, "
                                   "as <name>-d<N>")
    ap.add_argument("--db", type=Path, default=Path("build/library/seforim.db"))
    ap.add_argument("--cands-only", action="store_true", help="choose the test's candidates (-cands.json) and stop")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="float32")
    args = ap.parse_args()
    cands = args.test.with_name(f"{args.test.stem}-cands.json")
    if args.compare:
        a, b = args.compare
        pa, kinds = places(args.test, a); pb, _ = places(args.test, b)
        report(a, pa, kinds); report(b, pb, kinds)
        for label, hit in (("first", lambda p: p == 1), ("in ten", lambda p: p <= 10)):
            x = int((hit(pa) & ~hit(pb)).sum()); y = int((hit(pb) & ~hit(pa)).sum())
            bar = 2 * math.sqrt(x + y)
            verdict = "within the noise" if abs(x - y) <= bar else f"{a if x > y else b} better"
            print(f"{label}: only {a} {x}, only {b} {y}, bar {bar:.1f}: {verdict}")
        return
    if args.fuse:
        parts = [(spec.partition("@")[0], float(spec.partition("@")[2] or 1)) for spec in args.fuse]
        zs = [np.load(vectors(args.test, name)) for name, _ in parts]
        docs, lines = zs[0]["docs"], zs[0]["lines"]
        assert all((z["docs"] == docs).all() and (z["lines"] == lines).all() for z in zs), "not the same lines"
        pos = {int(d): k for k, d in enumerate(docs)}
        score = sum(w * (z["M"].astype(np.float32) @ z["Q"].astype(np.float32).T) for z, (_, w) in zip(zs, parts))
        rows = np.array([pos[int(line)] for line in lines])
        true = score[rows, np.arange(len(lines))]
        place = (score > true[None, :]).sum(0) + 1
        # The test's questions as the models' runs kept them: those whose line has a vector, in their order
        kept = [row for row in map(json.loads, args.test.open(encoding="utf-8")) if row["line"] in pos]
        assert [row["line"] for row in kept] == [int(line) for line in lines], "not the same questions"
        kinds = [row["type"] for row in kept]
        np.savez(result(args.test, args.as_), place=place, type=np.array(kinds), line=lines)
        report(f"{args.as_} ({' + '.join(args.fuse)}), among {len(docs)} lines", place, kinds)
        return
    import torch
    sys.path[:0] = ["."]
    import pool_rank
    from embed_corpus import MIN_WORDS, strip_number
    from pardes_semantic import model as m
    from pardes_semantic.clean import clean
    torch.set_num_threads(4)
    test = [json.loads(line) for line in args.test.open(encoding="utf-8")]
    con = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
    if cands.exists():
        ids = json.loads(cands.read_text())
    else:
        rng = random.Random(5811)
        kept = [t["line"] for t in test]
        place = {}
        for i in range(0, len(kept), 900):
            chunk = kept[i:i + 900]
            for lid, book, index in con.execute(f"SELECT id, bookId, lineIndex FROM line WHERE id IN ({','.join('?' * len(chunk))})", chunk):
                place[lid] = (book, index)
        near = {(b, x + d) for b, x in place.values() for d in range(-3, 4)}
        weight = collections.Counter(b for b, _ in place.values())
        others = set()
        for book, n in weight.items():
            rows = con.execute("SELECT id, lineIndex FROM line WHERE bookId = ? AND heRef IS NOT NULL", (book,)).fetchall()
            rows = [lid for lid, x in rows if (book, x) not in near]
            others.update(rng.sample(rows, min(len(rows), round(args.others * n / len(kept)) + 1)))
        ids = sorted(set(kept) | others)
        cands.write_text(json.dumps(ids))
    if args.cands_only:
        print(f"{len(ids)} candidates -> {cands}")
        return
    texts = {}
    for i in range(0, len(ids), 900):
        chunk = ids[i:i + 900]
        for lid, content in con.execute(f"SELECT id, content FROM line WHERE id IN ({','.join('?' * len(chunk))})", chunk):
            t = strip_number(clean(content or ""))
            if len(t.split()) >= MIN_WORDS:
                texts[lid] = m.DOCUMENT_PREFIX + t
    loaded = m.load(args.device, getattr(torch, args.dtype), args.model)
    t0 = time.time()
    vec = pool_rank.embed_docs(loaded, texts, 8192)
    print(len(vec), "lines embedded in", round((time.time() - t0) / 60, 1), "min", flush=True)
    docs = sorted(vec); M = np.stack([vec[d] for d in docs]); pos = {d: k for k, d in enumerate(docs)}
    test = [t for t in test if t["line"] in pos]
    Q = np.asarray(pool_rank.embed_queries(loaded, [m.QUERY_PREFIX + t["anchor"] for t in test]), dtype=np.float32)
    kinds = [t["type"] for t in test]
    rows = np.array([pos[t["line"]] for t in test])

    def unit(v):
        return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)

    full = M.shape[1]
    for name, n in [(args.name, full)] + [(f"{args.name}-d{d}", int(d)) for d in (args.dims or "").split(",") if d]:
        Mn, Qn = (M, Q) if n == full else (unit(M[:, :n]), unit(Q[:, :n]))
        # One product for every score, the question's own line's included: compared with its own dot product,
        # computed apart, a line's score in M @ q was larger than itself in about a quarter of the questions (until
        # 2026-11-29), which put it second where it was first
        score = Mn @ Qn.T
        true = score[rows, np.arange(len(test))]
        place = (score > true[None, :]).sum(0) + 1
        np.savez(result(args.test, name), place=place, type=np.array(kinds), line=np.array([t["line"] for t in test]))
        if args.vectors:
            np.savez(vectors(args.test, name), docs=np.array(docs), lines=np.array([t["line"] for t in test]), M=Mn,
                     Q=Qn)
        report(f"{name}, among {len(docs)} lines", place, kinds)


if __name__ == "__main__":
    main()
