"""A pack on the tests build_collection_pairs.py kept out, as test_rank.py ranks a model there: each question's own line
among the test's candidates (its -cands.json), here by the pack's int8 vectors of the lines and its int8 query model's
vector of the question, as the app's dense side ranks them (eval-pool/pack_ranks.py's query_embedder: one part or two).
The candidates the pack has no vector for (fewer than three words, short lines merged into the next) are left out, and
the questions whose own line is one of them. A line a pack with windows holds several vectors for (embed_corpus.py
--windows) is scored by the closest of them, or with --lines-only by its own. Writes <test>-<name>.npz as test_rank.py
does, so that test_rank.py --compare pairs two packs (of the same lines) question by question.

    python eval-pool/probes/collection/pack_test.py --vectors build/kaggle-output/joint5/vectors-joint \
        --model build/model-joint5 --name pack6 [--test build/train/collection-pairs-test.jsonl]
    python eval-pool/probes/collection/test_rank.py --compare pack5 pack6 [--test …]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent.parent)]
from pack_ranks import LineRows, app_embedder, query_embedder, unit_rows  # noqa: E402
from test_rank import TEST, report, result  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vectors", type=Path, required=True, help="the pack's vectors: int8's vectors-int8, or a joint's")
    ap.add_argument("--model", type=Path, required=True, help="the pack's query model (pardes-model.json)")
    ap.add_argument("--name", required=True)
    ap.add_argument("--test", type=Path, default=TEST)
    ap.add_argument("--app-queries", type=Path, help="with --app-vectors: the queries the app's vectors are of")
    ap.add_argument("--app-vectors", type=Path, help="the app's search vectors (pack_ranks.py's app_embedder)")
    ap.add_argument("--lines-only", action="store_true",
                    help="a pack with windows: each line by its own row, not by the closest of its windows")
    args = ap.parse_args()
    test = [json.loads(line) for line in args.test.open(encoding="utf-8")]
    cands = np.array(json.loads(args.test.with_name(f"{args.test.stem}-cands.json").read_text()), dtype=np.int64)

    count, dim = (int(x) for x in (args.vectors / "meta.txt").read_text().split())
    ids = np.fromfile(args.vectors / "ids.i64", dtype="<i8")
    vecs = np.memmap(args.vectors / "vecs.i8", dtype=np.int8, mode="r", shape=(count, dim))
    # A line of several rows (a pack with windows, embed_corpus.py --windows) is scored by the closest of them
    found, rows, starts = LineRows(ids, args.lines_only).of(cands)
    docs = cands[found]
    M = unit_rows(vecs, rows)
    where = {int(d): k for k, d in enumerate(docs)}

    test = [t for t in test if t["line"] in where]
    embed = app_embedder(args.app_queries, args.app_vectors) if args.app_vectors else query_embedder(args.model)
    t0 = time.time()
    Q = np.stack([embed(t["anchor"]) for t in test]).astype(np.float32)
    print(f"{len(test)} questions embedded in {time.time() - t0:.0f} s", flush=True)
    # One product for every score, the question's own line's included (as test_rank.py)
    score = np.maximum.reduceat(M @ Q.T, starts, axis=0)
    true = score[np.array([where[t["line"]] for t in test]), np.arange(len(test))]
    place = (score > true[None, :]).sum(0) + 1
    kinds = [t["type"] for t in test]
    np.savez(result(args.test, args.name), place=place, type=np.array(kinds), line=np.array([t["line"] for t in test]))
    report(f"{args.name}, among {len(docs)} lines of {len(cands)} (the pack has no vector for the rest)", place, kinds)


if __name__ == "__main__":
    main()
