"""What the windows of the long lines do to a search's list over the whole library (../results-long-lines.md), before
an index is built: the app's dense side takes the 150 closest vectors of the index and keeps each line once,
by its closest (IndependentSemanticSearch.search), so a line's windows take places among the 150 and the list is
shorter. For each search of a pool's spec, by an exact search of a pack's vectors with windows (embed_corpus.py
--windows), as the app's exact search scores them: how many lines the 150 closest vectors are of, how many of the
first lines stand where they do by a later window (it is closer than the line's own row), and how many of the first
lines are others than those of the lines' own rows alone (a pack without windows). The query is embedded by the pack's
int8 model (../pack_ranks.py's query_embedder).

    python eval-pool/probes/window_lists.py --spec pool.json --vectors vectors-int8 --model model-tuned [--out l.json]

Prints numbers alone, never a search's text.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pack_ranks import query_embedder  # noqa: E402

K = 150
FIRST = (10, 25)
# The rows scored at once: with 1,300 queries, 0.3 GB of scores
CHUNK = 50_000


def closest(vecs: np.ndarray, start: int, end: int, queries: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each of [queries] (unit rows), the [K] rows of [vecs] from [start] to [end] with the highest cosine: their
    scores and their row numbers, the closest first."""
    n = len(queries)
    scores = np.full((n, 0), -np.inf, dtype=np.float32)
    rows = np.zeros((n, 0), dtype=np.int64)
    for a in range(start, end, CHUNK):
        b = min(a + CHUNK, end)
        v = vecs[a:b].astype(np.float32)
        norm = np.linalg.norm(v, axis=1, keepdims=True)
        s = queries @ (v / np.maximum(norm, 1e-9)).T
        if b - a > K:
            top = np.argpartition(-s, K - 1, axis=1)[:, :K]
            s = np.take_along_axis(s, top, axis=1)
            top += a
        else:
            top = np.broadcast_to(np.arange(a, b), s.shape)
        scores, rows = merged(np.concatenate([scores, s], axis=1), np.concatenate([rows, top], axis=1))
    return scores, rows


def merged(scores: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The [K] highest of each row of [scores], the closest first (ties: the earlier row), with their [rows]."""
    order = np.lexsort((rows, -scores), axis=1)[:, :K]
    return np.take_along_axis(scores, order, axis=1), np.take_along_axis(rows, order, axis=1)


def lines_of(rows: np.ndarray, ids: np.ndarray, own: int) -> tuple[list[int], list[bool]]:
    """The lines of one search's closest [rows], each once, in order, and whether a line stands there by a later
    window: its closest row is one of those from [own] on."""
    seen, lines, by_window = set(), [], []
    for r in rows:
        line = int(ids[r])
        if line not in seen:
            seen.add(line)
            lines.append(line)
            by_window.append(bool(r >= own))
    return lines, by_window


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", type=Path, required=True, action="append", help="pool_spec.py's pool.json; may repeat")
    ap.add_argument("--vectors", type=Path, required=True, help="the pack's vectors with windows: int8's vectors-int8")
    ap.add_argument("--model", type=Path, required=True, help="the pack's query model (pardes-model.json)")
    ap.add_argument("--out", type=Path, help="by a search's key: its numbers, and its first lines (1: by a later window)")
    args = ap.parse_args()
    searches = {s["key"]: s["query"] for spec in args.spec for s in json.loads(spec.read_text("utf-8"))["searches"]}
    count, dim = (int(x) for x in (args.vectors / "meta.txt").read_text().split())
    info = json.loads((args.vectors / "embed-info.json").read_text("utf-8"))
    windows = (info.get("windows") or {}).get("rows", 0)
    if not windows:
        sys.exit(f"{args.vectors}: no windows (embed-info.json)")
    own = count - windows
    ids = np.fromfile(args.vectors / "ids.i64", dtype="<i8")
    vecs = np.memmap(args.vectors / "vecs.i8", dtype=np.int8, mode="r", shape=(count, dim))

    embed = query_embedder(args.model)
    t0 = time.time()
    queries = np.stack([embed(q) for q in searches.values()]).astype(np.float32)
    print(f"{len(searches)} searches embedded in {time.time() - t0:.0f} s; {own} lines' rows and {windows} windows",
          flush=True)
    t0 = time.time()
    line_scores, line_rows = closest(vecs, 0, own, queries)
    window_scores, window_rows = closest(vecs, own, count, queries)
    _, all_rows = merged(np.concatenate([line_scores, window_scores], axis=1),
                         np.concatenate([line_rows, window_rows], axis=1))
    print(f"exact search in {time.time() - t0:.0f} s", flush=True)

    per = {}
    for i, key in enumerate(searches):
        without, _ = lines_of(line_rows[i], ids, own)
        lines, by_window = lines_of(all_rows[i], ids, own)
        per[key] = {"lines": len(lines), "windowRows": int((all_rows[i] >= own).sum()),
                    **{f"byWindow{k}": sum(by_window[:k]) for k in FIRST},
                    **{f"other{k}": len(set(lines[:k]) - set(without[:k])) for k in FIRST},
                    "firstByWindow": by_window[0], "firstOther": lines[0] != without[0],
                    "first": [[line, int(by)] for line, by in zip(lines[:FIRST[-1]], by_window)]}
    if args.out:
        args.out.write_text(json.dumps(per) + "\n", "utf-8")

    n = len(per)
    kept = np.array([p["lines"] for p in per.values()])
    print(f"lines of the {K} closest vectors: mean {kept.mean():.1f}, median {np.median(kept):.0f}, "
          f"lowest {kept.min()}; all {K} in {int((kept == K).sum())} of {n} searches, "
          f"fewer than {K - 15} in {int((kept < K - 15).sum())}")
    rows = np.array([p["windowRows"] for p in per.values()])
    print(f"windows among the {K} vectors: mean {rows.mean():.1f}, most {rows.max()}")
    print(f"the first line stands there by a later window in {sum(p['firstByWindow'] for p in per.values())} searches, "
          f"and is another line than without windows in {sum(p['firstOther'] for p in per.values())}")
    for k in FIRST:
        by = np.array([p[f"byWindow{k}"] for p in per.values()])
        other = np.array([p[f"other{k}"] for p in per.values()])
        print(f"first {k} lines: {by.mean():.2f} by a later window on average, one or more in {int((by > 0).sum())} "
              f"searches; {other.mean():.2f} others than without windows, one or more in {int((other > 0).sum())}")


if __name__ == "__main__":
    main()
