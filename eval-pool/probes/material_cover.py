"""The training material against what readers search for (../results-material.md): how each is worded, how near each
evaluation's search is to a query a training file holds, and whether what a file taught shows in the searches near it.
A file that only helps the searches that resemble its queries is worth as much as it covers of what readers search.

    python eval-pool/probes/material_cover.py style --train build/tune14-data/questions.jsonl ... \
        --spec build/pool-base.json --spec build/review/judge2-measure.json
    python eval-pool/probes/material_cover.py vectors --model build/kaggle-output/berel2/tuned \
        --train build/tune14-data/collection-pairs-neg.jsonl --train build/tune14-data/micropedia-pairs-neg.jsonl \
        --spec build/pool-base.json --spec build/review/judge2-measure.json --out build/material/cover.json
    python eval-pool/probes/material_cover.py report --cover build/material/cover.json \
        --ranks tune3=build/work/ranks-tune3.json --ranks tune14=build/work/ranks-tune14.json
    python eval-pool/probes/material_cover.py words --db build/library/seforim.db --spec build/review/judge2-measure.json \
        --ranks tune14=build/work/judge2-ranks-tune14.json --ranks berel2=build/work/judge2-ranks-berel2.json
    python eval-pool/probes/material_cover.py fresh --feedback build/feedback --after 2026-11-19 \
        --learnt build/tune14-data/feedback.jsonl --out build/material/feedback-fresh.json

style: how each file's queries and each evaluation's searches are worded: their words (the median, the share of three
words or fewer and of five or fewer) and the share that are questions (a question word first, or a question mark).
vectors: the model embeds each training file's queries and the specs' searches, as queries, on the CPU; for each search,
its largest cosine with a query of each file (cover.json: {key: {file: cosine}}). No text is written.
report: by the nearest training query of each search (--files: only these files'; --edges: the cosines that part the
searches), the searches each model answers first: a good line first by the grades (eval-real, eval-v1, judge/,
judge/k/), the correct line first in crfh1672. Ranks files are ../../pool_rank.py's; two models are compared search by
search against twice the noise, as ../judged_measure.py compares them.
words: the judged searches by how many of the search's words the best line graded good holds (all of them: a search
the words find; none: a search only the meaning finds), and each model's first good line there. A word is compared
without points and accents, and without one particle letter before it. --db: the library, for the lines' text.
fresh: the searches users graded that no model has learnt from, as a pool spec for ../../pool_rank.py, each with its
graded lines: ../../feedback/collect.py's test (the searches of its queries.tsv whose split is eval, keys fbeval/<qid>)
and the searches for training first graded after --after (fbnew/<qid>), without a search whose words a --learnt pairs
file holds. The second part is a test only until a model learns from that download. The spec holds users' searches:
it is written under build/ and never saved (../../save_work.py).
"""
import argparse
import csv
import json
import math
import re
import statistics
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parents[2]
GOOD = 2
# The grades of each evaluation, by the first part of its searches' keys
GRADES = {"real": "eval-real/grades.tsv", "v1": "eval-v1/grades.tsv", "j": "judge/grades.tsv",
          "judged": "judge/k/grades.tsv"}


# A search worded as a question: its first word
QUESTION = re.compile(r"^(מה|מהו|מהי|מהם|מדוע|למה|האם|איך|כיצד|מתי|היכן|איפה|מי|כמה|איזה|איזו|באיזה|מנין|מניין|מאי)\b")


def style(args) -> None:
    groups = {}
    for path in args.train or []:
        groups[path.name] = sorted({json.loads(line)["anchor"] for line in path.open(encoding="utf-8")})
    for spec in args.spec or []:
        for s in json.loads(spec.read_text("utf-8"))["searches"]:
            groups.setdefault(s["key"].split("/")[0], []).append(s["query"])
    print("queries\tmedian words\tthree or fewer\tfive or fewer\tquestions\tof")
    for name, queries in groups.items():
        words = [len(q.split()) for q in queries]
        n = len(queries)
        asked = sum(1 for q in queries if QUESTION.match(q.strip()) or q.strip().endswith("?"))
        print(f"{n}\t{statistics.median(words):g}\t{100 * sum(1 for w in words if w <= 3) / n:.0f}%\t"
              f"{100 * sum(1 for w in words if w <= 5) / n:.0f}%\t{100 * asked / n:.0f}%\t{name}")


MARKS = re.compile(r"[֑-ׇ]")
PARTICLES = "והבלמכש"


def words_of(text: str) -> list[str]:
    return re.findall(r"[א-ת]+", MARKS.sub("", re.sub(r"<[^>]+>", " ", text or "")).replace("־", " "))


def bare(word: str) -> str:
    return word[1:] if len(word) > 3 and word[0] in PARTICLES else word


def words(args) -> None:
    import sqlite3

    queries = {s["key"]: s["query"] for spec in args.spec for s in json.loads(spec.read_text("utf-8"))["searches"]}
    models = {}
    for spec in args.ranks:
        name, _, path = spec.partition("=")
        for part in path.split("+"):
            models.setdefault(name, {}).update(json.loads(Path(part).read_text("utf-8")))
    con = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
    parts = ["all the words", "half or more", "less than half", "none"]
    together = defaultdict(list)

    def table(name, rows):
        print(f"{name}: {sum(len(v) for v in rows.values())} searches")
        for part, label in enumerate(parts):
            sub = rows[part]
            if not sub:
                continue
            line = f"  the best good line holds {label}: {len(sub)} searches | first good: " + ", ".join(
                f"{n} {sum(r[n] for r in sub)} ({100 * sum(r[n] for r in sub) / len(sub):.0f}%)" for n in models)
            if len(models) == 2:
                a, b = models
                x = sum(1 for r in sub if r[a] and not r[b])
                y = sum(1 for r in sub if r[b] and not r[a])
                line += f" | only {a} {x}, only {b} {y}, bar {2 * math.sqrt(x + y):.1f}"
            print(line)

    for prefix, path in GRADES.items():
        graded = defaultdict(dict)
        for r in csv.DictReader((HERE / path).open(encoding="utf-8"), delimiter="\t"):
            graded[r["qid"]][int(r["lineId"])] = int(r["grade"])
        rows = defaultdict(list)
        for qid, lines in graded.items():
            key = f"{prefix}/{qid}"
            asked = [w for w in words_of(queries.get(key, "")) if len(w) > 1]
            good = [line for line, grade in lines.items() if grade >= GOOD]
            if not asked or not good or any(key not in ranks for ranks in models.values()):
                continue
            best = 0.0
            for (content,) in con.execute(f"SELECT content FROM line WHERE id IN ({','.join('?' * len(good))})", good):
                held = set(words_of(content))
                stems = {bare(w) for w in held}
                best = max(best, sum(1 for w in asked if w in held or bare(w) in stems) / len(asked))
            part = 0 if best >= 0.999 else 1 if best >= 0.5 else 2 if best > 0 else 3
            first = {}
            for name, ranks in models.items():
                order = [lines[i] for i in ranks[key]["ids"] if i in lines]
                first[name] = bool(order) and order[0] >= GOOD
            rows[part].append(first)
            together[part].append(first)
        if rows:
            table(prefix, rows)
    table("all", together)


def fresh(args) -> None:
    graded = defaultdict(list)
    for r in csv.DictReader((args.feedback / "grades.tsv").open(encoding="utf-8"), delimiter="\t"):
        graded[r["qid"]].append(int(r["lineId"]))
    learnt = {json.loads(line)["anchor"] for path in args.learnt for line in path.open(encoding="utf-8")}
    searches, count = [], defaultdict(int)
    for r in csv.DictReader((args.feedback / "queries.tsv").open(encoding="utf-8"), delimiter="\t", quoting=csv.QUOTE_NONE):
        day = datetime.fromtimestamp(int(r["gradedAt"]) / 1000, timezone.utc).date().isoformat()
        group = "fbeval" if r["split"] == "eval" else "fbnew" if day > args.after else None
        if group is None or r["query"] in learnt:
            continue
        searches.append({"key": f"{group}/{r['qid']}", "query": r["query"], "candidates": sorted(set(graded[r["qid"]]))})
        count[group] += 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"searches": searches}, ensure_ascii=False), "utf-8")
    print(f"{count['fbeval']} searches of the feedback's test, {count['fbnew']} for training graded after {args.after} "
          f"-> {args.out}")


def vectors(args) -> None:
    import sys

    import numpy as np
    import torch
    sys.path[:0] = [str(HERE)]
    import pool_rank
    from pardes_semantic import model as m

    torch.set_num_threads(4)
    loaded = m.load("cpu", torch.float32, args.model)
    searches = {}
    for spec in args.spec:
        for s in json.loads(spec.read_text("utf-8"))["searches"]:
            searches.setdefault(s["key"], s["query"])
    keys = sorted(searches)
    q = pool_rank.embed_queries(loaded, [m.QUERY_PREFIX + searches[k] for k in keys])
    print(f"{len(keys)} searches embedded", flush=True)
    cover = {k: {} for k in keys}
    for path in args.train:
        anchors = sorted({json.loads(line)["anchor"] for line in path.open(encoding="utf-8")})
        # Sorted by length, so that a batch pads little
        anchors.sort(key=len)
        t = pool_rank.embed_queries(loaded, [m.QUERY_PREFIX + a for a in anchors])
        best = (q @ t.T).max(axis=1)
        for k, c in zip(keys, best):
            cover[k][path.stem] = round(float(c), 4)
        print(f"{path.stem}: {len(anchors)} queries; the searches' nearest: median {float(np.median(best)):.3f}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(cover), "utf-8")


def outcomes(ranks: dict) -> dict[str, bool]:
    """{search key: whether the model's first line answers it}, for every search an evaluation can score."""
    out = {}
    for prefix, path in GRADES.items():
        graded = defaultdict(dict)
        for r in csv.DictReader((HERE / path).open(encoding="utf-8"), delimiter="\t"):
            graded[r["qid"]][int(r["lineId"])] = int(r["grade"])
        for qid, lines in graded.items():
            r = ranks.get(f"{prefix}/{qid}")
            order = [lines[i] for i in r["ids"] if i in lines] if r else []
            if order:
                out[f"{prefix}/{qid}"] = order[0] >= GOOD
    for q in csv.DictReader((HERE / "eval-crfh" / "lines.tsv").open(encoding="utf-8"), delimiter="\t"):
        r = ranks.get(f"crfh/{q['id']}")
        if r:
            out[f"crfh/{q['id']}"] = bool(r["ids"]) and r["ids"][0] == int(q["correct_line"])
    return out


def report(args) -> None:
    cover = json.loads(args.cover.read_text("utf-8"))
    edges = [float(e) for e in args.edges.split(",")]
    files = args.files.split(",") if args.files else None

    def nearest(key):
        of = cover.get(key) or {}
        return max((c for f, c in of.items() if files is None or f in files), default=None)

    def part(c):
        return sum(1 for e in edges if c >= e)

    labels = [f"under {edges[0]:g}"] + [f"{a:g} to {b:g}" for a, b in zip(edges, edges[1:])] + [f"{edges[-1]:g} and over"]
    models = {}
    for spec in args.ranks:
        name, _, path = spec.partition("=")
        for p in path.split("+"):   # one model's ranks over several specs
            models.setdefault(name, {}).update(outcomes(json.loads(Path(p).read_text("utf-8"))))
    names = list(models)
    common = set.intersection(*(set(of) for of in models.values()))
    common = {k for k in common if nearest(k) is not None}
    evaluations = sorted({k.split("/")[0] for k in common})
    for group in evaluations + ["all but crfh", "all"]:
        keys = [k for k in common if group == "all" or (group == "all but crfh" and not k.startswith("crfh/"))
                or k.split("/")[0] == group]
        if not keys:
            continue
        print(f"{group}: {len(keys)} searches")
        for i, label in enumerate(labels):
            sub = [k for k in keys if part(nearest(k)) == i]
            if not sub:
                continue
            line = f"  nearest training query {label}: {len(sub)} searches | first good: " + ", ".join(
                f"{n} {sum(models[n][k] for k in sub)} ({100 * sum(models[n][k] for k in sub) / len(sub):.0f}%)" for n in names)
            if len(names) == 2:
                a, b = names
                x = sum(1 for k in sub if models[a][k] and not models[b][k])
                y = sum(1 for k in sub if models[b][k] and not models[a][k])
                line += f" | only {a} {x}, only {b} {y}, bar {2 * math.sqrt(x + y):.1f}"
            print(line)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    w = sub.add_parser("words")
    w.add_argument("--db", type=Path, required=True)
    w.add_argument("--spec", type=Path, action="append", required=True, help="the pool specs that hold the searches")
    w.add_argument("--ranks", action="append", required=True, help="<name>=<ranks.json>[+<ranks.json>]; repeatable")
    f = sub.add_parser("fresh")
    f.add_argument("--feedback", type=Path, required=True, help="feedback/collect.py's folder: queries.tsv, grades.tsv")
    f.add_argument("--after", required=True, help="YYYY-MM-DD: the training searches first graded after that day (UTC)")
    f.add_argument("--learnt", type=Path, action="append", default=[], help="a pairs file models learnt; repeatable")
    f.add_argument("--out", type=Path, required=True)
    t = sub.add_parser("style")
    t.add_argument("--train", type=Path, action="append", help="a pairs file: its anchors; repeatable")
    t.add_argument("--spec", type=Path, action="append", help="a pool spec: its searches, by evaluation; repeatable")
    v = sub.add_parser("vectors")
    v.add_argument("--model", required=True, help="a sentence-transformers directory (train_model.py's)")
    v.add_argument("--train", type=Path, action="append", required=True, help="a pairs file: its anchors; repeatable")
    v.add_argument("--spec", type=Path, action="append", required=True, help="a pool spec: its searches; repeatable")
    v.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("report")
    r.add_argument("--cover", type=Path, required=True)
    r.add_argument("--ranks", action="append", required=True, help="<name>=<ranks.json>[+<ranks.json>]; repeatable")
    r.add_argument("--files", help="comma separated: only these training files' queries (their names without .jsonl)")
    r.add_argument("--edges", default="0.75,0.85", help="the cosines that part the searches")
    args = ap.parse_args()
    {"fresh": fresh, "style": style, "vectors": vectors, "report": report, "words": words}[args.mode](args)


if __name__ == "__main__":
    main()
