"""The lines a judge grades for each search (README.md, the draw of 2026-11-29): the app's page, a harness run's first
lines (make_batches.py's), and each model's first lines among the search's candidates, from pool_rank.py's ranks of
the pool spec of the same searches. Every model measured then has its own first lines judged, not only those the page
of one model chose (the bias of the 451 judged searches, ../eval-pool/results-berel.md).

    python judge/pool_lines.py build/judge2/run.jsonl --ranks tune14=ranks-a.json --ranks fusion=ranks-b.json \
        --prefix k --out build/judge2/lines.tsv [--top 3] [--page 6]

The ranks name a search as the pool spec does (judged/k-0001, the search numbered 1 in the run). Writes a tsv for
make_batches.py --lines: search (the run's number), lineId, from (page, or the models whose first lines hold it).
Each search's lines in a shuffled order (by its number), so that a judge reads no model's order and no page's first.
"""

import argparse
import json
import random
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path, help="eval-100/harness/Eval.kt's output for pick_searches.py's queries.tsv")
    ap.add_argument("--ranks", action="append", default=[], help="<name>=<ranks.json>; repeatable")
    ap.add_argument("--prefix", default="j", help="the ids' letter of the draw (pick_searches.py --prefix)")
    ap.add_argument("--top", type=int, default=3, help="each model's first lines")
    ap.add_argument("--page", type=int, default=6, help="the page's first lines")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    models = {}
    for spec in args.ranks:
        name, _, path = spec.partition("=")
        models[name] = json.loads(Path(path).read_text("utf-8"))
    rows, extra = [], 0
    for line in args.run.open(encoding="utf-8"):
        search = json.loads(line)
        number = int(search["id"])
        lines = {}
        for hit in search["hybrid"][:args.page]:
            lines.setdefault(hit["lineId"], []).append("page")
        for name, ranks in models.items():
            for line_id in ranks.get(f"judged/{args.prefix}-{number:04d}", {}).get("ids", [])[:args.top]:
                lines.setdefault(line_id, []).append(name)
        extra += sum(1 for sources in lines.values() if "page" not in sources)
        shown = sorted(lines)
        random.Random(number).shuffle(shown)
        rows += [(number, line_id, "+".join(lines[line_id])) for line_id in shown]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        f.write("search\tlineId\tfrom\n")
        for number, line_id, sources in rows:
            f.write(f"{number}\t{line_id}\t{sources}\n")
    searches = len({number for number, _, _ in rows})
    print(f"{len(rows)} lines of {searches} searches, {extra} of them beside the page -> {args.out}")


if __name__ == "__main__":
    main()
