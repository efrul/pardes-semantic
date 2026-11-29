"""Feedback mode's grades as data for the semantic search: an evaluation of the searches graded, training pairs with
hard negatives, and what the grades say. README.md. The grades come from a user's user_settings.db (the app's
search_feedback table), or from the packages users send (Settings › ניהול נתונים › שליחת משוב, pardes-feedback-*.json
files, or folders of them), or both:

    python collect.py --settings user_settings.db --db seforim.db --out build/feedback [--eval-share 0.2]
    python collect.py --packages inbox/ --db seforim.db --out build/feedback
    python collect.py --packages pardes-feedback-2026-11-07.json --db seforim.db --out build/feedback   # the admin page's download
    python collect.py --packages pardes-feedback-2026-11-19.json --db seforim.db --out build/feedback --eval-until 2026-11-07
    python collect.py --packages inbox/ --db seforim.db --out build/feedback --one-sender   # as the site's download

A package holds what was new since its sender's previous one; a line graded again keeps its newest grade, each sender's
own (the senders' searches stay apart, and a query is on the same side of the evaluation for all of them). A grade or a
search two senders sent alike counts once: one user database, synced to two computers, is sent under two sender ids.
The site's download names no sender (feedback-service's app.js leaves them out), so its packages are all one sender's,
HIDDEN: a line two users graded in the same search keeps the newer grade. --one-sender reads every package so, the
inbox's too: the searches' ids are then the download's, as those of the pool's feedback searches (eval-pool's pool.json
of 2026-11-23), which the inbox's own ids (its senders') do not find.

The searches are the users' and the lines' text the library's, so everything is written outside the repository:
- queries.tsv: qid, query, its scope (categoryId, bookId, tocId, extended), the model it ran with, when it was graded,
  its sender (the first letters of the package's sender id, "local" for --settings), and the app it was graded in when
  not Pardes (source). Another app's result has none of the library's ids: it is placed by its book and reference
  (place_results), and left out when they name no line of this library, or more than one;
- grades.tsv: qid, lineId, grade (3 exactly this, 2 relevant, 0 not relevant), rank (the result's place, from 0);
- searches.json: each search with its graded lines as candidates (../eval-passages/rank.py, and its judged.py's way of
  scoring), the searches of the evaluation only (--eval-share of them, picked by their key, so a search stays where it
  is from one collection to the next; and with --eval-until every search first graded by that day, UTC, as run 3
  measured the searches of 2026-11-07's download);
- pairs.jsonl: the other searches, in train_model.py's format: the query as anchor, each line graded 2 or 3 as a
  positive, the lines graded 0 in the same search as "negatives" (train-v2/build_pairs.py --negatives' shape). A search
  whose words are those of a search of the evaluation (in another scope: the key differs, the query does not) is left
  out, and so is a search that is an evaluation's query, or a line an evaluation holds out, as build_chavruta_pairs.py
  leaves them out: the benchmark's books and Rambam halachot, crfh1672's tractates and a copy of their lines, the lines the
  evaluations judge or target and their neighbors, the dev questions' targets and theirs, a quote's source.
- history.tsv: the searches made, of the packages that hold them (their senders chose to send them) and of --settings:
  sender, query, scope, how many times, when last, and for a search made in another app (the app sends Zayit's and
  Otzaria's too, when its user says so) which app, where it searched as that app says it, and its own title for it;
- daf/<Tractate>.json: the daf view's line review of the packages, in its own format (the app's pardes-daf/feedback/,
  pardes-rashi-ocr's feedback.py reads it), one file a tractate, each line's newest mark of any sender. A review whose
  tractate is not a plain name, as the app names its layouts (BavaBatra), is left out: it would name a file elsewhere.
And prints what the grades say: how often the first result was good, by the query's length, and how long the lines
graded 0 are against the good ones (the semantic side's liking for very short lines).
"""

import argparse
import csv
import hashlib
import json
import re
import sqlite3
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "train-v2"))
from build_pairs import DEV_BATCHES, EVAL_QUERIES, letters, read_tsv  # noqa: E402
from build_train_pairs import MAX_PASSAGE_WORDS, benchmark_held  # noqa: E402
from pardes_semantic.clean import clean  # noqa: E402
from sample_targets import held_book_texts, held_out, neighbors, outside_set_books  # noqa: E402

GOOD = 2
SHORT_LINE_WORDS = 8  # Pardes's docs/SEARCH_ORDER_ISSUES.md, 1: the short lines the semantic side brings first
SHORT_QUERY_WORDS = 3
COLUMNS = ("searchKey", "query", "lineId", "bookId", "grade", "rank", "searchCategoryId", "searchBookId", "searchTocId",
           "searchExtended", "model", "gradedAt")


LOCAL = "local"  # the sender of --settings' grades
HIDDEN = "hidden"  # the sender of the site's download, which names none (feedback-service's app.js)
TRACTATE = re.compile(r"[A-Za-z]+")  # a tractate as the app names its layout file; a package's goes into a file name
HISTORY = ("query", "categoryId", "bookId", "tocId", "extended", "count", "lastAt")
# A search made in another app: which (zayit, otzaria), where it searched as that app says it, and its title for it
ELSEWHERE = ("source", "scope", "ref")


def read_feedback(settings: Path) -> tuple[list[dict], list[dict]]:
    """The grades and the searches of a user_settings.db, as a package holds them, from the LOCAL sender."""
    con = sqlite3.connect(f"file:{settings}?mode=ro", uri=True)
    if not con.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'search_feedback'").fetchone():
        sys.exit(f"{settings}: no search_feedback table, so no feedback yet (Settings › ניהול נתונים, feedback mode)")
    grades = [{**dict(zip(COLUMNS, row)), "sender": LOCAL} for row in
              con.execute(f"SELECT {', '.join(COLUMNS)} FROM search_feedback ORDER BY gradedAt")]
    if not con.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'visit_history'").fetchone():
        return grades, []
    history = [{**dict(zip(HISTORY, row)), "sender": LOCAL} for row in con.execute(
        "SELECT searchQuery, searchCategoryId, searchBookId, searchTocId, searchExtended, visitCount, visitedAt "
        "FROM visit_history WHERE kind = 'search' AND trim(coalesce(searchQuery, '')) != '' ORDER BY visitedAt")]
    return grades, history


def package_files(paths: list[Path]) -> list[Path]:
    files = []
    for path in paths:
        files += sorted(path.glob("pardes-feedback-*.json")) if path.is_dir() else [path]
    return files


def packages_of(file: Path) -> list[dict]:
    """The packages in [file]: one package as the app sends it, or many as the service gives them to the maintainer (the
    admin page's download, pardes-feedback-<date>.json, and GET /v1/packages?bodies=1: {"packages": [{"sender",
    "receivedAt", "package"}], "deletions": [{"sender", "deletedAt"}]}), without those a sender had deleted, as fetch.py
    leaves them out of the inbox. The site's download names no sender, in a package or a deletion: its packages are
    HIDDEN's, and a deleted sender's are not in it (the service deleted them)."""
    data = json.loads(file.read_text("utf-8"))
    if not (isinstance(data, dict) and isinstance(data.get("packages"), list)):
        return [data]
    deleted = {}
    for d in data.get("deletions") or []:
        if d.get("sender"):
            deleted[d["sender"]] = max(deleted.get(d["sender"], 0), d["deletedAt"])
    return [p["package"] if p["package"].get("sender") else {**p["package"], "sender": HIDDEN} for p in data["packages"]
            if isinstance(p.get("package"), dict) and p.get("receivedAt", 0) > deleted.get(p.get("sender"), -1)]


def once(rows: list[dict], fields: tuple[str, ...]) -> list[dict]:
    """[rows] without the copies another sender sent of the same row: the user database is synced between computers
    (Google Drive), and each computer sends it under its own sender id, so the same grades came twice."""
    seen, kept = set(), []
    for row in rows:
        key = tuple(row.get(f) for f in fields)
        if key not in seen:
            seen.add(key)
            kept.append(row)
    return kept


def read_packages(paths: list[Path], one_sender: bool = False) -> tuple[list[dict], list[dict], list[tuple[str, dict]],
                                                                       Counter]:
    """The grades, the searches and the daf reviews of the packages in [paths], each with its sender (HIDDEN for all
    with [one_sender], as the site's download), and how many packages each sender sent."""
    grades, history, daf, senders = [], [], [], Counter()
    for file in package_files(paths):
        try:
            packages = packages_of(file)
        except (OSError, ValueError, KeyError, TypeError) as e:
            print(f"{file}: not read ({e})", file=sys.stderr)
            continue
        for package in packages:
            if not isinstance(package, dict) or package.get("app") != "Pardes" or package.get("format") != 1 \
                    or not package.get("sender"):
                print(f"{file}: not a feedback package of Pardes (format 1)", file=sys.stderr)
                continue
            senders[package["sender"]] += 1
            sender = HIDDEN if one_sender else package["sender"]
            for g in package.get("grades", []):
                grades.append({"searchKey": g["search"], "query": g["query"], "lineId": g["lineId"],
                               "bookId": g["bookId"], "grade": g["grade"], "rank": g["rank"],
                               "searchCategoryId": g.get("categoryId"), "searchBookId": g.get("scopeBookId"),
                               "searchTocId": g.get("tocId"), "searchExtended": int(bool(g.get("extended"))),
                               "model": g.get("model"), "gradedAt": g["gradedAt"], "sender": sender,
                               "source": g.get("source"), "bookTitle": g.get("bookTitle"), "heRef": g.get("heRef")})
            history += [{**{k: h.get(k) for k in HISTORY + ELSEWHERE}, "sender": sender}
                        for h in package.get("searches", [])]
            daf += [(sender, review) for review in package.get("daf", [])]
    # Another app's grade has no line id of the library (0), and its search no id of a category: what tells two of them
    # apart is the app, and the book and reference graded
    grades = once(grades, ("searchKey", "lineId", "grade", "gradedAt", "source", "bookTitle", "heRef"))
    history = once(history, HISTORY + ELSEWHERE)
    return grades, history, daf, senders


def place_results(con: sqlite3.Connection, grades: list[dict]) -> tuple[list[dict], int]:
    """The grades with every result of another app placed in the library: such a result carries none of the library's
    ids (lineId 0), only its book's title and its reference as that app says them. One whose title and reference name
    one line of this library takes that line's ids; the others are left out, and counted."""
    placed, left_out = [], 0
    for g in grades:
        if g["lineId"]:
            placed.append(g)
            continue
        lines = con.execute(
            "SELECT id, bookId FROM line WHERE heRef = ? AND bookId IN (SELECT id FROM book WHERE title = ?) LIMIT 2",
            (g.get("heRef"), g.get("bookTitle"))).fetchall() if g.get("heRef") and g.get("bookTitle") else []
        if len(lines) == 1:
            placed.append({**g, "lineId": lines[0][0], "bookId": lines[0][1]})
        else:
            left_out += 1
    return placed, left_out


def newest(rows: list[dict], key, time: str) -> list[dict]:
    """Of the rows with the same [key], the one of the newest [time]: a package sends again what changed."""
    kept = {}
    for row in rows:
        k = key(row)
        if k not in kept or row[time] >= kept[k][time]:
            kept[k] = row
    return sorted(kept.values(), key=lambda r: r[time])


def sender_of(sender: str) -> str:
    return sender if sender in (LOCAL, HIDDEN) else sender[:8]


def qid_of(key: str, sender: str = LOCAL) -> str:
    """The search's id: its key's, a sender's own but for --settings' (the ids of the collections before packages)."""
    return "fb-" + hashlib.sha1((key if sender == LOCAL else f"{sender}|{key}").encode("utf-8")).hexdigest()[:10]


def in_evaluation(key: str, share: float) -> bool:
    """Whether the search [key] is one of the evaluation's, by its key alone: the same answer at every collection."""
    return int(hashlib.sha1(("eval:" + key).encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF < share


def graded_by(at: int, day: str) -> bool:
    """Whether a grade given at [at] (milliseconds, as the app saves gradedAt) was given on [day] (YYYY-MM-DD, UTC) or
    before."""
    return datetime.fromtimestamp(at / 1000, timezone.utc).date().isoformat() <= day


class HeldOut:
    """What the evaluations hold out of training (build_chavruta_pairs.py's checks), for any line."""

    def __init__(self, con: sqlite3.Connection):
        self.con = con
        self.books, self.lines = benchmark_held(con)
        self.books |= outside_set_books(con)
        self.texts = held_book_texts(con, self.books)
        judged, self.patterns, quotes = held_out(con)
        self.linked, self.near = neighbors(con, judged)
        dev = {int(q["target_line"]) for q in read_tsv(ROOT / "train-v2" / "questions.tsv") if q["batch"] in DEV_BATCHES}
        self.dev_linked, self.dev_near = neighbors(con, dev)
        self.quotes = [q for q in quotes if q]
        self.queries = {letters(r["query"]) for path in EVAL_QUERIES for r in read_tsv(path)}

    def query(self, query: str) -> bool:
        return letters(query) in self.queries

    def line(self, line_id: int, row) -> bool:
        book, index, ref, content = row
        if (line_id in self.lines or book in self.books or line_id in self.linked or (book, index) in self.near
                or line_id in self.dev_linked or (book, index) in self.dev_near):
            return True
        if ref and any(p.search(ref) for p in self.patterns):
            return True
        plain = " ".join(re.sub(r"[^א-ת ]", " ", re.sub(r"[֑-ׇ]", "", content.replace("־", " "))).split())
        return any(q in plain for q in self.quotes) or clean(content) in self.texts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--settings", type=Path, help="the app's user_settings.db")
    ap.add_argument("--packages", type=Path, nargs="+", default=[],
                    help="feedback packages users sent (pardes-feedback-*.json), or folders of them")
    ap.add_argument("--db", type=Path, required=True, help="seforim.db of the library the searches ran on")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--eval-share", type=float, default=0.2, help="the share of searches kept for the evaluation")
    ap.add_argument("--eval-until", help="YYYY-MM-DD: every search first graded by that day (UTC) in the evaluation too, "
                                         "whole: 2026-11-07 keeps run 3's feedback searches out of training")
    ap.add_argument("--one-sender", action="store_true",
                    help="every package one sender's (HIDDEN), as the site's download: the searches' ids of the pool's "
                         "feedback searches")
    args = ap.parse_args()
    if not args.settings and not args.packages:
        ap.error("--settings, --packages or both")
    rows, history = read_feedback(args.settings) if args.settings else ([], [])
    grades, sent, daf, senders = read_packages(args.packages, args.one_sender)
    if args.packages:
        print(f"{sum(senders.values())} packages from {len(senders)} senders")
    con = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
    grades, unplaced = place_results(con, grades)
    if unplaced:
        print(f"{unplaced} grades of other apps left out: their book and reference name no one line of this library")
    rows = newest(rows + grades, key=lambda r: (r["sender"], r["searchKey"], r["lineId"]), time="gradedAt")
    # A search made in each app, and in each of its scopes, counts apart
    history = newest(history + sent, time="lastAt",
                     key=lambda h: (h["sender"],) + tuple(h[k] for k in HISTORY[:5]) + tuple(h.get(k) for k in ELSEWHERE))
    args.out.mkdir(parents=True, exist_ok=True)
    write_history(history, args.out)
    write_daf(daf, args.out)
    if not rows:
        sys.exit("No grades yet.")
    searches = {}
    for r in rows:
        s = searches.setdefault((r["sender"], r["searchKey"]), {
            **{k: r[k] for k in COLUMNS if k not in ("lineId", "bookId", "grade", "rank")}, "sender": r["sender"],
            "source": r.get("source"), "lines": {}, "firstAt": r["gradedAt"]})
        s["lines"][r["lineId"]] = (r["grade"], r["rank"])
        s["gradedAt"] = max(s["gradedAt"], r["gradedAt"])
        s["firstAt"] = min(s["firstAt"], r["gradedAt"])
    # By the key alone (a query is on the same side for every sender), or by the day it was first graded
    evaluated = {k for k, s in searches.items() if in_evaluation(k[1], args.eval_share)
                 or (args.eval_until and graded_by(s["firstAt"], args.eval_until))}
    # The same words in another scope are another key: kept out of training too
    evaluated_queries = {letters(searches[k]["query"]) for k in evaluated}
    lines = {}
    ids = sorted({line for s in searches.values() for line in s["lines"]})
    for i in range(0, len(ids), 900):
        chunk = ids[i:i + 900]
        for lid, book, index, ref, content in con.execute(
                f"SELECT id, bookId, lineIndex, heRef, content FROM line WHERE id IN ({','.join('?' * len(chunk))})",
                chunk):
            lines[lid] = (book, index, ref, content or "")
    held = HeldOut(con)

    spec, pairs = [], []
    dropped = Counter()
    with (args.out / "queries.tsv").open("w", encoding="utf-8", newline="") as qf, \
            (args.out / "grades.tsv").open("w", encoding="utf-8", newline="") as gf:
        qw, gw = csv.writer(qf, delimiter="\t"), csv.writer(gf, delimiter="\t")
        qw.writerow(["qid", "query", "categoryId", "bookId", "tocId", "extended", "model", "gradedAt", "split",
                     "sender", "source"])
        gw.writerow(["qid", "lineId", "grade", "rank"])
        for (sender, key), s in sorted(searches.items(), key=lambda kv: kv[1]["gradedAt"]):
            qid = qid_of(key, sender)
            evaluation = (sender, key) in evaluated
            qw.writerow([qid, s["query"], s["searchCategoryId"] or "", s["searchBookId"] or "", s["searchTocId"] or "",
                         int(bool(s["searchExtended"])), s["model"] or "", s["gradedAt"],
                         "eval" if evaluation else "train", sender_of(sender), s["source"] or ""])
            for lid, (grade, rank) in sorted(s["lines"].items(), key=lambda kv: kv[1][1]):
                gw.writerow([qid, lid, grade, rank])
            if evaluation:
                spec.append({"key": f"feedback/{qid}", "query": s["query"], "candidates": sorted(s["lines"])})
                continue
            if held.query(s["query"]):
                dropped["an evaluation's query"] += 1
                continue
            if letters(s["query"]) in evaluated_queries:
                dropped["the words of a search of the evaluation"] += 1
                continue

            def usable(lid):
                if lid not in lines:
                    dropped["a line not in this library"] += 1
                    return False
                if held.line(lid, lines[lid]):
                    dropped["a line an evaluation holds out"] += 1
                    return False
                return True

            good = [lid for lid, (g, _) in s["lines"].items() if g >= GOOD and usable(lid)]
            bad = [lid for lid, (g, _) in s["lines"].items() if g < GOOD and usable(lid)]

            def passage(lid):
                return " ".join(clean(lines[lid][3]).split()[:MAX_PASSAGE_WORDS])

            for lid in good:
                pairs.append({"anchor": s["query"], "positive": passage(lid), "type": f"feedback-{s['lines'][lid][0]}",
                              "negatives": [passage(b) for b in bad]})
    (args.out / "searches.json").write_text(json.dumps({"searches": spec}, ensure_ascii=False) + "\n", "utf-8")
    with (args.out / "pairs.jsonl").open("w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    report(searches, lines)
    print(f"\n{len(spec)} searches for the evaluation -> {args.out / 'searches.json'}; {len(pairs)} training pairs, "
          f"{sum(len(p['negatives']) for p in pairs)} negatives -> {args.out / 'pairs.jsonl'}"
          + (f"; left out: {dict(dropped)}" if dropped else ""))


def write_history(history: list[dict], out: Path) -> None:
    """The searches made, and how many of them are short: the semantic side is weakest there (SEARCH_ORDER_ISSUES 1)."""
    if not history:
        return
    with (out / "history.tsv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["sender"] + list(HISTORY + ELSEWHERE))
        for h in history:
            w.writerow([sender_of(h["sender"])]
                       + ["" if h.get(k) is None else int(h[k]) if k == "extended" else h[k] for k in HISTORY + ELSEWHERE])
    queries = Counter(" ".join(h["query"].split()) for h in history)
    short = sum(1 for q in queries if len(q.split()) <= SHORT_QUERY_WORDS)
    print(f"{len(history)} searches made, {len(queries)} queries, {short} ({short / len(queries):.0%}) of up to "
          f"{SHORT_QUERY_WORDS} words -> {out / 'history.tsv'}")


def marked_at(at: str) -> datetime:
    """A mark's time (Instant.toString: Z, and up to nine digits of a second, which Python reads up to six of)."""
    return datetime.fromisoformat(re.sub(r"(\.\d{6})\d+", r"\1", at.replace("Z", "+00:00")))


def said(mark: dict) -> tuple:
    """What a daf mark says of its line: right or wrong, how many words its start moves, and what is wrong with it
    (how it is set on the page, its words: the app's two reasons, since 2026-11-10)."""
    return mark.get("ok"), mark.get("cut", 0), bool(mark.get("layout")), bool(mark.get("words"))


def write_daf(daf: list[tuple[str, dict]], out: Path) -> None:
    """The packages' daf reviews, one file a tractate in the app's format, each line's newest mark of any sender; and
    how many lines were marked by more than one sender, and how many of those differently."""
    if not daf:
        return
    tractates, marks = {}, defaultdict(dict)
    refused = 0
    for sender, review in daf:
        if not TRACTATE.fullmatch(str(review.get("tractate", ""))):
            refused += 1
            continue
        tractates.setdefault(review["tractate"], review)
        for m in review.get("marks", []):
            line = (review["tractate"], m["amud"], m["c"], m["i"], m["t"])
            marks[line][sender] = max(marks[line].get(sender, m), m, key=lambda x: marked_at(x["at"]))
    folder = out / "daf"
    folder.mkdir(exist_ok=True)
    by_tractate = defaultdict(list)
    shared = differ = 0
    for line, of in marks.items():
        newest_mark = max(of.values(), key=lambda x: marked_at(x["at"]))
        by_tractate[line[0]].append(newest_mark)
        if len(of) > 1:
            shared += 1
            differ += len({said(m) for m in of.values()}) > 1
    for tractate, kept in sorted(by_tractate.items()):
        review = tractates[tractate]
        kept.sort(key=lambda m: (m["amud"], m["c"], m["i"]))
        (folder / f"{tractate}.json").write_text(json.dumps(
            {"format": 1, "tractate": tractate, "tractateHe": review.get("tractateHe", tractate),
             "library": review.get("library"), "marks": kept}, ensure_ascii=False, indent=2) + "\n", "utf-8")
    print(f"{len(marks)} daf lines marked in {len(by_tractate)} tractates -> {folder}"
          + (f"; {shared} lines marked by more than one sender, {differ} of them differently" if shared else "")
          + (f"; {refused} reviews left out, their tractate not a plain name" if refused else ""))


def report(searches: dict, lines: dict) -> None:
    grades = [g for s in searches.values() for g, _ in s["lines"].values()]
    print(f"{len(searches)} searches graded, {len(grades)} grades: " +
          ", ".join(f"{n} × {g}" for g, n in sorted(Counter(grades).items(), reverse=True)))
    graders = Counter(sender_of(s["sender"]) for s in searches.values())
    if len(graders) > 1 or LOCAL not in graders:
        print("senders: " + ", ".join(f"{s} ({n})" for s, n in graders.most_common()))
    models = Counter(s["model"] or "no model" for s in searches.values())
    print("models: " + ", ".join(f"{m} ({n})" for m, n in models.most_common()))

    # The first result graded: good or not, by the query's length
    by_length = defaultdict(lambda: [0, 0])
    for s in searches.values():
        first = [g for g, rank in s["lines"].values() if rank == 0]
        if first:
            kind = "short" if len(s["query"].split()) <= SHORT_QUERY_WORDS else "long"
            by_length[kind][0] += 1
            by_length[kind][1] += first[0] >= GOOD
    for kind, (n, good) in sorted(by_length.items()):
        print(f"queries of {'up to' if kind == 'short' else 'more than'} {SHORT_QUERY_WORDS} words, first result graded: "
              f"{n}, good {good} ({good / n:.0%})")

    # How long the lines graded 0 are, against the good ones
    words = defaultdict(list)
    for s in searches.values():
        for lid, (g, _) in s["lines"].items():
            if lid in lines:
                words["good" if g >= GOOD else "not relevant"].append(len(clean(lines[lid][3]).split()))
    for kind, ws in words.items():
        short = sum(1 for w in ws if w <= SHORT_LINE_WORDS)
        print(f"lines graded {kind}: {len(ws)}, median {statistics.median(ws)} words, "
              f"{short} ({short / len(ws):.0%}) of {SHORT_LINE_WORDS} words or fewer")


if __name__ == "__main__":
    main()
