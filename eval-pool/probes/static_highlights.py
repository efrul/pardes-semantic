"""A probe: meaning highlights from a static table instead of the model (the public "static embeddings" method,
Model2Vec: a vector for each piece of the tokenizer's vocabulary, a text's vector the mean of its pieces'). The app
highlights the passage of a found line closest in meaning to the query (IndependentSemanticSearch.bestPassages): every
passage of the page through the model, 0.8 s a page of 25. Here a table of Dicta's vocabulary is learnt from tune14
itself, so that the mean of a passage's pieces comes as close as it can to tune14's vector of the passage, and it is
measured by how often it picks the passage tune14 picks, and how fast. Nothing of another app's model goes in.

    python eval-pool/probes/static_highlights.py passages --lines 60000 --out build/static     # passages, tune14's vectors
    python eval-pool/probes/static_highlights.py train --dir build/static                       # the table (table.npy)
    python eval-pool/probes/static_highlights.py agree --dir build/static --spec build/judge2/measure.json
    python eval-pool/probes/static_highlights.py small --dir build/static2 --out build/small --layers 2   # a small model
    python eval-pool/probes/static_highlights.py agree --dir build/static2 --spec ... --student build/small

passages: lines of the library drawn at random, cut as the app cuts them (Passages.kt, ported below), each passage
cleaned and embedded by tune14 as a document. train: the table starts as tune14's vector of each piece alone, then is
fitted on the passages (the cosine of the mean of the pieces with tune14's vector), on 95% of them, the rest kept to
measure. agree: for each search of a pool spec and each of its lines with more than one passage, the passage tune14
picks against the query's vector by tune14, and the one the table picks against the same vector; beside them the
passage holding most of the query's words, and the first. small: a small model instead of a table, tune14 cut to
--layers of its layers (its first and last, distill_model.py's cut), its pieces' embeddings and its projection kept,
taught tune14's vectors of the passages by their cosine; agree --student measures it in the table's place. Prints
numbers only.
"""
import argparse
import json
import re
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np

sys.path[:0] = ["."]

MIN_WORDS, MAX_WORDS, MAX_ENTITY = 4, 30, 10
SENTENCE_ENDS, CLAUSE_ENDS = set(".:;?!׃"), set(",،")
TUNE14 = "build/kaggle-output/tune14/tuned"


# Passages.kt, ported: a line cut after . : ; ? ! and sof pasuq, then after the commas of a long piece, then by words
# when still long; a short piece joined to the next one; ranges without the spaces around them
def _closes_entity(text, i):
    if text[i] != ";":
        return False
    j = i - 1
    while j >= 0 and i - j <= MAX_ENTITY and (text[j].isascii() and (text[j].isalnum() or text[j] == "#")):
        j -= 1
    return 0 <= j < i - 1 and text[j] == "&"


def _cut_after(text, rng, ends):
    out, start = [], rng[0]
    for i in range(rng[0], rng[1] + 1):
        if text[i] in ends and not _closes_entity(text, i):
            out.append((start, i))
            start = i + 1
    if start <= rng[1]:
        out.append((start, rng[1]))
    return out


def _words(text, rng):
    count, in_word = 0, False
    for i in range(rng[0], rng[1] + 1):
        word = text[i].isalnum()
        if word and not in_word:
            count += 1
        in_word = word or (in_word and not text[i].isspace())
    return count


def _by_words(text, rng):
    starts = [i for i in range(rng[0], rng[1] + 1)
              if not text[i].isspace() and (i == rng[0] or text[i - 1].isspace())]
    pieces = (len(starts) - MIN_WORDS + MAX_WORDS) // MAX_WORDS
    if pieces <= 1:
        return [rng]
    out = []
    for p in range(pieces):
        first = rng[0] if p == 0 else starts[p * len(starts) // pieces]
        last = rng[1] if p == pieces - 1 else starts[(p + 1) * len(starts) // pieces] - 1
        out.append((first, last))
    return out


def _join_short(text, pieces):
    out, pending = [], None
    for piece in pieces:
        current = (pending[0], piece[1]) if pending else piece
        if _words(text, current) < MIN_WORDS:
            pending = current
        else:
            out.append(current)
            pending = None
    if pending:
        if out:
            out[-1] = (out[-1][0], pending[1])
        else:
            out.append(pending)
    return out


def split(text):
    """The passages of [text] as (first, last) index ranges, as Passages.split gives them."""
    if not text:
        return []
    pieces = []
    for sentence in _cut_after(text, (0, len(text) - 1), SENTENCE_ENDS):
        if _words(text, sentence) <= MAX_WORDS:
            pieces.append(sentence)
            continue
        for clause in _cut_after(text, sentence, CLAUSE_ENDS):
            pieces += [clause] if _words(text, clause) <= MAX_WORDS else _by_words(text, clause)
    out = []
    for first, last in _join_short(text, pieces):
        while first <= last and text[first].isspace():
            first += 1
        while last >= first and text[last].isspace():
            last -= 1
        if first <= last:
            out.append((first, last))
    return out


def plain_line(content):
    """A line as a results snippet holds it: its text without tags (the app highlights the snippet's text)."""
    return " ".join(re.sub(r"<[^>]+>", " ", content or "").split())


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def embed_texts(texts, prefix, source=TUNE14):
    """A model's (tune14's) normalized vectors of [texts] (prefixed), as pool_rank.py embeds documents and queries."""
    import torch
    import pool_rank
    from pardes_semantic import model as m
    from pardes_semantic.clean import clean
    torch.set_num_threads(4)
    loaded = m.load("cpu", torch.float32, str(source))
    if prefix == "query":
        return unit(np.asarray(pool_rank.embed_queries(loaded, [m.QUERY_PREFIX + clean(t) for t in texts]), np.float32))
    vec = pool_rank.embed_docs(loaded, {i: m.DOCUMENT_PREFIX + clean(t) for i, t in enumerate(texts)}, 8192)
    return unit(np.stack([vec[i] for i in range(len(texts))]).astype(np.float32))


def tokenizer():
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(f"{TUNE14}/tokenizer.json")
    tok.no_padding()
    tok.no_truncation()
    return tok


def pieces(tok, texts):
    """The tokenizer's pieces of each cleaned text, the special ones left out."""
    from pardes_semantic.clean import clean
    special = {tok.token_to_id(t) for t in ("[CLS]", "[SEP]", "[PAD]", "<s>", "</s>", "<pad>") if tok.token_to_id(t) is not None}
    return [[i for i in e.ids if i not in special] for e in tok.encode_batch([clean(t) for t in texts], add_special_tokens=False)]


def cmd_passages(args):
    con = sqlite3.connect("file:build/library/seforim.db?mode=ro", uri=True)
    top = con.execute("SELECT MAX(id) FROM line").fetchone()[0]
    rng = np.random.default_rng(args.seed)
    texts = []
    while len(texts) < args.lines:
        ids = rng.integers(1, top + 1, size=5000).tolist()
        for (content,) in con.execute(f"SELECT content FROM line WHERE id IN ({','.join('?' * len(ids))})", ids):
            line = plain_line(content)
            if len(line.split()) >= MIN_WORDS:
                texts.append(line)
    passages = [line[a:b + 1] for line in texts[:args.lines] for a, b in split(line)]
    print(f"{args.lines} lines, {len(passages)} passages", flush=True)
    t0 = time.time()
    vectors = embed_texts(passages, "document")
    print(f"embedded by tune14 in {(time.time() - t0) / 60:.1f} min", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "passages.json").write_text(json.dumps(passages, ensure_ascii=False), "utf-8")
    np.save(args.out / "targets.npy", vectors.astype(np.float16))


def cmd_train(args):
    import torch
    torch.manual_seed(args.seed)
    tok = tokenizer()
    passages = json.loads((args.dir / "passages.json").read_text("utf-8"))
    targets = torch.from_numpy(np.load(args.dir / "targets.npy").astype(np.float32))
    ids = pieces(tok, passages)
    keep = [k for k, x in enumerate(ids) if x]
    vocab = tok.get_vocab_size()
    # The start: tune14's vector of each piece alone, as Model2Vec starts, for the pieces the passages hold
    used = sorted({i for x in ids for i in x})
    words = [tok.id_to_token(i).replace("##", "") for i in used]
    table = np.zeros((vocab, targets.shape[1]), np.float32)
    t0 = time.time()
    table[used] = embed_texts(words, "document")
    print(f"{len(used)} of {vocab} pieces started from tune14 in {(time.time() - t0) / 60:.1f} min", flush=True)
    emb = torch.nn.EmbeddingBag(vocab, targets.shape[1], mode="mean")
    with torch.no_grad():
        emb.weight.copy_(torch.from_numpy(table))
    order = np.random.default_rng(args.seed).permutation(keep)
    held = order[: len(order) // 20]
    fit = order[len(order) // 20:]

    def batch(rows):
        flat = [i for r in rows for i in ids[r]]
        offsets = np.cumsum([0] + [len(ids[r]) for r in rows[:-1]])
        return torch.tensor(flat), torch.tensor(offsets)

    def held_cosine():
        with torch.no_grad():
            cos = []
            for s in range(0, len(held), 4096):
                rows = held[s:s + 4096]
                out = emb(*batch(rows))
                cos.append(torch.nn.functional.cosine_similarity(out, targets[rows]).numpy())
        return float(np.concatenate(cos).mean())

    print(f"before fitting: held-out cosine {held_cosine():.3f}", flush=True)
    opt = torch.optim.Adam(emb.parameters(), lr=args.lr)
    for epoch in range(args.epochs):
        np.random.default_rng(epoch).shuffle(fit)
        for s in range(0, len(fit), 512):
            rows = fit[s:s + 512]
            out = emb(*batch(rows))
            loss = (1 - torch.nn.functional.cosine_similarity(out, targets[rows])).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        print(f"epoch {epoch + 1}: held-out cosine {held_cosine():.3f}", flush=True)
    np.save(args.dir / "table.npy", emb.weight.detach().numpy().astype(np.float32))


def cmd_small(args):
    import torch
    from distill_model import kept_layers
    from pardes_semantic import model as m
    from pardes_semantic.clean import clean
    from train_model import load_st
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    passages = json.loads((args.dir / "passages.json").read_text("utf-8"))
    targets = np.load(args.dir / "targets.npy").astype(np.float32)
    order = np.random.default_rng(args.seed).permutation(len(passages))[: args.texts]
    student = load_st(TUNE14, "cpu")
    student.max_seq_length = 128
    auto = student[0].auto_model
    total = len(auto.transformer_encoder)
    keep = kept_layers(total, args.layers)
    auto.transformer_encoder = torch.nn.ModuleList([auto.transformer_encoder[i] for i in keep])
    auto.config.num_hidden_layers = len(keep)
    # The pieces' embeddings stay tune14's: only the layers kept and the projection learn
    for param in student.parameters():
        param.requires_grad = param.shape[0] != auto.config.vocab_size
    trainable = [q for q in student.parameters() if q.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr)
    steps = len(order) // args.batch
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: min(1.0, (k + 1) / 100) * max(0.0, 1 - k / steps))
    print(f"student: layers {keep} of {total}, {sum(q.numel() for q in trainable)} parameters learn, {steps} steps", flush=True)
    student.train()
    t0 = time.time()
    for k in range(steps):
        rows = order[k * args.batch:(k + 1) * args.batch]
        features = student.tokenize([m.DOCUMENT_PREFIX + clean(passages[r]) for r in rows])
        out = student(features)["sentence_embedding"]
        loss = (1 - torch.nn.functional.cosine_similarity(out, torch.from_numpy(targets[rows]))).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if (k + 1) % 100 == 0 or k + 1 == steps:
            print(f"step {k + 1}/{steps}: cosine {1 - loss.item():.3f}, {(time.time() - t0) / 60:.1f} min", flush=True)
    student.eval()
    student.save(str(args.out))
    print(f"-> {args.out}")


def cmd_agree(args):
    tok = tokenizer()
    table = None if args.student else np.load(args.dir / "table.npy")
    con = sqlite3.connect("file:build/library/seforim.db?mode=ro", uri=True)
    searches = json.loads(args.spec.read_text("utf-8"))["searches"]
    cases = []                                    # (query index, line text, passage ranges)
    for qi, s in enumerate(searches):
        cands = list(dict.fromkeys(s["candidates"]))[: args.lines]
        rows = con.execute(f"SELECT id, content FROM line WHERE id IN ({','.join('?' * len(cands))})", cands).fetchall()
        for _, content in rows:
            line = plain_line(content)
            ranges = split(line)
            if len(ranges) > 1:
                cases.append((qi, line, ranges[:32]))
    print(f"{len(searches)} searches, {len(cases)} lines of more than one passage", flush=True)
    queries = embed_texts([s["query"] for s in searches], "query")
    texts = [line[a:b + 1] for _, line, ranges in cases for a, b in ranges]
    t0 = time.time()
    model_vectors = embed_texts(texts, "document")
    model_time = time.time() - t0
    t0 = time.time()
    if args.student:
        static_vectors = embed_texts(texts, "document", args.student)
    else:
        piece_ids = pieces(tok, texts)
        static_vectors = unit(np.stack([table[x].mean(axis=0) if x else np.zeros(table.shape[1], np.float32)
                                        for x in piece_ids]))
    static_time = time.time() - t0
    from pardes_semantic.clean import clean
    margins = []                                   # per line: the table's margin of its first over its second, agreed
    agree = words_agree = first_agree = 0
    within = {2: 0, 3: 0}                          # tune14's passage among the table's first two, three
    narrowed = {2: 0, 3: 0}                        # the passages tune14 would read after the table narrowed them
    k = 0
    for qi, line, ranges in cases:
        n = len(ranges)
        q = queries[qi]
        mv, sv = model_vectors[k:k + n], static_vectors[k:k + n]
        chosen = int(np.argmax(mv @ q))
        agree += int(np.argmax(sv @ q)) == chosen
        order = np.argsort(-(sv @ q))
        for top in within:
            within[top] += chosen in order[:top]
            narrowed[top] += min(top, n)
        static_scores = sv @ q
        margins.append((float(static_scores[order[0]] - static_scores[order[1]]), int(order[0]) == chosen,
                        chosen in order[:3], min(3, n)))
        qwords = {w for w in clean(searches[qi]["query"]).split() if len(w) > 1}
        overlap = [len(qwords & set(clean(t).split())) for t in texts[k:k + n]]
        words_agree += int(np.argmax(overlap)) == chosen
        first_agree += chosen == 0
        k += n
    total = len(cases)
    print(f"the static table picks tune14's passage in {agree} of {total} lines ({100 * agree / total:.1f}%)")
    print(f"  most of the query's words: {words_agree} ({100 * words_agree / total:.1f}%); the first passage: "
          f"{first_agree} ({100 * first_agree / total:.1f}%)")
    for top in within:
        print(f"  tune14's passage among the table's first {top}: {within[top]} ({100 * within[top] / total:.1f}%), "
              f"so that tune14 reads {narrowed[top]} passages instead of {len(texts)}")
    print(f"  {len(texts)} passages: tune14 {model_time:.1f} s, the table {static_time:.2f} s (this machine, 4 CPUs)")
    # The table decides alone where its first passage leads its second by a margin; tune14 picks among its first three
    # in the other lines
    print("  margin: lines the table decides alone (agreeing there) | all lines agreeing | passages tune14 reads")
    for t in (0.0, 0.01, 0.02, 0.03, 0.04, 0.06, 0.08, 1.0):
        alone = [m for m in margins if m[0] >= t]
        rest = [m for m in margins if m[0] < t]
        agreed = sum(m[1] for m in alone) + sum(m[2] for m in rest)
        print(f"  {t:.2f}: {len(alone)} ({100 * len(alone) / total:.0f}%, agreeing {100 * sum(m[1] for m in alone) / max(1, len(alone)):.0f}%) | "
              f"{100 * agreed / total:.1f}% | {sum(m[3] for m in rest)} of {len(texts)}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("passages")
    p.add_argument("--lines", type=int, default=60000)
    p.add_argument("--out", type=Path, default=Path("build/static"))
    p.add_argument("--seed", type=int, default=5811)
    t = sub.add_parser("train")
    t.add_argument("--dir", type=Path, default=Path("build/static"))
    t.add_argument("--epochs", type=int, default=4)
    t.add_argument("--lr", type=float, default=0.01)
    t.add_argument("--seed", type=int, default=5811)
    a = sub.add_parser("agree")
    a.add_argument("--dir", type=Path, default=Path("build/static"))
    a.add_argument("--spec", type=Path, required=True, help="a pool spec of real searches and their lines")
    a.add_argument("--lines", type=int, default=12, help="the first lines of each search's candidates")
    a.add_argument("--student", type=Path, help="a small model (small's) in the table's place")
    m = sub.add_parser("small")
    m.add_argument("--dir", type=Path, default=Path("build/static2"), help="passages' passages.json and targets.npy")
    m.add_argument("--out", type=Path, default=Path("build/small"))
    m.add_argument("--layers", type=int, default=2)
    m.add_argument("--texts", type=int, default=120_000)
    m.add_argument("--batch", type=int, default=64)
    m.add_argument("--lr", type=float, default=1e-4)
    m.add_argument("--seed", type=int, default=5811)
    args = ap.parse_args()
    {"passages": cmd_passages, "train": cmd_train, "agree": cmd_agree, "small": cmd_small}[args.cmd](args)


if __name__ == "__main__":
    main()
