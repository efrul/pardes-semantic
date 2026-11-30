"""Distills a model (the Dicta one, or train_model.py's) into a small, fast one: fewer layers, fewer dimensions.

    python distill_model.py --teacher build/teacher --pairs build/train/pairs.jsonl --out build/student   # on a GPU
    python distill_model.py --pairs build/train/pairs.jsonl --out /tmp/smoke --limit 64 --max-steps 2 --device cpu

The student is the teacher with --layers of its layers kept (evenly spaced, the last one always): same tokenizer, so
the app's HfTokenizer and its parity tests hold. Both get a projection to --dim dimensions, the PCA of the teacher's
embeddings of the texts (so the index is half the size at 384), and the student learns to give what the projected
teacher gives (MSE), on the queries and the passages of the pairs, and with --queries on searches like the users'
(build_distill_queries.py: the pairs' queries are slices of passages, not questions). The teacher's ranking is what is
kept: the benchmark (evaluate.py) says how much of it.

--teachers a,b: the teacher is several models together, as eval-pool/probes/fuse_ranks.py --raw fuses them: each one's
vector normalized, side by side, divided by the square root of their number, so that the cosine of two such vectors is
the mean of the models' cosines (tune14 and BEREL, eval-pool/results-berel.md). Its PCA is the targets, as for one
teacher; the models may be of other families, each with its own tokenizer. --student: start from that student (its
layers, a Dense at its end) instead of a cut of the teacher, which a fusion has no layers for: its Dense is fitted
again, by least squares from its pooled vectors to the targets, so that the training starts where a linear map can.
The student may be a tuned model too (train_model.py's, ending at its pooling: BEREL's 12 layers and its own
vocabulary), which gets its Dense so: one of the fusion's own models learning what the two give together.
"""

import argparse
import copy
import gc
import json
from pathlib import Path

import numpy as np
import torch

from pardes_semantic import model as m
from train_model import deadline_callback, last_checkpoint, load_st, precision


def kept_layers(total: int, keep: int) -> list[int]:
    return sorted({round(i * (total - 1) / (keep - 1)) for i in range(keep)}) if keep > 1 else [total - 1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", help="a local model (train_model.py); default: the Dicta model")
    ap.add_argument("--teachers", help="comma separated local models: the teacher is their fusion (the mean of their "
                                       "cosines), instead of --teacher")
    ap.add_argument("--student", help="a local student to start from (with a Dense at its end), instead of a cut of "
                                      "the teacher: its Dense is fitted to the targets again")
    ap.add_argument("--pairs", type=Path, required=True, help="pairs.jsonl: its queries and passages are the texts")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--layers", type=int, default=7)
    ap.add_argument("--dim", type=int, default=384)
    ap.add_argument("--texts", type=int, default=400_000, help="texts of the pairs to distill on")
    ap.add_argument("--queries", type=Path, help="searches to distill on too, one per line (build_distill_queries.py)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--limit", type=int, default=0, help="use only the first N pairs (a smoke test)")
    ap.add_argument("--deadline", type=float, default=0, help="Unix time to stop by, saving the model (0: none)")
    args = ap.parse_args()

    from datasets import Dataset
    from sentence_transformers import SentenceTransformerTrainer, SentenceTransformerTrainingArguments
    from sentence_transformers.losses import MSELoss
    from sentence_transformers.models import Dense, Pooling

    rows = [json.loads(line) for line in args.pairs.open(encoding="utf-8")]
    if args.limit:
        rows = rows[:args.limit]
    texts = []
    for r in rows:
        texts += [m.QUERY_PREFIX + r["anchor"], m.DOCUMENT_PREFIX + r["positive"]]
    texts = list(dict.fromkeys(texts))[:args.texts]
    if args.queries:
        searches = [m.QUERY_PREFIX + q for q in args.queries.read_text("utf-8").splitlines() if q.strip()]
        texts = list(dict.fromkeys(texts + searches))
        print(f"{len(searches)} searches with them")
    print(f"{len(texts)} texts")
    if len(texts) <= args.dim:
        raise SystemExit(f"{len(texts)} texts cannot give a {args.dim}-dimension PCA: use more pairs")

    teachers = args.teachers.split(",") if args.teachers else []
    teacher = None if teachers or args.student else load_st(args.teacher, args.device)
    gpu = args.device.startswith("cuda")
    dtype = torch.bfloat16 if precision(gpu)["bf16"] else torch.float16
    # The teacher's embeddings are the long part on a small GPU: kept in --out, a resumed run does not redo them
    cache = args.out / "teacher-embeddings.npy"
    if cache.exists() and np.load(cache, mmap_mode="r").shape[0] == len(texts):
        raw = np.load(cache)
        print(f"Teacher embeddings from {cache}")
    else:
        parts = []
        for source in teachers or [args.teacher]:
            model = teacher or load_st(source, args.device)
            with torch.autocast("cuda", dtype=dtype, enabled=gpu):
                part = model.encode(texts, batch_size=128, convert_to_numpy=True, show_progress_bar=True,
                                    normalize_embeddings=bool(teachers)).astype(np.float32)
            print(f"{source or m.MODEL_ID}: {part.shape[1]} dimensions")
            parts.append(part)
            if model is not teacher:
                del model
                gc.collect()
                if gpu:
                    torch.cuda.empty_cache()
        # A fusion: the normalized vectors side by side, their cosine the mean of the models' cosines
        raw = parts[0] if len(parts) == 1 else np.concatenate(parts, axis=1) / np.sqrt(len(parts), dtype=np.float32)
        del parts
        args.out.mkdir(parents=True, exist_ok=True)
        np.save(cache, raw)

    # PCA of the teacher's embeddings: the projection that keeps most of what distinguishes them (the covariance's
    # eigenvectors: a fusion's 1,152 dimensions over 445k texts are too many for the SVD of the whole matrix)
    mean = raw.mean(axis=0, dtype=np.float64)
    cov = np.zeros((raw.shape[1], raw.shape[1]))
    for i in range(0, len(raw), 50_000):
        block = raw[i:i + 50_000] - mean
        cov += block.T @ block
    values, vectors = np.linalg.eigh(cov / len(raw))
    components = vectors[:, ::-1][:, : args.dim].T.astype(np.float32)
    explained = float(values[::-1][: args.dim].sum() / values.sum())
    print(f"PCA to {args.dim} dimensions keeps {explained:.1%} of the variance")
    # No bias, no centring: the student's Dense is this same matrix, so student and targets are projected alike, and
    # the mean only adds the same offset to every vector
    targets = raw @ components.T

    if args.student:
        # A student given: its own layers, its Dense fitted again to these targets, from its pooled vectors of some
        # of the texts (the Dense taken off): the training starts from the best linear map, not from a basis it lacks
        student = load_st(args.student, args.device)
        last = student[len(student) - 1]
        if isinstance(last, Dense):
            del student[len(student) - 1]
        elif not isinstance(last, Pooling):  # a tuned model ends at its pooling; a Normalize would follow the new Dense
            raise SystemExit(f"{args.student}: ends in {type(last).__name__}, not in a Dense as distill_model.py's "
                             "students do, nor at its pooling as train_model.py's models do")
        auto = student[0].auto_model
        layers = getattr(auto, "transformer_encoder", None) or auto.encoder.layer  # NeoBERT's layers, or BERT's
        keep, total = list(range(len(layers))), len(layers)
        hidden = auto.config.hidden_size
        sample = np.random.default_rng(0).choice(len(texts), size=min(len(texts), 60_000), replace=False)
        with torch.autocast("cuda", dtype=dtype, enabled=gpu):
            pooled = student.encode([texts[i] for i in sample], batch_size=128, convert_to_numpy=True,
                                    show_progress_bar=True).astype(np.float32)
        weight = np.linalg.lstsq(pooled, targets[sample], rcond=None)[0].T.astype(np.float32)
        fitted = pooled @ weight.T
        cosine = np.sum(fitted * targets[sample], axis=1) / (
            np.linalg.norm(fitted, axis=1) * np.linalg.norm(targets[sample], axis=1) + 1e-12)
        print(f"Student: {args.student}, its {total} layers; its Dense fitted to the targets: cosine {cosine.mean():.3f}")
        components = weight
    else:
        # The student is cut from a copy of the teacher on the CPU: two full models and the encoding's cache on a 16 GB
        # GPU ran out of memory at the first training step
        teacher.to("cpu")
        if gpu:
            torch.cuda.empty_cache()
        student = copy.deepcopy(teacher)
        auto = student[0].auto_model
        total = len(auto.transformer_encoder)
        keep = kept_layers(total, args.layers)
        auto.transformer_encoder = torch.nn.ModuleList([auto.transformer_encoder[i] for i in keep])
        auto.config.num_hidden_layers = len(keep)
        print(f"Student: layers {keep} of {total}")
        hidden = auto.config.hidden_size
    # The targets are fixed vectors and no text comes twice in a pass, so dropout only blurs what the student is to
    # match. NeoBERT has none; BERT's 0.1 moved BEREL's vector of a text by 0.05 of cosine from one pass to the next,
    # near the whole distance to the targets (2026-11-30). The saved configuration keeps its value: a tune after this
    # trains with it, as BEREL's own tune did
    off = 0
    for module in student.modules():
        if isinstance(module, torch.nn.Dropout) and module.p:
            module.p, off = 0.0, off + 1
        if isinstance(getattr(module, "dropout_prob", None), float) and module.dropout_prob:  # BERT's SDPA attention
            module.dropout_prob, off = 0.0, off + 1
    if off:
        print(f"Dropout off in {off} places of the student")
    dense = Dense(hidden, args.dim, bias=False, activation_function=torch.nn.Identity())
    with torch.no_grad():
        dense.linear.weight.copy_(torch.from_numpy(components))
    student.append(dense)
    del teacher
    gc.collect()
    student.to(args.device)

    data = Dataset.from_dict({"text": texts, "label": [t.tolist() for t in targets]})
    training = SentenceTransformerTrainingArguments(
        output_dir=str(args.out / "checkpoints"),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        learning_rate=args.lr,
        warmup_ratio=0.05,
        **precision(gpu),
        logging_steps=50,
        save_strategy="steps",
        save_steps=500,
        save_total_limit=2,
        report_to="none",
        use_cpu=not gpu,
    )
    callbacks = [deadline_callback(args.deadline)] if args.deadline else None
    trainer = SentenceTransformerTrainer(model=student, args=training, train_dataset=data, loss=MSELoss(student),
                                         callbacks=callbacks)
    resume = last_checkpoint(args.out)
    if resume:
        print(f"Resuming from {resume}")
    trainer.train(resume_from_checkpoint=resume)
    student.save(str(args.out))
    (args.out / "distill-info.json").write_text(json.dumps(
        {"teacher": teachers or args.teacher or m.MODEL_ID, "student": args.student, "layers": keep, "of": total,
         "dim": args.dim, "pcaExplained": explained, "texts": len(texts)}, indent=2) + "\n", "utf-8")
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
