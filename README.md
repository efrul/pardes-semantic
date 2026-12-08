# pardes-semantic

<div dir="rtl">

המודל של החיפוש לפי משמעות ב[פרדס](https://github.com/efrul/Pardes): מודל פתוח של דיקטה, מאומן על הקישורים של
הספרייה ועל שאלות, ומיוצא למודל ONNX ‏int8 שהיישום טוען. מחבילה 8 (8.12.2026) זה
[BEREL_3.0](https://huggingface.co/dicta-il/BEREL_3.0), מוטל ל־384 ממדים. לפניה זה היה
[neodictabert-bilingual-embed](https://huggingface.co/dicta-il/neodictabert-bilingual-embed), מאומן ומזוקק. כאן גם
בונים את אינדקס הווקטורים שהיישום מחפש בו. עד 2026-11-05 כל זה היה בתיקייה `semantic-model/` של הריפו של פרדס,
וההיסטוריה שלה עברה איתה.

- **המודלים עצמם** נמצאים ב[עמוד הגרסאות](https://github.com/efrul/pardes-semantic/releases), והפרטים [למטה](#the-models):
  - המורה;
  - המורה אחרי האימון על השאלות;
  - התלמיד;
  - התלמיד כ־ONNX, כמו שהיישום מריץ אותו.
- **החבילה שהיישום מתקין** נשארת בעמוד הגרסאות של פרדס, בתגיות `semantic-*`, ומשם היישום מוריד אותה. יש בה המודל ואינדקס
  הווקטורים של כל הספרייה.
- **הקוד של היישום** שמשתמש במודל נמצא בפרדס, ב־`SeforimApp/.../features/search/semantic/`.
- **פרדס כתת־מודול:** פרדס נמצא כאן כתת־מודול בתיקייה `pardes/`. משתמשים בו הכלים שבודקים את המודל מול הקוד של היישום:
  `search-order/build.sh`, `eval-100/harness/` ו־`make_parity_fixtures.py`. הסקריפטים של Python לא צריכים אותו. כשהוא
  נדרש מריצים `git submodule update --init pardes`, ולכלים שבונים מול הקוד גם
  `git -C pardes submodule update --init SeforimLibrary`. לא `--recursive`: מהתת־מודולים של פרדס צריך רק את SeforimLibrary.
- **השוואת מודלים:** `search-order/compare.sh` מריץ חיפוש אחד בכמה חבילות בבת אחת, ומראה בדפדפן את התוצאות של כל
  אחת זו לצד זו ([`search-order/README.md`](search-order/README.md#השוואת-מודלים)).
- **רישיון:**
  - הקוד הוא חלק מפרדס ומופץ באותו רישיון: GNU AGPL v3 עם תנאי הייחוס הנוסף של זית (§7ב), ב־[LICENSE](LICENSE).
  - מה שיוצא מכאן (המודלים המאומנים, טבלאות הקטעים, הווקטורים, האינדקס והחבילות) מופץ מ־7.12.2026 לפי
    [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/): לכל שימוש שאינו מסחרי, עם קרדיט. בהחלטה
    מ־8.12.2026 גם מה שהופץ לפני כן מוצע מכאן לפי אותו רישיון; מי שקיבל עותק לפי הרישיון הקודם מחזיק בו לפיו.
    הפרטים ב־[NOTICE.md](NOTICE.md).
  - המודלים נגזרים מהמודלים של דיקטה, neodictabert-bilingual-embed‏ (CC BY 4.0) ו־BEREL_3.0‏ (Apache 2.0), והקרדיט להם
    ב־[NOTICE.md](NOTICE.md). דיקטה אינם קשורים לפרדס.

פרדס מבוסס על **זית מאת אליהו גמבש** ואינו מטעמו: הוא לא יצר אותו, אינו אחראי לו ואינו נותן לו תמיכה. שום דבר כאן אינו
בא מהחיפוש הסמנטי של זית או מהמודל שלו.

</div>

The open semantic search of [Pardes](https://github.com/efrul/Pardes): one of Dicta's open models (see
[NOTICE.md](NOTICE.md)), fine-tuned on the library's own links and on questions, exported to the int8 ONNX model the
app loads, and the vector index it searches. Since pack 8 (2026-12-08) the model is
[BEREL_3.0](https://huggingface.co/dicta-il/BEREL_3.0) (Apache 2.0), projected to 384 dimensions; before it,
[neodictabert-bilingual-embed](https://huggingface.co/dicta-il/neodictabert-bilingual-embed) (CC BY 4.0), fine-tuned
and distilled. Nothing here comes from Zayit's semantic search package or its model.

## Pipeline

| Step | Script | Where | Output |
|---|---|---|---|
| Library | `fetch_library.py --out build/library` | anywhere | `seforim.db` (8 GB) of a SeforimLibrary release |
| Benchmark | `build_eval_set.py --db … --out build/eval` | CPU | `corpus.jsonl`, `queries.jsonl` |
| Training pairs | `build_train_pairs.py --db … --out build/train/pairs.jsonl` | CPU | 400k query/passage pairs from the links |
| Hard negatives (optional) | `mine_hard_negatives.py queries`, `search-order/harness/Mine.kt`, `mine_hard_negatives.py candidates`, a reranker in `kaggle_run.py push pool`, then `mine_hard_negatives.py apply` | CPU, then GPU | the pairs with lines the model puts first that a reranker reads as no answer |
| Save (after every step) | `save_work.py <files> -m "what"` | anywhere | the working files no repository holds, in the private dataset `pardes-semantic-work` |
| Fine-tune (optional) | `train_model.py --pairs … --out build/teacher` | GPU | sentence-transformers model |
| Distill (optional) | `distill_model.py --teacher build/teacher --pairs … --out build/student` | GPU | 7 layers, 384 dims |
| Fewer dimensions (optional) | `project_model.py --source build/tuned --db … --short-merge 8 --strip-number --fit 40000 --out build/tuned-p384` | CPU, an hour | the model with a Dense at its end: its vectors' first 384 principal directions, fitted on the library's own lines (BEREL's 768 dimensions in an index of today's size). Exported and embedded as any model; on Kaggle, `push embed --project build/tuned-p384` |
| Export | `export_onnx.py [--source build/student] --out build/model` | CPU | `model.int8.onnx`, `tokenizer.json`, `pardes-model.json` |
| Passage table (optional) | `highlight_table.py passages --model build/model --lines 100000`, `train`, `export --model build/model`, then `measure` and `fixtures` (of a model of two parts, its first part's folder) | CPU, an hour | `passage-table.bin` beside the model, named in its `pardes-model.json` (`passageTable`: its sha256, and the rule's `gap` and `top`): with it the app highlights the passage closest in meaning at once, and its model reads a third of the passages ([`eval-pool/results-static-highlights.md`](eval-pool/results-static-highlights.md)) |
| Embed | `embed_corpus.py --db … --backend torch --device cuda --dtype float16 [--source …] --out build/vectors` | GPU | `ids.i64`, `vecs.f32`, `meta.txt`. With `--windows 384`, a line longer than the 512 tokens the model reads also gets a row for each later window of it, 384 tokens apart, under its own line id and after every line's own row ([`eval-pool/results-long-lines.md`](eval-pool/results-long-lines.md)): the index then holds several vectors for it, and the app's search keeps the closest. On Kaggle, `push embed --windows 384` |
| int8 (optional) | `quantize_vectors.py --vectors build/vectors --out build/vectors-int8` | CPU | `vecs.i8`: the same vectors as the index stores them, a quarter of the size. With `--lines-only`, without the windows' rows (and from vectors that are int8 already): what an index without windows is built from |
| Index | `./gradlew :SeforimApp:buildVectorIndex -Pvectors=build/vectors -Pdb=… -Pout=…/pardes.vec.lucene` | CPU | `pardes.vec.lucene` |
| Check the vectors | `check_vectors.py build/vectors-int8 build/model seforim.db` | CPU | 300 rows against their lines embedded again, and 30 long lines' windows against their rows when the vectors hold windows |
| Check the index | `eval-100/harness/IndexCheck.kt seforim.db queries.tsv check.jsonl`, then `check_index.py check.jsonl …/pardes-model` | CPU | the app's query vectors against Python's, the graph's first ten against an exact search, the search's time |
| Pack | `package_pack.py --model build/model --index …/pardes.vec.lucene --library v3-… --pack N --out build/pack`, then `--verify build/pack` | CPU | `pardes-semantic.tar.zst` (or its `.partNN`) and its manifest, SeforimLibrary's bundle format: efrul/Pardes's `semantic-release.yml` publishes it (its [docs/SEMANTIC_PLAN.md](https://github.com/efrul/Pardes/blob/main/docs/SEMANTIC_PLAN.md)), titled and described by its `semantic-model/release_notes.py` (`semantic-notes.yml` writes them again on a pack already released). With `--update-from <an earlier pack, unpacked as installed>`, also `pardes-semantic.update-from-<N>.tar.zst`, listed in the manifest: the model's files that pack lacks or holds otherwise, when the index is the same file for file. An app that holds pack N downloads it in place of the bundle (pack 7 from pack 6: 16 MB of 1.93 GB); with `--verify`, it is added to a pack already packed |
| Measure | `embed_corpus.py --corpus build/eval/corpus.jsonl --model build/model …` then `evaluate.py` | CPU | `report.md` |

The benchmark's books (the Shulchan Aruch, Berakhot, Shabbat, Bava Kamma, Bava Metzia, Sanhedrin) and the Rambam
halachot it queries with are kept out of the training pairs, so the benchmark measures what training did, not what
it memorised. Every candidate (the Dicta model as is, fine-tuned, distilled) is exported, embeds the same benchmark
corpus and goes through `evaluate.py`; the one that ships is the one whose numbers say so.

Until 2026-11-05 this was the `semantic-model/` folder of Pardes's repository, whose history came with it.

The workflows:
- `.github/workflows/model.yml` runs the export and the benchmark of the Dicta model on a CPU runner.
- `models.yml` publishes a trained model from its Kaggle stage as a release ([below](#the-models)).
- `model-licence.yml` issues a model released before 2026-12-07 again under CC BY-NC 4.0: the same weights, with a new
  notice, model card and licence text, and its notes written again (`release_model.py --reissue`).
- `tests.yml` runs the tests on every push.

## In the app

Next to the library's `seforim.db.lucene`, in the databases folder:

```
pardes-model/          model.int8.onnx, tokenizer.json, pardes-model.json, NOTICE.md (or PARDES_MODEL_DIR)
                       passage-table.bin, when the model has a passage table
pardes.vec.lucene/     the vector index
```

`IndependentSemanticSearch` uses them when both are there and the index was embedded with the model's `id`
(`pardes-model.json` and the index's commit data); otherwise it falls back to what it did before. The query is cleaned
(`OpenModelCleaner`, = `pardes_semantic/clean.py`) and tokenized (`HfTokenizer`, = the tokenizers library, checked by
`HfTokenizerParityTest`) exactly as the corpus was.

A passage table (`PassageTable`, = `pardes_semantic/passage_table.py`, checked by `PassageTableParityTest`) is its
model's alone: its header names the model's id, and the app refuses another's. A new model, tokenizer or cleaner needs
a new table, and new parity fixtures (`highlight_table.py fixtures`).

Lines added by a delta update after the index was built have no vector: the lexical search finds them, the semantic
one does not until the index is rebuilt for the new release.

## On Colab (the free T4 works)

Open [colab.ipynb](colab.ipynb) in Colab (File → Upload notebook, or from GitHub), choose a T4 GPU and run the
cells: the repository is public, so it needs no token. It measures the Dicta model, fine-tunes, distills, measures each and
embeds the library with the chosen one; everything long is kept in Google Drive and resumes after a disconnect
(training and distillation from their last checkpoint, embedding from its last batch). On a T4 the scripts use fp16
(it has no bf16).

## On Kaggle (free GPU, runs with the browser closed)

`kaggle_run.py` drives it from any machine with an API token (kaggle.com > Settings > API > Generate New Token, as
`KAGGLE_API_TOKEN`, with the user name as `KAGGLE_USERNAME`; a legacy key works too, as `KAGGLE_KEY`). The account must
be phone-verified for GPU and internet:

```bash
pip install "kaggle>=1.8"
python kaggle_run.py push train && python kaggle_run.py wait train && python kaggle_run.py output train
python kaggle_run.py push distill && python kaggle_run.py wait distill && python kaggle_run.py output distill
python kaggle_run.py push embed --chosen student --release v3-20261012193827   # after reading the reports
python kaggle_run.py wait embed && python kaggle_run.py push int8 && python kaggle_run.py wait int8
python kaggle_run.py output int8      # vectors-int8 (2.2 GB) and model-student, for buildVectorIndex
python kaggle_run.py push tune --questions build/train/questions.jsonl --hours 3   # train's teacher on the questions
python kaggle_run.py push pool --spec build/pool.json --release v3-20261012193827  # the models on the evaluations
```

Each stage is a private script kernel with the code inside it (no access to this repository needed); `distill` reads
`train`'s output, `embed` both, `int8` embed's. `embed` exports the query model first (with `--weight`, its
`hybridDenseWeight`), measures its RRF weights on the benchmark, then embeds the library of `--release`. A stage stops its training before `--hours` (8 by default) so that its output is
kept; `push ... --dry-run` writes the kernel to `build/kaggle` without sending it.

`tune` goes on from train's teacher with the training questions of [train-v2](train-v2/README.md) (`build_pairs.py
--hold-benchmark`, each `--repeat` times) and the first `--links` of train's pairs, then measures it on the benchmark.
`pool` ranks the evaluations' candidates by the base model and by each model of train, distill and tune
([eval-pool](eval-pool/README.md)): the models compared on the real searches without embedding the library.

## On a rented GPU (RunPod, Lambda...)

One A100/H100 (40 GB+), CUDA torch (`pip install torch --index-url https://download.pytorch.org/whl/cu124` before
`pip install -r requirements.txt`):

```bash
python fetch_library.py --out build/library
python build_eval_set.py --db build/library/seforim.db --out build/eval
python build_train_pairs.py --db build/library/seforim.db --out build/train/pairs.jsonl
python train_model.py --pairs build/train/pairs.jsonl --out build/teacher                       # ~2-4 h
python distill_model.py --teacher build/teacher --pairs build/train/pairs.jsonl --out build/student  # ~1-2 h
for m in teacher student; do
  python export_onnx.py --source build/$m --out build/model-$m
  python embed_corpus.py --corpus build/eval/corpus.jsonl --backend onnx --model build/model-$m --out build/eval/vec-$m
  python evaluate.py --eval build/eval --vectors build/eval/vec-$m --model build/model-$m --out build/eval/report-$m
done
# The chosen one, over the whole library (5.7M lines of 3 words or more; ~1 h on a T4 for the student):
python embed_corpus.py --db build/library/seforim.db --backend torch --device cuda --dtype float16 \
    --source build/student --out build/vectors
```

Keep `build/vectors` (with its `embed-info.json`) and `build/model-*`: the vector index is built from them on any
machine, and a model is only usable with vectors it embedded.

## The models

The trained models are releases of this repository, made by `models.yml` (Actions › Model release › Run workflow) from
the output of their stage on Kaggle, with `release_model.py`:

| Release | Stage | What it is |
|---|---|---|
| `teacher-<hash>` | `train` | Dicta's model fine-tuned on pairs of the library's links |
| `tuned-<hash>` | `tune` | train's teacher trained further on the questions of [train-v2](train-v2/README.md); or another base trained by the same stage (`--start-hub`), as `tuned-5bdf29d`: BEREL_3.0, the model of pack 8 before its projection to 384 dimensions |
| `student-<hash>` | `distill` | a teacher distilled into a smaller model (7 layers, 384 dims) |
| `student-onnx-<hash>` | `embed` | the student as the app runs it: `pardes-model/` (int8 ONNX, `tokenizer.json`, `pardes-model.json`) |

`<hash>` is the one in the model's id (`pardes_semantic.model.model_id`: the first 7 hex digits of the sha256 of its
weights), which the ONNX model exported from it and the vector index embedded with it carry too. A release holds a
zip of the model's folder, with Dicta's NOTICE.md inside (in parts under GitHub's 2 GiB per file when larger), and
`SHA256SUMS`. A stage's newest run replaces its output on Kaggle, so a model is released before its stage runs again,
or by the version that made it. The app does not install from here: it takes a pack (the ONNX model with the index of
the whole library) from Pardes's `semantic-*` releases.

Loaded as the pipeline loads it (the query prefixed with `query: `, both sides cleaned first):

```python
from pardes_semantic import model as m
from pardes_semantic.clean import clean

loaded = m.load(source="student")      # the folder from the zip
q = m.embed(loaded, [m.QUERY_PREFIX + clean("מי שאכל ושכח ולא בירך")], m.QUERY_MAX_TOKENS)
d = m.embed(loaded, [m.DOCUMENT_PREFIX + clean(t) for t in texts], m.DOCUMENT_MAX_TOKENS)
scores = q @ d.T                       # the vectors are normalised
```

The workflow's secret is `KAGGLE_API_TOKEN`, of the account the kernels belong to, which is never named here
([CLAUDE.md](CLAUDE.md)).

## Licence

The code is part of Pardes and under its licence: the GNU AGPL v3 with Zayit's additional attribution term (§7b), in
[LICENSE](LICENSE). Pardes is based on Zayit by Elie (Elyahou) Gambache and not made on his behalf: he did not make it,
is not responsible for it and does not support it.

Powered by the technologies that drive Zayit — https://zayitapp.com/

What is made here and released from 2026-12-07 on (the fine-tuned and distilled models, their passage tables, the
vectors, the index and the packs) is under CC BY-NC 4.0, for no commercial use: `OURS` in
[pardes_semantic/bases.py](pardes_semantic/bases.py), and the text in
[licenses/CC-BY-NC-4.0.txt](licenses/CC-BY-NC-4.0.txt). What was released before that date, under CC BY 4.0 or
Apache 2.0, is offered under CC BY-NC 4.0 too since the decision of 2026-12-08; a copy received under the earlier
licence keeps it. The models are derived from Dicta's, neodictabert-bilingual-embed (CC BY 4.0) and BEREL_3.0
(Apache 2.0): ship [NOTICE.md](NOTICE.md) and the licences' texts with them, and keep the attribution in the app. The
models learned from the library's own texts
(SeforimLibrary's, from Sefaria and Otzaria), whose licences are their sources'; the Bavli's text in the library, for
one, is CC BY-NC ([TRAINING_PLAN.md](TRAINING_PLAN.md), רישוי).
