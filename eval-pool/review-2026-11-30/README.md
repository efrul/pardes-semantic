<div dir="rtl">

# הכלים של הביקורת מ־2026-11-30

הדוח: [`../review-2026-11-30.md`](../review-2026-11-30.md). כל כלי מדפיס ספירות בלבד. הטקסטים (חיפושים של משתמשים, שורות
הספרייה, השאלות של האוסף) נשארים ב־`build/`, שאינו במאגר.

**מה צריך לפני ההרצה** ([`../../RUN5_PLAN.md`](../../RUN5_PLAN.md), "לסשן הבא"):
- `python save_work.py --restore build/work`, ואחריו הקבצים של המבחנים שנשמרו בצד תחת `build/train/` בשמות שהקוד משתמש
  בהם (`collection-pairs-test.jsonl` וכו'), כמו שכתוב ב־`collection-notes.md`.
- `python fetch_library.py --out build/library --release v3-20261012193827`.
- הפלט של הקרנלים: `int8` (חבילה 5), ‏`joint --as joint5`, ושל `embed` ו־`embedb` רק `vectors/` (22GB ביחד).
- `python joint_model.py --a …/model-tuned-embed --b …/model-tuned-embedb --vectors …/vectors-joint --out build/model-joint5`.
- `pool.json` של ה־dataset הפרטי `pardes-semantic-enc3-data` ב־`build/enc3-data/`, ושאלות האימון של `tune14`
  ב־`build/tune14-data/`.

| הכלי | מה הוא בודק | הסעיף בדוח |
|---|---|---|
| [`prepare.py`](prepare.py) | בונה את ה־spec של 229 השפוטים, ומטמיע את השאילתות של כל מבחן בשני החלקים | |
| [`judged_checks.py`](judged_checks.py) | 229 השפוטים: ליד שאלות אימון, חיפושים דומים כקבוצה | 4 |
| [`scope_check.py`](scope_check.py) | השורות הראשונות של הצד הסמנטי בכל ההיקף של כל חיפוש, וכמה מהן נשפטו | 4, 2.1 |
| [`check_joint_vectors.py`](check_joint_vectors.py) | שורות אקראיות של האינדקס המשותף מול הטקסט שלהן | 4 |
| [`proj_run.py`](proj_run.py) (עם `proj_lib.py`, ‏`proj_tests.py`) | חלופות להטלה: מרכוז, PCA אחר, מדגמים, משקלים, ממדים, int8 | 5 |
| [`hebrew_rule.py`](hebrew_rule.py) | מה מתקבל כש־BEREL מושמט מהשאילתה | 2.6 |
| [`query_noise.py`](query_noise.py) | כמה עולה שגיאה קטנה בווקטור של BEREL | 4 |
| [`highlights_check.py`](highlights_check.py) | הטבלה של ההדגשות: שחזור, int8, פער על חצי שלא נבחר עליו, ומדגם לקריאה עיוורת | 6 |
| [`outside_model_judged.py`](outside_model_judged.py) (עם `outside_model_lib.py`) | המודל Daas-P256 שפורסם באוצריא, לצד `tune14` ו־`berel1`, על 229 השפוטים. הקבצים של ה־release שלו ב־`build/outside-model/daas/` | 10 |
| [`highlight-verdicts.json`](highlight-verdicts.json) | 60 ההכרעות של הקריאה העיוורת, לפי הסדר של המדגם ש־`highlights_check.py` כותב. אותיות בלבד | 6 |
| [`page_measure.py`](page_measure.py) | העמוד של האפליקציה על 229 השפוטים, עם חבילה 5 ועם חבילה 6 בשישה משקלים. קורא את שלושת הקבצים הבאים, ולא צריך שום דבר מ־`build/` | 11.4 |
| [`pages.json`](pages.json) | עשר השורות הראשונות של כל עמוד, כמו ש־`eval-100/harness/Eval.kt` נתן אותן, וההיקף שבו רץ כל חיפוש. מזהים בלבד | 11.4 |
| [`page-grades.tsv`](page-grades.tsv) | הציונים של 175 השורות ש־`judge/k` לא קרא, בשלוש הראשונות של חבילה 6 במשקלים 2, 3 ו־4. שפט אותן הסשן, עיוור | 11.4 |
| [`page-grades-known.tsv`](page-grades-known.tsv) | 60 שורות ש־`judge/k` כבר שפט, והציון שהסשן נתן להן באותו שיפוט עיוור, לבדיקת ההסכמה | 11.4 |
| [`statements_first.py`](statements_first.py) | מבחן 10,000 הטענות עם האינדקס המשותף: איפה השורה המצוטטת, מה ראשון כשהיא לא ראשונה, ומדגם פרטי של 50 לקריאה (`build/review/enc/sample.txt`) | 10 |
| [`statements-sample.tsv`](statements-sample.tsv) | ההכרעות של הקריאה: האם השורה הראשונה אומרת גם היא את הטענה (Y), מאותה סוגיה בלי הטענה עצמה (P), או לא קשורה (N). מזהים ואותיות בלבד | 10 |

**קובצי העבודה של הביקורת** (ranks, מקומות, וקטורי שאילתות) לא נשמרו ב־dataset הפרטי, כדי לא לגעת בו בביקורת. הכלים בונים
אותם מחדש בכשעתיים של מעבד. יוצאים מן הכלל, לבקשת המשתמש ב־30.11: קובצי המדידה של סעיף 10 נשמרו בו בשמות
`review-1130-*`. אלה הדירוגים של המודל החיצוני, של `tune14` ושל `berel1` בשני המאגרים של השופט החיצוני, הציונים של המאגר
השני, הווקטורים שלו, הציונים ב־229 השפוטים, הדירוגים של מורה 4, והסקריפטים שיצרו אותם. במבחן הטענות: המקומות
והווקטורים של המודל החיצוני, והמקומות של השילוב שלו עם `tune14`. מזהים, ציונים ווקטורים בלבד, בלי השאלות.

**וקטור השאילתה כמו של האפליקציה:** `pip install --target <dir> onnxruntime==1.22.0`, ואז `PYTHONPATH=<dir>` לפני
`eval-pool/pack_ranks.py` ו־`eval-pool/probes/collection/pack_test.py`. הגרסה הזאת נותנת את הווקטורים של האפליקציה בדיוק.

**העמוד של האפליקציה** (סעיף 11.4): `fetch_library.py --indexes --no-db` מוסיף את אינדקס המילים של הספרייה;
`PARDES=<הענף של פרדס> search-order/build.sh <out>` בונה את ה־harness, ו־`Eval.kt` רץ על תיקייה שיש בה הספרייה,
`pardes-model/` ו־`pardes.vec.lucene/`. למשקל אחר משנים את `hybridDenseWeight` ב־`pardes-model.json` שבתיקייה. הפלט של
`Eval.kt` מחזיק חיפושים של משתמשים וטקסט של הספרייה, ונשאר ב־`build/`.

**שני קובצי ה־patch** הם הצעות לענף `ccr-4e8880c7-xyr3yi` של efrul/Pardes:
- [`pardes-joint-test-android-compile.patch`](pardes-joint-test-android-compile.patch): נבדק בדסקטופ ובקומפילציה של אנדרואיד.
  הוחל בענף `claude/semantic-pack-format-tag` של פרדס (`d64d6ab5b`).
- [`pardes-android-berel-parity.patch`](pardes-android-berel-parity.patch): לא נבדק במכשיר, והשורות שלו במפת השינויים חסרות.
  לא הוחל.

</div>
