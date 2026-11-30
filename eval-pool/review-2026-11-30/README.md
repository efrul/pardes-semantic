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

**קובצי העבודה של הביקורת** (ranks, מקומות, וקטורי שאילתות) לא נשמרו ב־dataset הפרטי, כדי לא לגעת בו בביקורת. הכלים בונים
אותם מחדש בכשעתיים של מעבד.

**וקטור השאילתה כמו של האפליקציה:** `pip install --target <dir> onnxruntime==1.22.0`, ואז `PYTHONPATH=<dir>` לפני
`eval-pool/pack_ranks.py` ו־`eval-pool/probes/collection/pack_test.py`. הגרסה הזאת נותנת את הווקטורים של האפליקציה בדיוק.

**שני קובצי ה־patch** הם הצעות לענף `ccr-4e8880c7-xyr3yi` של efrul/Pardes, ולא הוחלו שם:
- [`pardes-joint-test-android-compile.patch`](pardes-joint-test-android-compile.patch): נבדק בדסקטופ ובקומפילציה של אנדרואיד.
- [`pardes-android-berel-parity.patch`](pardes-android-berel-parity.patch): לא נבדק במכשיר, והשורות שלו במפת השינויים חסרות.

</div>
