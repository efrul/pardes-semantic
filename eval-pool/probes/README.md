<div dir="rtl">

# בדיקות חד־פעמיות (2026-11-23, 2026-11-24)

הסקריפטים של החקירה ב־[`../results-why.md`](../results-why.md): למה הזוגות השפוטים לא שיפרו בהרבה, ומה כן משפר.
`st_prompts.py`, `fuse_ranks.py` ו־`judged_pairs.py` הם של ההשוואה למודלים של גוגל ([`../results-google.md`](../results-google.md)).
הם נשמרים כדי שאפשר יהיה לחזור על המספרים. אף אחד מהם אינו חלק מהצנרת.

- **מריצים מהשורש של המאגר,** במעבד.
- **הקלט מחוץ למאגר,** תחת `build/`: המפתח של החיפושים השפוטים (`build/judge-pick/key.tsv`), הדף כמו שהשופטים ראו
  אותו (`build/judge/run.jsonl`, `build/demo/run.jsonl`), הספרייה (`build/library/`), והפלט של הקרנלים
  (`build/kaggle-output/`). החיפושים של המשתמשים והטקסט של השורות לא נכנסים למאגר.

| קובץ | מה הוא בודק |
|---|---|
| [`page_rerank.py`](page_rerank.py) | שש השורות של הדף בסדר של מדרג (קובצי דירוג של `pool_rerank.py`), מול הדף כמו שהוא |
| [`page_rerank_onnx.py`](page_rerank_onnx.py) | קובץ ONNX של מדרג במעבד, על אותם דפים: הזמן לדף, וקובץ דירוג ל־`page_rerank.py` |
| [`OrtScore.java`](OrtScore.java) | אותו קובץ ב־ONNX Runtime של האפליקציה (`java -cp <onnxruntime.jar> OrtScore.java model.onnx ids.tsv scores.tsv 4`) |
| [`cut_vocabulary.py`](cut_vocabulary.py) | קובץ ה־ONNX של המדרג רק עם האסימונים שהספרייה משתמשת בהם, ובדיקה שהציונים לא השתנו |
| [`rerank_tune.py`](rerank_tune.py) | מדרג קטן שמכוונן על הציונים של שני שלישים מהחיפושים השפוטים, על השליש שלא ראה |
| [`query_vectors.py`](query_vectors.py) | וקטורי השאילתות כמו שהאפליקציה מחשבת אותם (`build/why/qvec-int8.npz`) |
| [`memory.py`](memory.py) | זיכרון של החיפושים השפוטים: כל חיפוש מול כל האחרים, וכמה הוא מדבר במקומות אחרים |
| [`vectors.py`](vectors.py) | הווקטורים של מודל לשאילתות ולמועמדים של מאגר, קלט לשתי הבדיקות הבאות |
| [`projection.py`](projection.py) | הטלה ליניארית על וקטורים קפואים, מהציונים של השופטים |
| [`distill_map.py`](distill_map.py) | מפה ליניארית על וקטורים קפואים, מהציונים של מדרג גדול על חיפושים שלא נשפטו |
| [`st_prompts.py`](st_prompts.py) | מודל ממשפחה אחרת עם הוראות אחרות לפני השאילתה והשורה ([`../results-google.md`](../results-google.md)) |
| [`fuse_ranks.py`](fuse_ranks.py) | קובצי דירוג של כמה מודלים כאחד: הציונים מתוקננים ומחוברים |
| [`sefaria/`](sefaria/README.md) | הנתונים של ספריא: הנושאים, המקורות שלהם, והחיבור לשורות של הספרייה ([`../results-sefaria.md`](../results-sefaria.md)) |
| [`collection/`](collection/README.md) | האוסף: החיבור לשורות של הספרייה, ומה `tune3` יודע ממנו ([`../results-collection.md`](../results-collection.md)) |
| [`marks_reach.py`](marks_reach.py) | כמה מהחיפושים חוזרים אצל אותו אדם, וכמה מהם עשה גם אדם אחר: לאן זיכרון של סימונים היה מגיע |
| [`marks_transfer.py`](marks_transfer.py) | כשאותו צורך חוזר, האם הסימונים של הפעם הקודמת נכונים גם עכשיו |
| [`votes.py`](votes.py) | סימונים על התוצאות של דף, והדף הבא בסדר של השאילתה המוזזת לפיהם ([`../results-votes.md`](../results-votes.md)) |
| [`votes_app.py`](votes_app.py) | אותו כלל במנועים של התוכנה, על כל הספרייה: כותב את החיפושים ל־[`Votes.kt`](../../search-order/harness/Votes.kt) ומודד את מה שהוא מחזיר |
| [`marks_memory.py`](marks_memory.py) | זיכרון של הסימונים של כל אדם, לפי סדר הזמנים: באיזה חיפושים הוא היה פועל, ומה הכלל שלו עושה שם |
| [`line_lengths.py`](line_lengths.py) | אורכי השורות של הספרייה מול מה שהמודל קורא, ואורכי השורות שקיבלו ציון ([`../results-sefaria.md`](../results-sefaria.md), Patot) |
| [`judged_pairs.py`](judged_pairs.py) | מודלים זוג מול זוג על החיפושים השפוטים, עם המקורות הידועים: טובה ראשונה, מקור ראשון, ומאיזה חלק של הספרייה |
| [`outside_judged.py`](outside_judged.py) | חיפושים אמיתיים ששופט חיצוני (Claude Opus 5.5) שפט, מהחבילה שליד האוסף הפרטי: הקטעים השפוטים כשורות שלנו, בלי מה שרק המנוע של זית מצא, ושני מודלים שמדרגים אותם זה מול זה |
| [`material_cover.py`](material_cover.py) | חומר האימון מול מה שמחפשים: איך מנוסחות השאילתות של כל קובץ ושל כל מבחן, כמה קרוב כל חיפוש לשאילתה הקרובה ביותר בחומר, והאם הרווח של קובץ יושב ליד השאילתות שלו; וגם המבחן של חיפושי המשוב שאף מודל לא למד מהם ([`../results-material.md`](../results-material.md)) |
| [`graded_measure.py`](graded_measure.py) | כל החיפושים האמיתיים המדורגים יחד, מודל מול מודל: טובה ראשונה מול הרעש, ו־NDCG@10 מול שגיאת התקן שלו |
| [`dense_vectors.py`](dense_vectors.py) | הווקטורים הקפואים של מודל (`vectors.py`) תחת ההטלה של `project_model.py`, בלי להטמיע שוב: הדירוג של המאגר, ווקטורים של int8 למועמדים שלו, כקלט ל־`pack_ranks.py` ([`../results-single.md`](../results-single.md)) |
| [`long_lines.py`](long_lines.py) | השורות שארוכות ממה שהמודל קורא: כמה מהטקסט של הספרייה אחרי החיתוך, איפה מודל שם שורה טובה ארוכה, ומה משתנה כשלשורה ארוכה יש וקטור לכל חלון, בחיפושים המדורגים ובמבחנים שנשמרו בצד ([`../results-long-lines.md`](../results-long-lines.md)) |
| [`window_lists.py`](window_lists.py) | מה החלונות של השורות הארוכות עושים לרשימה של חיפוש בכל הספרייה, בחיפוש מדויק בווקטורים של חבילה ולפני שיש אינדקס: מכמה שורות באים 150 הווקטורים הקרובים, וכמה מהשורות הראשונות עומדות במקומן בגלל חלון מאוחר ([`../results-long-lines.md`](../results-long-lines.md)) |

</div>
