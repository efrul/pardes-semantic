<div dir="rtl">

# הכלים של בדיקת הסדר

הכלים שמאחורי [`docs/SEARCH_ORDER_ISSUES.md`](https://github.com/efrul/Pardes/blob/main/docs/SEARCH_ORDER_ISSUES.md) של פרדס: הרצת היסטוריית החיפושים דרך המנועים של
האפליקציה, ניתוח של ממה הרשימה בנויה, מיזוגים אחרים של אותם מועמדים, החיפוש הרגיל בהגדרות אחרות, ומעקב אחרי שורה אחת.

## הקבצים

| קובץ | מה הוא עושה |
|---|---|
| [`harness/History.kt`](harness/History.kt) | מריץ כל חיפוש של `history.tsv` בהיקף שבו נעשה (ספר שנבחר, ספרי יסוד, כל הספרים, מעבר אוטומטי), כמו `SearchResultViewModel`, עם `LongQuerySearchEngine` כמו באפליקציה |
| [`harness/Bm25.kt`](harness/Bm25.kt) | הצד הרגיל שוב, בהגדרות אחרות (k1, ‏b, ההכפלה של ספרי היסוד, דרישת קרבה), לשאילתות של jsonl של `Eval.kt` |
| [`harness/Bm25Knob.kt`](harness/Bm25Knob.kt), [`harness/bm25-knob.patch`](harness/bm25-knob.patch) | הכפתורים של `Bm25.kt`, ושלושת השינויים שהם דורשים בעותק של `LuceneSearchEngine.kt` (רק בבנייה כאן) |
| [`harness/Trace.kt`](harness/Trace.kt) | איפה שורות מסוימות עומדות בחיפוש אחד: ברגיל, בסמנטי וברשימה |
| [`harness/Terms.kt`](harness/Terms.kt) | הצורות של מילה במילון, ו־32 שהחיפוש הרגיל שומר מהן |
| [`harness/Embed.kt`](harness/Embed.kt) | הדמיון של שאילתה לטקסטים, כמו שהאפליקציה מטמיעה אותם |
| [`harness/Scope.kt`](harness/Scope.kt) | חיפושים בהיקפים של האפליקציה (ספרי יסוד, כל הספרים, קטגוריה מהשורה, לשונית של קטגוריה): המספר שמוצג, אורך הרשימה עד סופה, ממה העמוד הראשון בנוי והזמן של כל צד |
| [`harness/Knn.kt`](harness/Knn.kt) | החיפוש לפי משמעות עם מסנן של קטגוריה, בכל שדה: בלי מסנן, החיפוש המסונן של Lucene, ובדיקה של כל השורות (הזמן, וכמה מ־150 הקרובות באמת נמצאו) |
| [`harness/Mine.kt`](harness/Mine.kt) | לכל שאילתה של זוגות האימון, 100 השורות הראשונות של הצד הסמנטי בכל הספרייה, וציון השורה הנכונה: מהן נכרות דוגמאות שליליות קשות ([`../mine_hard_negatives.py`](../mine_hard_negatives.py)) |
| [`harness/Votes.kt`](harness/Votes.kt) | סימונים על השורות הראשונות של חיפוש: וקטור השאילתה מוזז לפיהם, והחיפוש רץ שוב במנועים של האפליקציה ([`../eval-pool/results-votes.md`](../eval-pool/results-votes.md)) |
| [`harness/QueryVectors.kt`](harness/QueryVectors.kt) | הווקטורים של שאילתות כמו שהאפליקציה מחשבת אותם, לבדיקה של סף שנמצא במודל האימון |
| [`harness/Weights.kt`](harness/Weights.kt) | העמוד של האפליקציה בכמה משקלים של הצד הסמנטי במעבר אחד: תיקיית ספרייה לכל משקל, זהות חוץ מ־`hybridDenseWeight` ([`../eval-real/results-dense-weight.md`](../eval-real/results-dense-weight.md)) |
| [`harness/OpenPack.kt`](harness/OpenPack.kt) | פותח את שתי התיקיות של חבילה כמו שהאפליקציה פותחת אותן, ומחפש בהן שאילתות בצד הסמנטי: הווקטור של כל שאילתה ו־150 השורות. נבנה גם לבדו מול הקוד של גרסה של פרדס שכבר יצאה, כדי לדעת מה היא עושה עם חבילה לפני שהחבילה מתפרסמת ([`../eval-pool/results-single.md`](../eval-pool/results-single.md), סעיף 7 ו"לשחזור") |
| [`harness/Compare.kt`](harness/Compare.kt), [`harness/compare.html`](harness/compare.html), [`compare.sh`](compare.sh) | חיפוש אחד בכמה מודלים בבת אחת, זה לצד זה בדפדפן: עמוד התוצאות של האפליקציה, או צד המשמעות לבדו, של כל חבילה, ואם רוצים גם החיפוש לפי המילים לבדו (למטה, [השוואת מודלים](#השוואת-מודלים)) |
| [`build.sh`](build.sh) | בונה את כל אלה (וגם את [`Eval.kt`](../eval-100/harness/Eval.kt)) בלי Gradle. מול `main` של פרדס מאז 8.12 הוא מביא גם את `LexiconConnection.kt` ושלושה jars של SQLDelight, שחבילת החיפוש הסמנטי צריכה מאז |
| [`history.py`](history.py) | מוציא את החיפושים מ־`user_settings.db` של זית ושל פרדס ל־`history.tsv` |
| [`analyze.py`](analyze.py) | ממה בנויה הרשימה בכל היקף, ודוח של כל חיפוש (`--report`) |
| [`fusions.py`](fusions.py) | מיזוגים אחרים של המועמדים, מול `grades.tsv` של eval-real ו־`expected.py` של eval-100 |
| [`bm25score.py`](bm25score.py) | הציונים של `Bm25.kt`, לבד וממוזג, ואורך השורות של הרגיל לפי ציון |
| [`order_common.py`](order_common.py) | מה שמשותף: ה־RRF, `verbatimKey`, `holdsQuote` ו־`keepLeaders` של `HybridSearchEngine`, ושורות הספרייה |

## בנייה

```
JAVA=<JDK 21>/bin/java bash build.sh <תיקייה>
```

צריך JDK 21, ‏`patch` ו־`curl`. ה־jars נלקחים מה־cache של Gradle, ואם אינם שם, מ־Maven Central. ב־Windows (Git Bash) התיקייה
צריכה להיות בנתיב של אותיות לטיניות בלבד: Java לא קורא נכון אותיות אחרות שמגיעות מה־shell. הבנייה כותבת את ה־classpath
ל־`<תיקייה>/classpath.txt`. התוכניות מדפיסות את יומן ה־debug של SeforimLibrary ל־stdout; את התוצאות הן כותבות לקבצים
(חוץ מ־`Trace.kt`, ששם מסננים את השורות שמתחילות ב־`Debug:`).

## הרצה

הספרייה היא של `v3-20261012193827` (`seforim.db`, `seforim.db.lucene`, `lexical.db`), ולידה `pardes-model/` ו־`pardes.vec.lucene/`.
להלן `CP="$(cat <תיקייה>/classpath.txt)"`.

**ההיסטוריה** (בעיות 1, 2 ו־6 עד 10 במסמך):
1. `python history.py out zayit=<...>/user_settings.db pardes=<...>/user_settings.db` (עם `--until "YYYY-MM-DD HH:MM"`
   כדי לעצור בזמן מסוים). `visit_history` שומר לכל חיפוש רק את הפעם האחרונה שבה נעשה, ולכן רשימה משתחזרת רק מאותו עותק של
   מסד הנתונים.
2. `"$JAVA" -cp "$CP" HistoryKt seforim.db out/history.tsv out/history.jsonl > /dev/null`: כמה שניות לחיפוש.
3. `python analyze.py out/history.jsonl out/history_meta.json seforim.db --report out/order.md`.

**מיזוגים אחרים** (בעיות 1, 2, 7 ו־9):
1. `Eval.kt` על השאילתות של eval-100 ‏(`queries.tsv`) ושל eval-real (ה־`harness.tsv` של [ה־README שלו](../eval-real/README.md)):
   `"$JAVA" -cp "$CP" EvalKt seforim.db queries.tsv e100.jsonl`, וכך `real.jsonl`.
2. `python fusions.py real.jsonl e100.jsonl seforim.db`; ‏`--diff "<שם>"` מפרט את החיפושים שמשתנים;
   `--trace <jsonl של History.kt> <lineIds>` מראה את המקום של שורות בכל מיזוג.

**החיפוש הרגיל בהגדרות אחרות** (בעיה 5): הגדרה היא `k1,b,boost[,near[,keep]]`. ההגדרות של המסמך:
`1.2,0.75,1;1.2,0.75,0;0.6,0.75,1;2.0,0.75,1;1.2,0,1;1.2,0.4,1;1.2,1.0,1;0.6,0.4,1;0.6,1.0,1;2.0,0.4,1;2.0,1.0,1;0.6,0,1;2.0,0,1;1.2,0.75,1,1;1.2,1.0,1,1;1.2,0.75,1,1,1`.
1. `"$JAVA" -cp "$CP" Bm25Kt seforim.db real.jsonl "<הגדרות>" bm25_real.jsonl > /dev/null`, וכך על `e100.jsonl`.
2. `python bm25score.py real.jsonl e100.jsonl bm25_real.jsonl bm25_e100.jsonl seforim.db`.

**היקפים וקטגוריות** (בעיה 11, ו־`IndependentSemanticSearch.searchField`): השאילתות בקובץ, שורה לכל אחת (Java בקונטיינר קורא עברית בארגומנטים כ־`?`).
- `"$JAVA" -cp "$CP" ScopeKt seforim.db queries.txt base,all,cat:13,tab:13 out.tsv 2500`: היקף `cat:<קטגוריה>` הוא קטגוריה שנבחרה בשורה (כל הספרים שבה),
  ו־`tab:<קטגוריה>` הוא הלשונית שלה מעל התוצאות (ספרי היסוד שבה). המספר האחרון הוא כמה תוצאות לטעון לכל היותר.
- `"$JAVA" -cp "$CP" KnnKt seforim.db queries.txt 432,63,1,44,13`: הקטגוריות לפי המזהה שלהן ב־`category`. עם `--add-modules jdk.incubator.vector` Lucene משתמש ב־SIMD.

**שורה אחת** (בעיות 2 עד 4):
- `"$JAVA" -cp "$CP" TraceKt seforim.db <lineIds> queries.txt`, שורה לכל חיפוש: `base:<שאילתה>` או `all:<שאילתה>`.
- `"$JAVA" -cp "$CP" TermsKt lexical.db words.txt out.txt`, שורה לכל מילה, ואחריה טאב וצורות לבדוק.
- `"$JAVA" -cp "$CP" EmbedKt pardes-model query.txt out.txt`: בשורה הראשונה השאילתה, ובכל שורה אחריה טקסט (ה־HTML של שורה, כמו שהוא שמור).

## השוואת מודלים

שרת קטן במחשב שלך: שאילתה אחת רצה בכמה חבילות בבת אחת, וכל חבילה מקבלת עמודה בדף. החבילות חולקות את הספרייה, את
האינדקס של הטקסט ואת המילון שלה, וכל אחת פותחת את המודל ואת הווקטורים שלה כמו שהאפליקציה פותחת אותם, עם `HybridSearchEngine`
של האפליקציה. בלי קישורים ובלי העתקה של הספרייה, ולכן זה עובד גם ב-Windows.

**מה צריך:**
1. הספרייה: התיקייה שיש בה `seforim.db`, ‏`seforim.db.lucene` ו־`lexical.db`, כמו התיקייה של הספרייה של פרדס. החיפוש במילים
   קורא את המילון של פרדס, `pardes-lexical.db`, כמו האפליקציה (`PardesLexicon`). אם הוא לא בתיקייה, או שהוא של ספרייה אחרת,
   הכלי בונה אותו שם לפני שהוא מתחיל, כמה דקות. בתיקייה של הספרייה של פרדס הוא כבר נמצא.
2. תיקייה לכל חבילה, ובה `pardes-model/` ו־`pardes.vec.lucene/`: מה שיוצא מ־`pardes-model.zip` ומ־`pardes.vec.lucene.zip`
   של השחרור שלה ב־[`semantic-*`](https://github.com/efrul/Pardes/releases) של פרדס (למשל `semantic-8-v3-20261012193827`
   ו־`semantic-f2-7-v3-20261012193827`), שני הקבצים בתוך אותה תיקייה. אפשר גם להצביע על חבילה שהאפליקציה כבר הורידה: התיקייה
   של הספרייה של פרדס, שבה שתי התיקיות האלה יושבות.
3. JDK 21, ו־Pardes עם SeforimLibrary: `git submodule update --init pardes` ואז `git -C pardes submodule update --init SeforimLibrary`,
   או `PARDES=<תיקייה של פרדס>`.

**הרצה:**

```
bash search-order/compare.sh <ספרייה> 8=<חבילה 8> 7=<חבילה 7>
```

ואז לפתוח ב־http://127.0.0.1:8765/. בפעם הראשונה הסקריפט בונה את הכלים עם `build.sh` לתוך `build/compare` (כמה דקות);
אחר כך הוא רק מריץ, ועם `REBUILD=1` בונה שוב. השם שלפני `=` הוא שם העמודה. `--port N` לפורט אחר. אפשר יותר משני מודלים,
וכל אחד צריך כמה מאות MB של זיכרון. השרת עונה רק למחשב עצמו.

**בדף:**
- **מה כל מודל מראה:** עמוד התוצאות כמו באפליקציה (המיזוג של המילים ושל המשמעות), צד המשמעות לבדו (150 השורות הקרובות
  במשמעות, עם הדמיון של כל אחת לשאילתה), או שניהם זה לצד זה.
- **ההיקף:** כמו שהאפליקציה בוחרת (ספרי היסוד, וכל הספרים כשבספרי היסוד אין למילים תוצאות), ספרי היסוד, או כל הספרים.
- **כמה שורות** בכל עמודה (25 עד 150), ו**החיפוש לפי המילים לבדו** כעמודה נוספת: מה שהאפליקציה מראה בלי חבילה.
- **בכל שורה:** המקום (הספר והמקום בו), הקטגוריה, הטקסט עם מילות השאילתה מסומנות (לחיצה פותחת אותו כולו), ותגים:
  בעמוד התוצאות, מאיפה השורה הגיעה (מילים, משמעות או שניהם, כלומר באיזו מ־150 השורות של כל צד היא הייתה); המקום של אותה
  שורה בכל עמודה אחרת (`7 · 4`: במקום 4 בעמודה 7); ו"רק כאן" לשורה שאין בשום עמודה אחרת. מעבר עם העכבר על שורה מסמן אותה
  בכל העמודות. בראש כל עמודה: כמה שורות יש לה משותפות עם כל עמודה אחרת, והזמן.
- **הזמנים** נמדדים כשכל המודלים רצים בבת אחת, ולכן הם גבוהים מזמן של מודל לבדו.
- השאילתה נשמרת בכתובת הדף, ולכן רענון או שמירה של הכתובת מחזירים אותה.

**כמה שאילתות לקובץ אחד:** `--batch queries.txt out.html`, שאילתה בכל שורה (שורה שמתחילה ב־`#` היא הערה), עם
`--mode page|meaning|both`, ‏`--scope auto|base|all`, ‏`--n N` ו־`--words`. התוצאה היא דף אחד שנפתח בלי השרת, עם רשימה
של השאילתות בראשו. יש בו את הטקסט של השורות, ולכן הוא נשאר מחוץ לריפו.

**ב־Windows (Git Bash):** הנתיבים ושמות העמודות באותיות לטיניות בלבד, כי Java לא קורא נכון אותיות אחרות בארגומנטים. מאותה
סיבה השאילתות מגיעות רק מהדף או מקובץ. `JAVA=<JDK 21>/bin/java` אם `java` שבנתיב אינו 21.

## מה נשאר מחוץ לריפו

ההיסטוריה של המשתמש וכל מה שנוצר ממנה (`history.tsv`, ה־jsonl, הדוח), וגם ה־jsonl של `Eval.kt` והדף של `Compare.kt --batch`,
שיש בהם קטעי טקסט של ספרים, וחלקם ספרים מודרניים שאינם נחלת הכלל.

</div>
