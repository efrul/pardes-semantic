import io.github.kdroidfilter.seforimapp.features.search.semantic.HybridSearchEngine
import io.github.kdroidfilter.seforimapp.framework.search.LongQuerySearchEngine
import io.github.kdroidfilter.seforimlibrary.search.LineHit
import io.github.kdroidfilter.seforimlibrary.search.LuceneSearchEngine
import kotlinx.coroutines.runBlocking
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.nio.file.Path
import java.sql.DriverManager
import java.util.Properties

// The app's page under several weights of the dense side (the model's hybridDenseWeight), in one pass
// (eval-real/results-dense-weight.md): one library folder for each weight, the same library, index and model but for
// that number in pardes-model.json (links to the same files, and a copy of the json). Each search runs in the scope the
// app gives it, base books, and all books when the lexical facets find none there, through the app's own
// HybridSearchEngine, once for each folder.
//
// args: queries.tsv (id, group, query, expected), out.jsonl, then name=seforim.db for each folder
// Each line: the scope, and for each name the hybrid's first 25 line ids (eval-real/weight_pages.py measures them).
fun main(args: Array<String>): Unit =
    runBlocking {
        val folders = args.drop(2).map { it.substringBefore('=') to Path.of(it.substringAfter('=')) }
        val first = folders.first().second
        val firstIndex = Path.of("$first.lucene")
        val lexical = LongQuerySearchEngine(LuceneSearchEngine(firstIndex, null, dictionaryPath = firstIndex.resolveSibling("lexical.db")))
        val con = DriverManager.getConnection("jdbc:sqlite:$first", Properties().apply { put("open_mode", "1") })
        val st = con.prepareStatement("SELECT l.bookId, l.lineIndex, l.content, b.title FROM line l JOIN book b ON b.id = l.bookId WHERE l.id = ?")

        fun hit(lineId: Long): LineHit? =
            synchronized(st) {
                st.setLong(1, lineId)
                st.executeQuery().use { rs ->
                    if (!rs.next()) return null
                    LineHit(rs.getLong(1), rs.getString(4), lineId, rs.getInt(2), "", 0f, rs.getString(3))
                }
            }
        val engines = folders.map { (name, db) -> name to HybridSearchEngine(lexical, Path.of("$db.lucene")) { lineId, _ -> hit(lineId) } }
        File(args[1]).bufferedWriter().use { out ->
            File(args[0]).readLines().drop(1).filter { it.isNotBlank() }.forEach { line ->
                val (id, _, query, _) = line.split('\t')
                val baseOnly = (runCatching { lexical.computeFacets(query, 5, baseBookOnly = true)?.totalHits }.getOrNull() ?: 0L) > 0
                val pages = JSONObject()
                val t0 = System.nanoTime()
                engines.forEach { (name, hybrid) ->
                    val hits =
                        runCatching { hybrid.openSession(query, 5, baseBookOnly = baseOnly)?.use { it.nextPage(25, snippets = false)?.hits }.orEmpty() }
                            .getOrElse { pages.put("error", it.javaClass.simpleName); emptyList() }
                    pages.put(name, JSONArray(hits.map { it.lineId }))
                }
                out.write(JSONObject().put("id", id.toInt()).put("scope", if (baseOnly) "base" else "all").put("pages", pages).toString())
                out.newLine()
                out.flush()
                System.err.println("$id ${if (baseOnly) "base" else "all"} ${(System.nanoTime() - t0) / 1_000_000}ms")
            }
        }
        engines.forEach { it.second.close() }
    }
