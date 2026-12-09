import co.touchlab.kermit.Logger
import co.touchlab.kermit.Severity
import com.sun.net.httpserver.HttpExchange
import com.sun.net.httpserver.HttpServer
import io.github.kdroidfilter.seforimapp.features.search.semantic.DenseHit
import io.github.kdroidfilter.seforimapp.features.search.semantic.HybridSearchEngine
import io.github.kdroidfilter.seforimapp.features.search.semantic.IndependentSemanticSearch
import io.github.kdroidfilter.seforimapp.features.search.semantic.JointEmbeddingProvider
import io.github.kdroidfilter.seforimapp.features.search.semantic.OnnxEmbeddingProvider
import io.github.kdroidfilter.seforimapp.features.search.semantic.OpenModelSpec
import io.github.kdroidfilter.seforimapp.features.search.semantic.VectorIndexBuilder
import io.github.kdroidfilter.seforimapp.framework.search.LongQuerySearchEngine
import io.github.kdroidfilter.seforimapp.framework.search.PardesLexicon
import io.github.kdroidfilter.seforimlibrary.search.LineHit
import io.github.kdroidfilter.seforimlibrary.search.LuceneSearchEngine
import kotlinx.coroutines.Deferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.runBlocking
import org.json.JSONArray
import org.json.JSONObject
import org.jsoup.Jsoup
import java.io.File
import java.net.InetSocketAddress
import java.net.URLDecoder
import java.nio.file.Files
import java.nio.file.Path
import java.sql.DriverManager
import java.util.Properties
import java.util.concurrent.Executors

// One search in several models at once, side by side in a browser: the app's results page (its HybridSearchEngine) or
// the meaning side alone (IndependentSemanticSearch) of each pack named, or both, with the words' search alone beside
// them if asked, each line's place in the other columns marked (README.md, השוואת מודלים). A small web server on this
// computer, at http://127.0.0.1:8765/; its page is compare.html, which build.sh puts beside the classes. The packs share
// the library, its text index and its dictionary (Pardes's pardes-lexical.db, as the app); each opens its model and
// vectors as the app opens them, from the folders their two zips unpack to, with no link or copy of the library
// (Weights.kt makes a folder for each instead).
// With --batch, the same page written to one file for the queries of a list, to keep or to send: it holds the lines'
// text, so it stays out of the repository.
//
// args: the library's folder (seforim.db, seforim.db.lucene, lexical.db), then name=folder for each model, the folder
// holding a pack's pardes-model/ and pardes.vec.lucene/; then, as needed:
//   --port N                       the server's port (8765)
//   --batch queries.txt out.html   a query a line, with --mode page|meaning|both, --scope auto|base|all, --n N, --words
// Names of ASCII letters: Java misreads other letters in its arguments, so the queries come by the page or a file.

// As HybridSearchEngine's: the lines each side gives the fusion, and the words' first lines a short walk starts from
private const val CANDIDATES = 150
private const val DENSE_SEEDS = 64

// The words' distance the app searches with (Weights.kt, Eval.kt)
private const val NEAR = 5
private const val DEFAULT_PORT = 8765
private const val DEFAULT_LINES = 25
private const val MAX_TEXT = 700
private const val NANOS_PER_MILLI = 1_000_000
private const val DICTIONARY_BUILD_MILLIS = 30 * 60_000L

private fun millisSince(start: Long) = (System.nanoTime() - start) / NANOS_PER_MILLI

/** The library the models share: its words' search, and its lines and categories as the page shows them. */
private class Library(
    folder: Path,
) : AutoCloseable {
    val index: Path = folder.resolve("seforim.db.lucene")
    val release: String = folder.resolve("release_info.txt").takeIf { Files.isRegularFile(it) }?.let { Files.readString(it).trim() }.orEmpty()
    // As the app (AppCoreBindings): Pardes's fixed copy of lexical.db, built beside it the first time (minutes), not lexical.db
    val dictionary: Path =
        PardesLexicon.dictionaryFor(folder.resolve("lexical.db"), index).also { PardesLexicon.awaitBuild(DICTIONARY_BUILD_MILLIS) }
    val lexical = LongQuerySearchEngine(LuceneSearchEngine(index, null, dictionaryPath = dictionary))
    private val con = DriverManager.getConnection("jdbc:sqlite:${folder.resolve("seforim.db")}", Properties().apply { put("open_mode", "1") })
    private val lineSt =
        con.prepareStatement(
            "SELECT l.bookId, l.lineIndex, l.content, l.heRef, b.title, b.isBaseBook, b.categoryId FROM line l JOIN book b ON b.id = l.bookId WHERE l.id = ?",
        )
    private val categorySt = con.prepareStatement("SELECT parentId, title FROM category WHERE id = ?")
    private val categoryPaths = HashMap<Long, String>()

    class Line(
        val bookId: Long,
        val lineIndex: Int,
        val html: String,
        val ref: String,
        val book: String,
        val base: Boolean,
        val categoryId: Long,
    )

    fun line(id: Long): Line? =
        synchronized(this) {
            lineSt.setLong(1, id)
            lineSt.executeQuery().use { rs ->
                if (!rs.next()) return null
                Line(rs.getLong(1), rs.getInt(2), rs.getString(3).orEmpty(), rs.getString(4).orEmpty(), rs.getString(5).orEmpty(), rs.getInt(6) != 0, rs.getLong(7))
            }
        }

    /** The category's names from the library's root down, as the results page shows a line's books. */
    fun categoryPath(id: Long): String =
        synchronized(this) {
            categoryPaths.getOrPut(id) {
                val names = ArrayList<String>()
                var at: Long? = id
                while (at != null && at > 0 && names.size < MAX_DEPTH) {
                    categorySt.setLong(1, at)
                    at =
                        categorySt.executeQuery().use { rs ->
                            if (!rs.next()) return@use null
                            names += rs.getString(2).orEmpty()
                            rs.getLong(1).takeIf { !rs.wasNull() }
                        }
                }
                names.asReversed().joinToString(" › ")
            }
        }

    /** A line the dense side found and the words' side didn't, as the hybrid asks for it (Weights.kt). */
    fun hit(id: Long): LineHit? = line(id)?.let { LineHit(it.bookId, it.book, id, it.lineIndex, "", 0f, it.html) }

    override fun close() = con.close()

    private companion object {
        const val MAX_DEPTH = 32
    }
}

/** A pack: its model and vectors, searched alone ([dense]) and through the app's fusion with the words ([hybrid]). */
private class Model(
    val name: String,
    val spec: OpenModelSpec,
    val info: VectorIndexBuilder.Info,
    val dense: IndependentSemanticSearch,
    val hybrid: HybridSearchEngine,
)

// The pack in [folder] opened as IndependentSemanticSearch.open opens the one beside the library, and the app's hybrid
// over it and the library's words
private fun openModel(
    name: String,
    folder: Path,
    library: Library,
): Model {
    val spec =
        OpenModelSpec.read(folder.resolve(IndependentSemanticSearch.OPEN_MODEL_DIR_NAME))
            ?: error("$name: no ${IndependentSemanticSearch.OPEN_MODEL_DIR_NAME}/ with its manifest in $folder")
    val vectors = folder.resolve(VectorIndexBuilder.DIR_NAME)
    val info = VectorIndexBuilder.readInfo(vectors) ?: error("$name: no vector index in $vectors")
    // As the app: the vectors of another model would be compared with unrelated query vectors
    check(info.model == spec.id && info.dimension == spec.dimension) {
        "$name: $vectors was embedded with ${info.model} (${info.dimension} dims), the model is ${spec.id} (${spec.dimension})"
    }
    val provider = if (spec.joint != null) JointEmbeddingProvider.open(spec) else OnnxEmbeddingProvider.open(spec)
    val dense = IndependentSemanticSearch(vectors, provider, spec.hybridDenseWeight)
    val hybrid =
        HybridSearchEngine(
            library.lexical,
            library.index,
            { lineId, _ -> library.hit(lineId) },
            semanticConfigured = true,
            hebrewOnly = spec.hebrewOnly,
            openSemantic = { dense },
        )
    return Model(name, spec, info, dense, hybrid)
}

private class Comparison(
    private val library: Library,
    private val models: List<Model>,
) : AutoCloseable {
    fun info(): JSONObject =
        JSONObject().put("library", library.release).put(
            "models",
            JSONArray(
                models.map { m ->
                    JSONObject()
                        .put("name", m.name)
                        .put("model", m.spec.id)
                        .put("dimension", m.spec.dimension)
                        .put("weight", m.spec.hybridDenseWeight)
                        .put("lines", m.info.lines ?: 0L)
                        .put("release", m.info.dbRelease.orEmpty())
                },
            ),
        )

    /**
     * The columns of [query]: each model's results page as the app shows it, its meaning side alone, or both ([mode]),
     * in [scope] (auto: base books, and all books when the words find none there, as the app), [n] lines each, and the
     * words' search alone first when [words]. The models run at once, so each column's time is under the others' load.
     */
    fun search(
        query: String,
        mode: String,
        scope: String,
        n: Int,
        words: Boolean,
    ): JSONObject =
        runBlocking {
            val started = System.nanoTime()
            val baseOnly =
                when (scope) {
                    "base" -> true
                    "all" -> false
                    else -> (runCatching { library.lexical.computeFacets(query, NEAR, baseBookOnly = true)?.totalHits }.getOrNull() ?: 0L) > 0
                }
            // The words' first lines: where each line of a page came from, and where a short walk starts again
            val lexical = async(Dispatchers.IO) { lexicalHits(query, baseOnly, CANDIDATES) }
            val kinds = if (mode == "both") listOf("page", "meaning") else listOf(mode.takeIf { it == "meaning" } ?: "page")
            val columns =
                buildList {
                    if (words) add(async(Dispatchers.IO) { wordsColumn(query, baseOnly, n) })
                    models.forEach { m -> kinds.forEach { kind -> add(async(Dispatchers.Default) { modelColumn(m, kind, query, baseOnly, n, lexical) }) } }
                }.awaitAll()
            JSONObject()
                .put("query", query)
                .put("mode", mode)
                .put("scope", if (baseOnly) "base" else "all")
                .put("ms", millisSince(started))
                .put("columns", JSONArray(columns))
        }

    private suspend fun lexicalHits(
        query: String,
        baseOnly: Boolean,
        n: Int,
    ): List<LineHit> =
        runCatching { library.lexical.openSession(query, NEAR, baseBookOnly = baseOnly)?.use { it.nextPage(n, snippets = false)?.hits }.orEmpty() }
            .getOrDefault(emptyList())

    private suspend fun wordsColumn(
        query: String,
        baseOnly: Boolean,
        n: Int,
    ): JSONObject {
        val column = JSONObject().put("name", "מילים").put("model", "").put("kind", "words")
        val t = System.nanoTime()
        return runCatching {
            val hits = library.lexical.openSession(query, NEAR, baseBookOnly = baseOnly)?.use { it.nextPage(n, snippets = false) }
            column
                .put("ms", millisSince(t))
                .put("total", hits?.totalHits ?: 0L)
                .put("hits", JSONArray(hits?.hits.orEmpty().map { hitJson(it.lineId, null, null) }))
        }.getOrElse { column.put("error", it.message ?: it.javaClass.simpleName) }
    }

    private suspend fun modelColumn(
        m: Model,
        kind: String,
        query: String,
        baseOnly: Boolean,
        n: Int,
        lexical: Deferred<List<LineHit>>,
    ): JSONObject {
        val column = JSONObject().put("name", m.name).put("model", m.spec.id).put("kind", kind)
        return try {
            val t = System.nanoTime()
            if (kind == "meaning") {
                val hits = denseHits(m, query, baseOnly, lexical).take(n)
                column.put("ms", millisSince(t)).put("hits", JSONArray(hits.map { hitJson(it.lineId, it.score, null) }))
            } else {
                val page = m.hybrid.openSession(query, NEAR, baseBookOnly = baseOnly)?.use { it.nextPage(n, snippets = false)?.hits }.orEmpty()
                column.put("ms", millisSince(t))
                // Where each line came from: the words' first lines, the model's, or both, as the fusion had them
                val byWords = lexical.await().mapTo(HashSet()) { it.lineId }
                val byMeaning = denseHits(m, query, baseOnly, lexical).mapTo(HashSet()) { it.lineId }
                column.put("hits", JSONArray(page.map { hitJson(it.lineId, null, origin(it.lineId in byWords, it.lineId in byMeaning)) }))
            }
        } catch (e: Exception) {
            column.put("error", e.message ?: e.javaClass.simpleName)
        }
    }

    // The dense side's lines as the hybrid has them: again from the words' first lines when its walk came back short
    // (IndependentSemanticSearch.search), none for a query a model of Hebrew alone doesn't read
    private suspend fun denseHits(
        m: Model,
        query: String,
        baseOnly: Boolean,
        lexical: Deferred<List<LineHit>>,
    ): List<DenseHit> {
        if (m.spec.hebrewOnly && query.none { it in 'א'..'ת' }) return emptyList()
        var short = false
        val hits = m.dense.search(query, CANDIDATES, baseOnly, onShort = { short = true })
        if (!short) return hits
        return m.dense.search(query, CANDIDATES, baseOnly, seeds = lexical.await().take(DENSE_SEEDS).map { it.lineId })
    }

    private fun origin(
        byWords: Boolean,
        byMeaning: Boolean,
    ): String? =
        when {
            byWords && byMeaning -> "both"
            byWords -> "words"
            byMeaning -> "meaning"
            else -> null
        }

    private fun hitJson(
        id: Long,
        score: Float?,
        from: String?,
    ): JSONObject {
        val line = library.line(id) ?: return JSONObject().put("id", id).put("missing", true)
        val text = Jsoup.parseBodyFragment(line.html).text().let { if (it.length > MAX_TEXT) it.take(MAX_TEXT) + "…" else it }
        return JSONObject()
            .put("id", id)
            .put("book", line.book)
            .put("ref", line.ref.ifEmpty { line.book })
            .put("path", library.categoryPath(line.categoryId))
            .put("text", text)
            .put("base", line.base)
            .apply {
                score?.let { put("score", it.toDouble()) }
                from?.let { put("from", it) }
            }
    }

    override fun close() {
        models.forEach { runCatching { it.hybrid.close() } }
        library.close()
    }
}

private fun page(): String =
    Comparison::class.java.classLoader.getResource("compare.html")?.readText()
        ?: error("compare.html is not beside the classes: build with build.sh")

private fun params(raw: String?): Map<String, String> =
    raw.orEmpty().split('&').filter { it.isNotEmpty() }.associate {
        URLDecoder.decode(it.substringBefore('='), Charsets.UTF_8) to URLDecoder.decode(it.substringAfter('=', ""), Charsets.UTF_8)
    }

private fun send(
    ex: HttpExchange,
    status: Int,
    type: String,
    body: String,
) {
    val bytes = body.toByteArray(Charsets.UTF_8)
    ex.responseHeaders.add("Content-Type", type)
    ex.responseHeaders.add("Cache-Control", "no-store")
    ex.sendResponseHeaders(status, bytes.size.toLong())
    ex.responseBody.use { it.write(bytes) }
}

private fun handle(
    ex: HttpExchange,
    answer: (HttpExchange) -> Unit,
) {
    try {
        answer(ex)
    } catch (e: Exception) {
        runCatching { send(ex, 500, "text/plain; charset=utf-8", e.message ?: e.javaClass.simpleName) }
    } finally {
        ex.close()
    }
}

private fun serve(
    comparison: Comparison,
    port: Int,
) {
    val html = page()
    val json = "application/json; charset=utf-8"
    // This computer alone: the lines' text is the library's
    val server = HttpServer.create(InetSocketAddress("127.0.0.1", port), 0)
    server.executor = Executors.newFixedThreadPool(2)
    server.createContext("/") { ex ->
        handle(ex) { if (it.requestURI.path == "/") send(it, 200, "text/html; charset=utf-8", html) else send(it, 404, "text/plain", "not found") }
    }
    server.createContext("/info") { ex -> handle(ex) { send(it, 200, json, comparison.info().toString()) } }
    server.createContext("/search") { ex ->
        handle(ex) {
            val p = params(it.requestURI.rawQuery)
            val query = p["q"].orEmpty().trim()
            if (query.isEmpty()) {
                send(it, 400, "text/plain; charset=utf-8", "no query")
            } else {
                val n = (p["n"]?.toIntOrNull() ?: DEFAULT_LINES).coerceIn(1, CANDIDATES)
                send(it, 200, json, comparison.search(query, p["mode"] ?: "page", p["scope"] ?: "auto", n, p["words"] == "1").toString())
            }
        }
    }
    server.start()
    println("Open http://127.0.0.1:$port/ in a browser (Ctrl+C stops)")
}

// The page with the results of every query of [queries] in it, for reading without the server
private fun batch(
    comparison: Comparison,
    queries: File,
    out: File,
    options: Map<String, String>,
    words: Boolean,
) {
    val mode = options["mode"] ?: "page"
    val scope = options["scope"] ?: "auto"
    val n = (options["n"]?.toIntOrNull() ?: DEFAULT_LINES).coerceIn(1, CANDIDATES)
    val results = JSONArray()
    queries.readLines().map { it.trim() }.filter { it.isNotEmpty() && !it.startsWith("#") }.forEachIndexed { i, query ->
        val result = comparison.search(query, mode, scope, n, words)
        results.put(result)
        println("query ${i + 1}: ${result.getString("scope")}, ${result.getLong("ms")} ms")
    }
    // "</" in the text would close the script
    val data = JSONObject().put("info", comparison.info()).put("results", results).toString().replace("</", "<\\/")
    out.writeText(page().replace("</head>", "<script>window.COMPARE_STATIC = $data;</script>\n</head>"))
    println("wrote ${out.path}")
}

fun main(args: Array<String>) {
    // SeforimLibrary's debug log (each query's every form) kept out of the console, where the page's address is
    Logger.setMinSeverity(Severity.Info)
    val options = HashMap<String, String>()
    val folders = ArrayList<String>()
    var words = false
    var i = 0
    while (i < args.size) {
        when (val arg = args[i]) {
            "--words" -> words = true
            "--batch" -> {
                options["batch"] = args[i + 1]
                options["out"] = args[i + 2]
                i += 2
            }
            else ->
                if (arg.startsWith("--")) {
                    options[arg.removePrefix("--")] = args[i + 1]
                    i++
                } else {
                    folders += arg
                }
        }
        i++
    }
    require(folders.size >= 2) { "args: the library's folder, then name=pack folder for each model" }
    val library = Library(Path.of(folders.first()))
    println("library ${library.release}, dictionary ${library.dictionary.fileName}")
    val models =
        folders.drop(1).map { arg ->
            require('=' in arg) { "a model is name=folder: $arg" }
            val t = System.nanoTime()
            openModel(arg.substringBefore('='), Path.of(arg.substringAfter('=')), library).also { m ->
                // The model's first run is its slowest: made here, not in the first search's time
                m.dense.search("שלום", 1)
                println("${m.name}: ${m.spec.id}, ${m.spec.dimension} dims, ${m.info.lines} vectors, opened in ${millisSince(t)} ms")
            }
        }
    val comparison = Comparison(library, models)
    val batchFile = options["batch"]
    if (batchFile != null) {
        comparison.use { batch(it, File(batchFile), File(options.getValue("out")), options, words) }
    } else {
        Runtime.getRuntime().addShutdownHook(Thread { runCatching { comparison.close() } })
        serve(comparison, options["port"]?.toIntOrNull() ?: DEFAULT_PORT)
    }
}
