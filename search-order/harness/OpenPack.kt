import io.github.kdroidfilter.seforimapp.features.search.semantic.IndependentSemanticSearch
import io.github.kdroidfilter.seforimapp.features.search.semantic.OnnxEmbeddingProvider
import io.github.kdroidfilter.seforimapp.features.search.semantic.OpenModelSpec
import org.json.JSONObject
import java.io.File
import java.nio.file.Path

// A pack's two folders opened as the app opens them, and the queries of a file, a line each, searched in them: for
// each query a JSON line with its vector (the model's float vector) and the lines of the dense side, closest first.
// For knowing what a Pardes already released does with a pack before the pack is released: built with that release's
// semantic package in place of today's (eval-pool/results-single.md, לשחזור), it tells whether its code reads the
// model's manifest, its tokenizer and the index, and with an earlier output as the fourth argument, whether it finds
// what the other code found. It names only what the app has had since its first packs, so that it compiles with both.
//
// args: the folder that holds pardes-model/ and pardes.vec.lucene/, queries.txt, out.jsonl [an earlier out.jsonl]
private const val LINES = 150
private const val FIRST = 10

fun main(args: Array<String>) {
    val folder = Path.of(args[0])
    val spec =
        OpenModelSpec.read(folder.resolve(IndependentSemanticSearch.OPEN_MODEL_DIR_NAME))
            ?: error("no pardes-model.json in ${args[0]}")
    val model = OnnxEmbeddingProvider.open(spec)
    // The app gives the folder of its full-text index, and looks for the pack's two folders beside it
    val search = IndependentSemanticSearch.open(folder.resolve("seforim.db.lucene")) ?: error("this code does not open the pack")
    println("${spec.id}: ${spec.dimension} dimensions, the dense side's weight ${spec.hybridDenseWeight}")
    val earlier = args.getOrNull(3)?.let { path -> File(path).readLines().map(::JSONObject) }
    search.use {
        File(args[2]).bufferedWriter().use { out ->
            File(args[1]).readLines().filter { it.isNotBlank() }.forEachIndexed { i, query ->
                val vector = model.embedFloat(query)
                val lines = search.search(query, LINES).map { it.lineId }
                out.write("""{"vector": [${vector.joinToString(",")}], "lines": [${lines.joinToString(",")}]}""")
                out.newLine()
                val before = earlier?.getOrNull(i)
                if (before == null) {
                    println("query ${i + 1}: ${lines.size} lines")
                } else {
                    val vectorBefore = before.getJSONArray("vector").let { a -> FloatArray(a.length()) { a.getDouble(it).toFloat() } }
                    val linesBefore = before.getJSONArray("lines").let { a -> List(a.length()) { a.getLong(it) } }
                    println(
                        "query ${i + 1}: the vector ${if (vector.contentEquals(vectorBefore)) "the same" else "DIFFERS"}, " +
                            "the first $FIRST lines ${if (lines.take(FIRST) == linesBefore.take(FIRST)) "the same" else "DIFFER"}, " +
                            "${lines.toSet().intersect(linesBefore.toSet()).size} of ${lines.size} lines shared",
                    )
                }
            }
        }
    }
}
