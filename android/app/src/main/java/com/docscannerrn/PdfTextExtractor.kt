package com.docscannerrn

import java.io.File
import java.text.Normalizer
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

/**
 * Reads the text of a PDF together with where each word sits on the page, written from scratch
 * (standard Java/Kotlin only, on top of the PDF reader in [PdfMerger]).
 *
 * It runs the pages' drawing instructions (content streams) the way a viewer does, but instead of
 * painting glyphs it records them: which character (via the font's ToUnicode map or its encoding),
 * where (text matrix × current transform), and how wide (the font's widths). Glyphs are then joined
 * into words.
 *
 * Word boxes are returned as fractions (0..1) of the page *as displayed* (crop box, /Rotate applied),
 * top-left origin, so the caller can lay them over a rendered page image of any size.
 *
 * Pages without any text (scans saved as pictures) come back empty; the caller can OCR those.
 */
class PdfTextExtractor {

    class Word(val text: String, val x0: Float, val y0: Float, val x1: Float, val y1: Float)
    class PageText(val words: List<Word>)

    private companion object {
        // Widths (1/1000 em) of ASCII 32..126 for the standard PDF fonts, which files often use without a /Widths table.
        private val HELV = intArrayOf(278, 278, 355, 556, 556, 889, 667, 191, 333, 333, 389, 584, 278, 333, 278, 278, 556, 556, 556, 556, 556, 556, 556, 556, 556, 556, 278, 278, 584, 584, 584, 556, 1015, 667, 667, 722, 722, 667, 611, 778, 722, 278, 500, 667, 556, 833, 722, 778, 667, 778, 722, 667, 611, 722, 667, 944, 667, 667, 611, 278, 278, 278, 469, 556, 333, 556, 556, 500, 556, 556, 278, 556, 556, 222, 222, 500, 222, 833, 556, 556, 556, 556, 333, 500, 278, 556, 500, 722, 500, 500, 500, 334, 260, 334, 584)
        private val HELVB = intArrayOf(278, 333, 474, 556, 556, 889, 722, 238, 333, 333, 389, 584, 278, 333, 278, 278, 556, 556, 556, 556, 556, 556, 556, 556, 556, 556, 333, 333, 584, 584, 584, 611, 975, 722, 722, 722, 722, 667, 611, 778, 722, 278, 556, 722, 611, 833, 722, 778, 667, 778, 722, 667, 611, 722, 667, 944, 667, 667, 611, 333, 278, 333, 584, 556, 333, 556, 611, 556, 611, 556, 333, 611, 611, 278, 278, 556, 278, 889, 611, 611, 611, 611, 389, 556, 333, 611, 556, 778, 556, 556, 500, 389, 280, 389, 584)
        private val TIMES = intArrayOf(250, 333, 408, 500, 500, 833, 778, 180, 333, 333, 500, 564, 250, 333, 250, 278, 500, 500, 500, 500, 500, 500, 500, 500, 500, 500, 278, 278, 564, 564, 564, 444, 921, 722, 667, 667, 722, 611, 556, 722, 722, 333, 389, 722, 611, 889, 722, 722, 556, 722, 667, 556, 611, 722, 722, 944, 722, 722, 611, 333, 278, 333, 469, 500, 333, 444, 500, 444, 500, 444, 333, 500, 500, 278, 278, 500, 278, 778, 500, 500, 500, 500, 333, 389, 278, 500, 500, 722, 500, 500, 444, 480, 200, 480, 541)
        private val TIMESB = intArrayOf(250, 333, 555, 500, 500, 1000, 833, 278, 333, 333, 500, 570, 250, 333, 250, 278, 500, 500, 500, 500, 500, 500, 500, 500, 500, 500, 333, 333, 570, 570, 570, 500, 930, 722, 667, 722, 722, 667, 611, 778, 778, 389, 500, 778, 667, 944, 722, 778, 611, 778, 722, 556, 667, 722, 722, 1000, 722, 722, 667, 333, 278, 333, 581, 500, 333, 500, 556, 444, 556, 444, 333, 500, 556, 278, 333, 556, 278, 833, 556, 500, 556, 556, 444, 389, 333, 556, 500, 722, 500, 500, 444, 394, 220, 394, 520)
    }

    /** Built-in metrics for the 14 standard fonts (by /BaseFont name); null if not one of them. */
    private fun standardWidth(base: String, c: Int): Double? {
        val b = base.substringAfter('+')
        if (b.startsWith("Courier")) return 600.0
        val t = when {
            b.startsWith("Helvetica") || b.startsWith("Arial") -> if (b.contains("Bold")) HELVB else HELV
            b.startsWith("Times") -> if (b.contains("Bold")) TIMESB else TIMES
            else -> return null
        }
        return if (c in 32..126) t[c - 32].toDouble() else 500.0
    }

    private val merger = PdfMerger()
    private lateinit var doc: PdfMerger.Doc

    // ======================================================================= pages

    /** All pages of [file], in order. Encrypted or unreadable files throw. */
    fun extract(file: File): List<PageText> {
        doc = merger.open(file.name, file.readBytes())
        val root = doc.resolve(doc.trailer?.get("Root")) as? PdfMerger.PDict ?: return emptyList()
        val out = ArrayList<PageText>()
        val seen = HashSet<Int>()
        fun walk(ref: Any?, inh: Map<String, Any>, depth: Int) {
            if (depth > 64) return
            val num = (ref as? PdfMerger.PRef)?.num ?: -1
            if (num >= 0 && !seen.add(num)) return
            val node = doc.resolve(ref) as? PdfMerger.PDict ?: return
            val here = HashMap(inh)
            for (k in listOf("Resources", "MediaBox", "CropBox", "Rotate")) node[k]?.let { here[k] = it }
            val kids = doc.resolve(node["Kids"]) as? PdfMerger.PArr
            if (kids != null && (node["Type"] as? PdfMerger.PName)?.n != "Page") {
                for (k in kids.items) walk(k, here, depth + 1)
            } else {
                out.add(try { page(node, here) } catch (e: Exception) { PageText(emptyList()) })
            }
        }
        walk(root["Pages"], emptyMap(), 0)
        return out
    }

    private fun nums(o: Any?): DoubleArray? {
        val a = doc.resolve(o) as? PdfMerger.PArr ?: return null
        return a.items.map { num(it) }.toDoubleArray()
    }

    private fun num(o: Any?): Double = (doc.resolve(o) as? PdfMerger.PRaw)?.text()?.toDoubleOrNull() ?: 0.0

    private fun page(node: PdfMerger.PDict, inh: Map<String, Any>): PageText {
        val media = nums(inh["MediaBox"])?.takeIf { it.size == 4 } ?: doubleArrayOf(0.0, 0.0, 612.0, 792.0)
        val crop = nums(inh["CropBox"])?.takeIf { it.size == 4 } ?: media
        val box = doubleArrayOf(min(crop[0], crop[2]), min(crop[1], crop[3]), max(crop[0], crop[2]), max(crop[1], crop[3]))
        val rotate = (((num(inh["Rotate"]).toInt() % 360) + 360) % 360)
        val res = doc.resolve(inh["Resources"]) as? PdfMerger.PDict

        val glyphs = ArrayList<Glyph>()
        val content = contentOf(node["Contents"])
        if (content.isNotEmpty()) run(content, res, Matrix(), glyphs, 0, HashSet())
        val words = toWords(glyphs)

        // user space -> fraction of the displayed page
        val w = (box[2] - box[0]).coerceAtLeast(1.0); val h = (box[3] - box[1]).coerceAtLeast(1.0)
        fun norm(x: Double, y: Double): Pair<Double, Double> {
            val u = (x - box[0]) / w; val v = (box[3] - y) / h
            return when (rotate) {
                90 -> (1 - v) to u
                180 -> (1 - u) to (1 - v)
                270 -> v to (1 - u)
                else -> u to v
            }
        }
        val out = words.mapNotNull { wd ->
            val a = norm(wd.x0, wd.y0); val b = norm(wd.x1, wd.y1)
            val x0 = min(a.first, b.first); val x1 = max(a.first, b.first)
            val y0 = min(a.second, b.second); val y1 = max(a.second, b.second)
            if (x1 < 0 || y1 < 0 || x0 > 1 || y0 > 1) null    // outside the visible page
            else Word(wd.text, x0.toFloat(), y0.toFloat(), x1.toFloat(), y1.toFloat())
        }
        return PageText(out)
    }

    /** Page /Contents: one stream or an array of streams, decoded and joined. */
    private fun contentOf(c: Any?): ByteArray {
        val r = doc.resolve(c)
        val parts = when (r) {
            is PdfMerger.PStream -> listOf(r)
            is PdfMerger.PArr -> r.items.mapNotNull { doc.resolve(it) as? PdfMerger.PStream }
            else -> emptyList()
        }
        val out = java.io.ByteArrayOutputStream()
        for (p in parts) {
            try { out.write(doc.decode(p)) } catch (e: Exception) { }
            out.write('\n'.code)
        }
        return out.toByteArray()
    }

    // ======================================================================= matrices

    /** Affine matrix [a b c d e f] (PDF row-vector convention: p' = p × M). */
    private class Matrix(val a: Double = 1.0, val b: Double = 0.0, val c: Double = 0.0, val d: Double = 1.0, val e: Double = 0.0, val f: Double = 0.0) {
        fun times(m: Matrix) = Matrix(
            a * m.a + b * m.c, a * m.b + b * m.d,
            c * m.a + d * m.c, c * m.b + d * m.d,
            e * m.a + f * m.c + m.e, e * m.b + f * m.d + m.f)
        fun x(px: Double, py: Double) = px * a + py * c + e
        fun y(px: Double, py: Double) = px * b + py * d + f
    }

    // ======================================================================= fonts

    private class Font(
        val twoByte: Boolean,
        val toUnicode: Map<Int, String>?,
        val encoding: Array<String?>,        // 1-byte fonts: code -> text
        val widths: (Int) -> Double,         // glyph width in text space units per 1 unit of font size
    )

    private val fontCache = HashMap<Any, Font>()

    private fun font(ref: Any?): Font? {
        val key: Any = (ref as? PdfMerger.PRef)?.num ?: (ref ?: return null)
        fontCache[key]?.let { return it }
        val d = doc.resolve(ref) as? PdfMerger.PDict ?: return null
        val f = try { buildFont(d) } catch (e: Exception) { null } ?: return null
        fontCache[key] = f
        return f
    }

    private fun buildFont(d: PdfMerger.PDict): Font {
        val sub = (d["Subtype"] as? PdfMerger.PName)?.n ?: "Type1"
        val toUni = (doc.resolve(d["ToUnicode"]) as? PdfMerger.PStream)?.let { parseCMap(it) }
        if (sub == "Type0") {
            val desc = (doc.resolve(d["DescendantFonts"]) as? PdfMerger.PArr)?.items?.firstOrNull()?.let { doc.resolve(it) as? PdfMerger.PDict }
            val dw = desc?.get("DW")?.let { num(it) } ?: 1000.0
            val wmap = HashMap<Int, Double>()
            (doc.resolve(desc?.get("W")) as? PdfMerger.PArr)?.items?.let { items ->
                var i = 0
                while (i < items.size) {
                    val first = num(items[i]).toInt()
                    val next = doc.resolve(items.getOrNull(i + 1))
                    if (next is PdfMerger.PArr) {
                        for ((k, w) in next.items.withIndex()) wmap[first + k] = num(w)
                        i += 2
                    } else {
                        val last = num(next).toInt(); val w = num(items.getOrNull(i + 2))
                        if (last - first in 0..65535) for (c in first..last) wmap[c] = w
                        i += 3
                    }
                }
            }
            return Font(true, toUni, arrayOfNulls(256)) { c -> (wmap[c] ?: dw) / 1000.0 }
        }
        // simple font: 1-byte codes
        val first = num(d["FirstChar"]).toInt()
        val ws = nums(d["Widths"])
        val fd = doc.resolve(d["FontDescriptor"]) as? PdfMerger.PDict
        val missing = fd?.get("MissingWidth")?.let { num(it) }?.takeIf { it > 0 } ?: 500.0
        val scale = if (sub == "Type3") (nums(d["FontMatrix"])?.getOrNull(0) ?: 0.001) else 0.001
        val base = (d["BaseFont"] as? PdfMerger.PName)?.n ?: ""
        val mono = base.contains("Courier", true)
        val enc = encodingOf(d)
        return Font(false, toUni, enc) { c ->
            val w = if (ws != null && c - first in ws.indices) ws[c - first]
                    else standardWidth(base, c) ?: if (mono) 600.0 else missing
            w * scale
        }
    }

    private fun encodingOf(d: PdfMerger.PDict): Array<String?> {
        val e = doc.resolve(d["Encoding"])
        val baseName = when (e) {
            is PdfMerger.PName -> e.n
            is PdfMerger.PDict -> (e["BaseEncoding"] as? PdfMerger.PName)?.n ?: "StandardEncoding"
            else -> "StandardEncoding"
        }
        val t = arrayOfNulls<String>(256)
        for (c in 32 until 256) t[c] = base(baseName, c)
        if (e is PdfMerger.PDict) (doc.resolve(e["Differences"]) as? PdfMerger.PArr)?.let { diff ->
            var code = 0
            for (it in diff.items) {
                val r = doc.resolve(it)
                when (r) {
                    is PdfMerger.PRaw -> code = r.text().toDoubleOrNull()?.toInt() ?: code
                    is PdfMerger.PName -> { if (code in 0..255) glyphName(r.n)?.let { g -> t[code] = g }; code++ }
                }
            }
        }
        return t
    }

    /** Base encodings: printable ASCII is the same in all; the rest follows Windows-1252 / Latin-1. */
    private fun base(name: String, c: Int): String? {
        if (name == "StandardEncoding") {
            if (c == 0x27) return "’"; if (c == 0x60) return "‘"
        }
        if (c in 32..126) return c.toChar().toString()
        if (name == "WinAnsiEncoding" || name == "StandardEncoding" || name == "MacRomanEncoding") {
            val s = String(byteArrayOf(c.toByte()), charset("windows-1252"))
            return if (s == "�") null else s
        }
        return String(byteArrayOf(c.toByte()), Charsets.ISO_8859_1)
    }

    private val GLYPHS = mapOf(
        "space" to " ", "exclam" to "!", "quotedbl" to "\"", "numbersign" to "#", "dollar" to "$", "percent" to "%",
        "ampersand" to "&", "quotesingle" to "'", "parenleft" to "(", "parenright" to ")", "asterisk" to "*",
        "plus" to "+", "comma" to ",", "hyphen" to "-", "period" to ".", "slash" to "/", "colon" to ":",
        "semicolon" to ";", "less" to "<", "equal" to "=", "greater" to ">", "question" to "?", "at" to "@",
        "bracketleft" to "[", "backslash" to "\\", "bracketright" to "]", "asciicircum" to "^", "underscore" to "_",
        "grave" to "`", "braceleft" to "{", "bar" to "|", "braceright" to "}", "asciitilde" to "~",
        "quoteright" to "’", "quoteleft" to "‘", "quotedblleft" to "“", "quotedblright" to "”",
        "endash" to "–", "emdash" to "—", "bullet" to "•", "fi" to "fi", "fl" to "fl", "ff" to "ff",
        "ffi" to "ffi", "ffl" to "ffl", "dotlessi" to "ı", "minus" to "-", "copyright" to "©",
        "registered" to "®", "degree" to "°", "ellipsis" to "…", "trademark" to "™",
        "zero" to "0", "one" to "1", "two" to "2", "three" to "3", "four" to "4", "five" to "5", "six" to "6",
        "seven" to "7", "eight" to "8", "nine" to "9", "nbspace" to " ", "periodcentered" to "·",
        "quotesinglbase" to "‚", "quotedblbase" to "„", "dagger" to "†", "section" to "§",
        "paragraph" to "¶", "germandbls" to "ß", "ae" to "æ", "AE" to "Æ", "oe" to "œ",
        "OE" to "Œ", "oslash" to "ø", "Oslash" to "Ø", "multiply" to "×", "divide" to "÷",
    )
    private val MARKS = mapOf("acute" to "́", "grave" to "̀", "circumflex" to "̂", "dieresis" to "̈",
        "tilde" to "̃", "ring" to "̊", "cedilla" to "̧", "caron" to "̌")

    private fun glyphName(raw: String): String? {
        val n = raw.substringBefore('.').substringBefore('_')
        GLYPHS[n]?.let { return it }
        if (n.length == 1) return n
        if (n.startsWith("uni") && n.length >= 7) return n.substring(3).chunked(4).mapNotNull { it.toIntOrNull(16)?.toChar() }.joinToString("")
        if (n.startsWith("u") && n.length in 5..7) n.substring(1).toIntOrNull(16)?.let { return String(Character.toChars(it)) }
        for ((m, comb) in MARKS) if (n.length == m.length + 1 && n.endsWith(m)) return Normalizer.normalize(n.substring(0, 1) + comb, Normalizer.Form.NFC)
        // Names that are just a number ("a97", "g12", "cid65"), as TeX bitmap and other Type3 fonts use: the code itself.
        Regex("^[A-Za-z]{1,3}(\\d{2,3})$").find(n)?.let { m ->
            val c = m.groupValues[1].toInt()
            return when (c) { 27 -> "ff"; 28 -> "fi"; 29 -> "fl"; 30 -> "ffi"; 31 -> "ffl"; in 32..126, in 160..255 -> c.toChar().toString(); else -> null }
        }
        return null
    }

    /** ToUnicode CMap: bfchar / bfrange entries -> code to text. */
    private fun parseCMap(st: PdfMerger.PStream): Map<Int, String> {
        val text = String(try { doc.decode(st) } catch (e: Exception) { return emptyMap() }, Charsets.ISO_8859_1)
        val map = HashMap<Int, String>()
        fun hex(s: String): Int = s.trim('<', '>').toLongOrNull(16)?.toInt() ?: -1
        fun utf16(s: String): String {
            val h = s.trim('<', '>')
            val sb = StringBuilder()
            var i = 0
            while (i + 4 <= h.length) { sb.append(h.substring(i, i + 4).toInt(16).toChar()); i += 4 }
            if (h.length == 2) sb.append(h.toInt(16).toChar())
            return sb.toString()
        }
        val tok = Regex("<[0-9A-Fa-f\\s]*>|\\[|\\]|beginbfchar|endbfchar|beginbfrange|endbfrange|/[^\\s/<>\\[\\]()]+|[^\\s<>\\[\\]]+")
            .findAll(text).map { it.value.replace(Regex("\\s"), "") }.toList()
        var i = 0
        while (i < tok.size) {
            when (tok[i]) {
                "beginbfchar" -> {
                    i++
                    while (i + 1 < tok.size && tok[i] != "endbfchar") {
                        val c = hex(tok[i]); val dst = tok[i + 1]
                        if (c >= 0 && dst.startsWith("<")) map[c] = utf16(dst)
                        i += 2
                    }
                }
                "beginbfrange" -> {
                    i++
                    while (i + 2 < tok.size && tok[i] != "endbfrange") {
                        val lo = hex(tok[i]); val hi = hex(tok[i + 1])
                        if (tok[i + 2] == "[") {
                            var j = i + 3; var c = lo
                            while (j < tok.size && tok[j] != "]") { if (c >= 0) map[c] = utf16(tok[j]); c++; j++ }
                            i = j + 1
                        } else {
                            val dst = utf16(tok[i + 2])
                            if (lo >= 0 && hi >= lo && hi - lo < 65536 && dst.isNotEmpty()) {
                                for (c in lo..hi) map[c] = dst.dropLast(1) + (dst.last() + (c - lo))
                            }
                            i += 3
                        }
                    }
                }
            }
            i++
        }
        return map
    }

    // ======================================================================= content streams

    /** One drawn character: its text and its box in user space, plus baseline geometry for word grouping. */
    private class Glyph(val text: String, val x0: Double, val y0: Double, val x1: Double, val y1: Double,
                        val ox: Double, val oy: Double, val ex: Double, val ey: Double, val size: Double)

    private class TextState {
        var font: Font? = null; var size = 0.0
        var tc = 0.0; var tw = 0.0; var th = 1.0; var tl = 0.0; var rise = 0.0
        fun copy() = TextState().also { it.font = font; it.size = size; it.tc = tc; it.tw = tw; it.th = th; it.tl = tl; it.rise = rise }
    }

    private fun run(content: ByteArray, res: PdfMerger.PDict?, ctm0: Matrix, out: MutableList<Glyph>, depth: Int, forms: HashSet<Int>) {
        val ps = PdfMerger.Parser(content, 0) { null }
        val ops = ArrayList<Any>()
        var ctm = ctm0
        var ts = TextState()
        val stack = ArrayList<Pair<Matrix, TextState>>()
        var tm = Matrix(); var tlm = Matrix()
        val fonts = doc.resolve(res?.get("Font")) as? PdfMerger.PDict
        val xobjects = doc.resolve(res?.get("XObject")) as? PdfMerger.PDict

        fun n(i: Int) = (ops.getOrNull(i) as? PdfMerger.PRaw)?.text()?.toDoubleOrNull() ?: 0.0

        fun show(bytes: ByteArray) {
            val f = ts.font ?: return
            var i = 0
            while (i < bytes.size) {
                val code: Int
                if (f.twoByte && i + 1 < bytes.size) { code = ((bytes[i].toInt() and 0xFF) shl 8) or (bytes[i + 1].toInt() and 0xFF); i += 2 }
                else { code = bytes[i].toInt() and 0xFF; i++ }
                val text = f.toUnicode?.get(code) ?: if (!f.twoByte) f.encoding.getOrNull(code) else null
                val adv = (f.widths(code) * ts.size + ts.tc + (if (!f.twoByte && code == 32) ts.tw else 0.0)) * ts.th
                val m = tm.times(ctm)
                if (text != null && text.isNotEmpty()) {
                    val lo = ts.rise - 0.22 * ts.size; val hi = ts.rise + 0.78 * ts.size
                    val xs = doubleArrayOf(m.x(0.0, lo), m.x(adv, lo), m.x(adv, hi), m.x(0.0, hi))
                    val ys = doubleArrayOf(m.y(0.0, lo), m.y(adv, lo), m.y(adv, hi), m.y(0.0, hi))
                    val size = hypot(m.x(0.0, ts.size) - m.x(0.0, 0.0), m.y(0.0, ts.size) - m.y(0.0, 0.0))
                    out.add(Glyph(text, xs.min(), ys.min(), xs.max(), ys.max(),
                        m.x(0.0, ts.rise), m.y(0.0, ts.rise), m.x(adv, ts.rise), m.y(adv, ts.rise), size))
                }
                tm = Matrix(1.0, 0.0, 0.0, 1.0, adv, 0.0).times(tm)
            }
        }

        fun nextLine(tx: Double, ty: Double) {
            tlm = Matrix(1.0, 0.0, 0.0, 1.0, tx, ty).times(tlm); tm = tlm
        }

        while (true) {
            ps.skipWs()
            if (ps.p >= content.size) break
            val o = try { ps.parse() } catch (e: Exception) { break }
            val op = (o as? PdfMerger.PRaw)?.text()
            val isOp = op != null && op.isNotEmpty() && (op[0].isLetter() || op[0] == '\'' || op[0] == '"' || op[0] == '*') &&
                op != "true" && op != "false" && op != "null"
            if (!isOp) { ops.add(o); continue }
            try {
                when (op) {
                    "q" -> stack.add(ctm to ts.copy())
                    "Q" -> if (stack.isNotEmpty()) { val s = stack.removeAt(stack.size - 1); ctm = s.first; ts = s.second }
                    "cm" -> ctm = Matrix(n(0), n(1), n(2), n(3), n(4), n(5)).times(ctm)
                    "BT" -> { tm = Matrix(); tlm = Matrix() }
                    "Tf" -> {
                        ts.size = n(1)
                        val name = (ops.getOrNull(0) as? PdfMerger.PName)?.n
                        ts.font = name?.let { font(fonts?.get(it)) }
                    }
                    "Tc" -> ts.tc = n(0)
                    "Tw" -> ts.tw = n(0)
                    "Tz" -> ts.th = n(0) / 100.0
                    "TL" -> ts.tl = n(0)
                    "Ts" -> ts.rise = n(0)
                    "Td" -> nextLine(n(0), n(1))
                    "TD" -> { ts.tl = -n(1); nextLine(n(0), n(1)) }
                    "Tm" -> { tlm = Matrix(n(0), n(1), n(2), n(3), n(4), n(5)); tm = tlm }
                    "T*" -> nextLine(0.0, -ts.tl)
                    "Tj" -> strBytes(ops.lastOrNull())?.let { show(it) }
                    "'" -> { nextLine(0.0, -ts.tl); strBytes(ops.lastOrNull())?.let { show(it) } }
                    "\"" -> { ts.tw = n(0); ts.tc = n(1); nextLine(0.0, -ts.tl); strBytes(ops.lastOrNull())?.let { show(it) } }
                    "TJ" -> (ops.lastOrNull() as? PdfMerger.PArr)?.items?.forEach { it2 ->
                        val b = strBytes(it2)
                        if (b != null) show(b)
                        else {
                            val k = (it2 as? PdfMerger.PRaw)?.text()?.toDoubleOrNull() ?: 0.0
                            tm = Matrix(1.0, 0.0, 0.0, 1.0, -k / 1000.0 * ts.size * ts.th, 0.0).times(tm)
                        }
                    }
                    "Do" -> {
                        val name = (ops.getOrNull(0) as? PdfMerger.PName)?.n
                        val ref = name?.let { xobjects?.get(it) }
                        val refNum = (ref as? PdfMerger.PRef)?.num ?: -1
                        val xo = doc.resolve(ref) as? PdfMerger.PStream
                        if (xo != null && (xo.dict["Subtype"] as? PdfMerger.PName)?.n == "Form" && depth < 6 && (refNum < 0 || forms.add(refNum))) {
                            val fm = nums(xo.dict["Matrix"])?.takeIf { it.size == 6 }?.let { Matrix(it[0], it[1], it[2], it[3], it[4], it[5]) } ?: Matrix()
                            val fres = (doc.resolve(xo.dict["Resources"]) as? PdfMerger.PDict) ?: res
                            val data = try { doc.decode(xo) } catch (e: Exception) { ByteArray(0) }
                            run(data, fres, fm.times(ctm), out, depth + 1, forms)
                            if (refNum >= 0) forms.remove(refNum)
                        }
                    }
                    "BI" -> skipInlineImage(ps, content)
                }
            } catch (e: Exception) { }
            ops.clear()
        }
    }

    /** Inline image data is raw bytes: jump past "ID ... EI". */
    private fun skipInlineImage(ps: PdfMerger.Parser, b: ByteArray) {
        var i = ps.p
        while (i + 1 < b.size && !(b[i].toInt() == 'I'.code && b[i + 1].toInt() == 'D'.code && (i == 0 || isWs(b[i - 1])))) i++
        i += 3
        while (i + 2 < b.size) {
            if (isWs(b[i]) && b[i + 1].toInt() == 'E'.code && b[i + 2].toInt() == 'I'.code && (i + 3 >= b.size || isWs(b[i + 3]))) { i += 3; break }
            i++
        }
        ps.p = min(i, b.size)
    }

    private fun isWs(x: Byte): Boolean { val c = x.toInt() and 0xFF; return c == 0 || c == 9 || c == 10 || c == 12 || c == 13 || c == 32 }

    /** The bytes of a PDF string token: (literal) with escapes, or <hex>. */
    private fun strBytes(o: Any?): ByteArray? {
        val raw = (o as? PdfMerger.PRaw)?.b ?: return null
        if (raw.isEmpty()) return null
        if (raw[0].toInt() == '<'.code) {
            val h = String(raw, Charsets.ISO_8859_1).trim('<', '>').filter { Character.digit(it, 16) >= 0 }
            val hh = if (h.length % 2 == 1) h + "0" else h
            return ByteArray(hh.length / 2) { hh.substring(it * 2, it * 2 + 2).toInt(16).toByte() }
        }
        if (raw[0].toInt() != '('.code) return null
        val out = java.io.ByteArrayOutputStream(raw.size)
        var i = 1
        val end = if (raw.last().toInt() == ')'.code) raw.size - 1 else raw.size
        while (i < end) {
            val c = raw[i].toInt() and 0xFF
            if (c != '\\'.code) { out.write(c); i++; continue }
            i++
            if (i >= end) break
            val e = raw[i].toInt() and 0xFF
            when (e) {
                'n'.code -> { out.write(10); i++ }
                'r'.code -> { out.write(13); i++ }
                't'.code -> { out.write(9); i++ }
                'b'.code -> { out.write(8); i++ }
                'f'.code -> { out.write(12); i++ }
                13 -> { i++; if (i < end && raw[i].toInt() == 10) i++ }   // line continuation
                10 -> i++
                in '0'.code..'7'.code -> {
                    var v = 0; var k = 0
                    while (k < 3 && i < end && (raw[i].toInt() and 0xFF) in '0'.code..'7'.code) { v = v * 8 + (raw[i] - '0'.code.toByte()); i++; k++ }
                    out.write(v and 0xFF)
                }
                else -> { out.write(e); i++ }
            }
        }
        return out.toByteArray()
    }

    // ======================================================================= glyphs -> words

    /** Ligature characters (from ToUnicode maps) spelled out, so "ﬁnd" matches a search for "find". */
    private val LIGATURES = mapOf("\uFB00" to "ff", "\uFB01" to "fi", "\uFB02" to "fl", "\uFB03" to "ffi", "\uFB04" to "ffl", "\uFB05" to "st", "\uFB06" to "st")

    private class RawWord(val text: String, val x0: Double, val y0: Double, val x1: Double, val y1: Double)

    private fun toWords(gs: List<Glyph>): List<RawWord> {
        val words = ArrayList<RawWord>()
        val sb = StringBuilder()
        var x0 = 0.0; var y0 = 0.0; var x1 = 0.0; var y1 = 0.0
        var last: Glyph? = null
        fun flush() {
            if (sb.isNotBlank()) words.add(RawWord(sb.toString().trim(), x0, y0, x1, y1))
            sb.setLength(0); last = null
        }
        for (g in gs) {
            if (g.text.isBlank()) { flush(); continue }
            val l = last
            if (l != null) {
                // gap along the baseline direction and offset across it, in units of the font size
                val dx = l.ex - l.ox; val dy = l.ey - l.oy
                val len = hypot(dx, dy).takeIf { it > 1e-6 } ?: 1.0
                val ux = dx / len; val uy = dy / len
                val along = (g.ox - l.ex) * ux + (g.oy - l.ey) * uy
                val across = abs(-(g.oy - l.ey) * ux + (g.ox - l.ex) * uy)
                val s = max(l.size, 1e-6)
                if (along > 0.13 * s || along < -0.6 * s || across > 0.5 * s || abs(g.size - l.size) > 0.5 * s) flush()
            }
            if (sb.isEmpty()) { x0 = g.x0; y0 = g.y0; x1 = g.x1; y1 = g.y1 }
            else { x0 = min(x0, g.x0); y0 = min(y0, g.y0); x1 = max(x1, g.x1); y1 = max(y1, g.y1) }
            sb.append(LIGATURES[g.text] ?: g.text)
            last = g
        }
        flush()
        // a word written with a space inside (some PDFs) -> split on the spaces, sharing the box by length
        return words.flatMap { w ->
            val parts = w.text.split(Regex("\\s+")).filter { it.isNotEmpty() }
            if (parts.size <= 1) listOf(w) else {
                val total = w.text.length.toDouble(); var pos = 0
                parts.map { p ->
                    val st = w.text.indexOf(p, pos); pos = st + p.length
                    RawWord(p, w.x0 + (w.x1 - w.x0) * st / total, w.y0, w.x0 + (w.x1 - w.x0) * pos / total, w.y1)
                }
            }
        }
    }
}