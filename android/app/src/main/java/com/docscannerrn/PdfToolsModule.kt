package com.docscannerrn

import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.pdf.PdfRenderer
import android.os.ParcelFileDescriptor
import com.facebook.react.bridge.Arguments
import com.facebook.react.bridge.Promise
import com.facebook.react.bridge.ReactApplicationContext
import com.facebook.react.bridge.ReactContextBaseJavaModule
import com.facebook.react.bridge.ReactMethod
import com.facebook.react.bridge.ReadableArray
import java.io.File
import java.io.FileOutputStream
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * In-app PDF viewer support ("PdfTools" in JS):
 *  - page sizes and page images (Android PdfRenderer),
 *  - the text of every page with word positions (PdfTextExtractor, our own PDF text reader),
 *  - OCR of pages that have no text, e.g. scans saved as pictures (OcrEngine, OpenCV only).
 * Word positions are fractions (0..1) of the displayed page, so they fit any rendered size.
 */
class PdfToolsModule(private val reactContext: ReactApplicationContext) : ReactContextBaseJavaModule(reactContext) {

    override fun getName() = "PdfTools"

    companion object {
        /** PdfRenderer (pdfium) isn't safe to use from several threads at once. */
        private val RENDER_LOCK = Any()
        private const val OCR_DPI = 200f
        private const val OCR_MAX_PX = 2600
    }

    private fun <T> withPage(path: String, index: Int, block: (PdfRenderer.Page) -> T): T = synchronized(RENDER_LOCK) {
        ParcelFileDescriptor.open(File(path), ParcelFileDescriptor.MODE_READ_ONLY).use { fd ->
            PdfRenderer(fd).use { r ->
                if (index !in 0 until r.pageCount) throw IllegalArgumentException("No page $index")
                r.openPage(index).use { block(it) }
            }
        }
    }

    /** Page sizes in points (rotation applied): resolves [{ w, h }]. Rejects PDF_PROTECTED for password-locked files. */
    @ReactMethod
    fun getPageSizes(path: String, promise: Promise) {
        Thread {
            try {
                val arr = Arguments.createArray()
                synchronized(RENDER_LOCK) {
                    ParcelFileDescriptor.open(File(path), ParcelFileDescriptor.MODE_READ_ONLY).use { fd ->
                        PdfRenderer(fd).use { r ->
                            for (i in 0 until r.pageCount) r.openPage(i).use { p ->
                                arr.pushMap(Arguments.createMap().apply { putInt("w", p.width); putInt("h", p.height) })
                            }
                        }
                    }
                }
                promise.resolve(arr)
            } catch (e: SecurityException) {
                promise.reject("PDF_PROTECTED", "This PDF is password-protected.")
            } catch (e: Exception) {
                promise.reject("PDF_OPEN_FAILED", e.message ?: e.toString())
            }
        }.start()
    }

    /** Renders one page, [widthPx] wide, as a JPEG at [outPath] (reused if already there). Resolves outPath. */
    @ReactMethod
    fun renderPage(path: String, index: Int, widthPx: Int, outPath: String, promise: Promise) {
        Thread {
            try {
                val out = File(outPath)
                if (!out.exists() || out.lastModified() < File(path).lastModified()) {
                    out.parentFile?.mkdirs()
                    val bmp = withPage(path, index) { p -> renderBitmap(p, widthPx) }
                    FileOutputStream(out).use { bmp.compress(Bitmap.CompressFormat.JPEG, 88, it) }
                    bmp.recycle()
                }
                promise.resolve(outPath)
            } catch (e: Exception) {
                promise.reject("RENDER_FAILED", e.message ?: e.toString())
            }
        }.start()
    }

    private fun renderBitmap(p: PdfRenderer.Page, widthPx: Int): Bitmap {
        val w = max(1, widthPx)
        val h = max(1, (p.height.toFloat() / p.width * w).roundToInt())
        val bmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        bmp.eraseColor(Color.WHITE)
        p.render(bmp, null, null, PdfRenderer.Page.RENDER_MODE_FOR_DISPLAY)
        return bmp
    }

    /**
     * Text of every page with word boxes, as JSON (much faster over the bridge than maps):
     * { "pages": [ [ ["word", x0, y0, x1, y1], ... ], ... ], "error": null | "message" }.
     * A page with no words has no text layer (OCR it with ocrPage).
     */
    @ReactMethod
    fun extractText(path: String, promise: Promise) {
        Thread {
            val sb = StringBuilder("{\"pages\":[")
            var error: String? = null
            try {
                val pages = PdfTextExtractor().extract(File(path))
                for ((i, pg) in pages.withIndex()) {
                    if (i > 0) sb.append(',')
                    appendWords(sb, pg.words.map { Quad(it.text, it.x0, it.y0, it.x1, it.y1) })
                }
            } catch (e: Throwable) {
                // e.g. an encrypted file: its pages can still be OCR'd
                error = e.message ?: e.toString()
            }
            sb.append("],\"error\":").append(if (error == null) "null" else json(error)).append('}')
            promise.resolve(sb.toString())
        }.start()
    }

    /**
     * Reads one page with OCR (for scans without a text layer). Same JSON word format as one page of
     * extractText. Cached in [cacheDir] so a page is only read once.
     */
    @ReactMethod
    fun ocrPage(path: String, index: Int, cacheDir: String, promise: Promise) {
        Thread {
            try {
                val src = File(path)
                val key = "${src.absolutePath.hashCode().toUInt()}_${src.length()}_${src.lastModified()}_$index"
                val cache = File(cacheDir, "ocr_$key.json")
                if (cache.exists()) { promise.resolve(cache.readText()); return@Thread }
                val engine = OcrEngine.get(reactContext) ?: throw IllegalStateException("Text recognition is unavailable")
                val bmp = withPage(path, index) { p ->
                    renderBitmap(p, min(OCR_MAX_PX, (p.width / 72f * OCR_DPI).roundToInt()))
                }
                val w = bmp.width.toFloat(); val h = bmp.height.toFloat()
                val words = ArrayList<Quad>()
                try {
                    for (line in engine.recognize(bmp)) for (wd in line.words) {
                        val q = wd.quad
                        val xs = floatArrayOf(q[0], q[2], q[4], q[6]); val ys = floatArrayOf(q[1], q[3], q[5], q[7])
                        words.add(Quad(wd.text, xs.min() / w, ys.min() / h, xs.max() / w, ys.max() / h))
                    }
                } finally {
                    bmp.recycle()
                }
                val sb = StringBuilder()
                appendWords(sb, words)
                cache.parentFile?.mkdirs()
                cache.writeText(sb.toString())
                promise.resolve(sb.toString())
            } catch (e: Throwable) {
                promise.reject("OCR_FAILED", e.message ?: e.toString())
            }
        }.start()
    }

    /**
     * Splits a PDF without re-rendering: one output per entry of [partsJs] (each a list of 0-based page
     * numbers), written to the matching path of [outputsJs]. Resolves [{ path, pages, size }].
     * Rejects PDF_PROTECTED / PDF_UNREADABLE.
     */
    @ReactMethod
    fun splitPdf(path: String, name: String, partsJs: ReadableArray, outputsJs: ReadableArray, promise: Promise) {
        val parts = (0 until partsJs.size()).map { i ->
            val a = partsJs.getArray(i)
            IntArray(a?.size() ?: 0) { k -> a!!.getInt(k) }
        }
        val outs = (0 until outputsJs.size()).map { File(outputsJs.getString(it) ?: "") }
        Thread {
            try {
                if (parts.size != outs.size || parts.isEmpty()) throw IllegalArgumentException("Nothing to split")
                val counts = PdfMerger().split(File(path), name, parts, outs)
                val arr = Arguments.createArray()
                for ((i, f) in outs.withIndex()) arr.pushMap(Arguments.createMap().apply {
                    putString("path", f.absolutePath); putInt("pages", counts[i]); putDouble("size", f.length().toDouble())
                })
                promise.resolve(arr)
            } catch (e: PdfMerger.ProtectedPdfException) {
                outs.forEach { it.delete() }
                promise.reject("PDF_PROTECTED", "${e.fileName} is password-protected, so it can't be split.")
            } catch (e: PdfMerger.BadPdfException) {
                outs.forEach { it.delete() }
                promise.reject("PDF_UNREADABLE", "${e.fileName} couldn't be read. It may be damaged.")
            } catch (e: Throwable) {
                outs.forEach { it.delete() }
                promise.reject("SPLIT_FAILED", e.message ?: e.toString())
            }
        }.start()
    }

    private class Quad(val t: String, val x0: Float, val y0: Float, val x1: Float, val y1: Float)

    private fun appendWords(sb: StringBuilder, words: List<Quad>) {
        sb.append('[')
        for ((k, w) in words.withIndex()) {
            if (k > 0) sb.append(',')
            sb.append('[').append(json(w.t)).append(',')
                .append(f(w.x0)).append(',').append(f(w.y0)).append(',').append(f(w.x1)).append(',').append(f(w.y1)).append(']')
        }
        sb.append(']')
    }

    private fun f(v: Float) = String.format(java.util.Locale.US, "%.5f", if (v.isFinite()) v else 0f)

    private fun json(s: String): String {
        val sb = StringBuilder("\"")
        for (c in s) when {
            c == '"' -> sb.append("\\\"")
            c == '\\' -> sb.append("\\\\")
            c < ' ' -> sb.append(String.format("\\u%04x", c.code))
            else -> sb.append(c)
        }
        return sb.append('"').toString()
    }
}