package com.fleetface.cloud.ai

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Matrix
import android.graphics.Rect
import com.fleetface.cloud.DriverProfile
import java.io.File
import java.io.FileOutputStream
import java.nio.FloatBuffer
import kotlin.math.atan2
import kotlin.math.sqrt

/**
 * PA 1: MobileFaceNet / SFace INT8 ONNX inference on Android Box via ONNX Runtime + NNAPI.
 * Input : (1, 3, 112, 112) float32 NCHW (BGR order matching OpenCV FaceRecognizerSF)
 * Output: 128-D L2-normalized embedding vector
 */
class MobileFaceNetEmbedder(context: Context) {
    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val session: OrtSession
    val accelerationLabel: String

    init {
        val modelFile = copyAssetToCache(context, "mobilefacenet_int8.onnx")
        var created: OrtSession? = null
        var accel = "ONNX CPU (INT8)"
        try {
            val opts = OrtSession.SessionOptions().apply {
                setIntraOpNumThreads(4)
                setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                addNnapi()
            }
            created = env.createSession(modelFile.absolutePath, opts)
            accel = "ONNX INT8 + NNAPI"
        } catch (_: Throwable) {
            val fallbackOpts = OrtSession.SessionOptions().apply {
                setIntraOpNumThreads(4)
                setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            }
            created = env.createSession(modelFile.absolutePath, fallbackOpts)
            accel = "ONNX CPU (INT8)"
        }
        session = created!!
        accelerationLabel = accel
    }

    private fun copyAssetToCache(context: Context, assetName: String): File {
        val outFile = File(context.filesDir, assetName)
        if (!outFile.exists() || outFile.length() < 1024L) {
            context.assets.open(assetName).use { input ->
                FileOutputStream(outFile).use { output ->
                    input.copyTo(output)
                }
            }
        }
        return outFile
    }

    /**
     * Aligns face using eye positions (optional rotation correction) and crops to 112x112.
     */
    fun alignAndCropFace(
        frame: Bitmap,
        box: Rect,
        leftEyeX: Float?,
        leftEyeY: Float?,
        rightEyeX: Float?,
        rightEyeY: Float?
    ): Bitmap {
        val padW = (box.width() * 0.12f).toInt()
        val padH = (box.height() * 0.12f).toInt()
        val x1 = (box.left - padW).coerceIn(0, frame.width - 1)
        val y1 = (box.top - padH).coerceIn(0, frame.height - 1)
        val x2 = (box.right + padW).coerceIn(x1 + 1, frame.width)
        val y2 = (box.bottom + padH).coerceIn(y1 + 1, frame.height)
        var crop = Bitmap.createBitmap(frame, x1, y1, x2 - x1, y2 - y1)

        if (leftEyeX != null && leftEyeY != null && rightEyeX != null && rightEyeY != null) {
            val dx = rightEyeX - leftEyeX
            val dy = rightEyeY - leftEyeY
            if (kotlin.math.abs(dx) > 5f) {
                val angleDeg = Math.toDegrees(atan2(dy.toDouble(), dx.toDouble())).toFloat()
                if (kotlin.math.abs(angleDeg) in 2f..35f) {
                    val m = Matrix().apply { postRotate(-angleDeg) }
                    val rotated = Bitmap.createBitmap(crop, 0, 0, crop.width, crop.height, m, true)
                    if (rotated !== crop) {
                        crop.recycle()
                        crop = rotated
                    }
                }
            }
        }

        val scaled = Bitmap.createScaledBitmap(crop, 112, 112, true)
        if (scaled !== crop) crop.recycle()
        return scaled
    }

    /**
     * Extracts 128-D L2-normalized embedding from a 112x112 aligned face bitmap.
     */
    fun extractEmbedding(aligned112: Bitmap): FloatArray {
        val w = 112
        val h = 112
        val pixels = IntArray(w * h)
        aligned112.getPixels(pixels, 0, w, 0, 0, w, h)

        // SFace/MobileFaceNet ONNX expects NCHW float32 BGR [0..255] (normalization is inside graph)
        val channelSize = w * h
        val floatData = FloatArray(3 * channelSize)
        for (i in 0 until channelSize) {
            val p = pixels[i]
            val r = ((p shr 16) and 0xFF).toFloat()
            val g = ((p shr 8) and 0xFF).toFloat()
            val b = (p and 0xFF).toFloat()
            floatData[i] = b
            floatData[channelSize + i] = g
            floatData[2 * channelSize + i] = r
        }

        val inputName = session.inputNames.iterator().next()
        val tensor = OnnxTensor.createTensor(
            env,
            FloatBuffer.wrap(floatData),
            longArrayOf(1, 3, h.toLong(), w.toLong())
        )
        tensor.use { t ->
            session.run(mapOf(inputName to t)).use { results ->
                val raw = results[0].value as Array<FloatArray>
                val emb = raw[0].copyOf()
                return l2Normalize(emb)
            }
        }
    }

    fun match(
        embedding: FloatArray,
        drivers: List<DriverProfile>,
        threshold: Float
    ): Pair<DriverProfile?, Float> {
        if (drivers.isEmpty()) return Pair(null, 0f)
        var bestDriver: DriverProfile? = null
        var bestSim = -1f
        for (d in drivers) {
            val sim = cosineSimilarity(embedding, d.embedding)
            if (sim > bestSim) {
                bestSim = sim
                bestDriver = d
            }
        }
        return if (bestSim >= threshold) Pair(bestDriver, bestSim) else Pair(null, bestSim)
    }

    fun close() {
        try {
            session.close()
        } catch (_: Exception) {
        }
    }

    companion object {
        fun l2Normalize(v: FloatArray): FloatArray {
            var sumSq = 0f
            for (x in v) sumSq += x * x
            val norm = sqrt(sumSq)
            if (norm > 1e-6f) {
                for (i in v.indices) v[i] /= norm
            }
            return v
        }

        fun cosineSimilarity(a: FloatArray, b: FloatArray): Float {
            val n = minOf(a.size, b.size)
            var dot = 0f
            for (i in 0 until n) dot += a[i] * b[i]
            return dot
        }

        fun meanEmbedding(list: List<FloatArray>): FloatArray {
            if (list.isEmpty()) return FloatArray(128)
            val dim = list[0].size
            val avg = FloatArray(dim)
            for (v in list) {
                for (i in 0 until dim) avg[i] += v[i]
            }
            for (i in 0 until dim) avg[i] /= list.size.toFloat()
            return l2Normalize(avg)
        }
    }
}