package com.fleetface.androidbox.ai

import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.Rect
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * PA 3: Lightweight Passive + Eye-Blink (EAR) Liveness Detection for Android Box.
 * Combines:
 *  1. Laplacian texture sharpness (printed/blurry spoof photos lose skin micro-texture)
 *  2. Screen glare / skin chroma spread (backlit phone screens exhibit bright specular glare)
 *  3. ML Kit Eye-Open Probability dynamics (blinking / natural micro-variation of eyes)
 */
class LivenessChecker {
    private val eyeHistory = ArrayDeque<Float>(10)

    fun reset() {
        eyeHistory.clear()
    }

    fun evaluate(
        frame: Bitmap,
        box: Rect,
        leftEyeOpenProb: Float?,
        rightEyeOpenProb: Float?,
        threshold: Float
    ): Pair<Boolean, Float> {
        val x1 = box.left.coerceIn(0, frame.width - 1)
        val y1 = box.top.coerceIn(0, frame.height - 1)
        val x2 = box.right.coerceIn(x1 + 1, frame.width)
        val y2 = box.bottom.coerceIn(y1 + 1, frame.height)
        if (x2 - x1 < 30 || y2 - y1 < 30) return Pair(false, 0f)

        val crop = Bitmap.createBitmap(frame, x1, y1, x2 - x1, y2 - y1)
        val roi = Bitmap.createScaledBitmap(crop, 64, 64, true)
        if (roi !== crop) crop.recycle()

        val size = 64
        val pixels = IntArray(size * size)
        roi.getPixels(pixels, 0, size, 0, 0, size, size)
        roi.recycle()

        val gray = FloatArray(size * size)
        var glareCount = 0
        var sumR = 0f
        var sumB = 0f
        var sumR2 = 0f
        var sumB2 = 0f
        val hsv = FloatArray(3)

        for (i in pixels.indices) {
            val p = pixels[i]
            val r = (p shr 16) and 0xFF
            val g = (p shr 8) and 0xFF
            val b = p and 0xFF
            gray[i] = 0.299f * r + 0.587f * g + 0.114f * b

            Color.RGBToHSV(r, g, b, hsv)
            if (hsv[2] > 0.96f && hsv[1] < 0.11f) glareCount++

            val cr = (r - g).toFloat()
            val cb = (b - g).toFloat()
            sumR += cr
            sumB += cb
            sumR2 += cr * cr
            sumB2 += cb * cb
        }

        // 1. Laplacian variance
        var lapSum = 0f
        var lapSum2 = 0f
        var lapCnt = 0
        for (y in 1 until size - 1) {
            for (x in 1 until size - 1) {
                val idx = y * size + x
                val lap = 4f * gray[idx] - gray[idx - 1] - gray[idx + 1] - gray[idx - size] - gray[idx + size]
                lapSum += lap
                lapSum2 += lap * lap
                lapCnt++
            }
        }
        val lapMean = lapSum / max(1, lapCnt)
        val lapVar = (lapSum2 / max(1, lapCnt)) - lapMean * lapMean
        val textureScore = when {
            lapVar < 22f -> (lapVar / 22f) * 0.45f
            lapVar <= 750f -> min(1f, 0.55f + ((lapVar - 22f) / 160f) * 0.45f)
            else -> max(0.35f, 1f - (lapVar - 750f) / 1600f)
        }

        // 2. Color richness & glare suppression
        val n = pixels.size.toFloat()
        val stdCr = kotlin.math.sqrt(max(0f, sumR2 / n - (sumR / n) * (sumR / n)))
        val stdCb = kotlin.math.sqrt(max(0f, sumB2 / n - (sumB / n) * (sumB / n)))
        val glareRatio = glareCount / n
        val colorRichness = min(1f, (stdCr + stdCb) / 22f)
        val colorScore = (colorRichness * (1f - min(0.85f, glareRatio * 4.5f))).coerceIn(0f, 1f)

        // 3. Eye-open probability / Blink dynamics (ML Kit EAR proxy)
        var eyeScore = 0.72f
        if (leftEyeOpenProb != null && rightEyeOpenProb != null) {
            val avgEye = (leftEyeOpenProb + rightEyeOpenProb) * 0.5f
            if (eyeHistory.size >= 10) eyeHistory.removeFirst()
            eyeHistory.addLast(avgEye)
            if (eyeHistory.size >= 3) {
                val minE = eyeHistory.minOrNull() ?: avgEye
                val maxE = eyeHistory.maxOrNull() ?: avgEye
                val span = abs(maxE - minE)
                eyeScore = when {
                    span >= 0.18f -> 1.0f // Clear blink detected!
                    span >= 0.03f -> 0.80f
                    else -> 0.55f // Completely frozen eyes (possible printed photo)
                }
            }
        }

        val finalScore = (0.40f * textureScore + 0.35f * colorScore + 0.25f * eyeScore).coerceIn(0f, 1f)
        return Pair(finalScore >= threshold, finalScore)
    }
}
