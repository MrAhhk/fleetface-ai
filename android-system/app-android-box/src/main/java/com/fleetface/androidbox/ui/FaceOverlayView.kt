package com.fleetface.androidbox.ui

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Rect
import android.graphics.RectF
import android.util.AttributeSet
import android.view.View

class FaceOverlayView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null
) : View(context, attrs) {

    private var srcWidth = 640
    private var srcHeight = 360
    private var mirrorX = true
    private var faceBox: Rect? = null
    private var label: String = ""
    private var subLabel: String = ""
    private var boxColor: Int = Color.parseColor("#22C55E")

    private val boxPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 5f
    }
    private val cornerPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 10f
        strokeCap = Paint.Cap.ROUND
    }
    private val pillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }
    private val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = 32f
        isFakeBoldText = true
    }
    private val subTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#E2E8F0")
        textSize = 24f
    }

    fun updateOverlay(
        frameW: Int,
        frameH: Int,
        box: Rect?,
        title: String,
        subtitle: String,
        color: Int,
        isFrontCamera: Boolean
    ) {
        srcWidth = frameW.coerceAtLeast(1)
        srcHeight = frameH.coerceAtLeast(1)
        faceBox = box?.let { Rect(it) }
        label = title
        subLabel = subtitle
        boxColor = color
        mirrorX = isFrontCamera
        postInvalidate()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val box = faceBox ?: return
        if (width == 0 || height == 0) return

        val scaleX = width.toFloat() / srcWidth
        val scaleY = height.toFloat() / srcHeight

        var left = box.left * scaleX
        var right = box.right * scaleX
        val top = box.top * scaleY
        val bottom = box.bottom * scaleY

        if (mirrorX) {
            val nl = width - right
            val nr = width - left
            left = nl
            right = nr
        }

        val rf = RectF(
            left.coerceIn(4f, width - 4f),
            top.coerceIn(4f, height - 4f),
            right.coerceIn(4f, width - 4f),
            bottom.coerceIn(4f, height - 4f)
        )

        boxPaint.color = boxColor
        cornerPaint.color = boxColor
        canvas.drawRoundRect(rf, 14f, 14f, boxPaint)

        // Corner ticks
        val cLen = ((rf.width()) * 0.18f).coerceIn(18f, 42f)
        canvas.drawLine(rf.left, rf.top, rf.left + cLen, rf.top, cornerPaint)
        canvas.drawLine(rf.left, rf.top, rf.left, rf.top + cLen, cornerPaint)
        canvas.drawLine(rf.right, rf.top, rf.right - cLen, rf.top, cornerPaint)
        canvas.drawLine(rf.right, rf.top, rf.right, rf.top + cLen, cornerPaint)
        canvas.drawLine(rf.left, rf.bottom, rf.left + cLen, rf.bottom, cornerPaint)
        canvas.drawLine(rf.left, rf.bottom, rf.left, rf.bottom - cLen, cornerPaint)
        canvas.drawLine(rf.right, rf.bottom, rf.right - cLen, rf.bottom, cornerPaint)
        canvas.drawLine(rf.right, rf.bottom, rf.right, rf.bottom - cLen, cornerPaint)

        if (label.isNotBlank()) {
            val pad = 14f
            val tw = maxOf(textPaint.measureText(label), subTextPaint.measureText(subLabel))
            val pillW = (tw + pad * 2).coerceAtLeast(220f)
            val pillH = if (subLabel.isNotBlank()) 78f else 48f
            val pl = rf.left.coerceIn(8f, (width - pillW - 8f).coerceAtLeast(8f))
            val pt = (rf.top - pillH - 8f).coerceAtLeast(8f)

            pillPaint.color = Color.argb(225, Color.red(boxColor), Color.green(boxColor), Color.blue(boxColor))
            canvas.drawRoundRect(RectF(pl, pt, pl + pillW, pt + pillH), 12f, 12f, pillPaint)
            canvas.drawText(label, pl + pad, pt + 34f, textPaint)
            if (subLabel.isNotBlank()) {
                canvas.drawText(subLabel, pl + pad, pt + 66f, subTextPaint)
            }
        }
    }
}
