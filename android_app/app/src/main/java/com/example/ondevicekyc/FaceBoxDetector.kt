package com.example.ondevicekyc

import android.content.Context
import android.graphics.Bitmap
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.facelandmarker.FaceLandmarker

/**
 * Real, working face detection for the KYC pipeline's face-match crop step.
 *
 * This replaces the previous approach of relying on a face detector baked
 * into the TFLite monolith (action_6), which was discovered on 2026-07-25 to
 * be a leftover placeholder ("SimpleFaceDetector") that always returned the
 * identical hardcoded box regardless of input -- face-match was silently
 * comparing near-garbage regions (a blank ID-card background vs a sliver of
 * ceiling) rather than actual faces. MediaPipe cannot run inside a TF graph,
 * so detection happens here in Kotlin and the resulting box is passed into
 * the interpreter as data (see MonolithicKYCPipeline.runKYC).
 *
 * A document photo's face is often a small fraction of the full captured
 * frame (the rest is card background/other side/table), which single-shot
 * detection at native resolution frequently misses. This mirrors that with a
 * full-frame pass first, then a 2x2 overlapping-tile fallback.
 */
class FaceBoxDetector(context: Context) {
    private val landmarker: FaceLandmarker

    init {
        val baseOptions = BaseOptions.builder().setModelAssetPath("face_landmarker.task").build()
        val options = FaceLandmarker.FaceLandmarkerOptions.builder()
            .setBaseOptions(baseOptions)
            .setRunningMode(RunningMode.IMAGE)
            .setNumFaces(1)
            .build()
        landmarker = FaceLandmarker.createFromOptions(context, options)
    }

    /** Normalized [y1, x1, y2, x2] box in the full [bitmap]'s coordinates with
     *  a 30% margin, or null if no face was found. */
    fun detect(bitmap: Bitmap): FloatArray? {
        detectInRegion(bitmap)?.let { return it }

        val tw = (bitmap.width * 0.6).toInt().coerceAtLeast(1)
        val th = (bitmap.height * 0.6).toInt().coerceAtLeast(1)
        val positions = listOf(
            0 to 0, (bitmap.width - tw) to 0,
            0 to (bitmap.height - th), (bitmap.width - tw) to (bitmap.height - th)
        )
        for ((tx, ty) in positions) {
            val tile = Bitmap.createBitmap(bitmap, tx, ty, tw, th)
            val box = detectInRegion(tile) ?: continue
            // box is [y1,x1,y2,x2] normalized within the tile; map back to
            // the full bitmap's normalized coordinates.
            return floatArrayOf(
                (ty + box[0] * th) / bitmap.height,
                (tx + box[1] * tw) / bitmap.width,
                (ty + box[2] * th) / bitmap.height,
                (tx + box[3] * tw) / bitmap.width,
            )
        }
        return null
    }

    private fun detectInRegion(bitmap: Bitmap): FloatArray? {
        val mpImage = BitmapImageBuilder(bitmap).build()
        val result = landmarker.detect(mpImage)
        val landmarks = result.faceLandmarks()
        if (landmarks.isEmpty()) return null
        val lms = landmarks[0]
        var minX = 1f; var minY = 1f; var maxX = 0f; var maxY = 0f
        for (lm in lms) {
            minX = minOf(minX, lm.x()); maxX = maxOf(maxX, lm.x())
            minY = minOf(minY, lm.y()); maxY = maxOf(maxY, lm.y())
        }
        val marginX = (maxX - minX) * 0.3f
        val marginY = (maxY - minY) * 0.3f
        return floatArrayOf(
            (minY - marginY).coerceIn(0f, 1f), (minX - marginX).coerceIn(0f, 1f),
            (maxY + marginY).coerceIn(0f, 1f), (maxX + marginX).coerceIn(0f, 1f),
        )
    }

    fun close() {
        landmarker.close()
    }
}
