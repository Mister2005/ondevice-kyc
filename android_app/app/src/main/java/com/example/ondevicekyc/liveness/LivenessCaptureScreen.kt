package com.example.ondevicekyc.liveness

import android.annotation.SuppressLint
import android.graphics.Bitmap
import android.graphics.Matrix
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalLifecycleOwner
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.facelandmarker.FaceLandmarker
import com.google.mediapipe.tasks.vision.facelandmarker.FaceLandmarkerResult
import java.util.concurrent.Executors

private const val FACE_LANDMARKER_MODEL_ASSET = "face_landmarker.task"

/**
 * Live front-camera capture screen that only yields a selfie once the user
 * has completed a randomized liveness challenge (blink or head-turn). See
 * [ChallengeController] for the anti-replay logic driving this.
 */
@Composable
fun LivenessCaptureScreen(onCaptured: (Bitmap) -> Unit, onCancelled: () -> Unit) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current

    var controller by remember { mutableStateOf(ChallengeController()) }
    var promptText by remember { mutableStateOf(promptFor(controller.currentChallenge())) }
    var statusText by remember { mutableStateOf<String?>(null) }

    val onCapturedState = rememberUpdatedState(onCaptured)
    var latestBitmap by remember { mutableStateOf<Bitmap?>(null) }
    var done by remember { mutableStateOf(false) }

    val faceLandmarker = remember {
        val baseOptions = BaseOptions.builder().setModelAssetPath(FACE_LANDMARKER_MODEL_ASSET).build()
        val options = FaceLandmarker.FaceLandmarkerOptions.builder()
            .setBaseOptions(baseOptions)
            .setRunningMode(RunningMode.LIVE_STREAM)
            .setNumFaces(1)
            .setResultListener { result: FaceLandmarkerResult, _ ->
                if (done) return@setResultListener
                val landmarks = result.faceLandmarks().firstOrNull()
                    ?.map { Landmark(it.x(), it.y()) }
                    ?: emptyList()

                when (val outcome = controller.processFrame(landmarks)) {
                    is ChallengeResult.InProgress -> {
                        statusText = null
                    }
                    is ChallengeResult.Completed -> {
                        done = true
                        latestBitmap?.let { onCapturedState.value(it) }
                    }
                    is ChallengeResult.Failed -> {
                        statusText = outcome.reason + " -- try again"
                        controller = ChallengeController()
                        promptText = promptFor(controller.currentChallenge())
                    }
                }
            }
            .setErrorListener { e -> statusText = "Face tracking error: ${e.message}" }
            .build()
        FaceLandmarker.createFromOptions(context, options)
    }

    DisposableEffect(Unit) {
        onDispose { faceLandmarker.close() }
    }

    Column(
        modifier = Modifier.fillMaxWidth().padding(16.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        Text(promptText, style = MaterialTheme.typography.titleMedium)
        statusText?.let { Text(it, style = MaterialTheme.typography.bodyMedium) }

        Box(modifier = Modifier.fillMaxWidth().aspectRatio(3f / 4f)) {
            CameraPreview(
                onFrame = { bitmap, timestampMs ->
                    latestBitmap = bitmap
                    if (!done) {
                        faceLandmarker.detectAsync(BitmapImageBuilder(bitmap).build(), timestampMs)
                    }
                },
                lifecycleOwner = lifecycleOwner
            )
        }
    }
}

private fun promptFor(challenge: ChallengeType): String = when (challenge) {
    ChallengeType.BLINK -> "Blink to verify you're here"
    ChallengeType.TURN -> "Slowly turn your head to one side"
}

@SuppressLint("UnsafeOptInUsageError")
@Composable
private fun CameraPreview(
    onFrame: (Bitmap, Long) -> Unit,
    lifecycleOwner: androidx.lifecycle.LifecycleOwner
) {
    val context = LocalContext.current
    val onFrameState = rememberUpdatedState(onFrame)
    val analysisExecutor = remember { Executors.newSingleThreadExecutor() }

    DisposableEffect(Unit) {
        onDispose { analysisExecutor.shutdown() }
    }

    AndroidView(
        modifier = Modifier.fillMaxWidth(),
        factory = { ctx ->
            val previewView = PreviewView(ctx)
            val cameraProviderFuture = ProcessCameraProvider.getInstance(ctx)
            cameraProviderFuture.addListener({
                val cameraProvider = cameraProviderFuture.get()
                val preview = Preview.Builder().build().also {
                    it.setSurfaceProvider(previewView.surfaceProvider)
                }
                val analysis = ImageAnalysis.Builder()
                    .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                    .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                    .build()
                analysis.setAnalyzer(analysisExecutor) { imageProxy ->
                    val bitmap = imageProxyToBitmap(imageProxy, mirror = true)
                    imageProxy.close()
                    if (bitmap != null) onFrameState.value(bitmap, System.currentTimeMillis())
                }
                cameraProvider.unbindAll()
                cameraProvider.bindToLifecycle(
                    lifecycleOwner, CameraSelector.DEFAULT_FRONT_CAMERA, preview, analysis
                )
            }, ContextCompat.getMainExecutor(ctx))
            previewView
        }
    )
}

/** Converts an RGBA_8888 [ImageProxy] into an upright, correctly-mirrored
 *  [Bitmap], applying the sensor rotation CameraX reports for this frame. */
private fun imageProxyToBitmap(imageProxy: ImageProxy, mirror: Boolean): Bitmap? {
    val plane = imageProxy.planes.getOrNull(0) ?: return null
    val buffer = plane.buffer
    val pixelStride = plane.pixelStride
    val rowStride = plane.rowStride
    val rowPadding = rowStride - pixelStride * imageProxy.width

    val bitmap = Bitmap.createBitmap(
        imageProxy.width + rowPadding / pixelStride, imageProxy.height, Bitmap.Config.ARGB_8888
    )
    bitmap.copyPixelsFromBuffer(buffer)
    val cropped = if (rowPadding == 0) bitmap else Bitmap.createBitmap(bitmap, 0, 0, imageProxy.width, imageProxy.height)

    val matrix = Matrix().apply {
        postRotate(imageProxy.imageInfo.rotationDegrees.toFloat())
        if (mirror) postScale(-1f, 1f)
    }
    return Bitmap.createBitmap(cropped, 0, 0, cropped.width, cropped.height, matrix, true)
}
