package com.example.ondevicekyc

import android.content.Context
import android.graphics.Bitmap
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel

class MonolithicKYCPipeline(private val context: Context) {
    private var interpreter: Interpreter
    private var selfieIdx: Int
    private var docIdx: Int
    private val faceDetector = FaceBoxDetector(context)

    init {
        val assetManager = context.assets
        val fileDescriptor = assetManager.openFd("kyc_monolithic_pipeline.tflite")
        val inputStream = FileInputStream(fileDescriptor.fileDescriptor)
        val fileChannel = inputStream.channel
        val startOffset = fileDescriptor.startOffset
        val declaredLength = fileDescriptor.declaredLength
        val modelBuffer = fileChannel.map(FileChannel.MapMode.READ_ONLY, startOffset, declaredLength)

        val options = Interpreter.Options()
        options.setNumThreads(4)
        interpreter = Interpreter(modelBuffer, options)

        selfieIdx = (0 until interpreter.inputTensorCount)
            .firstOrNull { interpreter.getInputTensor(it).name().contains("selfie_image") }
            ?: throw IllegalStateException("No input tensor named *selfie_image* in model")
        docIdx = (0 until interpreter.inputTensorCount)
            .firstOrNull { interpreter.getInputTensor(it).name().contains("document_image") }
            ?: throw IllegalStateException("No input tensor named *document_image* in model")

        // The document tensor is compiled as [1, 1, 1, 3] by default due to dynamic shapes.
        // We MUST resize it to our actual target (1080x1920) before allocating tensors!
        interpreter.resizeInput(docIdx, intArrayOf(1, 1080, 1920, 3))
        interpreter.allocateTensors()

        val signatureOutputs = interpreter.getSignatureOutputs(SIGNATURE_KEY).toSet()
        val missing = REQUIRED_OUTPUTS.filterNot { it in signatureOutputs }
        require(missing.isEmpty()) { "Model missing signature outputs: $missing" }
    }

    companion object {
        private const val SIGNATURE_KEY = "serving_default"
        private val REQUIRED_OUTPUTS = listOf(
            "final_risk_score", "doc_class_probs", "doc_confidence",
            "tamper_score", "liveness_score", "match_score", "face_found"
        )
    }

    fun runKYC(docBitmap: Bitmap, selfieBitmap: Bitmap): KYCResult {
        // Contract (configs/preprocessing.md): float32, RGB, raw [0, 255], NHWC.
        val docBuffer = convertBitmapToByteBufferFloat(Bitmap.createScaledBitmap(docBitmap, 1920, 1080, true), 1920, 1080)
        val selfieBuffer = convertBitmapToByteBufferFloat(Bitmap.createScaledBitmap(selfieBitmap, 224, 224, true), 224, 224)

        // Real face detection happens here in Kotlin (MediaPipe) -- the TFLite
        // monolith no longer has its own face detector (action_6 was a dummy
        // stub that always returned the same hardcoded box). The detected box
        // is passed in as data; a null result means "no face found", which
        // falls back to a full-frame box on the model side and zeroes
        // face_found so match_score can't be trusted for that side.
        val docBox = faceDetector.detect(docBitmap)
        val selfieBox = faceDetector.detect(selfieBitmap)
        val zeroBox = floatArrayOf(0f, 0f, 1f, 1f)

        val inputs = mapOf(
            "document_image" to docBuffer,
            "selfie_image" to selfieBuffer,
            "document_face_box" to arrayOf(docBox ?: zeroBox),
            "document_face_found" to floatArrayOf(if (docBox != null) 1f else 0f),
            "selfie_face_box" to arrayOf(selfieBox ?: zeroBox),
            "selfie_face_found" to floatArrayOf(if (selfieBox != null) 1f else 0f)
        )
        // Resolve outputs by SIGNATURE NAME, never by tensor index.
        val outputs = mapOf(
            "final_risk_score" to Array(1) { FloatArray(3) },
            "doc_class_probs" to Array(1) { FloatArray(3) },
            "doc_confidence" to FloatArray(1),
            "tamper_score" to FloatArray(1),
            "liveness_score" to FloatArray(1),
            "match_score" to FloatArray(1),
            "face_found" to FloatArray(1)
        )

        interpreter.runSignature(inputs, outputs, SIGNATURE_KEY)

        @Suppress("UNCHECKED_CAST")
        fun matrix(key: String) = (outputs[key] as Array<FloatArray>)[0]
        fun scalar(key: String) = (outputs[key] as FloatArray)[0]

        return KYCResult(
            riskScores = matrix("final_risk_score"),
            docClassProbs = matrix("doc_class_probs"),
            docConfidence = scalar("doc_confidence"),
            tamperScore = scalar("tamper_score"),
            livenessScore = scalar("liveness_score"),
            matchScore = scalar("match_score"),
            faceFound = scalar("face_found") >= 0.5f
        )
    }

    private fun convertBitmapToByteBufferFloat(bitmap: Bitmap, width: Int, height: Int): ByteBuffer {
        val byteBuffer = ByteBuffer.allocateDirect(4 * width * height * 3)
        byteBuffer.order(ByteOrder.nativeOrder())
        val intValues = IntArray(width * height)
        bitmap.getPixels(intValues, 0, width, 0, 0, width, height)
        var pixel = 0
        for (i in 0 until height) {
            for (j in 0 until width) {
                val valInt = intValues[pixel++]
                byteBuffer.putFloat(((valInt shr 16) and 0xFF).toFloat())
                byteBuffer.putFloat(((valInt shr 8) and 0xFF).toFloat())
                byteBuffer.putFloat((valInt and 0xFF).toFloat())
            }
        }
        return byteBuffer
    }

    fun close() {
        interpreter.close()
        faceDetector.close()
    }
}

data class KYCResult(
    val riskScores: FloatArray,      // [PASS, REVIEW, FAIL]
    val docClassProbs: FloatArray,   // [ID_CARD, PASSPORT, UNKNOWN]
    val docConfidence: Float,
    val tamperScore: Float,
    val livenessScore: Float,
    val matchScore: Float,
    val faceFound: Boolean
) {
    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (javaClass != other?.javaClass) return false
        other as KYCResult
        return riskScores.contentEquals(other.riskScores) &&
            docClassProbs.contentEquals(other.docClassProbs) &&
            docConfidence == other.docConfidence &&
            tamperScore == other.tamperScore &&
            livenessScore == other.livenessScore &&
            matchScore == other.matchScore &&
            faceFound == other.faceFound
    }

    override fun hashCode(): Int {
        var result = riskScores.contentHashCode()
        result = 31 * result + docClassProbs.contentHashCode()
        result = 31 * result + docConfidence.hashCode()
        result = 31 * result + tamperScore.hashCode()
        result = 31 * result + livenessScore.hashCode()
        result = 31 * result + matchScore.hashCode()
        result = 31 * result + faceFound.hashCode()
        return result
    }
}
