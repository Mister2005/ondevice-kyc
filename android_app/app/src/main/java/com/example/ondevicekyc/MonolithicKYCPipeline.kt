package com.example.ondevicekyc

import android.content.Context
import android.graphics.Bitmap
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel

class MonolithicKYCPipeline(context: Context) {
    private var interpreter: Interpreter
    private var selfieIdx: Int = 0
    private var docIdx: Int = 1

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

        selfieIdx = if (interpreter.getInputTensor(0).name().contains("selfie")) 0 else 1
        docIdx = 1 - selfieIdx

        // The document tensor is compiled as [1, 1, 1, 3] by default due to dynamic shapes.
        // We MUST resize it to our actual target (1080x1920) before allocating tensors!
        interpreter.resizeInput(docIdx, intArrayOf(1, 1080, 1920, 3))
        interpreter.allocateTensors()
    }

    fun runKYC(docBitmap: Bitmap, selfieBitmap: Bitmap): KYCResult {
        // Both tensors are float32 now (since we removed uint8 constraint) in range [0, 255]
        val docBuffer = convertBitmapToByteBufferFloat(Bitmap.createScaledBitmap(docBitmap, 1920, 1080, true), 1920, 1080)
        val selfieBuffer = convertBitmapToByteBufferFloat(Bitmap.createScaledBitmap(selfieBitmap, 224, 224, true), 224, 224)

        val inputs = arrayOfNulls<Any>(2)
        inputs[selfieIdx] = selfieBuffer
        inputs[docIdx] = docBuffer
        
        val outputCount = interpreter.outputTensorCount
        val outputs = mutableMapOf<Int, Any>()
        
        for (i in 0 until outputCount) {
            val shape = interpreter.getOutputTensor(i).shape()
            var flatSize = 1
            for (s in shape) flatSize *= s
            val buffer = ByteBuffer.allocateDirect(flatSize * 4).order(ByteOrder.nativeOrder())
            outputs[i] = buffer
        }

        interpreter.runForMultipleInputsOutputs(inputs, outputs)

        val res1 = outputs[0] as ByteBuffer
        res1.rewind()
        val riskScores = FloatArray(3)
        if (res1.capacity() >= 12) {
            res1.asFloatBuffer().get(riskScores)
        }

        val classProbs = FloatArray(3)
        if (outputCount > 1) {
            val res2 = outputs[1] as ByteBuffer
            res2.rewind()
            if (res2.capacity() >= 12) {
                res2.asFloatBuffer().get(classProbs)
            }
        }

        return KYCResult(riskScores, classProbs)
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
    }
}

data class KYCResult(
    val riskScores: FloatArray,
    val docClassProbs: FloatArray
) {
    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (javaClass != other?.javaClass) return false
        other as KYCResult
        if (!riskScores.contentEquals(other.riskScores)) return false
        if (!docClassProbs.contentEquals(other.docClassProbs)) return false
        return true
    }

    override fun hashCode(): Int {
        var result = riskScores.contentHashCode()
        result = 31 * result + docClassProbs.contentHashCode()
        return result
    }
}
