package com.example.ondevicekyc.liveness

import kotlin.math.abs
import kotlin.math.sqrt
import kotlin.random.Random

/** A single face landmark in normalized image coordinates ([0, 1]). */
data class Landmark(val x: Float, val y: Float)

/**
 * Indices into MediaPipe FaceLandmarker's 478-point face mesh (the first 468
 * points follow the canonical FaceMesh topology used across MediaPipe).
 */
object FaceLandmarkIndices {
    // Eye 1: upper lid, lower lid, outer corner, inner corner.
    const val EYE1_UPPER = 159
    const val EYE1_LOWER = 145
    const val EYE1_OUTER = 33
    const val EYE1_INNER = 133

    // Eye 2 (the other eye).
    const val EYE2_UPPER = 386
    const val EYE2_LOWER = 374
    const val EYE2_OUTER = 263
    const val EYE2_INNER = 362

    const val NOSE_TIP = 1
    const val CHEEK_A = 234
    const val CHEEK_B = 454

    // A handful of rigid, well-separated points used for the planar-homography
    // check. Chosen because they stay put on a real face regardless of
    // expression (unlike, say, mouth corners).
    val HOMOGRAPHY_POINTS = listOf(EYE1_OUTER, EYE1_INNER, EYE2_OUTER, EYE2_INNER, NOSE_TIP, CHEEK_A, CHEEK_B)
}

enum class ChallengeType { BLINK, TURN }

sealed class ChallengeResult {
    /** Challenge still in progress; UI should keep showing the prompt. */
    data class InProgress(val challenge: ChallengeType) : ChallengeResult()

    /** Challenge satisfied and passed the anti-replay planarity check. */
    data class Completed(val challenge: ChallengeType) : ChallengeResult()

    /** Challenge timed out, or (for TURN) motion looked planar -- likely a
     *  flat photo/screen rather than a real 3D face. Caller should restart. */
    data class Failed(val reason: String) : ChallengeResult()
}

private fun distance(a: Landmark, b: Landmark): Float {
    val dx = a.x - b.x
    val dy = a.y - b.y
    return sqrt(dx * dx + dy * dy)
}

private fun eyeAspectRatio(landmarks: List<Landmark>, upper: Int, lower: Int, outer: Int, inner: Int): Float {
    val vertical = distance(landmarks[upper], landmarks[lower])
    val horizontal = distance(landmarks[outer], landmarks[inner])
    if (horizontal < 1e-6f) return 1f
    return vertical / horizontal
}

/** Average eye-aspect-ratio across both eyes; lower means more closed. */
fun averageEyeAspectRatio(landmarks: List<Landmark>): Float {
    val ear1 = eyeAspectRatio(
        landmarks, FaceLandmarkIndices.EYE1_UPPER, FaceLandmarkIndices.EYE1_LOWER,
        FaceLandmarkIndices.EYE1_OUTER, FaceLandmarkIndices.EYE1_INNER
    )
    val ear2 = eyeAspectRatio(
        landmarks, FaceLandmarkIndices.EYE2_UPPER, FaceLandmarkIndices.EYE2_LOWER,
        FaceLandmarkIndices.EYE2_OUTER, FaceLandmarkIndices.EYE2_INNER
    )
    return (ear1 + ear2) / 2f
}

/**
 * Ratio of nose-to-cheek distances; ~1.0 when frontal, drifts away from 1.0
 * as the head turns to either side. Direction is not disambiguated (front
 * camera mirroring makes "left"/"right" ambiguous without knowing device
 * orientation conventions) -- any sufficiently large deviation counts as a
 * turn, which is all the anti-replay property below actually needs.
 */
fun yawRatio(landmarks: List<Landmark>): Float {
    val nose = landmarks[FaceLandmarkIndices.NOSE_TIP]
    val distA = distance(nose, landmarks[FaceLandmarkIndices.CHEEK_A])
    val distB = distance(nose, landmarks[FaceLandmarkIndices.CHEEK_B])
    if (distB < 1e-6f) return 1f
    return distA / distB
}

/**
 * Fits a homography mapping [src] points onto [dst] points via the direct
 * linear transform (least squares over an 8-parameter homography, h33 = 1),
 * then returns the mean reprojection error. A real, non-planar 3D face
 * rotating in front of the camera cannot be exactly explained by a single
 * homography -- the residual will be meaningfully larger than for a flat
 * photo or screen undergoing the same apparent motion.
 *
 * Requires at least 4 point correspondences.
 */
fun planarReprojectionError(src: List<Landmark>, dst: List<Landmark>): Float {
    require(src.size == dst.size && src.size >= 4) { "Need >= 4 matching points" }
    val n = src.size

    // Build the 2n x 8 system A*h = b for h = [h11 h12 h13 h21 h22 h23 h31 h32], h33 = 1.
    val a = Array(2 * n) { DoubleArray(8) }
    val b = DoubleArray(2 * n)
    for (i in 0 until n) {
        val x = src[i].x.toDouble(); val y = src[i].y.toDouble()
        val xp = dst[i].x.toDouble(); val yp = dst[i].y.toDouble()
        a[2 * i] = doubleArrayOf(x, y, 1.0, 0.0, 0.0, 0.0, -x * xp, -y * xp)
        b[2 * i] = xp
        a[2 * i + 1] = doubleArrayOf(0.0, 0.0, 0.0, x, y, 1.0, -x * yp, -y * yp)
        b[2 * i + 1] = yp
    }

    val h = solveLeastSquares(a, b) ?: return Float.MAX_VALUE

    var sumSqError = 0.0
    for (i in 0 until n) {
        val x = src[i].x.toDouble(); val y = src[i].y.toDouble()
        val denom = h[6] * x + h[7] * y + 1.0
        if (abs(denom) < 1e-9) return Float.MAX_VALUE
        val xProj = (h[0] * x + h[1] * y + h[2]) / denom
        val yProj = (h[3] * x + h[4] * y + h[5]) / denom
        val dx = xProj - dst[i].x
        val dy = yProj - dst[i].y
        sumSqError += dx * dx + dy * dy
    }
    return sqrt(sumSqError / n).toFloat()
}

/** Solves the normal equations (Aᵀ A) h = Aᵀ b via Gaussian elimination with
 *  partial pivoting. Returns null if the system is singular. */
private fun solveLeastSquares(a: Array<DoubleArray>, b: DoubleArray): DoubleArray? {
    val k = a[0].size
    val ata = Array(k) { DoubleArray(k) }
    val atb = DoubleArray(k)
    for (row in a.indices) {
        for (i in 0 until k) {
            atb[i] += a[row][i] * b[row]
            for (j in 0 until k) {
                ata[i][j] += a[row][i] * a[row][j]
            }
        }
    }
    return solveLinearSystem(ata, atb)
}

private fun solveLinearSystem(matrix: Array<DoubleArray>, rhs: DoubleArray): DoubleArray? {
    val n = rhs.size
    val m = Array(n) { i -> matrix[i].copyOf() }
    val v = rhs.copyOf()

    for (col in 0 until n) {
        var pivotRow = col
        for (row in col + 1 until n) {
            if (abs(m[row][col]) > abs(m[pivotRow][col])) pivotRow = row
        }
        if (abs(m[pivotRow][col]) < 1e-12) return null
        val tmpRow = m[col]; m[col] = m[pivotRow]; m[pivotRow] = tmpRow
        val tmpVal = v[col]; v[col] = v[pivotRow]; v[pivotRow] = tmpVal

        val pivot = m[col][col]
        for (row in 0 until n) {
            if (row == col) continue
            val factor = m[row][col] / pivot
            if (factor == 0.0) continue
            for (c in col until n) m[row][c] -= factor * m[col][c]
            v[row] -= factor * v[col]
        }
    }
    return DoubleArray(n) { i -> v[i] / m[i][i] }
}

/**
 * Randomized blink/turn challenge state machine driven by per-frame face
 * landmarks. Pure logic, no Android/MediaPipe dependency -- the caller
 * converts FaceLandmarker output into [Landmark] lists.
 *
 * Anti-replay property: a TURN challenge is only accepted if the head motion
 * between the frontal reference frame and the turned frame is NOT well
 * explained by a single homography (see [planarReprojectionError]). A flat
 * printed photo or a phone/tablet screen held up to the camera moves as a
 * rigid plane, so tilting/turning it produces near-zero reprojection error
 * and is rejected as a spoof.
 */
class ChallengeController(
    private val maxFrames: Int = 150,           // ~5s at 30fps
    private val blinkEarThreshold: Float = 0.18f,
    private val turnRatioDeviation: Float = 0.25f,
    private val minPlanarReprojectionError: Float = 0.01f,
    random: Random = Random.Default,
    forcedChallenge: ChallengeType? = null
) {
    private val challenge: ChallengeType = forcedChallenge
        ?: if (random.nextBoolean()) ChallengeType.BLINK else ChallengeType.TURN

    private var frameCount = 0
    private var referenceLandmarks: List<Landmark>? = null

    /** Blink must be observed as an ordered open -> closed -> open sequence,
     *  not just "closed at some point and open at some point" (which a
     *  single closed frame would satisfy against the initial-frame baseline
     *  and complete too early without ever seeing a reopen). */
    private enum class BlinkState { AWAITING_CLOSE, AWAITING_REOPEN, DONE }
    private var blinkState = BlinkState.AWAITING_CLOSE

    fun currentChallenge(): ChallengeType = challenge

    /** Feed the next frame's landmarks (empty list if no face was detected). */
    fun processFrame(landmarks: List<Landmark>): ChallengeResult {
        frameCount++
        if (landmarks.isEmpty()) {
            return if (frameCount > maxFrames) ChallengeResult.Failed("No face detected") else ChallengeResult.InProgress(challenge)
        }
        if (referenceLandmarks == null) {
            referenceLandmarks = landmarks
        }

        val result = when (challenge) {
            ChallengeType.BLINK -> processBlink(landmarks)
            ChallengeType.TURN -> processTurn(landmarks)
        }
        if (result is ChallengeResult.InProgress && frameCount > maxFrames) {
            return ChallengeResult.Failed("Challenge timed out")
        }
        return result
    }

    private fun processBlink(landmarks: List<Landmark>): ChallengeResult {
        val eyesClosed = averageEyeAspectRatio(landmarks) < blinkEarThreshold
        when (blinkState) {
            BlinkState.AWAITING_CLOSE -> if (eyesClosed) blinkState = BlinkState.AWAITING_REOPEN
            BlinkState.AWAITING_REOPEN -> if (!eyesClosed) blinkState = BlinkState.DONE
            BlinkState.DONE -> {}
        }
        return if (blinkState == BlinkState.DONE) {
            ChallengeResult.Completed(ChallengeType.BLINK)
        } else {
            ChallengeResult.InProgress(ChallengeType.BLINK)
        }
    }

    private fun processTurn(landmarks: List<Landmark>): ChallengeResult {
        val ref = referenceLandmarks ?: return ChallengeResult.InProgress(ChallengeType.TURN)
        val ratio = yawRatio(landmarks)
        val turned = abs(ratio - 1f) >= turnRatioDeviation
        if (!turned) return ChallengeResult.InProgress(ChallengeType.TURN)

        val srcPoints = FaceLandmarkIndices.HOMOGRAPHY_POINTS.map { ref[it] }
        val dstPoints = FaceLandmarkIndices.HOMOGRAPHY_POINTS.map { landmarks[it] }
        val error = planarReprojectionError(srcPoints, dstPoints)
        return if (error < minPlanarReprojectionError) {
            ChallengeResult.Failed("Motion looked planar (possible photo/screen replay)")
        } else {
            ChallengeResult.Completed(ChallengeType.TURN)
        }
    }
}
