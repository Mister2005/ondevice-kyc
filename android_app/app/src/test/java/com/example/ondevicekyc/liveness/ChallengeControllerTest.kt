package com.example.ondevicekyc.liveness

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.cos
import kotlin.math.sin

/** Builds a 478-entry landmark list with plausible frontal-face coordinates
 *  at the indices this module actually reads; everything else is filler. */
private fun frontalFace(eyeOpen: Boolean = true): MutableList<Landmark> {
    val landmarks = MutableList(478) { Landmark(0.5f, 0.5f) }
    val earHeight = if (eyeOpen) 0.03f else 0.002f
    landmarks[FaceLandmarkIndices.EYE1_UPPER] = Landmark(0.40f, 0.40f - earHeight / 2)
    landmarks[FaceLandmarkIndices.EYE1_LOWER] = Landmark(0.40f, 0.40f + earHeight / 2)
    landmarks[FaceLandmarkIndices.EYE1_OUTER] = Landmark(0.36f, 0.40f)
    landmarks[FaceLandmarkIndices.EYE1_INNER] = Landmark(0.44f, 0.40f)
    landmarks[FaceLandmarkIndices.EYE2_UPPER] = Landmark(0.60f, 0.40f - earHeight / 2)
    landmarks[FaceLandmarkIndices.EYE2_LOWER] = Landmark(0.60f, 0.40f + earHeight / 2)
    landmarks[FaceLandmarkIndices.EYE2_OUTER] = Landmark(0.64f, 0.40f)
    landmarks[FaceLandmarkIndices.EYE2_INNER] = Landmark(0.56f, 0.40f)
    landmarks[FaceLandmarkIndices.NOSE_TIP] = Landmark(0.50f, 0.50f)
    landmarks[FaceLandmarkIndices.CHEEK_A] = Landmark(0.30f, 0.50f)
    landmarks[FaceLandmarkIndices.CHEEK_B] = Landmark(0.70f, 0.50f)
    return landmarks
}

/** Applies an exact 2D affine map (a valid homography) to every landmark --
 *  what a flat printed photo or screen does when tilted/moved in front of
 *  the camera. */
private fun applyPlanarTransform(landmarks: List<Landmark>, angle: Float, scale: Float, tx: Float, ty: Float): List<Landmark> {
    val c = cos(angle); val s = sin(angle)
    return landmarks.map {
        val x = it.x - 0.5f; val y = it.y - 0.5f
        Landmark(
            0.5f + scale * (c * x - s * y) + tx,
            0.5f + scale * (s * x + c * y) + ty
        )
    }
}

/** Applies an exact perspective homography (nonzero projective term) to
 *  every landmark -- the foreshortening a real flat photo/screen undergoes
 *  when tilted about a vertical axis in front of a camera. Unlike a plain
 *  similarity transform (rotate/scale/translate), this changes the RATIO of
 *  distances between points, which is what can make it cross the yaw-ratio
 *  "turned" threshold -- while remaining, by construction, an exact
 *  homography (so [planarReprojectionError] against it should be ~0). */
private fun applyPerspectiveTilt(landmarks: List<Landmark>, h31: Float): List<Landmark> {
    return landmarks.map {
        val x = it.x - 0.5f
        val y = it.y - 0.5f
        val denom = h31 * x + 1f
        Landmark(0.5f + x / denom, 0.5f + y / denom)
    }
}

/** Simulates a genuine head turn: points closer to the turn axis (nose)
 *  shift less than points farther away (cheeks), which a single homography
 *  cannot explain -- unlike a flat photo, which moves as one rigid plane. */
private fun applyHeadTurn(landmarks: List<Landmark>): List<Landmark> {
    return landmarks.mapIndexed { i, lm ->
        val depthProxy = when (i) {
            FaceLandmarkIndices.NOSE_TIP -> 0.06f
            FaceLandmarkIndices.CHEEK_A -> -0.10f
            FaceLandmarkIndices.CHEEK_B -> 0.14f
            FaceLandmarkIndices.EYE1_OUTER, FaceLandmarkIndices.EYE1_INNER -> -0.03f
            FaceLandmarkIndices.EYE2_OUTER, FaceLandmarkIndices.EYE2_INNER -> 0.05f
            else -> 0f
        }
        Landmark(lm.x + depthProxy, lm.y)
    }
}

class ChallengeControllerTest {

    @Test
    fun `eye aspect ratio drops when eyes close`() {
        val openEar = averageEyeAspectRatio(frontalFace(eyeOpen = true))
        val closedEar = averageEyeAspectRatio(frontalFace(eyeOpen = false))
        assertTrue("open EAR ($openEar) should exceed closed EAR ($closedEar)", openEar > closedEar)
    }

    @Test
    fun `yaw ratio is near 1 when frontal`() {
        val ratio = yawRatio(frontalFace())
        assertEquals(1f, ratio, 0.05f)
    }

    @Test
    fun `yaw ratio deviates from 1 when cheeks are asymmetric`() {
        val turned = applyHeadTurn(frontalFace())
        val ratio = yawRatio(turned)
        assertTrue("expected deviation from 1.0, got $ratio", kotlin.math.abs(ratio - 1f) > 0.1f)
    }

    @Test
    fun `planar transform has near-zero reprojection error`() {
        val ref = frontalFace()
        val moved = applyPlanarTransform(ref, angle = 0.3f, scale = 1.1f, tx = 0.05f, ty = -0.02f)
        val src = FaceLandmarkIndices.HOMOGRAPHY_POINTS.map { ref[it] }
        val dst = FaceLandmarkIndices.HOMOGRAPHY_POINTS.map { moved[it] }
        val error = planarReprojectionError(src, dst)
        assertTrue("planar motion should fit a homography almost exactly, got error=$error", error < 1e-3f)
    }

    @Test
    fun `genuine head turn has meaningfully higher reprojection error than planar motion`() {
        val ref = frontalFace()
        val turned = applyHeadTurn(ref)
        val src = FaceLandmarkIndices.HOMOGRAPHY_POINTS.map { ref[it] }
        val dst = FaceLandmarkIndices.HOMOGRAPHY_POINTS.map { turned[it] }
        val error = planarReprojectionError(src, dst)
        assertTrue("expected non-planar motion to leave a real residual, got error=$error", error > 0.01f)
    }

    @Test
    fun `blink challenge completes after eyes close then reopen`() {
        val controller = ChallengeController(forcedChallenge = ChallengeType.BLINK)

        assertTrue(controller.processFrame(frontalFace(eyeOpen = true)) is ChallengeResult.InProgress)
        assertTrue(controller.processFrame(frontalFace(eyeOpen = false)) is ChallengeResult.InProgress)
        val result = controller.processFrame(frontalFace(eyeOpen = true))
        assertTrue("expected Completed, got $result", result is ChallengeResult.Completed)
    }

    @Test
    fun `blink challenge never completes if eyes stay open`() {
        val controller = ChallengeController(maxFrames = 5, forcedChallenge = ChallengeType.BLINK)

        var last: ChallengeResult = ChallengeResult.InProgress(ChallengeType.BLINK)
        repeat(10) { last = controller.processFrame(frontalFace(eyeOpen = true)) }
        assertTrue("expected timeout Failed, got $last", last is ChallengeResult.Failed)
    }

    @Test
    fun `turn challenge completes for a genuine head turn`() {
        val controller = ChallengeController(forcedChallenge = ChallengeType.TURN)

        controller.processFrame(frontalFace()) // establishes reference frame
        val result = controller.processFrame(applyHeadTurn(frontalFace()))
        assertTrue("expected Completed, got $result", result is ChallengeResult.Completed)
    }

    @Test
    fun `turn challenge rejects a flat photo tilted to fake a turn`() {
        val controller = ChallengeController(forcedChallenge = ChallengeType.TURN)

        val ref = frontalFace()
        controller.processFrame(ref) // establishes reference frame
        // Perspective-tilt the whole face as a rigid plane -- exactly what
        // tilting a printed photo or screen looks like to the camera.
        val planarFake = applyPerspectiveTilt(ref, h31 = 0.6f)
        val result = controller.processFrame(planarFake)
        assertTrue("expected Failed (planar), got $result", result is ChallengeResult.Failed)
    }

    @Test
    fun `no face detected eventually times out`() {
        val controller = ChallengeController(maxFrames = 3)
        var last: ChallengeResult = ChallengeResult.InProgress(controller.currentChallenge())
        repeat(5) { last = controller.processFrame(emptyList()) }
        assertTrue(last is ChallengeResult.Failed)
    }
}
