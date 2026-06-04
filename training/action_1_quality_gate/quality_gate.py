"""
Action 1 — Quality Gate
========================
Heuristic-based frame quality assessment + tiny lighting classifier.
No GPU required. Runs in <15ms.

Components:
  - Blur detection: Laplacian variance
  - Lighting check: Mean pixel brightness
  - Motion check: Accelerometer delta (Android-only, simulated in Python)
  - Lighting classifier: MobileNetV2-tiny (optional, for edge cases)

Reference: PRD Section 6 (US-01), TRD Section 3 (Action 1)
"""

import numpy as np
import cv2
from dataclasses import dataclass
from typing import Optional
import time


@dataclass
class QualityGateOutput:
    """Output contract for the Quality Gate action."""
    capture_ready: bool
    quality_score: float  # 0.0 - 1.0 composite score
    reject_reason: Optional[str] = None
    blur_score: float = 0.0
    brightness_score: float = 0.0
    motion_score: float = 1.0  # 1.0 = stable, 0.0 = moving
    latency_ms: float = 0.0


class QualityGate:
    """
    Frame quality assessor combining blur, lighting, and motion checks.
    
    This is the first action in the KYC pipeline. It blocks frame processing
    until a stable, well-lit, blur-free frame is available.
    
    Thresholds are configurable per deployment context.
    """
    
    def __init__(
        self,
        blur_threshold: float = 100.0,
        brightness_min: float = 40.0,
        brightness_max: float = 220.0,
        motion_threshold: float = 0.5,  # m/s² — for Android accelerometer
    ):
        self.blur_threshold = blur_threshold
        self.brightness_min = brightness_min
        self.brightness_max = brightness_max
        self.motion_threshold = motion_threshold
    
    def run(
        self,
        frame: np.ndarray,
        accel_magnitude_delta: float = 0.0,
    ) -> QualityGateOutput:
        """
        Evaluate frame quality.
        
        Args:
            frame: BGR image (H, W, 3), uint8
            accel_magnitude_delta: Change in accelerometer magnitude over last 300ms.
                                   Only available on Android; defaults to 0 (stable).
        
        Returns:
            QualityGateOutput with capture_ready flag and detailed scores.
        """
        start = time.perf_counter()
        
        # Convert to grayscale once — shared by blur and brightness checks
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # === Check 1: Blur Detection (Laplacian Variance) ===
        blur_score, is_sharp = self._check_blur(gray)
        
        # === Check 2: Lighting Assessment ===
        brightness_score, is_well_lit, lighting_reason = self._check_lighting(gray)
        
        # === Check 3: Motion Stability ===
        motion_score, is_stable = self._check_motion(accel_magnitude_delta)
        
        # === Composite Decision ===
        capture_ready = is_sharp and is_well_lit and is_stable
        
        # Determine reject reason (first failure wins)
        reject_reason = None
        if not is_sharp:
            reject_reason = "BLUR_DETECTED — Hold the camera still"
        elif not is_well_lit:
            reject_reason = f"LIGHTING_{lighting_reason} — Move to better light"
        elif not is_stable:
            reject_reason = "MOTION_DETECTED — Hold still"
        
        # Composite quality score (weighted average)
        quality_score = (
            0.4 * blur_score +
            0.35 * brightness_score +
            0.25 * motion_score
        )
        
        latency_ms = (time.perf_counter() - start) * 1000
        
        return QualityGateOutput(
            capture_ready=capture_ready,
            quality_score=float(np.clip(quality_score, 0.0, 1.0)),
            reject_reason=reject_reason,
            blur_score=float(blur_score),
            brightness_score=float(brightness_score),
            motion_score=float(motion_score),
            latency_ms=latency_ms,
        )
    
    def _check_blur(self, gray: np.ndarray) -> tuple[float, bool]:
        """
        Detect blur using Laplacian variance.
        Higher variance = sharper image.
        
        Returns:
            (normalized_score, is_sharp)
        """
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        variance = laplacian.var()
        
        # Normalize to 0-1 range (variance typically 0-1000 for document images)
        normalized = float(np.clip(variance / 500.0, 0.0, 1.0))
        is_sharp = variance > self.blur_threshold
        
        return normalized, is_sharp
    
    def _check_lighting(self, gray: np.ndarray) -> tuple[float, bool, str]:
        """
        Check ambient lighting using mean pixel brightness.
        
        Returns:
            (normalized_score, is_well_lit, reason_if_rejected)
        """
        mean_brightness = float(gray.mean())
        
        if mean_brightness < self.brightness_min:
            # Too dark
            normalized = mean_brightness / self.brightness_min
            return float(np.clip(normalized, 0.0, 1.0)), False, "TOO_DARK"
        elif mean_brightness > self.brightness_max:
            # Too bright / washed out
            normalized = 1.0 - (mean_brightness - self.brightness_max) / (255 - self.brightness_max)
            return float(np.clip(normalized, 0.0, 1.0)), False, "TOO_BRIGHT"
        else:
            # Good lighting — normalize to 0-1 within acceptable range
            range_width = self.brightness_max - self.brightness_min
            distance_from_center = abs(mean_brightness - (self.brightness_min + range_width / 2))
            normalized = 1.0 - (distance_from_center / (range_width / 2))
            return float(np.clip(normalized, 0.0, 1.0)), True, "OK"
    
    def _check_motion(self, accel_delta: float) -> tuple[float, bool]:
        """
        Check motion stability from accelerometer data.
        
        On Android, SensorManager.TYPE_ACCELEROMETER provides magnitude changes.
        In Python testing, this is simulated (defaults to stable).
        
        Returns:
            (normalized_score, is_stable)
        """
        if accel_delta <= 0:
            return 1.0, True
        
        # Normalize: 0.5 m/s² threshold, score decreases linearly
        normalized = float(np.clip(1.0 - accel_delta / self.motion_threshold, 0.0, 1.0))
        is_stable = accel_delta < self.motion_threshold
        
        return normalized, is_stable


# ============================================================================
# Tiny Lighting Classifier (MobileNetV2-tiny) — optional enhancement
# ============================================================================

def build_lighting_classifier():
    """
    Build a tiny MobileNetV2 for edge-case lighting classification.
    Input: (1, 96, 96, 3) — tiny resolution sufficient for quality assessment.
    Output: (1, 3) — [TOO_DARK, ACCEPTABLE, TOO_BRIGHT]
    
    This is optional — the heuristic check handles 95%+ of cases.
    The model helps with uneven lighting (e.g., half-shadow on document).
    """
    import tensorflow as tf
    
    base = tf.keras.applications.MobileNetV2(
        input_shape=(96, 96, 3),
        include_top=False,
        weights='imagenet',
        alpha=0.35,  # Tiny width multiplier — very small model
    )
    base.trainable = False
    
    x = tf.keras.layers.GlobalAveragePooling2D()(base.output)
    x = tf.keras.layers.Dropout(0.2)(x)
    x = tf.keras.layers.Dense(32, activation='relu')(x)
    output = tf.keras.layers.Dense(3, activation='softmax')(x)
    
    model = tf.keras.Model(inputs=base.input, outputs=output)
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return model


def convert_lighting_classifier_to_tflite(model, output_path: str):
    """Convert the tiny lighting classifier to TFLite with INT8 quantization."""
    import tensorflow as tf
    
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_model = converter.convert()
    
    with open(output_path, 'wb') as f:
        f.write(tflite_model)
    
    size_mb = len(tflite_model) / 1e6
    print(f"Lighting classifier TFLite saved: {output_path} — {size_mb:.2f}MB")
    return size_mb


# ============================================================================
# CLI / Testing
# ============================================================================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Action 1: Quality Gate")

    parser.add_argument("--image", type=str, help="Path to a test image")
    parser.add_argument("--blur-threshold", type=float, default=100.0)
    parser.add_argument("--build-model", action="store_true", help="Build lighting classifier model")
    args = parser.parse_args()
    
    gate = QualityGate(blur_threshold=args.blur_threshold)
    
    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            print(f"Error: Could not load image from {args.image}")
            exit(1)
        result = gate.run(frame)
        print(f"Quality Gate Result:")
        print(f"  capture_ready:   {result.capture_ready}")
        print(f"  quality_score:   {result.quality_score:.3f}")
        print(f"  blur_score:      {result.blur_score:.3f}")
        print(f"  brightness:      {result.brightness_score:.3f}")
        print(f"  reject_reason:   {result.reject_reason}")
        print(f"  latency:         {result.latency_ms:.2f}ms")
    
    elif args.build_model:
        model = build_lighting_classifier()
        model.summary()
        convert_lighting_classifier_to_tflite(model, "models/tflite/standard/action_1_quality_gate.tflite")
    
    else:
        parser.print_help()
