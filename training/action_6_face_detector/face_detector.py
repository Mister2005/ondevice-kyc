"""
Action 6 — Face Detector: BlazeFace Download + Wrapper
========================================================
Downloads pre-trained BlazeFace model from MediaPipe and wraps it
for face extraction from document portrait regions.

No training required — uses Google's pre-trained model directly.

Target: <1MB TFLite, <10ms inference

Reference: TRD Section 3 (Action 6), Feature Ticket TICKET-014
"""

import os
import argparse
import json
import numpy as np
import cv2
import time
from dataclasses import dataclass
from typing import Optional, Tuple, List


@dataclass
class FaceDetectorOutput:
    """Output from the face detector."""
    face_crop: Optional[np.ndarray] = None  # (112, 112, 3) RGB face crop
    face_bbox: Optional[Tuple[float, float, float, float]] = None  # [x1, y1, x2, y2] normalized
    confidence: float = 0.0
    num_faces: int = 0
    latency_ms: float = 0.0


class FaceDetector:
    """
    BlazeFace-based face detector for extracting portrait faces.
    
    Uses MediaPipe FaceDetection for robust, lightweight face detection.
    Designed to extract the portrait photo from identity documents.
    """
    
    def __init__(self, min_detection_confidence: float = 0.5):
        self.min_confidence = min_detection_confidence
        self.detector = None
        self._init_detector()
    
    def _init_detector(self):
        """Initialize MediaPipe face detector."""
        try:
            import mediapipe as mp
            self.mp_face = mp.solutions.face_detection
            self.detector = self.mp_face.FaceDetection(
                model_selection=0,  # 0 = short-range (< 2m), faster
                min_detection_confidence=self.min_confidence,
            )
            print("[FACE] MediaPipe FaceDetection initialized")
        except ImportError:
            print("[WARN] MediaPipe not installed. Using OpenCV Haar cascade fallback.")
            self.detector = None
            # Fallback: OpenCV Haar Cascade
            cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            if os.path.exists(cascade_path):
                self.haar_cascade = cv2.CascadeClassifier(cascade_path)
            else:
                self.haar_cascade = None
    
    def run(self, image: np.ndarray, target_size: int = 112) -> FaceDetectorOutput:
        """
        Detect faces in image and extract the primary face crop.
        
        Args:
            image: BGR image (H, W, 3)
            target_size: Output face crop size (default 112 for MobileFaceNet)
        
        Returns:
            FaceDetectorOutput with face crop and bounding box.
        """
        start = time.perf_counter()
        output = FaceDetectorOutput()
        
        h, w = image.shape[:2]
        
        if self.detector is not None:
            output = self._detect_mediapipe(image, target_size, h, w)
        elif hasattr(self, 'haar_cascade') and self.haar_cascade is not None:
            output = self._detect_haar(image, target_size, h, w)
        else:
            # Last resort: center crop (assuming document portrait is centered)
            output = self._center_crop_fallback(image, target_size, h, w)
        
        output.latency_ms = (time.perf_counter() - start) * 1000
        return output
    
    def _detect_mediapipe(self, image, target_size, h, w) -> FaceDetectorOutput:
        """Detect face using MediaPipe."""
        output = FaceDetectorOutput()
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self.detector.process(rgb)
        
        if results.detections:
            output.num_faces = len(results.detections)
            
            # Take the highest-confidence detection
            best_det = max(results.detections, key=lambda d: d.score[0])
            output.confidence = float(best_det.score[0])
            
            # Extract bounding box
            bbox = best_det.location_data.relative_bounding_box
            x1 = max(0, bbox.xmin)
            y1 = max(0, bbox.ymin)
            x2 = min(1.0, x1 + bbox.width)
            y2 = min(1.0, y1 + bbox.height)
            output.face_bbox = (x1, y1, x2, y2)
            
            # Crop and resize face
            px1, py1 = int(x1 * w), int(y1 * h)
            px2, py2 = int(x2 * w), int(y2 * h)
            
            # Add padding (10% each side)
            pad_x = int((px2 - px1) * 0.1)
            pad_y = int((py2 - py1) * 0.1)
            px1 = max(0, px1 - pad_x)
            py1 = max(0, py1 - pad_y)
            px2 = min(w, px2 + pad_x)
            py2 = min(h, py2 + pad_y)
            
            face_crop = image[py1:py2, px1:px2]
            if face_crop.size > 0:
                face_crop = cv2.resize(face_crop, (target_size, target_size))
                output.face_crop = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
        
        return output
    
    def _detect_haar(self, image, target_size, h, w) -> FaceDetectorOutput:
        """Fallback: Haar cascade face detection."""
        output = FaceDetectorOutput()
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = self.haar_cascade.detectMultiScale(gray, 1.1, 5, minSize=(30, 30))
        
        if len(faces) > 0:
            output.num_faces = len(faces)
            # Take largest face
            x, y, fw, fh = max(faces, key=lambda f: f[2] * f[3])
            output.face_bbox = (x/w, y/h, (x+fw)/w, (y+fh)/h)
            output.confidence = 0.7  # Haar doesn't provide confidence
            
            face_crop = image[y:y+fh, x:x+fw]
            face_crop = cv2.resize(face_crop, (target_size, target_size))
            output.face_crop = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
        
        return output
    
    def _center_crop_fallback(self, image, target_size, h, w) -> FaceDetectorOutput:
        """Fallback: center crop for document portraits."""
        output = FaceDetectorOutput()
        
        # Assume portrait is in the left 30% of the document
        crop_w = int(w * 0.3)
        crop_h = int(h * 0.5)
        x1 = 0
        y1 = int(h * 0.2)
        
        face_crop = image[y1:y1+crop_h, x1:x1+crop_w]
        if face_crop.size > 0:
            face_crop = cv2.resize(face_crop, (target_size, target_size))
            output.face_crop = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
            output.face_bbox = (0.0, 0.2, 0.3, 0.7)
            output.confidence = 0.3
            output.num_faces = 1
        
        return output
    
    def close(self):
        """Release resources."""
        if self.detector is not None:
            self.detector.close()


def download_blazeface(output_dir: str):
    """
    Download BlazeFace TFLite model.
    
    MediaPipe's face detection model is already available as TFLite.
    This function documents the process and saves the reference config.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    config = {
        'model': 'BlazeFace',
        'source': 'MediaPipe',
        'description': 'Short-range face detection, optimized for mobile',
        'tflite_url': 'https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/latest/blaze_face_short_range.tflite',
        'input_shape': [1, 128, 128, 3],
        'output': {
            'regressors': [1, 896, 16],
            'classificators': [1, 896, 1],
        },
        'model_size_mb': 0.2,
        'latency_target_ms': 10,
        'note': 'MediaPipe provides the TFLite model directly. No conversion needed.',
    }
    
    config_path = os.path.join(output_dir, 'blazeface_config.json')
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)
    
    print(f"[DOWNLOAD] BlazeFace config saved: {config_path}")
    print(f"[DOWNLOAD] Model URL: {config['tflite_url']}")
    print(f"[NOTE] For production, download the .tflite file and place in:")
    print(f"  android/app/src/main/assets/models/<tier>/action_6_face_detector.tflite")
    
    # Try to download the model
    try:
        import requests
        print(f"[DOWNLOAD] Downloading BlazeFace model...")
        resp = requests.get(config['tflite_url'], timeout=30)
        if resp.status_code == 200:
            model_path = os.path.join(output_dir, 'action_6_face_detector.tflite')
            with open(model_path, 'wb') as f:
                f.write(resp.content)
            size_mb = len(resp.content) / 1e6
            print(f"[DOWNLOAD] Saved: {model_path} ({size_mb:.2f}MB)")
        else:
            print(f"[DOWNLOAD] HTTP {resp.status_code} — manual download required")
    except Exception as e:
        print(f"[DOWNLOAD] Could not auto-download: {e}")
        print("[DOWNLOAD] Please download manually from the URL above.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Action 6: Face Detector")
    parser.add_argument('--output_dir', type=str, default='models/action_6')
    parser.add_argument('--test', action='store_true')
    parser.add_argument('--image', type=str)
    parser.add_argument('--download', action='store_true')
    args = parser.parse_args()
    
    if args.download:
        download_blazeface(args.output_dir)
    elif args.test:
        detector = FaceDetector()
        test_img = np.random.randint(100, 200, (224, 224, 3), dtype=np.uint8)
        result = detector.run(test_img)
        print(f"Face Detector Test:")
        print(f"  Faces found: {result.num_faces}")
        print(f"  Confidence: {result.confidence:.3f}")
        print(f"  Face crop: {result.face_crop.shape if result.face_crop is not None else None}")
        print(f"  Latency: {result.latency_ms:.2f}ms")
        detector.close()
    elif args.image:
        detector = FaceDetector()
        img = cv2.imread(args.image)
        result = detector.run(img)
        print(f"Faces: {result.num_faces}, Conf: {result.confidence:.3f}, Latency: {result.latency_ms:.2f}ms")
        detector.close()
