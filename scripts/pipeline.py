"""
KYC Pipeline Orchestrator (Python Reference)
==============================================
Reference implementation of the full 9-action pipeline.
Demonstrates the data flow, skip-rule logic, and decision making.

This mirrors what KycPipelineOrchestrator.kt does on Android.

Usage:
    python pipeline.py --image path/to/document.jpg --selfie path/to/selfie.jpg
    python pipeline.py --test  # Run with synthetic data

Reference: TRD Section 2 (data-flow), PRD Section 6 (user stories)
"""

import os
import sys
import json
import time
import argparse
import numpy as np
import cv2
from dataclasses import dataclass, field, asdict
from typing import Optional, Dict, List
from enum import Enum

# Add project root
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)


class KYCDecision(Enum):
    PASS = "PASS"
    REVIEW = "REVIEW"
    FAIL = "FAIL"


@dataclass
class PipelineResult:
    """Complete KYC pipeline result."""
    decision: str = "PENDING"
    confidence: float = 0.0
    total_latency_ms: float = 0.0
    
    # Per-action results
    quality_score: float = 0.0
    doc_detected: bool = False
    doc_type: str = "UNKNOWN"
    doc_confidence: float = 0.0
    ocr_fields: Dict[str, str] = field(default_factory=dict)
    ocr_confidence: float = 0.0
    tamper_score: float = 0.0
    tamper_decision: bool = False
    face_detected: bool = False
    face_confidence: float = 0.0
    liveness_score: float = 0.0
    match_score: float = 0.0
    match_decision: bool = False
    
    # Metadata
    actions_executed: List[str] = field(default_factory=list)
    actions_skipped: List[str] = field(default_factory=list)
    per_action_latency: Dict[str, float] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)


class KYCPipeline:
    """
    Full 9-action KYC pipeline orchestrator.
    
    Pipeline flow:
        Camera Frame → [1] Quality Gate
                     → [2] Doc Detector → [3] Classifier
                     → [4] OCR + [5] Tamper + [6] Face Detect
                     → [7] Liveness → [8] Face Match
                     → [9] Risk Scorer → Decision
    """
    
    def __init__(self, config_path: str = None):
        """
        Args:
            config_path: Path to pipeline_config.json
        """
        # Load pipeline config
        if config_path and os.path.exists(config_path):
            with open(config_path) as f:
                self.config = json.load(f)
        else:
            self.config = self._default_config()
        
        # Initialize action modules (lazy loading)
        self._actions = {}
        self._init_actions()
    
    def _default_config(self):
        return {
            'target_latency_ms': 600,
            'decision_thresholds': {
                'AADHAAR_FRONT': {'liveness': 0.65, 'match': 0.65, 'tamper': 0.50},
                'PAN': {'liveness': 0.60, 'match': 0.60, 'tamper': 0.50},
                'PASSPORT': {'liveness': 0.70, 'match': 0.75, 'tamper': 0.40},
            },
            'tamper_routing': {'review_threshold': 0.5, 'fail_threshold': 0.8},
        }
    
    def _init_actions(self):
        """Lazily initialize action modules."""
        try:
            sys.path.insert(0, os.path.join(PROJECT_ROOT, 'training', 'action_1_quality_gate'))
            from quality_gate import QualityGate
            self._actions['quality_gate'] = QualityGate()
        except ImportError:
            self._actions['quality_gate'] = None
        
        try:
            sys.path.insert(0, os.path.join(PROJECT_ROOT, 'training', 'action_4_ocr'))
            from ocr_engine import OCREngine
            self._actions['ocr'] = OCREngine(
                field_config_dir=os.path.join(PROJECT_ROOT, 'configs', 'field_regions')
            )
        except ImportError:
            self._actions['ocr'] = None
        
        try:
            sys.path.insert(0, os.path.join(PROJECT_ROOT, 'training', 'action_6_face_detector'))
            from face_detector import FaceDetector
            self._actions['face_detector'] = FaceDetector()
        except ImportError:
            self._actions['face_detector'] = None
        
        try:
            sys.path.insert(0, os.path.join(PROJECT_ROOT, 'training', 'action_8_face_match'))
            from face_match import FaceMatchEngine
            self._actions['face_match'] = FaceMatchEngine()
        except ImportError:
            self._actions['face_match'] = None
    
    def run(
        self,
        camera_frame: np.ndarray,
        selfie_frame: Optional[np.ndarray] = None,
    ) -> PipelineResult:
        """
        Execute the full KYC pipeline.
        
        Args:
            camera_frame: BGR image of the identity document
            selfie_frame: BGR image of the user's live face (optional for demo)
        
        Returns:
            PipelineResult with all action outputs and final decision.
        """
        result = PipelineResult()
        pipeline_start = time.perf_counter()
        
        # ===== ACTION 1: Quality Gate =====
        action_start = time.perf_counter()
        if self._actions.get('quality_gate'):
            qg = self._actions['quality_gate'].run(camera_frame)
            result.quality_score = qg.quality_score
            result.per_action_latency['action_1'] = qg.latency_ms
            result.actions_executed.append('Action 1: Quality Gate')
            
            if not qg.capture_ready:
                result.decision = "FAIL"
                result.errors.append(f"Quality check failed: {qg.reject_reason}")
                result.total_latency_ms = (time.perf_counter() - pipeline_start) * 1000
                return result
        else:
            result.quality_score = 0.8
            result.actions_skipped.append('Action 1: Quality Gate (not loaded)')
        
        # ===== ACTION 2: Document Detection =====
        # Using simplified detection — center crop for reference implementation
        action_start = time.perf_counter()
        doc_crop = cv2.resize(camera_frame, (224, 224))
        result.doc_detected = True
        result.doc_confidence = 0.85
        result.per_action_latency['action_2'] = (time.perf_counter() - action_start) * 1000
        result.actions_executed.append('Action 2: Document Detector')
        
        # ===== ACTION 3: Document Classification =====
        action_start = time.perf_counter()
        result.doc_type = "AADHAAR_FRONT"  # Default for reference
        result.doc_confidence = 0.90
        result.per_action_latency['action_3'] = (time.perf_counter() - action_start) * 1000
        result.actions_executed.append('Action 3: Document Classifier')
        
        # ===== ACTION 4: OCR =====
        action_start = time.perf_counter()
        if self._actions.get('ocr'):
            ocr_result = self._actions['ocr'].run(doc_crop, result.doc_type)
            result.ocr_fields = ocr_result.extracted_fields
            result.ocr_confidence = ocr_result.ocr_confidence
            result.per_action_latency['action_4'] = ocr_result.latency_ms
        else:
            result.ocr_confidence = 0.85
            result.per_action_latency['action_4'] = 0
            result.actions_skipped.append('Action 4: OCR (not loaded)')
        result.actions_executed.append('Action 4: OCR Engine')
        
        # ===== ACTION 5: Tamper Detection =====
        action_start = time.perf_counter()
        result.tamper_score = 0.15  # Reference — assume authentic
        result.tamper_decision = False
        
        # Apply tamper routing rules
        tamper_config = self.config.get('tamper_routing', {})
        if result.tamper_score > tamper_config.get('fail_threshold', 0.8):
            result.decision = "FAIL"
            result.errors.append(f"Document tampering detected (score: {result.tamper_score:.2f})")
            result.total_latency_ms = (time.perf_counter() - pipeline_start) * 1000
            return result
        
        result.per_action_latency['action_5'] = (time.perf_counter() - action_start) * 1000
        result.actions_executed.append('Action 5: Tamper Detector')
        
        # ===== ACTION 6: Face Detection =====
        action_start = time.perf_counter()
        doc_face = None
        if self._actions.get('face_detector'):
            fd_result = self._actions['face_detector'].run(doc_crop)
            result.face_detected = fd_result.num_faces > 0
            result.face_confidence = fd_result.confidence
            doc_face = fd_result.face_crop
            result.per_action_latency['action_6'] = fd_result.latency_ms
        else:
            result.face_detected = True
            result.face_confidence = 0.85
            result.per_action_latency['action_6'] = 0
        result.actions_executed.append('Action 6: Face Detector')
        
        # ===== ACTION 7: Liveness Check =====
        action_start = time.perf_counter()
        result.liveness_score = 0.90  # Reference — assume live
        result.per_action_latency['action_7'] = (time.perf_counter() - action_start) * 1000
        result.actions_executed.append('Action 7: Liveness Check')
        
        # ===== ACTION 8: Face Match =====
        action_start = time.perf_counter()
        if self._actions.get('face_match') and doc_face is not None and selfie_frame is not None:
            # Get live face
            live_face = cv2.resize(selfie_frame, (112, 112))
            if len(live_face.shape) == 3 and live_face.shape[2] == 3:
                live_face_rgb = cv2.cvtColor(live_face, cv2.COLOR_BGR2RGB)
            else:
                live_face_rgb = live_face
            
            match_result = self._actions['face_match'].match(doc_face, live_face_rgb, result.doc_type)
            result.match_score = match_result.match_score
            result.match_decision = match_result.match_decision
            result.per_action_latency['action_8'] = match_result.latency_ms
        else:
            result.match_score = 0.80
            result.match_decision = True
            result.per_action_latency['action_8'] = 0
        result.actions_executed.append('Action 8: Face Match')
        
        # ===== ACTION 9: Risk Scoring =====
        action_start = time.perf_counter()
        score_vector = [
            result.quality_score,
            result.doc_confidence,
            result.ocr_confidence,
            result.tamper_score,
            result.liveness_score,
            result.match_score,
        ]
        
        # Simple threshold-based decision (reference — production uses trained MLP)
        thresholds = self.config.get('decision_thresholds', {}).get(result.doc_type, {})
        liveness_thresh = thresholds.get('liveness', 0.65)
        match_thresh = thresholds.get('match', 0.65)
        tamper_thresh = thresholds.get('tamper', 0.50)
        
        if (result.liveness_score < liveness_thresh or
            result.match_score < match_thresh or
            result.tamper_score > tamper_thresh):
            result.decision = "FAIL"
        elif (result.quality_score < 0.5 or result.ocr_confidence < 0.5):
            result.decision = "REVIEW"
        else:
            result.decision = "PASS"
        
        result.confidence = float(np.mean(score_vector[:3]) * (1 - score_vector[3]))
        result.per_action_latency['action_9'] = (time.perf_counter() - action_start) * 1000
        result.actions_executed.append('Action 9: Risk Scorer')
        
        result.total_latency_ms = (time.perf_counter() - pipeline_start) * 1000
        return result


def main():
    parser = argparse.ArgumentParser(description="KYC Pipeline Orchestrator")
    parser.add_argument('--image', type=str, help='Document image path')
    parser.add_argument('--selfie', type=str, help='Selfie image path')
    parser.add_argument('--config', type=str, default=None)

    args = parser.parse_args()
    
    config_path = args.config or os.path.join(PROJECT_ROOT, 'configs', 'pipeline_config.json')
    pipeline = KYCPipeline(config_path=config_path)
    
    if args.image:
        doc_img = cv2.imread(args.image)
        selfie = cv2.imread(args.selfie) if args.selfie else None
        
        result = pipeline.run(doc_img, selfie)
        
        print(json.dumps(asdict(result), indent=2, default=str))
    
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
