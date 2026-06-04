"""
Action 4 — OCR Engine: PaddleOCR Export + Field Extraction
===========================================================
Wraps PaddleOCR PP-OCRv4 for on-device text extraction.
Region-aware field extraction using per-document-type configs.

Target: CER < 5%, ~15MB TFLite bundle, <80ms inference

Reference: TRD Section 3 (Action 4), Feature Tickets TICKET-010, TICKET-011
"""

import os
import sys
import json
import argparse
import numpy as np
import cv2
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
import time


@dataclass
class OCRResult:
    """Structured output from the OCR engine."""
    extracted_fields: Dict[str, str] = field(default_factory=dict)
    field_confidences: Dict[str, float] = field(default_factory=dict)
    ocr_confidence: float = 0.0
    raw_lines: List[Dict] = field(default_factory=list)
    latency_ms: float = 0.0


class OCREngine:
    """
    Region-aware OCR engine wrapping PaddleOCR.
    
    Uses field region configs (configs/field_regions/*.json) to extract
    structured fields from document crops based on document type.
    """
    
    def __init__(self, field_config_dir: str = 'configs/field_regions', use_gpu: bool = False):
        """
        Args:
            field_config_dir: Directory containing per-document-type field region configs.
            use_gpu: Whether to use GPU for OCR inference.
        """
        self.field_configs = self._load_field_configs(field_config_dir)
        self.use_gpu = use_gpu
        self.ocr_engine = None
        self._init_ocr()
    
    def _init_ocr(self):
        """Initialize PaddleOCR engine."""
        try:
            from paddleocr import PaddleOCR
            self.ocr_engine = PaddleOCR(
                use_angle_cls=True,
                lang='en',
                use_gpu=self.use_gpu,
                show_log=False,
                det_model_dir=None,   # Use default PP-OCRv4 detection
                rec_model_dir=None,   # Use default PP-OCRv4 recognition
                cls_model_dir=None,   # Use default angle classifier
            )
            print("[OCR] PaddleOCR initialized successfully")
        except ImportError:
            print("[WARN] PaddleOCR not installed. Using fallback OCR stub.")
            self.ocr_engine = None
    
    def _load_field_configs(self, config_dir: str) -> Dict[str, dict]:
        """Load all field region configs."""
        configs = {}
        if not os.path.exists(config_dir):
            print(f"[WARN] Field config dir not found: {config_dir}")
            return configs
        
        for fname in os.listdir(config_dir):
            if fname.endswith('.json'):
                with open(os.path.join(config_dir, fname)) as f:
                    cfg = json.load(f)
                    doc_type = cfg.get('doc_type', os.path.splitext(fname)[0])
                    configs[doc_type] = cfg
        
        print(f"[OCR] Loaded {len(configs)} field region configs: {list(configs.keys())}")
        return configs
    
    def run(
        self,
        doc_crop: np.ndarray,
        doc_type: str,
    ) -> OCRResult:
        """
        Extract structured text fields from a document crop.
        
        Args:
            doc_crop: BGR image of the deskewed document crop (224x224 or larger).
            doc_type: Document type (e.g., 'AADHAAR_FRONT', 'PAN', 'PASSPORT').
        
        Returns:
            OCRResult with extracted fields and confidences.
        """
        start = time.perf_counter()
        
        result = OCRResult()
        
        # Get field regions for this document type
        field_config = self.field_configs.get(doc_type)
        if not field_config:
            # Fallback: run full-page OCR without region targeting
            result = self._full_page_ocr(doc_crop)
            result.latency_ms = (time.perf_counter() - start) * 1000
            return result
        
        fields = field_config.get('fields', {})
        h, w = doc_crop.shape[:2]
        
        for field_name, region in fields.items():
            if region.get('type') == 'portrait':
                # Skip portrait regions — handled by face detector
                continue
            
            # Extract region of interest
            x = int(region['x'] * w)
            y = int(region['y'] * h)
            rw = int(region['w'] * w)
            rh = int(region['h'] * h)
            
            roi = doc_crop[y:y+rh, x:x+rw]
            
            if roi.size == 0:
                continue
            
            # Run OCR on region
            text, confidence = self._ocr_region(roi)
            
            # Post-process based on field type
            text = self._postprocess_field(text, field_name, region)
            
            if text:
                result.extracted_fields[field_name] = text
                result.field_confidences[field_name] = confidence
        
        # Overall confidence = mean of field confidences
        if result.field_confidences:
            result.ocr_confidence = float(np.mean(list(result.field_confidences.values())))
        
        result.latency_ms = (time.perf_counter() - start) * 1000
        return result
    
    def _ocr_region(self, roi: np.ndarray) -> Tuple[str, float]:
        """Run OCR on a single region."""
        if self.ocr_engine is None:
            return self._stub_ocr(roi)
        
        try:
            result = self.ocr_engine.ocr(roi, cls=True)
            
            if not result or not result[0]:
                return "", 0.0
            
            # Concatenate all detected text lines
            texts = []
            confidences = []
            for line in result[0]:
                text = line[1][0]
                conf = line[1][1]
                texts.append(text)
                confidences.append(conf)
            
            full_text = " ".join(texts).strip()
            avg_conf = float(np.mean(confidences)) if confidences else 0.0
            
            return full_text, avg_conf
        except Exception as e:
            print(f"[OCR WARN] Error processing region: {e}")
            return "", 0.0
    
    def _stub_ocr(self, roi: np.ndarray) -> Tuple[str, float]:
        """Stub OCR for when PaddleOCR is not installed."""
        # Return placeholder text for development
        return "STUB_TEXT", 0.5
    
    def _full_page_ocr(self, image: np.ndarray) -> OCRResult:
        """Run full-page OCR without region targeting."""
        result = OCRResult()
        
        if self.ocr_engine is None:
            result.extracted_fields = {'full_text': 'PADDLEOCR_NOT_INSTALLED'}
            result.ocr_confidence = 0.0
            return result
        
        try:
            ocr_result = self.ocr_engine.ocr(image, cls=True)
            
            if ocr_result and ocr_result[0]:
                lines = []
                confs = []
                for line in ocr_result[0]:
                    lines.append(line[1][0])
                    confs.append(line[1][1])
                    result.raw_lines.append({
                        'text': line[1][0],
                        'confidence': float(line[1][1]),
                        'bbox': line[0],
                    })
                
                result.extracted_fields = {'full_text': '\n'.join(lines)}
                result.ocr_confidence = float(np.mean(confs)) if confs else 0.0
        except Exception as e:
            print(f"[OCR ERROR] {e}")
        
        return result
    
    def _postprocess_field(self, text: str, field_name: str, region: dict) -> str:
        """Post-process extracted text based on field type."""
        if not text:
            return ""
        
        text = text.strip()
        
        # Remove common OCR artifacts
        text = text.replace('|', '')
        
        # Field-specific postprocessing
        fmt = region.get('format', '')
        
        if 'dob' in field_name or 'date' in field_name.lower():
            # Keep only digits and /
            text = ''.join(c for c in text if c.isdigit() or c == '/')
        
        elif field_name in ('aadhaar_number',):
            # Keep only digits and spaces: XXXX XXXX XXXX
            text = ''.join(c for c in text if c.isdigit() or c == ' ')
            digits = text.replace(' ', '')
            if len(digits) == 12:
                text = f"{digits[:4]} {digits[4:8]} {digits[8:12]}"
        
        elif field_name == 'pan_number':
            # Uppercase: AAAAA9999A
            text = text.upper().replace(' ', '')
        
        elif field_name == 'pin_code':
            # 6 digits
            text = ''.join(c for c in text if c.isdigit())[:6]
        
        elif field_name == 'gender':
            text = text.upper()
            if 'MALE' in text and 'FEMALE' not in text:
                text = 'MALE'
            elif 'FEMALE' in text:
                text = 'FEMALE'
        
        return text


# ============================================================================
# PaddleOCR Export to TFLite (wrapper)
# ============================================================================

def export_paddleocr(output_dir: str):
    """
    Export PaddleOCR PP-OCRv4 models for mobile deployment.
    
    PaddleOCR provides pre-built mobile models that can be used with
    Paddle Lite or converted through ONNX → TFLite.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    print("[EXPORT] PaddleOCR PP-OCRv4 mobile model export")
    print("[EXPORT] PaddleOCR provides pre-built mobile inference models.")
    print("[EXPORT] For TFLite conversion:")
    print("  1. Download PP-OCRv4 mobile models from PaddleOCR release")
    print("  2. Use paddle2onnx to convert to ONNX")
    print("  3. Use onnx-tf to convert ONNX -> TF SavedModel")
    print("  4. Convert SavedModel -> TFLite via TF Lite Converter")
    
    # Save a reference config for the export pipeline
    export_config = {
        'model': 'PP-OCRv4',
        'components': {
            'detection': {
                'model': 'en_PP-OCRv4_det',
                'url': 'https://paddleocr.bj.bcebos.com/PP-OCRv4/english/en_PP-OCRv4_det_infer.tar',
                'input_shape': [1, 3, 640, 640],
                'output': 'detection_boxes',
            },
            'recognition': {
                'model': 'en_PP-OCRv4_rec',
                'url': 'https://paddleocr.bj.bcebos.com/PP-OCRv4/english/en_PP-OCRv4_rec_infer.tar',
                'input_shape': [1, 3, 48, 320],
                'output': 'recognized_text',
            },
            'classifier': {
                'model': 'ch_ppocr_mobile_v2.0_cls',
                'url': 'https://paddleocr.bj.bcebos.com/dygraph_v2.0/ch/ch_ppocr_mobile_v2.0_cls_infer.tar',
                'input_shape': [1, 3, 48, 192],
                'output': 'angle_class',
            }
        },
        'target_total_size_mb': 15.0,
        'quantization': 'FP16',
    }
    
    config_path = os.path.join(output_dir, 'ocr_export_config.json')
    with open(config_path, 'w') as f:
        json.dump(export_config, f, indent=2)
    
    print(f"[EXPORT] Config saved to: {config_path}")
    return export_config


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Action 4: OCR Engine")
    parser.add_argument('--test', action='store_true', help='Run OCR test')
    parser.add_argument('--image', type=str, help='Test image path')
    parser.add_argument('--doc-type', type=str, default='PAN', help='Document type')
    parser.add_argument('--output_dir', type=str, default='models/action_4')
    parser.add_argument('--export', action='store_true', help='Export PaddleOCR config')
    args = parser.parse_args()
    
    if args.export:
        export_paddleocr(args.output_dir)
    elif args.test:
        engine = OCREngine(field_config_dir='configs/field_regions')
        # Test with synthetic image
        test_img = np.random.randint(180, 240, (224, 224, 3), dtype=np.uint8)
        result = engine.run(test_img, args.doc_type)
        print(f"OCR Result:")
        print(f"  Fields: {result.extracted_fields}")
        print(f"  Confidence: {result.ocr_confidence:.3f}")
        print(f"  Latency: {result.latency_ms:.2f}ms")
    elif args.image:
        engine = OCREngine(field_config_dir='configs/field_regions')
        img = cv2.imread(args.image)
        result = engine.run(img, args.doc_type)
        print(f"OCR Result for {args.doc_type}:")
        for field_name, value in result.extracted_fields.items():
            conf = result.field_confidences.get(field_name, 0.0)
            print(f"  {field_name}: {value} (conf: {conf:.3f})")
        print(f"  Overall confidence: {result.ocr_confidence:.3f}")
        print(f"  Latency: {result.latency_ms:.2f}ms")
