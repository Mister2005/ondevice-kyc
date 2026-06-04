"""
TFLite Model Conversion Pipeline
==================================
Converts all trained PyTorch/TF models to TFLite with tiered quantization.

Conversion path: PyTorch → ONNX → TF SavedModel → TFLite

Hardware tiers:
  - Flagship (INT16): Best accuracy, larger models
  - Standard (INT8):  Balanced, recommended for most devices
  - Lite (INT4):      Maximum compression, some accuracy loss

Usage:
    python convert_all.py

Reference: TRD Section 4 (quantization strategy)
"""

import os
import sys
import subprocess
import shutil
import json
import argparse
import numpy as np
import time
from typing import Optional


# Force utf-8 encoding to avoid Windows charmap errors on emoji output from torch ONNX
if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')


# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)


def convert_pytorch_to_onnx(
    model_path: str,
    model_class,
    input_shape: tuple,
    output_path: str,
    **model_kwargs
) -> bool:
    """Convert PyTorch model to ONNX."""
    import torch
    
    try:
        model = model_class(**model_kwargs)
        checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        model.eval()
        
        dummy = torch.randn(*input_shape)
        
        torch.onnx.export(
            model, dummy, output_path,
            input_names=['input'],
            output_names=['output'],
            opset_version=13,
        )
        
        size_mb = os.path.getsize(output_path) / 1e6
        print(f"  [ONNX] {output_path} — {size_mb:.2f}MB")
        return True
    except Exception as e:
        print(f"  [ONNX ERROR] {e}")
        return False


def convert_onnx_to_tflite(
    onnx_path: str,
    output_path: str,
    quantization: str = 'INT8',
    representative_data: Optional[np.ndarray] = None,
) -> bool:
    """Convert ONNX model to TFLite with specified quantization."""
    import tensorflow as tf
    
    try:
        # ONNX → TF SavedModel using onnx2tf
        saved_model_dir = output_path + '_savedmodel'
        cmd = [sys.executable, '-m', 'onnx2tf', '-i', onnx_path, '-o', saved_model_dir, '-b', '1']
        subprocess.run(cmd, check=True, capture_output=True)
        
        # TF SavedModel → TFLite
        converter = tf.lite.TFLiteConverter.from_saved_model(saved_model_dir)
        
        if quantization == 'INT8':
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            if representative_data is not None:
                def representative_dataset():
                    for sample in representative_data[:100]:
                        yield [sample[np.newaxis].astype(np.float32)]
                converter.representative_dataset = representative_dataset
                converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
                converter.inference_input_type = tf.uint8
                converter.inference_output_type = tf.float32
        elif quantization == 'INT16':
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            converter.target_spec.supported_types = [tf.float16]
        elif quantization == 'FP16':
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            converter.target_spec.supported_types = [tf.float16]
        elif quantization == 'NONE':
            pass  # No quantization
        
        tflite_model = converter.convert()
        
        with open(output_path, 'wb') as f:
            f.write(tflite_model)
        
        size_mb = len(tflite_model) / 1e6
        print(f"  [TFLITE] {output_path} — {size_mb:.2f}MB ({quantization})")
        
        # Cleanup saved model
        import shutil
        shutil.rmtree(saved_model_dir, ignore_errors=True)
        
        return True
    except subprocess.CalledProcessError as e:
        print(f"  [TFLITE ERROR] Command failed: {e}")
        if e.stdout:
            print(f"  [STDOUT] {e.stdout.decode('utf-8', errors='replace')}")
        if e.stderr:
            print(f"  [STDERR] {e.stderr.decode('utf-8', errors='replace')}")
        return False
    except Exception as e:
        print(f"  [TFLITE ERROR] {e}")
        return False


def convert_keras_to_tflite(
    model_dir: str,
    output_path: str,
    quantization: str = 'INT8',
) -> bool:
    """Convert Keras SavedModel to TFLite."""
    import tensorflow as tf
    
    try:
        converter = tf.lite.TFLiteConverter.from_saved_model(model_dir)
        
        if quantization in ('INT8', 'INT8_DYNAMIC'):
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
        elif quantization == 'FP16':
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            converter.target_spec.supported_types = [tf.float16]
        
        tflite_model = converter.convert()
        
        with open(output_path, 'wb') as f:
            f.write(tflite_model)
        
        size_mb = len(tflite_model) / 1e6
        print(f"  [TFLITE] {output_path} — {size_mb:.2f}MB ({quantization})")
        return True
    except Exception as e:
        print(f"  [TFLITE ERROR] {e}")
        return False


# ============================================================================
# Master Conversion Pipeline
# ============================================================================

CONVERSION_PLAN = [
    {
        'action': 'Action 2 — Document Detector',
        'source': 'models/action_2/best_model.pt',
        'type': 'pytorch',
        'model_import': 'training.action_2_doc_detector.model',
        'model_class': 'SimplifiedDocDetector',
        'input_shape': (1, 3, 480, 640),
        'output_name': 'action_2_doc_detector',
    },
    {
        'action': 'Action 3 — Document Classifier',
        'source': 'models/action_3/saved_model',
        'type': 'keras_savedmodel',
        'output_name': 'action_3_doc_classifier',
    },
    {
        'action': 'Action 5 — Tamper Detector',
        'source': 'models/action_5/best_model.pt',
        'type': 'pytorch',
        'model_import': 'training.action_5_tamper.train',
        'model_class': 'TamperDetector',
        'input_shape': (1, 3, 224, 224),
        'output_name': 'action_5_tamper_detector',
    },
    {
        'action': 'Action 7 — Liveness Check',
        'source': 'models/action_7/best_model.pt',
        'type': 'pytorch',
        'model_import': 'training.action_7_liveness.train',
        'model_class': 'LivenessClassifier',
        'input_shape': (1, 3, 224, 224),
        'output_name': 'action_7_liveness',
    },
    {
        'action': 'Action 8 — Face Match',
        'source': 'models/action_8/mobilefacenet.onnx',
        'type': 'onnx',
        'output_name': 'action_8_face_match',
    },
    {
        'action': 'Action 9 — Risk Scorer',
        'source': 'models/action_9/risk_scorer.onnx',
        'type': 'onnx',
        'output_name': 'action_9_risk_scorer',
    },
]

TIERS = {
    'flagship': 'FP16',
    'standard': 'INT8',
    'lite': 'INT8',  # Could be INT4 with further optimization
}


def convert_all():
    """Run the full conversion pipeline."""
    print("=" * 60)
    print(" On-Device KYC — TFLite Conversion Pipeline")
    print("=" * 60)
    
    results = {}
    
    for plan in CONVERSION_PLAN:
        print(f"\n[{plan['action']}]")
        source = os.path.join(PROJECT_ROOT, plan['source'])
        
        if not os.path.exists(source):
            print(f"  [SKIP] Source not found: {source}")
            results[plan['action']] = 'SKIPPED'
            continue
        
        for tier, quant in TIERS.items():
            output_dir = os.path.join(PROJECT_ROOT, 'models', 'tflite', tier)
            os.makedirs(output_dir, exist_ok=True)
            output_path = os.path.join(output_dir, f"{plan['output_name']}.tflite")
            
            if os.path.exists(output_path):
                print(f"  [SKIP] Already converted: {output_path}")
                results[f"{plan['action']} ({tier})"] = 'OK'
                continue
                
            if plan['type'] == 'keras_savedmodel':
                success = convert_keras_to_tflite(source, output_path, quant)
            elif plan['type'] == 'onnx':
                success = convert_onnx_to_tflite(source, output_path, quant)
            elif plan['type'] == 'pytorch':
                onnx_path = os.path.join(PROJECT_ROOT, 'models', 'onnx', f"{plan['output_name']}.onnx")
                os.makedirs(os.path.dirname(onnx_path), exist_ok=True)
                
                # Dynamic import of model class
                import importlib
                mod = importlib.import_module(plan['model_import'])
                model_class = getattr(mod, plan['model_class'])
                
                if convert_pytorch_to_onnx(source, model_class, plan['input_shape'], onnx_path):
                    success = convert_onnx_to_tflite(onnx_path, output_path, quant)
                else:
                    success = False
            else:
                success = False
            
            results[f"{plan['action']} ({tier})"] = 'OK' if success else 'FAILED'
    
    # Summary
    print("\n" + "=" * 60)
    print(" Conversion Summary")
    print("=" * 60)
    for action, status in results.items():
        icon = "✓" if status == 'OK' else "✗" if status == 'FAILED' else "⊘"
        print(f"  {icon} {action}: {status}")
    
    # Compute total bundle size
    total_sizes = {}
    for tier in TIERS:
        tier_dir = os.path.join(PROJECT_ROOT, 'models', 'tflite', tier)
        if os.path.exists(tier_dir):
            total = sum(
                os.path.getsize(os.path.join(tier_dir, f))
                for f in os.listdir(tier_dir) if f.endswith('.tflite')
            )
            total_sizes[tier] = total / 1e6
    
    print(f"\nBundle sizes:")
    for tier, size in total_sizes.items():
        target = "38MB"
        status = "✓" if size <= 38 else "⚠ OVER"
        print(f"  {tier}: {size:.1f}MB (target: <{target}) {status}")


if __name__ == "__main__":
    convert_all()
