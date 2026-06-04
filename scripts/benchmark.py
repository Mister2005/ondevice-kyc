"""
Benchmark Script
==================
Measures per-action latency on CPU and GPU using TFLite or PyTorch.
Target: <600ms total pipeline, <300ms fast-path.

Usage:
    python benchmark.py --output evaluation/results/benchmark_report.md
"""

import os
import sys
import time
import json
import argparse
import numpy as np
from datetime import datetime

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)


LATENCY_TARGETS = {
    'Action 1 — Quality Gate': 15,
    'Action 2 — Document Detector': 25,
    'Action 3 — Document Classifier': 20,
    'Action 4 — OCR Engine': 80,
    'Action 5 — Tamper Detector': 30,
    'Action 6 — Face Detector': 10,
    'Action 7 — Liveness Check': 60,
    'Action 8 — Face Match': 25,
    'Action 9 — Risk Scorer': 5,
}


def benchmark_tflite_model(tflite_path: str, input_shape: tuple, n_runs: int = 100) -> dict:
    """Benchmark a TFLite model."""
    import tensorflow as tf
    
    interpreter = tf.lite.Interpreter(model_path=tflite_path)
    interpreter.allocate_tensors()
    
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    # Generate random input
    input_data = np.random.rand(*input_shape).astype(np.float32)
    
    # Warmup
    for _ in range(10):
        interpreter.set_tensor(input_details[0]['index'], input_data)
        interpreter.invoke()
    
    # Benchmark
    latencies = []
    for _ in range(n_runs):
        start = time.perf_counter()
        interpreter.set_tensor(input_details[0]['index'], input_data)
        interpreter.invoke()
        latencies.append((time.perf_counter() - start) * 1000)
    
    return {
        'mean_ms': float(np.mean(latencies)),
        'median_ms': float(np.median(latencies)),
        'p95_ms': float(np.percentile(latencies, 95)),
        'p99_ms': float(np.percentile(latencies, 99)),
        'min_ms': float(np.min(latencies)),
        'max_ms': float(np.max(latencies)),
        'std_ms': float(np.std(latencies)),
    }


def benchmark_quality_gate(n_runs: int = 100) -> dict:
    """Benchmark Action 1 (heuristic, no TFLite needed)."""
    import cv2
    sys.path.insert(0, os.path.join(PROJECT_ROOT, 'training', 'action_1_quality_gate'))
    from quality_gate import QualityGate
    
    gate = QualityGate()
    frame = np.random.randint(80, 200, (480, 640, 3), dtype=np.uint8)
    
    latencies = []
    for _ in range(n_runs):
        start = time.perf_counter()
        gate.run(frame)
        latencies.append((time.perf_counter() - start) * 1000)
    
    return {
        'mean_ms': float(np.mean(latencies)),
        'median_ms': float(np.median(latencies)),
        'p95_ms': float(np.percentile(latencies, 95)),
    }


def generate_report(output_path: str, tier: str = 'standard'):
    """Run all benchmarks and generate report."""
    print("=" * 60)
    print(" On-Device KYC — Latency Benchmark")
    print(f" Tier: {tier}")
    print("=" * 60)
    
    results = {}
    
    # Action 1: Quality Gate (heuristic)
    print("\n[1/9] Quality Gate (heuristic)...")
    try:
        results['Action 1 — Quality Gate'] = benchmark_quality_gate()
        print(f"  Mean: {results['Action 1 — Quality Gate']['mean_ms']:.2f}ms")
    except Exception as e:
        print(f"  Error: {e}")
        results['Action 1 — Quality Gate'] = {'mean_ms': -1, 'error': str(e)}
    
    # TFLite models
    tflite_models = {
        'Action 2 — Document Detector': ('action_2_doc_detector.tflite', (1, 3, 480, 640)),
        'Action 3 — Document Classifier': ('action_3_doc_classifier.tflite', (1, 224, 224, 3)),
        'Action 5 — Tamper Detector': ('action_5_tamper_detector.tflite', (1, 3, 224, 224)),
        'Action 6 — Face Detector': ('action_6_face_detector.tflite', (1, 128, 128, 3)),
        'Action 7 — Liveness Check': ('action_7_liveness.tflite', (1, 3, 224, 224)),
        'Action 8 — Face Match': ('action_8_face_match.tflite', (1, 3, 112, 112)),
        'Action 9 — Risk Scorer': ('action_9_risk_scorer.tflite', (1, 6)),
    }
    
    idx = 2
    for action, (fname, shape) in tflite_models.items():
        print(f"\n[{idx}/9] {action}...")
        tflite_path = os.path.join(PROJECT_ROOT, 'models', 'tflite', tier, fname)
        
        if os.path.exists(tflite_path):
            try:
                results[action] = benchmark_tflite_model(tflite_path, shape)
                print(f"  Mean: {results[action]['mean_ms']:.2f}ms")
            except Exception as e:
                print(f"  Error: {e}")
                results[action] = {'mean_ms': -1, 'error': str(e)}
        else:
            print(f"  [SKIP] Model not found: {tflite_path}")
            results[action] = {'mean_ms': -1, 'note': 'model not found'}
        idx += 1
    
    # Generate markdown report
    report = []
    report.append("# On-Device KYC — Benchmark Report")
    report.append(f"\n_Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}_")
    report.append(f"_Tier: {tier}_\n")
    
    report.append("## Per-Action Latency\n")
    report.append("| Action | Target (ms) | Mean (ms) | P95 (ms) | Status |")
    report.append("|--------|------------|-----------|----------|--------|")
    
    total_latency = 0
    for action, target_ms in LATENCY_TARGETS.items():
        result = results.get(action, {})
        mean = result.get('mean_ms', -1)
        p95 = result.get('p95_ms', -1)
        
        if mean < 0:
            status = '⏳'
            mean_str = 'N/A'
            p95_str = 'N/A'
        else:
            total_latency += mean
            mean_str = f'{mean:.1f}'
            p95_str = f'{p95:.1f}' if p95 > 0 else 'N/A'
            status = '✅' if mean <= target_ms else '⚠️'
        
        report.append(f"| {action} | {target_ms} | {mean_str} | {p95_str} | {status} |")
    
    # Total pipeline latency
    report.append(f"\n**Total estimated pipeline latency: {total_latency:.1f}ms**")
    report.append(f"Target: <600ms (full) / <300ms (fast-path)")
    
    if total_latency > 0:
        if total_latency <= 600:
            report.append(f"\n✅ Full pipeline latency is within target.")
        else:
            report.append(f"\n⚠️ Full pipeline latency exceeds 600ms target.")
    
    # Write
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w') as f:
        f.write('\n'.join(report))
    
    print(f"\n[BENCH] Report saved: {output_path}")
    print(f"[BENCH] Total estimated latency: {total_latency:.1f}ms")


def main():
    parser = argparse.ArgumentParser(description="Benchmark KYC pipeline latency")
    parser.add_argument('--output', type=str, default='evaluation/results/benchmark_report.md')
    parser.add_argument('--tier', type=str, default='standard', choices=['flagship', 'standard', 'lite'])
    args = parser.parse_args()
    
    output_path = os.path.join(PROJECT_ROOT, args.output)
    generate_report(output_path, args.tier)


if __name__ == "__main__":
    main()
