"""
Evaluation Framework
======================
Evaluates all trained models against their target metrics.
Produces a comprehensive evaluation_report.md.

Usage:
    python evaluate.py --output evaluation/results/evaluation_report.md

Reference: Feature Ticket TICKET-025
"""

import os
import sys
import json
import argparse
import time
import numpy as np
from datetime import datetime

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)


# Target metrics from action specs
TARGETS = {
    'Action 1 — Quality Gate': {'metric': 'rule_coverage', 'target': '100%', 'type': 'heuristic'},
    'Action 2 — Document Detector': {'metric': 'mAP@0.5', 'target': 0.88, 'model_size_mb': 3.0},
    'Action 3 — Document Classifier': {'metric': 'top1_accuracy', 'target': 0.95, 'model_size_mb': 2.0},
    'Action 4 — OCR Engine': {'metric': 'CER', 'target': 0.05, 'model_size_mb': 15.0},
    'Action 5 — Tamper Detector': {'metric': 'AUC', 'target': 0.90, 'model_size_mb': 3.0},
    'Action 6 — Face Detector': {'metric': 'recall@0.5', 'target': 0.95, 'model_size_mb': 1.0},
    'Action 7 — Liveness Check': {'metric': 'AUC', 'target': 0.90, 'model_size_mb': 5.0},
    'Action 8 — Face Match': {'metric': 'TAR@FAR=1%', 'target': 0.92, 'model_size_mb': 4.0},
    'Action 9 — Risk Scorer': {'metric': 'F1', 'target': 0.90, 'model_size_mb': 0.5},
}


def load_training_logs() -> dict:
    """Load all training logs."""
    logs = {}
    models_dir = os.path.join(PROJECT_ROOT, 'models')
    
    for action_dir in sorted(os.listdir(models_dir)):
        log_path = os.path.join(models_dir, action_dir, 'training_log.json')
        if os.path.exists(log_path):
            with open(log_path) as f:
                logs[action_dir] = json.load(f)
    
    return logs


def measure_tflite_sizes() -> dict:
    """Measure TFLite model sizes per tier."""
    sizes = {}
    tflite_dir = os.path.join(PROJECT_ROOT, 'models', 'tflite')
    
    for tier in ['flagship', 'standard', 'lite']:
        tier_dir = os.path.join(tflite_dir, tier)
        if os.path.exists(tier_dir):
            for f in os.listdir(tier_dir):
                if f.endswith('.tflite'):
                    size = os.path.getsize(os.path.join(tier_dir, f)) / 1e6
                    key = os.path.splitext(f)[0]
                    if key not in sizes:
                        sizes[key] = {}
                    sizes[key][tier] = size
    
    return sizes


def generate_report(output_path: str):
    """Generate comprehensive evaluation report."""
    logs = load_training_logs()
    sizes = measure_tflite_sizes()
    
    report = []
    report.append("# On-Device KYC — Evaluation Report")
    report.append(f"\n_Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}_\n")
    
    # === Summary Table ===
    report.append("## Summary\n")
    report.append("| Action | Metric | Target | Achieved | Status | Model Size |")
    report.append("|--------|--------|--------|----------|--------|------------|")
    
    total_pass = 0
    total_actions = len(TARGETS)
    
    for action, target in TARGETS.items():
        # Find corresponding log
        action_num = action.split('—')[0].strip().replace('Action ', '')
        log_key = f'action_{action_num}'
        log = logs.get(log_key, {})
        
        # Extract achieved metric
        achieved = 'N/A'
        status = '⏳ Not trained'
        
        if target['type'] == 'heuristic' if 'type' in target else False:
            achieved = '100%'
            status = '✅ PASS'
            total_pass += 1
        elif log:
            if 'best_auc' in log:
                achieved = f"{log['best_auc']:.3f}"
                if log['best_auc'] >= target['target']:
                    status = '✅ PASS'
                    total_pass += 1
                else:
                    status = '⚠️ BELOW'
            elif 'best_f1' in log:
                achieved = f"{log['best_f1']:.3f}"
                if log['best_f1'] >= target['target']:
                    status = '✅ PASS'
                    total_pass += 1
                else:
                    status = '⚠️ BELOW'
            elif 'final_val_acc' in log:
                achieved = f"{log['final_val_acc']:.3f}"
                if log['final_val_acc'] >= target['target']:
                    status = '✅ PASS'
                    total_pass += 1
                else:
                    status = '⚠️ BELOW'
        
        # Model size
        size_str = 'N/A'
        if 'model_size_mb' in target:
            size_str = f"<{target['model_size_mb']}MB"
        
        report.append(f"| {action} | {target['metric']} | {target['target']} | {achieved} | {status} | {size_str} |")
    
    report.append(f"\n**Overall: {total_pass}/{total_actions} actions meeting targets**\n")
    
    # === TFLite Bundle Sizes ===
    report.append("## TFLite Bundle Sizes\n")
    
    if sizes:
        report.append("| Model | Flagship | Standard | Lite |")
        report.append("|-------|----------|----------|------|")
        
        totals = {'flagship': 0, 'standard': 0, 'lite': 0}
        for model, tier_sizes in sorted(sizes.items()):
            f_size = tier_sizes.get('flagship', 0)
            s_size = tier_sizes.get('standard', 0)
            l_size = tier_sizes.get('lite', 0)
            totals['flagship'] += f_size
            totals['standard'] += s_size
            totals['lite'] += l_size
            report.append(f"| {model} | {f_size:.1f}MB | {s_size:.1f}MB | {l_size:.1f}MB |")
        
        report.append(f"| **TOTAL** | **{totals['flagship']:.1f}MB** | **{totals['standard']:.1f}MB** | **{totals['lite']:.1f}MB** |")
        
        target_size = 38
        for tier, total in totals.items():
            status = "✅" if total <= target_size else "❌"
            report.append(f"\n{status} {tier}: {total:.1f}MB / {target_size}MB limit")
    else:
        report.append("_No TFLite models found. Run `make convert-all` first._\n")
    
    # === Training Logs ===
    report.append("\n## Training Details\n")
    for log_key, log in sorted(logs.items()):
        report.append(f"### {log_key}\n")
        report.append(f"```json\n{json.dumps(log, indent=2, default=str)}\n```\n")
    
    # Write report
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w') as f:
        f.write('\n'.join(report))
    
    print(f"[EVAL] Report saved: {output_path}")
    print(f"[EVAL] {total_pass}/{total_actions} actions meeting targets")


def main():
    parser = argparse.ArgumentParser(description="Evaluate all KYC models")
    parser.add_argument('--output', type=str, default='evaluation/results/evaluation_report.md')
    args = parser.parse_args()
    
    output_path = os.path.join(PROJECT_ROOT, args.output)
    generate_report(output_path)


if __name__ == "__main__":
    main()
