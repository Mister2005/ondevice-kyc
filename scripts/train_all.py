"""
Master Training Orchestrator
=============================
Runs all 9 action training stages sequentially.
Designed for local GPU training on RTX 5060 (8GB VRAM).

Usage:
    python train_all.py                    # Train everything
    python train_all.py --action 2         # Train only Action 2
    python train_all.py --skip 1 4 6 8     # Skip specified actions
    python train_all.py --dry-run          # Print plan without training

Reference: TRD Section 2 (training pipeline)
"""

import os
import sys
import json
import time
import argparse
import subprocess
import traceback
from datetime import datetime, timedelta

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)


# ============================================================================
# Training Configuration (tuned for RTX 5060 8GB VRAM)
# ============================================================================

TRAINING_STAGES = [
    {
        'action': 1,
        'name': 'Quality Gate',
        'type': 'heuristic',
        'description': 'No ML training — heuristic-based quality checks',
    },
    {
        'action': 2,
        'name': 'Document Detector',
        'type': 'pytorch',
        'script': 'training/action_2_doc_detector/train.py',
        'args': ['--data_dir', 'data/midv500', '--output_dir', 'models/action_2',
                 '--epochs', '50', '--batch_size', '8', '--lr', '1e-3'],
        'est_minutes': 30,
    },
    {
        'action': 3,
        'name': 'Document Classifier',
        'type': 'tensorflow',
        'script': 'training/action_3_doc_classifier/train.py',
        'args': ['--data_dir', 'data/midv500', '--output_dir', 'models/action_3',
                 '--batch_size', '32', '--phase1_epochs', '20', '--phase2_epochs', '10'],
        'est_minutes': 20,
    },
    {
        'action': 4,
        'name': 'OCR Engine',
        'type': 'export',
        'script': 'training/action_4_ocr/export_paddleocr.py',
        'args': ['--output_dir', 'models/action_4'],
        'est_minutes': 2,
    },
    {
        'action': 5,
        'name': 'Tamper Detector',
        'type': 'pytorch',
        'script': 'training/action_5_tamper/train.py',
        'args': ['--data_dir', 'data/tamper', '--output_dir', 'models/action_5',
                 '--epochs', '40', '--batch_size', '16', '--lr', '1e-3'],
        'est_minutes': 25,
    },
    {
        'action': 6,
        'name': 'Face Detector',
        'type': 'download',
        'script': 'training/action_6_face_detector/download_blazeface.py',
        'args': ['--output_dir', 'models/action_6'],
        'est_minutes': 1,
    },
    {
        'action': 7,
        'name': 'Liveness Check',
        'type': 'pytorch',
        'script': 'training/action_7_liveness/train.py',
        'args': ['--data_dir', 'data/celeba_spoof', '--output_dir', 'models/action_7',
                 '--epochs', '30', '--batch_size', '32', '--lr', '3e-4'],
        'est_minutes': 15,
    },
    {
        'action': 8,
        'name': 'Face Match',
        'type': 'download',
        'script': 'training/action_8_face_match/download_and_convert.py',
        'args': ['--output_dir', 'models/action_8'],
        'est_minutes': 2,
    },
    {
        'action': 9,
        'name': 'Risk Scorer',
        'type': 'pytorch',
        'script': 'training/action_9_risk_scorer/train.py',
        'args': ['--output_dir', 'models/action_9', '--epochs', '50',
                 '--batch_size', '256', '--n_samples', '10000'],
        'est_minutes': 5,
    },
]


def run_stage(stage: dict, dry_run: bool = False) -> dict:
    """Run a single training stage and return results."""
    action_id = stage['action']
    name = stage['name']

    print(f"\n{'='*60}")
    print(f"  Action {action_id}: {name}")
    print(f"  Type: {stage['type']}")
    if 'est_minutes' in stage:
        print(f"  Estimated time: ~{stage['est_minutes']} minutes")
    print(f"{'='*60}\n")

    if stage['type'] == 'heuristic':
        print(f"  [SKIP] No ML training needed for Action {action_id}")
        return {'action': action_id, 'status': 'SKIPPED', 'reason': 'heuristic', 'time_s': 0}

    if dry_run:
        cmd = ['python', stage['script']] + stage.get('args', [])
        print(f"  [DRY RUN] Would execute: {' '.join(cmd)}")
        return {'action': action_id, 'status': 'DRY_RUN', 'time_s': 0}

    script = os.path.join(PROJECT_ROOT, stage['script'])
    if not os.path.exists(script):
        print(f"  [ERROR] Script not found: {script}")
        return {'action': action_id, 'status': 'ERROR', 'reason': 'script_not_found', 'time_s': 0}

    cmd = [sys.executable, script] + stage.get('args', [])
    start = time.time()

    try:
        env = os.environ.copy()
        env['PYTHONIOENCODING'] = 'utf-8'
        result = subprocess.run(
            cmd,
            cwd=PROJECT_ROOT,
            capture_output=False,  # Stream output to console
            text=True,
            timeout=3600 * 2,  # 2 hour timeout per action
            env=env,
        )

        elapsed = time.time() - start

        if result.returncode == 0:
            print(f"\n  [OK] Action {action_id} completed in {elapsed/60:.1f} minutes")
            return {'action': action_id, 'status': 'OK', 'time_s': elapsed}
        else:
            print(f"\n  [ERROR] Action {action_id} failed (exit code {result.returncode})")
            return {'action': action_id, 'status': 'FAILED', 'exit_code': result.returncode, 'time_s': elapsed}

    except subprocess.TimeoutExpired:
        elapsed = time.time() - start
        print(f"\n  [TIMEOUT] Action {action_id} exceeded 2 hour limit")
        return {'action': action_id, 'status': 'TIMEOUT', 'time_s': elapsed}
    except Exception as e:
        elapsed = time.time() - start
        print(f"\n  [ERROR] Action {action_id}: {e}")
        traceback.print_exc()
        return {'action': action_id, 'status': 'ERROR', 'reason': str(e), 'time_s': elapsed}


def main():
    parser = argparse.ArgumentParser(description="Master Training Orchestrator")
    parser.add_argument('--action', type=int, help='Train only this action')
    parser.add_argument('--skip', type=int, nargs='+', default=[], help='Skip these actions')
    parser.add_argument('--dry-run', action='store_true', help='Print plan without training')
    parser.add_argument('--from-action', type=int, default=1, help='Start from this action')
    args = parser.parse_args()

    print("=" * 60)
    print(" On-Device KYC — Master Training Orchestrator")
    print(f" Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)

    # Estimate total time
    total_est = sum(s.get('est_minutes', 0) for s in TRAINING_STAGES
                    if s['action'] not in args.skip and s['action'] >= args.from_action)
    print(f"\n Estimated total time: ~{total_est} minutes ({total_est/60:.1f} hours)")

    results = []
    total_start = time.time()

    for stage in TRAINING_STAGES:
        action_id = stage['action']

        # Filter by --action flag
        if args.action and action_id != args.action:
            continue

        # Skip specified actions
        if action_id in args.skip:
            print(f"\n  [SKIP] Action {action_id}: {stage['name']} (user-skipped)")
            results.append({'action': action_id, 'status': 'SKIPPED', 'reason': 'user', 'time_s': 0})
            continue

        # Start from specified action
        if action_id < args.from_action:
            continue

        result = run_stage(stage, dry_run=args.dry_run)
        results.append(result)

    total_elapsed = time.time() - total_start

    # Summary
    print(f"\n\n{'='*60}")
    print(f" Training Summary")
    print(f" Total time: {total_elapsed/60:.1f} minutes")
    print(f"{'='*60}\n")

    for r in results:
        icon = 'OK' if r['status'] == 'OK' else 'SKIP' if 'SKIP' in r['status'] else 'FAIL'
        time_str = f"{r['time_s']/60:.1f}min" if r['time_s'] > 0 else '-'
        print(f"  [{icon:4s}] Action {r['action']:1d}: {time_str}")

    # Save results
    log_path = os.path.join(PROJECT_ROOT, 'models', 'training_summary.json')
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, 'w') as f:
        json.dump({
            'timestamp': datetime.now().isoformat(),
            'total_time_minutes': total_elapsed / 60,
            'results': results,
        }, f, indent=2)
    print(f"\n  Summary saved: {log_path}")


if __name__ == "__main__":
    main()
