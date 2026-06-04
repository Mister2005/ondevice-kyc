"""
Action 9 — Risk Scorer: MLP Aggregator + Training
====================================================
3-layer MLP that aggregates all action scores into PASS/REVIEW/FAIL decision.
Trains on simulated risk data (domain-expert-generated distribution).

Target: F1 > 0.90, <0.5MB TFLite, <5ms inference

Reference: TRD Section 3 (Action 9), Feature Ticket TICKET-018
"""

import os
import argparse
import json
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, TensorDataset
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ============================================================================
# Model
# ============================================================================

class RiskScorer(nn.Module):
    """
    3-layer MLP that maps 6 action scores -> PASS/REVIEW/FAIL.
    
    Input features (6):
        [quality_score, doc_confidence, ocr_confidence,
         tamper_score, liveness_score, match_score]
    
    Output (3): softmax probabilities for [FAIL, REVIEW, PASS]
    """
    
    def __init__(self, input_dim: int = 6, hidden_dim: int = 64, num_classes: int = 3):
        super().__init__()
        
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(hidden_dim),
            nn.Dropout(0.2),
            
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.Dropout(0.1),
            
            nn.Linear(hidden_dim // 2, num_classes),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 6) — score vector from pipeline actions
        Returns:
            (B, 3) — logits for [FAIL, REVIEW, PASS]
        """
        return self.net(x)
    
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Get class probabilities."""
        logits = self.forward(x)
        return torch.softmax(logits, dim=-1)


# ============================================================================
# Simulated Risk Profiles Generator
# ============================================================================

def generate_simulated_risk_profiles(n_samples: int = 10000, seed: int = 42) -> tuple:
    """
    Generate domain-expert-designed simulated risk scoring data.
    
    The distribution follows real-world KYC patterns:
        - ~60% PASS: all scores high (genuine documents, live person)
        - ~25% REVIEW: borderline scores (poor lighting, worn documents)
        - ~15% FAIL: clear failures (spoof, tamper, mismatch)
    
    Features: [quality, doc_confidence, ocr_confidence, tamper, liveness, match]
    Labels: 0=FAIL, 1=REVIEW, 2=PASS
    """
    np.random.seed(seed)
    
    X = []
    y = []
    
    # ===== PASS cases (60%) =====
    n_pass = int(0.60 * n_samples)
    for _ in range(n_pass):
        quality = np.random.uniform(0.7, 1.0)
        doc_conf = np.random.uniform(0.75, 1.0)
        ocr_conf = np.random.uniform(0.8, 1.0)
        tamper = np.random.uniform(0.0, 0.25)  # Low tamper
        liveness = np.random.uniform(0.75, 1.0)  # High liveness
        match = np.random.uniform(0.7, 1.0)  # High match
        X.append([quality, doc_conf, ocr_conf, tamper, liveness, match])
        y.append(2)  # PASS
    
    # ===== REVIEW cases (25%) =====
    n_review = int(0.25 * n_samples)
    for _ in range(n_review):
        quality = np.random.uniform(0.4, 0.8)
        doc_conf = np.random.uniform(0.5, 0.85)
        ocr_conf = np.random.uniform(0.4, 0.85)
        tamper = np.random.uniform(0.15, 0.55)
        liveness = np.random.uniform(0.5, 0.8)
        match = np.random.uniform(0.45, 0.75)
        X.append([quality, doc_conf, ocr_conf, tamper, liveness, match])
        y.append(1)  # REVIEW
    
    # ===== FAIL cases (15%) =====
    n_fail = n_samples - n_pass - n_review
    for i in range(n_fail):
        fail_type = i % 4
        
        if fail_type == 0:
            # Spoof detected — low liveness
            quality = np.random.uniform(0.5, 0.9)
            doc_conf = np.random.uniform(0.6, 0.95)
            ocr_conf = np.random.uniform(0.5, 0.9)
            tamper = np.random.uniform(0.0, 0.3)
            liveness = np.random.uniform(0.0, 0.4)
            match = np.random.uniform(0.3, 0.7)
        elif fail_type == 1:
            # Tampered document — high tamper score
            quality = np.random.uniform(0.5, 0.9)
            doc_conf = np.random.uniform(0.6, 0.9)
            ocr_conf = np.random.uniform(0.3, 0.7)
            tamper = np.random.uniform(0.6, 1.0)
            liveness = np.random.uniform(0.6, 1.0)
            match = np.random.uniform(0.5, 0.9)
        elif fail_type == 2:
            # Face mismatch
            quality = np.random.uniform(0.6, 0.95)
            doc_conf = np.random.uniform(0.7, 0.95)
            ocr_conf = np.random.uniform(0.6, 0.95)
            tamper = np.random.uniform(0.0, 0.3)
            liveness = np.random.uniform(0.6, 0.95)
            match = np.random.uniform(0.0, 0.35)
        else:
            # Multiple failures
            quality = np.random.uniform(0.2, 0.5)
            doc_conf = np.random.uniform(0.3, 0.6)
            ocr_conf = np.random.uniform(0.2, 0.5)
            tamper = np.random.uniform(0.4, 0.8)
            liveness = np.random.uniform(0.2, 0.5)
            match = np.random.uniform(0.1, 0.4)
        
        X.append([quality, doc_conf, ocr_conf, tamper, liveness, match])
        y.append(0)  # FAIL
    
    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int64)
    
    # Shuffle
    indices = np.arange(len(X))
    np.random.shuffle(indices)
    X = X[indices]
    y = y[indices]
    
    return X, y


# ============================================================================
# Training
# ============================================================================

def train(args):
    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print(f"\n{'='*60}")
    print(f" Action 9: Risk Scorer Training")
    print(f" Device: {device}")
    print(f"{'='*60}\n")
    
    # Generate simulated risk data
    print("[DATA] Generating simulated risk scoring data...")
    X, y = generate_simulated_risk_profiles(n_samples=args.n_samples, seed=args.seed)
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.15, random_state=42, stratify=y_train)
    
    print(f"[DATA] Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    
    # Create dataloaders
    train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    val_ds = TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val))
    test_ds = TensorDataset(torch.from_numpy(X_test), torch.from_numpy(y_test))
    
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size)
    
    # Model
    model = RiskScorer(input_dim=6, hidden_dim=64, num_classes=3).to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()
    
    # Training loop
    train_losses, val_losses = [], []
    best_f1 = 0.0
    
    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        
        avg_train = epoch_loss / len(train_loader)
        train_losses.append(avg_train)
        
        # Validate
        model.eval()
        val_loss = 0
        all_preds, all_labels = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                val_loss += loss_fn(logits, yb).item()
                preds = logits.argmax(dim=-1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(yb.cpu().numpy())
        
        avg_val = val_loss / len(val_loader)
        val_losses.append(avg_val)
        f1 = f1_score(all_labels, all_preds, average='weighted')
        
        if f1 > best_f1:
            best_f1 = f1
            torch.save(model.state_dict(), os.path.join(args.output_dir, 'best_model.pt'))
        
        if epoch % 5 == 0 or epoch == 1:
            print(f"Epoch {epoch:3d}/{args.epochs} | "
                  f"Train: {avg_train:.4f} | Val: {avg_val:.4f} | F1: {f1:.3f}")
    
    # Final test evaluation
    print(f"\n{'='*40}")
    print(f" Test Evaluation")
    print(f"{'='*40}")
    
    model.load_state_dict(torch.load(os.path.join(args.output_dir, 'best_model.pt'), weights_only=True))
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for xb, yb in test_loader:
            xb = xb.to(device)
            preds = model(xb).argmax(dim=-1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(yb.numpy())
    
    print(classification_report(all_labels, all_preds, target_names=['FAIL', 'REVIEW', 'PASS']))
    test_f1 = f1_score(all_labels, all_preds, average='weighted')
    print(f"Test F1 (weighted): {test_f1:.3f} (target: >0.90)")
    
    # Export to ONNX
    model.eval()
    dummy = torch.randn(1, 6).to(device)
    onnx_path = os.path.join(args.output_dir, 'risk_scorer.onnx')
    try:
        torch.onnx.export(model, dummy, onnx_path, input_names=['scores'], output_names=['decision'],
                          dynamic_axes={'scores': {0: 'batch'}, 'decision': {0: 'batch'}}, opset_version=13)
        print(f"[ONNX] Exported: {onnx_path}")
    except Exception as e:
        print(f"[ONNX] Failed: {str(e).encode('ascii', 'ignore').decode('ascii')}")
    
    # Plot
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label='Train')
    plt.plot(val_losses, label='Val')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Action 9: Risk Scorer — Training Curves')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(args.output_dir, 'training_curves.png'), dpi=150)
    plt.close()
    
    # Log
    with open(os.path.join(args.output_dir, 'training_log.json'), 'w') as f:
        json.dump({
            'best_f1': float(best_f1),
            'test_f1': float(test_f1),
            'epochs': args.epochs,
            'n_samples': args.n_samples,
        }, f, indent=2)
    
    print(f"\n[DONE] Best F1: {best_f1:.3f}, Test F1: {test_f1:.3f}")


def main():
    parser = argparse.ArgumentParser(description="Action 9: Risk Scorer Training")
    parser.add_argument('--output_dir', type=str, default='models/action_9')
    parser.add_argument('--n_samples', type=int, default=10000)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--test', action='store_true')
    args = parser.parse_args()
    
    if args.test:
        args.epochs = 10
        args.n_samples = 500
    
    train(args)


if __name__ == "__main__":
    main()
