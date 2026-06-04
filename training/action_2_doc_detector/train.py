"""
Action 2 — Document Detector: Training Script
===============================================
Train SSD+MobileNetV3 for document bounding box detection.
Target: mAP@0.5 > 0.88 on MIDV-500 test set.

Usage:
    python train.py --data_dir data/midv500 --output_dir models/action_2 --epochs 50 --batch_size 32
    python train.py --test  # Quick test with synthetic data

Reference: TRD Section 3 (Action 2), Feature Ticket TICKET-007
"""

import os
import sys
import argparse
import time
import json
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import build_model
from dataset import get_dataloaders


def set_seed(seed: int = 42):
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class DocumentDetectorTrainer:
    """Training orchestrator for the document detector."""
    
    def __init__(self, args):
        self.args = args
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"[TRAINER] Using device: {self.device}")
        
        if torch.cuda.is_available():
            print(f"[TRAINER] GPU: {torch.cuda.get_device_name(0)}")
            print(f"[TRAINER] VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f}GB")
        
        # Build model
        self.model = build_model(simplified=True, pretrained=True).to(self.device)
        
        # Optimizer + Scheduler
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay,
        )
        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=args.epochs,
            eta_min=1e-6,
        )
        
        # Loss: Smooth L1 for bbox regression + BCE for confidence
        self.bbox_loss_fn = nn.SmoothL1Loss()
        self.conf_loss_fn = nn.BCELoss()
        
        # Tracking
        self.train_losses = []
        self.val_losses = []
        self.best_val_loss = float('inf')
    
    def train_epoch(self, loader) -> float:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        pbar = tqdm(loader, desc="Training", leave=False)
        for images, targets in pbar:
            images = images.to(self.device)
            
            # Build target tensors
            batch_bboxes = []
            batch_confs = []
            for tgt in targets:
                if tgt['boxes'].shape[0] > 0:
                    bbox = tgt['boxes'][0]  # Take first bbox (single document)
                    batch_bboxes.append(bbox)
                    batch_confs.append(1.0)
                else:
                    batch_bboxes.append(torch.tensor([0.0, 0.0, 0.0, 0.0]))
                    batch_confs.append(0.0)
            
            gt_bboxes = torch.stack(batch_bboxes).to(self.device)
            gt_confs = torch.tensor(batch_confs, dtype=torch.float32).to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            preds = self.model(images)  # (B, 5) — [x1, y1, x2, y2, conf]
            
            pred_bboxes = preds[:, :4]
            pred_confs = preds[:, 4]
            
            # Loss
            bbox_loss = self.bbox_loss_fn(pred_bboxes, gt_bboxes)
            conf_loss = self.conf_loss_fn(pred_confs, gt_confs)
            loss = bbox_loss + 0.5 * conf_loss
            
            # Backward
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
            self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        return total_loss / max(num_batches, 1)
    
    @torch.no_grad()
    def validate(self, loader) -> dict:
        """Validate model and compute metrics."""
        self.model.eval()
        total_loss = 0.0
        total_iou = 0.0
        num_batches = 0
        num_samples = 0
        
        for images, targets in loader:
            images = images.to(self.device)
            
            batch_bboxes = []
            batch_confs = []
            for tgt in targets:
                if tgt['boxes'].shape[0] > 0:
                    batch_bboxes.append(tgt['boxes'][0])
                    batch_confs.append(1.0)
                else:
                    batch_bboxes.append(torch.tensor([0.0, 0.0, 0.0, 0.0]))
                    batch_confs.append(0.0)
            
            gt_bboxes = torch.stack(batch_bboxes).to(self.device)
            gt_confs = torch.tensor(batch_confs, dtype=torch.float32).to(self.device)
            
            preds = self.model(images)
            pred_bboxes = preds[:, :4]
            pred_confs = preds[:, 4]
            
            bbox_loss = self.bbox_loss_fn(pred_bboxes, gt_bboxes)
            conf_loss = self.conf_loss_fn(pred_confs, gt_confs)
            loss = bbox_loss + 0.5 * conf_loss
            
            total_loss += loss.item()
            
            # Compute IoU
            for pred_bb, gt_bb, gt_c in zip(pred_bboxes, gt_bboxes, gt_confs):
                if gt_c > 0.5:
                    iou = self._compute_iou(pred_bb, gt_bb)
                    total_iou += iou
                    num_samples += 1
            
            num_batches += 1
        
        avg_loss = total_loss / max(num_batches, 1)
        avg_iou = total_iou / max(num_samples, 1)
        
        # Approximate mAP@0.5 as the fraction of detections with IoU > 0.5
        # (simplified metric for training monitoring)
        
        return {
            'val_loss': avg_loss,
            'avg_iou': avg_iou,
        }
    
    def _compute_iou(self, box1: torch.Tensor, box2: torch.Tensor) -> float:
        """Compute IoU between two boxes [x1, y1, x2, y2]."""
        x1 = torch.max(box1[0], box2[0])
        y1 = torch.max(box1[1], box2[1])
        x2 = torch.min(box1[2], box2[2])
        y2 = torch.min(box1[3], box2[3])
        
        inter = torch.clamp(x2 - x1, min=0) * torch.clamp(y2 - y1, min=0)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - inter
        
        return float(inter / (union + 1e-6))
    
    def train(self, train_loader, val_loader):
        """Full training loop."""
        print(f"\n{'='*60}")
        print(f" Action 2: Document Detector Training")
        print(f" Epochs: {self.args.epochs} | LR: {self.args.lr}")
        print(f" Device: {self.device}")
        print(f"{'='*60}\n")
        
        for epoch in range(1, self.args.epochs + 1):
            epoch_start = time.time()
            
            # Train
            train_loss = self.train_epoch(train_loader)
            self.train_losses.append(train_loss)
            
            # Validate
            val_metrics = self.validate(val_loader)
            val_loss = val_metrics['val_loss']
            self.val_losses.append(val_loss)
            
            # Update scheduler
            self.scheduler.step()
            
            # Save best model
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.save_checkpoint(os.path.join(self.args.output_dir, 'best_model.pt'))
            
            # Print progress
            elapsed = time.time() - epoch_start
            print(
                f"Epoch {epoch:3d}/{self.args.epochs} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Avg IoU: {val_metrics['avg_iou']:.3f} | "
                f"LR: {self.scheduler.get_last_lr()[0]:.2e} | "
                f"Time: {elapsed:.1f}s"
            )
        
        # Save final model and training curves
        self.save_checkpoint(os.path.join(self.args.output_dir, 'final_model.pt'))
        self.plot_training_curves()
        self.save_training_log()
        
        print(f"\n[DONE] Best val loss: {self.best_val_loss:.4f}")
        print(f"[DONE] Model saved to: {self.args.output_dir}")
    
    def save_checkpoint(self, path: str):
        """Save model checkpoint."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'best_val_loss': self.best_val_loss,
            'args': vars(self.args),
        }, path)
    
    def plot_training_curves(self):
        """Save training/validation loss curves."""
        plt.figure(figsize=(10, 6))
        plt.plot(self.train_losses, label='Train Loss', linewidth=2)
        plt.plot(self.val_losses, label='Val Loss', linewidth=2)
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Action 2: Document Detector — Training Curves')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        path = os.path.join(self.args.output_dir, 'training_curves.png')
        plt.savefig(path, dpi=150)
        plt.close()
        print(f"[PLOT] Training curves saved to: {path}")
    
    def save_training_log(self):
        """Save training metrics as JSON."""
        log = {
            'action': 'Action 2 — Document Detector',
            'model': 'SimplifiedDocDetector (MobileNetV3-Small)',
            'best_val_loss': self.best_val_loss,
            'total_epochs': len(self.train_losses),
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'config': vars(self.args),
        }
        path = os.path.join(self.args.output_dir, 'training_log.json')
        with open(path, 'w') as f:
            json.dump(log, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description="Action 2: Document Detector Training")
    parser.add_argument('--data_dir', type=str, default='data/midv500', help='Dataset directory')
    parser.add_argument('--output_dir', type=str, default='models/action_2', help='Output directory')
    parser.add_argument('--epochs', type=int, default=50, help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4, help='Weight decay')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--test', action='store_true', help='Quick test with synthetic data')
    args = parser.parse_args()
    
    # Reproducibility
    set_seed(args.seed)
    
    # Quick test mode
    if args.test:
        args.epochs = 3
        args.batch_size = 4
        max_samples = 20
        print("[TEST MODE] Running with 3 epochs, 20 samples")
    else:
        max_samples = None
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Data
    train_loader, val_loader, test_loader = get_dataloaders(
        args.data_dir, args.batch_size, max_samples=max_samples, num_workers=0,
    )
    
    # Train
    trainer = DocumentDetectorTrainer(args)
    trainer.train(train_loader, val_loader)
    
    # Final evaluation on test set
    print("\n[EVAL] Evaluating on test set...")
    test_metrics = trainer.validate(test_loader)
    print(f"[EVAL] Test Loss: {test_metrics['val_loss']:.4f} | Test IoU: {test_metrics['avg_iou']:.3f}")


if __name__ == "__main__":
    main()
