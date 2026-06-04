"""
Action 5 — Tamper Detector: Model + Training
==============================================
EfficientNet-Lite0 dual-head: binary classifier + U-Net decoder.
Detects digital tampering and produces pixel-level tamper mask.

Target: AUC > 0.90 (classifier), IoU > 0.65 (segmentation), ~3MB TFLite

Reference: TRD Section 3 (Action 5), Feature Tickets TICKET-012, TICKET-013
"""

import os
import sys
import argparse
import json
import random
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.metrics import roc_auc_score
from tqdm import tqdm
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ============================================================================
# Model
# ============================================================================

class TamperDetector(nn.Module):
    """
    Dual-head tamper detector:
      Head 1: Binary forgery classifier → tamper_score [0, 1]
      Head 2: Tiny U-Net decoder → tamper_mask [224, 224]
    
    Backbone: EfficientNet-B0 (pretrained on ImageNet)
    """
    
    def __init__(self, pretrained: bool = True):
        super().__init__()
        
        # Use torchvision's EfficientNet-B0 for better compatibility
        from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
        
        if pretrained:
            base = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
        else:
            base = efficientnet_b0(weights=None)
        
        self.backbone = base.features  # Output: (B, 1280, 7, 7) for 224x224 input
        
        # Head 1: Binary classifier
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(1280, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 1),
            nn.Sigmoid(),
        )
        
        # Head 2: Tamper localization decoder (tiny U-Net)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(1280, 256, 4, stride=2, padding=1),  # 7→14
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1),   # 14→28
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),    # 28→56
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),     # 56→112
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 1, 4, stride=2, padding=1),      # 112→224
            nn.Sigmoid(),
        )
    
    def forward(self, x: torch.Tensor):
        """
        Args:
            x: (B, 3, 224, 224) document crop
        Returns:
            tamper_score: (B, 1) — probability of tampering
            tamper_mask: (B, 1, 224, 224) — pixel-level tamper probability
        """
        features = self.backbone(x)          # (B, 1280, 7, 7)
        tamper_score = self.classifier(features)  # (B, 1)
        tamper_mask = self.decoder(features)      # (B, 1, 224, 224)
        return tamper_score, tamper_mask


# ============================================================================
# Dataset
# ============================================================================

class TamperDataset(Dataset):
    """
    Dataset for tamper detection training.
    
    Expected structure:
        data_dir/
            real/         # Authentic document crops
                img_001.jpg
            tampered/     # Tampered document crops
                img_001.jpg
            masks/        # Binary tamper masks (white = tampered region)
                img_001.png
    """
    
    def __init__(self, data_dir: str, split: str = 'train', img_size: int = 224, max_samples=None):
        self.img_size = img_size
        self.samples = []
        
        real_dir = os.path.join(data_dir, 'real')
        tampered_dir = os.path.join(data_dir, 'tampered')
        masks_dir = os.path.join(data_dir, 'masks')
        
        # Load real (non-tampered) samples
        if os.path.exists(real_dir):
            for fname in os.listdir(real_dir):
                if fname.lower().endswith(('.jpg', '.png', '.jpeg')):
                    self.samples.append({
                        'image': os.path.join(real_dir, fname),
                        'label': 0,
                        'mask': None,
                    })
        
        # Load tampered samples
        if os.path.exists(tampered_dir):
            for fname in os.listdir(tampered_dir):
                if fname.lower().endswith(('.jpg', '.png', '.jpeg')):
                    mask_path = os.path.join(masks_dir, os.path.splitext(fname)[0] + '.png')
                    self.samples.append({
                        'image': os.path.join(tampered_dir, fname),
                        'label': 1,
                        'mask': mask_path if os.path.exists(mask_path) else None,
                    })
        
        if len(self.samples) == 0:
            raise ValueError(f"[ERROR] No data at {data_dir}. Please generate forgeries from real dataset.")
        
        # Split
        random.seed(42)
        random.shuffle(self.samples)
        n = len(self.samples)
        if split == 'train':
            self.samples = self.samples[:int(0.7 * n)]
        elif split == 'val':
            self.samples = self.samples[int(0.7 * n):int(0.85 * n)]
        else:
            self.samples = self.samples[int(0.85 * n):]
        
        if max_samples:
            self.samples = self.samples[:max_samples]
        
        print(f"[TamperDataset] {split}: {len(self.samples)} samples")
    

    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        # Load image
        img = cv2.imread(sample['image'])
        if img is None:
            return self.__getitem__(random.randint(0, len(self) - 1))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.img_size, self.img_size))
        img = img.astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))  # HWC → CHW
        
        # Label
        label = np.float32(sample['label'])
        
        # Mask
        if sample['mask'] and os.path.exists(sample['mask']):
            mask = cv2.imread(sample['mask'], cv2.IMREAD_GRAYSCALE)
            mask = cv2.resize(mask, (self.img_size, self.img_size))
            mask = (mask > 127).astype(np.float32)
        else:
            mask = np.zeros((self.img_size, self.img_size), dtype=np.float32)
        
        mask = mask[np.newaxis, ...]  # Add channel dim: (1, H, W)
        
        return torch.from_numpy(img), torch.tensor([label]), torch.from_numpy(mask)


# ============================================================================
# Training
# ============================================================================

def train(args):
    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(args.output_dir, exist_ok=True)
    
    print(f"\n{'='*60}")
    print(f" Action 5: Tamper Detector Training")
    print(f" Device: {device}")
    print(f"{'='*60}\n")
    
    # Data
    max_samples = 20 if args.test else None
    train_ds = TamperDataset(args.data_dir, 'train', max_samples=max_samples)
    val_ds = TamperDataset(args.data_dir, 'val', max_samples=max_samples)
    
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    
    # Model
    model = TamperDetector(pretrained=True).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, patience=3, factor=0.5)
    
    # Loss
    cls_loss_fn = nn.BCELoss()
    seg_loss_fn = nn.BCELoss()
    
    # Training loop
    best_auc = 0.0
    train_losses, val_losses = [], []
    
    for epoch in range(1, args.epochs + 1):
        # Train
        model.train()
        epoch_loss = 0.0
        for imgs, labels, masks in tqdm(train_loader, desc=f"Epoch {epoch}", leave=False):
            imgs, labels, masks = imgs.to(device), labels.to(device), masks.to(device)
            
            optimizer.zero_grad()
            pred_score, pred_mask = model(imgs)
            
            cls_loss = cls_loss_fn(pred_score, labels)
            seg_loss = seg_loss_fn(pred_mask, masks)
            loss = cls_loss + 0.5 * seg_loss
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            epoch_loss += loss.item()
        
        avg_train_loss = epoch_loss / max(len(train_loader), 1)
        train_losses.append(avg_train_loss)
        
        # Validate
        model.eval()
        val_loss = 0.0
        all_labels, all_scores = [], []
        
        with torch.no_grad():
            for imgs, labels, masks in val_loader:
                imgs, labels, masks = imgs.to(device), labels.to(device), masks.to(device)
                pred_score, pred_mask = model(imgs)
                
                cls_loss = cls_loss_fn(pred_score, labels)
                seg_loss = seg_loss_fn(pred_mask, masks)
                val_loss += (cls_loss + 0.5 * seg_loss).item()
                
                all_labels.extend(labels.cpu().numpy().flatten())
                all_scores.extend(pred_score.cpu().numpy().flatten())
        
        avg_val_loss = val_loss / max(len(val_loader), 1)
        val_losses.append(avg_val_loss)
        
        # AUC
        try:
            auc = roc_auc_score(all_labels, all_scores)
        except ValueError:
            auc = 0.0
        
        scheduler.step(avg_val_loss)
        
        # Save best
        if auc > best_auc:
            best_auc = auc
            torch.save(model.state_dict(), os.path.join(args.output_dir, 'best_model.pt'))
        
        print(f"Epoch {epoch:3d}/{args.epochs} | "
              f"Train: {avg_train_loss:.4f} | Val: {avg_val_loss:.4f} | "
              f"AUC: {auc:.3f} | Best AUC: {best_auc:.3f}")
    
    # Save final
    torch.save(model.state_dict(), os.path.join(args.output_dir, 'final_model.pt'))
    
    # Plot
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Action 5: Tamper Detector — Training Curves')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(args.output_dir, 'training_curves.png'), dpi=150)
    plt.close()
    
    # Log
    with open(os.path.join(args.output_dir, 'training_log.json'), 'w') as f:
        json.dump({'best_auc': best_auc, 'epochs': args.epochs, 'config': vars(args)}, f, indent=2)
    
    print(f"\n[DONE] Best AUC: {best_auc:.3f} (target: >0.90)")


def main():
    parser = argparse.ArgumentParser(description="Action 5: Tamper Detector Training")
    parser.add_argument('--data_dir', type=str, default='data/tamper')
    parser.add_argument('--output_dir', type=str, default='models/action_5')
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--test', action='store_true')
    args = parser.parse_args()
    
    if args.test:
        args.epochs = 3
        args.batch_size = 4
    
    train(args)


if __name__ == "__main__":
    main()
