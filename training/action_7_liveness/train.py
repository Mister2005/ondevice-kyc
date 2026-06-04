"""
Action 7 — Passive Liveness Check: Model + Training
=====================================================
MobileNetV2 binary texture classifier for spoof detection.
Distinguishes live faces from print/replay/mask attacks.

Target: AUC > 0.90 on CelebA-Spoof test, ~5MB TFLite, <60ms inference

Reference: TRD Section 3 (Action 7), Feature Tickets TICKET-015, TICKET-016
"""

import os
import argparse
import json
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torchvision import transforms, models
from sklearn.metrics import roc_auc_score, classification_report
from tqdm import tqdm
import cv2
import matplotlib
matplotlib.use('Agg')

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import matplotlib.pyplot as plt


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ============================================================================
# Model
# ============================================================================

class LivenessClassifier(nn.Module):
    """
    MobileNetV2-based passive liveness detector.
    Binary classifier: 1.0 = live, 0.0 = spoof.
    
    Uses texture-based cues to detect print, replay, and mask attacks.
    """
    
    def __init__(self, pretrained: bool = True):
        super().__init__()
        
        if pretrained:
            base = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
        else:
            base = models.mobilenet_v2(weights=None)
        
        # Replace classifier head
        base.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(1280, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, 1),
            nn.Sigmoid(),
        )
        self.model = base
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 3, 224, 224) face image
        Returns:
            (B, 1) — liveness score [0=spoof, 1=live]
        """
        return self.model(x)


# ============================================================================
# Dataset
# ============================================================================

class LivenessDataset(Dataset):
    """
    CelebA-Spoof dataset loader.
    
    Expected structure:
        data_dir/
            Data/
                train/
                    <subject_id>/
                        live/
                            img.jpg
                        spoof/
                            img.jpg

    """
    
    def __init__(self, data_dir: str, split: str = 'train', img_size: int = 224, max_samples=None):
        self.img_size = img_size
        self.samples = []
        
        split_dir = os.path.join(data_dir, split)
        
        if os.path.exists(split_dir):
            self._load_from_dir(split_dir)
        else:
            raise FileNotFoundError(f"[ERROR] CelebA-Spoof dataset not found at {split_dir}.")
        
        if max_samples:
            self.samples = self.samples[:max_samples]
        
        # Count classes
        live_count = sum(1 for s in self.samples if s['label'] == 1)
        spoof_count = sum(1 for s in self.samples if s['label'] == 0)
        print(f"[LivenessDataset] {split}: {len(self.samples)} samples (live={live_count}, spoof={spoof_count})")
        
        # Transforms
        if split == 'train':
            self.transform = transforms.Compose([
                transforms.ToPILImage(),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.3, contrast=0.3),
                transforms.RandomGrayscale(p=0.1),
                transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
                transforms.RandomAffine(degrees=10),
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ])
        else:
            self.transform = transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ])
    
    def _load_from_dir(self, split_dir: str):
        """Load samples from directory structure."""
        for root, dirs, files in os.walk(split_dir):
            for fname in files:
                if not fname.lower().endswith(('.jpg', '.png', '.jpeg')):
                    continue
                fpath = os.path.join(root, fname)
                # Determine label from directory name
                if 'live' in root.lower() or 'real' in root.lower():
                    self.samples.append({'image': fpath, 'label': 1})
                elif 'spoof' in root.lower() or 'fake' in root.lower():
                    self.samples.append({'image': fpath, 'label': 0})
    

    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        img = cv2.imread(sample['image'])
        if img is None:
            return self.__getitem__(random.randint(0, len(self) - 1))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        img_tensor = self.transform(img)
        label = torch.tensor([sample['label']], dtype=torch.float32)
        
        return img_tensor, label


# ============================================================================
# Training
# ============================================================================

def train(args):
    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(args.output_dir, exist_ok=True)
    
    print(f"\n{'='*60}")
    print(f" Action 7: Passive Liveness Check Training")
    print(f" Device: {device}")
    print(f"{'='*60}\n")
    
    # Data
    max_samples = 30 if args.test else None
    train_ds = LivenessDataset(args.data_dir, 'train', max_samples=max_samples)
    val_ds = LivenessDataset(args.data_dir, 'val', max_samples=max_samples)
    
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    
    # Model
    model = LivenessClassifier(pretrained=True).to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = ReduceLROnPlateau(optimizer, patience=3, factor=0.5)
    loss_fn = nn.BCELoss()  # Using Sigmoid in model, so BCELoss not BCEWithLogitsLoss
    
    # Training
    best_auc = 0.0
    patience_counter = 0
    train_losses, val_losses, val_aucs = [], [], []
    
    for epoch in range(1, args.epochs + 1):
        # Train
        model.train()
        epoch_loss = 0.0
        for imgs, labels in tqdm(train_loader, desc=f"Epoch {epoch}", leave=False):
            imgs, labels = imgs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            preds = model(imgs)
            loss = loss_fn(preds, labels)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        
        avg_train = epoch_loss / max(len(train_loader), 1)
        train_losses.append(avg_train)
        
        # Validate
        model.eval()
        val_loss = 0.0
        all_labels, all_preds = [], []
        
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                preds = model(imgs)
                val_loss += loss_fn(preds, labels).item()
                all_labels.extend(labels.cpu().numpy().flatten())
                all_preds.extend(preds.cpu().numpy().flatten())
        
        avg_val = val_loss / max(len(val_loader), 1)
        val_losses.append(avg_val)
        
        try:
            auc = roc_auc_score(all_labels, all_preds)
        except ValueError:
            auc = 0.0
        val_aucs.append(auc)
        
        scheduler.step(avg_val)
        
        # Early stopping
        if auc > best_auc:
            best_auc = auc
            torch.save(model.state_dict(), os.path.join(args.output_dir, 'best_model.pt'))
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= 5 and not args.test:
                print(f"[EARLY STOP] No improvement for 5 epochs.")
                break
        
        print(f"Epoch {epoch:3d}/{args.epochs} | "
              f"Train: {avg_train:.4f} | Val: {avg_val:.4f} | "
              f"AUC: {auc:.3f} | Best: {best_auc:.3f}")
    
    # Save
    torch.save(model.state_dict(), os.path.join(args.output_dir, 'final_model.pt'))
    
    # Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.plot(train_losses, label='Train')
    ax1.plot(val_losses, label='Val')
    ax1.set_title('Action 7: Liveness — Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax2.plot(val_aucs, label='Val AUC', color='green')
    ax2.axhline(y=0.90, color='red', linestyle='--', label='Target (0.90)')
    ax2.set_title('Action 7: Liveness — AUC')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, 'training_curves.png'), dpi=150)
    plt.close()
    
    with open(os.path.join(args.output_dir, 'training_log.json'), 'w') as f:
        json.dump({'best_auc': best_auc, 'epochs': len(train_losses), 'config': vars(args)}, f, indent=2)
    
    print(f"\n[DONE] Best AUC: {best_auc:.3f} (target: >0.90)")


def main():
    parser = argparse.ArgumentParser(description="Action 7: Liveness Check Training")
    parser.add_argument('--data_dir', type=str, default=os.path.join(PROJECT_ROOT, 'data', 'lcc_fasd'))
    parser.add_argument('--output_dir', type=str, default=os.path.join(PROJECT_ROOT, 'models', 'action_7'))
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--test', action='store_true')
    args = parser.parse_args()
    
    if args.test:
        args.epochs = 3
        args.batch_size = 8
    
    train(args)


if __name__ == "__main__":
    main()
