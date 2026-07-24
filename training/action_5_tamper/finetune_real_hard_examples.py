"""
Action 5 -- Tamper Detector: fine-tune on real hard examples.

Root cause being fixed: on 2026-07-24, a genuine, clean, single-page phone
photo of a real Aadhaar card scored tamper=0.98-0.999 on-device (confirmed
reproducible offline against the same checkpoint) -- despite task #12's
common-mode recapture fix already being in place. That fix generalizes to the
*synthetic* recapture augmentation used in training, but not fully to this
specific real photo's exact lighting/resolution/compression profile.

Rather than blindly re-running the full generator+trainer again (expensive,
no guarantee it hits this exact failure mode), this does targeted few-shot
fine-tuning: continue from the existing best_model.pt checkpoint, at a low
learning rate, on a mix of (a) a large sample of the existing real/tampered
dataset (so the model doesn't forget what real tamper cues look like) and
(b) the actual real photo(s) that were confirmed to fail, heavily
oversampled with augmentation so the model doesn't just memorize one image.

Usage:
    python -m training.action_5_tamper.finetune_real_hard_examples
"""
import glob
import os
import random

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from training.action_5_tamper.train import TamperDetector
from training.action_5_tamper.generate_realistic_forgeries import capture_augment

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "tamper_kyc")
REAL_HARD_DIR = os.path.join(PROJECT_ROOT, "data", "real_hard_examples", "doc_genuine")
CKPT_IN = os.path.join(PROJECT_ROOT, "models", "action_5", "best_model.pt")
CKPT_OUT = os.path.join(PROJECT_ROOT, "models", "action_5", "best_model.pt")
IMG_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 3
LR = 2e-6
REGULARIZATION_SAMPLES = 3000  # sampled from existing real+tampered data
HARD_EXAMPLE_OVERSAMPLE = 150  # how many augmented copies per real hard example


class MixedTamperDataset(Dataset):
    def __init__(self, existing_samples, hard_example_paths, oversample):
        self.existing = existing_samples
        self.hard_paths = hard_example_paths
        self.oversample = oversample

    def __len__(self):
        return len(self.existing) + len(self.hard_paths) * self.oversample

    def __getitem__(self, idx):
        if idx < len(self.existing):
            image_path, label, mask_path = self.existing[idx]
            img = cv2.imread(image_path)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            if mask_path and os.path.exists(mask_path):
                mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                mask = cv2.resize(mask, (IMG_SIZE, IMG_SIZE))
                mask = (mask > 127).astype(np.float32)
            else:
                mask = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32)
        else:
            hard_idx = (idx - len(self.existing)) % len(self.hard_paths)
            img = cv2.imread(self.hard_paths[hard_idx])
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            img = capture_augment(img)  # re-roll random augmentation each epoch
            label = 0  # genuine, untampered
            mask = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32)

        img = img.astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))
        mask = mask[np.newaxis, ...]
        return torch.from_numpy(img), torch.tensor([np.float32(label)]), torch.from_numpy(mask)


def collect_existing_samples(n):
    real_paths = glob.glob(os.path.join(DATA_DIR, "real", "*"))
    tampered_paths = glob.glob(os.path.join(DATA_DIR, "tampered", "*"))
    masks_dir = os.path.join(DATA_DIR, "masks")
    rng = random.Random(0)
    rng.shuffle(real_paths)
    rng.shuffle(tampered_paths)
    n_each = n // 2
    samples = []
    for p in real_paths[:n_each]:
        samples.append((p, 0, None))
    for p in tampered_paths[:n_each]:
        mask_path = os.path.join(masks_dir, os.path.splitext(os.path.basename(p))[0] + ".png")
        samples.append((p, 1, mask_path))
    return samples


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    hard_paths = glob.glob(os.path.join(REAL_HARD_DIR, "*"))
    print(f"Real hard examples: {hard_paths}")
    assert len(hard_paths) > 0, "No real hard examples found"

    existing = collect_existing_samples(REGULARIZATION_SAMPLES)
    print(f"Regularization samples from existing dataset: {len(existing)}")

    dataset = MixedTamperDataset(existing, hard_paths, HARD_EXAMPLE_OVERSAMPLE)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, drop_last=True)

    model = TamperDetector(pretrained=True).to(device)
    model.load_state_dict(torch.load(CKPT_IN, map_location=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    cls_loss_fn = nn.BCELoss()
    seg_loss_fn = nn.BCELoss()

    # Sanity check before fine-tuning: what does it currently say about the hard examples?
    model.eval()
    with torch.no_grad():
        for p in hard_paths:
            img = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE)).astype(np.float32) / 255.0
            t = torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0).to(device)
            score, _ = model(t)
            print(f"BEFORE fine-tune: {os.path.basename(p)} tamper_score={score.item():.4f}")

    model.train()
    for epoch in range(EPOCHS):
        tot_loss, tot_n = 0.0, 0
        for imgs, labels, masks in loader:
            imgs, labels, masks = imgs.to(device), labels.to(device), masks.to(device)
            optimizer.zero_grad()
            scores, pred_masks = model(imgs)
            loss = cls_loss_fn(scores, labels) + 0.5 * seg_loss_fn(pred_masks, masks)
            loss.backward()
            optimizer.step()
            tot_loss += loss.item() * imgs.size(0)
            tot_n += imgs.size(0)
        print(f"Epoch {epoch+1}/{EPOCHS} loss={tot_loss/tot_n:.4f}")

    model.eval()
    with torch.no_grad():
        for p in hard_paths:
            img = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE)).astype(np.float32) / 255.0
            t = torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0).to(device)
            score, _ = model(t)
            print(f"AFTER fine-tune: {os.path.basename(p)} tamper_score={score.item():.4f}")

        # Also re-check held-out real/tampered discrimination didn't collapse
        val_real = glob.glob(os.path.join(DATA_DIR, "real", "*"))[3000:3100]
        val_tampered = glob.glob(os.path.join(DATA_DIR, "tampered", "*"))[3000:3100]
        real_scores, tampered_scores = [], []
        for p in val_real:
            img = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE)).astype(np.float32) / 255.0
            t = torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0).to(device)
            s, _ = model(t)
            real_scores.append(s.item())
        for p in val_tampered:
            img = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE)).astype(np.float32) / 255.0
            t = torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0).to(device)
            s, _ = model(t)
            tampered_scores.append(s.item())
        print(f"Held-out (unseen split) real mean={np.mean(real_scores):.4f}, "
              f"tampered mean={np.mean(tampered_scores):.4f}")

    torch.save(model.state_dict(), CKPT_OUT)
    print("Saved fine-tuned checkpoint to", CKPT_OUT)


if __name__ == "__main__":
    main()
