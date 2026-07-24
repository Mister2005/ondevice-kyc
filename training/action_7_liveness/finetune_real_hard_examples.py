"""
Action 7 -- Liveness: fine-tune on real hard examples.

Root cause being fixed: on 2026-07-24, two different real, genuinely-live
phone selfies (harsh one-sided ceiling lighting, upward camera angle,
glasses) scored liveness P(live)=0.001-0.002 -- confirmed reproducible
offline against the standalone checkpoint, not a device fluke. This is
despite task #10's real-world-augmented CelebA-Spoof retrain already fixing
a *different* real selfie's identical failure mode earlier in this same
project. The augmentation clearly narrowed but didn't close the real-world
generalization gap.

Same targeted approach as the other two fixes: continue from the existing
checkpoint at a low learning rate, mixing a large sample of the existing
CelebA-Spoof (live + spoof) dataset with the actual real selfies confirmed
to fail, heavily oversampled with the existing real-world augmentation
pipeline so the model generalizes around these examples rather than just
memorizing them.

Usage:
    python -m training.action_7_liveness.finetune_real_hard_examples
"""
import glob
import os
import random

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch.utils.data import Dataset, DataLoader

from training.action_7_liveness.train_celeba_augmented import (
    parse_label_file, balance_classes, build_model, augment,
    DATA_ROOT, IMG_SIZE, IMAGENET_MEAN, IMAGENET_STD,
)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REAL_HARD_DIR = os.path.join(PROJECT_ROOT, "data", "real_hard_examples", "selfie_live")
CKPT_IN = os.path.join(PROJECT_ROOT, "models", "action_7", "liveness_celeba_augmented.pt")
CKPT_OUT = os.path.join(PROJECT_ROOT, "models", "action_7", "liveness_celeba_augmented.pt")
BATCH_SIZE = 64
EPOCHS = 3
LR = 2e-6
REGULARIZATION_PER_CLASS = 1500
HARD_EXAMPLE_OVERSAMPLE = 250  # live-labeled, oversampled with real-world augmentation


class MixedLivenessDataset(Dataset):
    def __init__(self, existing_paths, existing_labels, hard_example_paths, oversample):
        self.paths = existing_paths
        self.labels = existing_labels
        self.hard_paths = hard_example_paths
        self.oversample = oversample

    def __len__(self):
        return len(self.paths) + len(self.hard_paths) * self.oversample

    def __getitem__(self, idx):
        if idx < len(self.paths):
            img = Image.open(self.paths[idx]).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
            arr = augment(img)
            label = self.labels[idx]
        else:
            hard_idx = (idx - len(self.paths)) % len(self.hard_paths)
            img = Image.open(self.hard_paths[hard_idx]).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
            arr = augment(img)
            label = 1  # genuinely live
        arr = (arr / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        tensor = torch.from_numpy(arr.transpose(2, 0, 1).copy())
        return tensor, torch.tensor(label, dtype=torch.float32)


def score_hard_examples(model, device, hard_paths, label):
    model.eval()
    with torch.no_grad():
        for p in hard_paths:
            img = Image.open(p).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
            arr = (np.asarray(img, dtype=np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
            t = torch.from_numpy(arr.transpose(2, 0, 1).copy()).unsqueeze(0).to(device)
            prob = torch.sigmoid(model(t).squeeze(1)).item()
            print(f"{label}: {os.path.basename(p)} P(live)={prob:.4f}")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    hard_paths = glob.glob(os.path.join(REAL_HARD_DIR, "*"))
    print("Real hard examples:", hard_paths)
    assert len(hard_paths) > 0

    train_paths, train_labels = parse_label_file(os.path.join(DATA_ROOT, "metas", "intra_test", "train_label.txt"))
    train_paths, train_labels = balance_classes(train_paths, train_labels, REGULARIZATION_PER_CLASS)
    test_paths, test_labels = parse_label_file(os.path.join(DATA_ROOT, "metas", "intra_test", "test_label.txt"))
    test_paths, test_labels = balance_classes(test_paths, test_labels, 500)
    print(f"Regularization samples: {len(train_paths)}, held-out test: {len(test_paths)}")

    dataset = MixedLivenessDataset(train_paths, train_labels, hard_paths, HARD_EXAMPLE_OVERSAMPLE)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, drop_last=True)

    model = build_model().to(device)
    model.load_state_dict(torch.load(CKPT_IN, map_location=device))
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    score_hard_examples(model, device, hard_paths, "BEFORE fine-tune")

    model.train()
    for epoch in range(EPOCHS):
        tot_loss, tot_n = 0.0, 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x).squeeze(1)
            loss = F.binary_cross_entropy_with_logits(logits, y)
            loss.backward()
            optimizer.step()
            tot_loss += loss.item() * x.size(0)
            tot_n += x.size(0)
        print(f"Epoch {epoch+1}/{EPOCHS} loss={tot_loss/tot_n:.4f}")

    score_hard_examples(model, device, hard_paths, "AFTER fine-tune")

    model.eval()
    probs, labels_arr = [], []
    with torch.no_grad():
        for p, l in zip(test_paths, test_labels):
            img = Image.open(p).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
            arr = (np.asarray(img, dtype=np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
            t = torch.from_numpy(arr.transpose(2, 0, 1).copy()).unsqueeze(0).to(device)
            probs.append(torch.sigmoid(model(t).squeeze(1)).item())
            labels_arr.append(l)
    auc = roc_auc_score(labels_arr, probs)
    print(f"Held-out test AUC={auc:.4f}")

    torch.save(model.state_dict(), CKPT_OUT)
    print("Saved fine-tuned checkpoint to", CKPT_OUT)


if __name__ == "__main__":
    main()
