"""
Action 3 -- Document Classifier: fine-tune on real hard examples.

Root cause being fixed: on 2026-07-24, a genuine, clean, single-page phone
photo of a real Aadhaar card scored P(NOT_DOCUMENT)=0.83 (vs P(ID_CARD)=0.15)
-- above the pipeline's NOT_DOCUMENT_THRESHOLD=0.75, hard-failing a real KYC
submission. This is despite task #13's retrain already adding a real
NOT_DOCUMENT negative class and phone-capture augmentation, and despite that
retrain's own notes describing a near-identical fix for a *different* real
Aadhaar photo (P(NOT_DOCUMENT)=0.01 at the time) -- confirming the model
still doesn't generalize across all real capture conditions (lighting, phone
sensor, compression).

Same targeted approach as the tamper detector fix: continue from the
existing checkpoint at a low learning rate, mixing a large sample of the
existing training data (so it doesn't forget how to reject actual
non-documents -- the original bug this whole class was added to fix) with
the actual real photo that was confirmed to fail, heavily oversampled with
capture augmentation so the model generalizes around it rather than
memorizing one image.

Usage:
    python -m training.action_3_doc_classifier.finetune_real_hard_examples
"""
import glob
import os
import random

import numpy as np
import tensorflow as tf
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights


def resize_like_inference(pil_img, size=224):
    """Matches crop_resize_builtin's tf.image.resize exactly (bilinear,
    no antialiasing) -- NOT PIL's .resize(), which at large downsampling
    ratios (this real photo is ~2800x2500 -> 224x224, ~12x) produces
    meaningfully different pixel statistics and was found to make the
    fine-tuned classifier's real NOT_DOCUMENT probability look far better
    in training verification than it actually was at real inference time."""
    arr = np.asarray(pil_img, dtype=np.float32)[np.newaxis, ...]
    resized = tf.image.resize(arr, [size, size]).numpy()[0]
    return resized.astype(np.uint8)

from training.action_5_tamper.generate_realistic_forgeries import capture_augment
from training.action_3_doc_classifier.train_pytorch import (
    collect_samples, DocDataset, build_model, IMG_SIZE, IMAGENET_MEAN, IMAGENET_STD, CLASS_NAMES,
)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REAL_HARD_DIR = os.path.join(PROJECT_ROOT, "data", "real_hard_examples", "doc_genuine")
CKPT_IN = os.path.join(PROJECT_ROOT, "models", "action_3", "doc_classifier_pt.pt")
CKPT_OUT = os.path.join(PROJECT_ROOT, "models", "action_3", "doc_classifier_pt.pt")
BATCH_SIZE = 64
EPOCHS = 3
LR = 2e-6
REGULARIZATION_SAMPLES = 3000
HARD_EXAMPLE_OVERSAMPLE = 200  # ID_CARD label, oversampled with augmentation


class MixedDocDataset(Dataset):
    def __init__(self, existing_samples, hard_example_paths, oversample):
        self.existing = DocDataset(existing_samples, train=True)
        self.hard_paths = hard_example_paths
        self.oversample = oversample

    def __len__(self):
        return len(self.existing) + len(self.hard_paths) * self.oversample

    def __getitem__(self, idx):
        if idx < len(self.existing):
            return self.existing[idx]
        hard_idx = (idx - len(self.existing)) % len(self.hard_paths)
        img = Image.open(self.hard_paths[hard_idx]).convert("RGB")
        arr = resize_like_inference(img, IMG_SIZE)
        arr = capture_augment(arr)
        arr = (arr.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        return torch.from_numpy(arr.transpose(2, 0, 1).copy()), 0  # ID_CARD


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    hard_paths = glob.glob(os.path.join(REAL_HARD_DIR, "*"))
    print("Real hard examples:", hard_paths)
    assert len(hard_paths) > 0

    all_samples = collect_samples()
    rng = random.Random(1)
    rng.shuffle(all_samples)
    existing = all_samples[:REGULARIZATION_SAMPLES]
    val_samples = all_samples[REGULARIZATION_SAMPLES:REGULARIZATION_SAMPLES + 500]
    print(f"Regularization samples: {len(existing)}, held-out val: {len(val_samples)}")

    dataset = MixedDocDataset(existing, hard_paths, HARD_EXAMPLE_OVERSAMPLE)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, drop_last=True)
    val_loader = DataLoader(DocDataset(val_samples, train=False), batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    model = build_model().to(device)
    model.load_state_dict(torch.load(CKPT_IN, map_location=device))
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    def score_hard_examples(label):
        model.eval()
        with torch.no_grad():
            for p in hard_paths:
                img = Image.open(p).convert("RGB")
                arr = resize_like_inference(img, IMG_SIZE)
                arr = (arr.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
                t = torch.from_numpy(arr.transpose(2, 0, 1).copy()).unsqueeze(0).to(device)
                probs = F.softmax(model(t), dim=1)[0].cpu().numpy()
                print(f"{label}: {os.path.basename(p)} "
                      f"P(ID_CARD)={probs[0]:.4f} P(PASSPORT)={probs[1]:.4f} P(NOT_DOCUMENT)={probs[2]:.4f}")

    score_hard_examples("BEFORE fine-tune")

    model.train()
    for epoch in range(EPOCHS):
        tot_loss, tot_n = 0.0, 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            optimizer.step()
            tot_loss += loss.item() * x.size(0)
            tot_n += x.size(0)
        print(f"Epoch {epoch+1}/{EPOCHS} loss={tot_loss/tot_n:.4f}")

    score_hard_examples("AFTER fine-tune")

    model.eval()
    preds, gts = [], []
    with torch.no_grad():
        for x, y in val_loader:
            p = model(x.to(device)).argmax(1).cpu().numpy()
            preds.extend(p.tolist())
            gts.extend(y.numpy().tolist())
    preds_a, gts_a = np.array(preds), np.array(gts)
    acc = float(np.mean(preds_a == gts_a))
    nd_recall = float(np.mean(preds_a[gts_a == 2] == 2)) if (gts_a == 2).any() else 0.0
    print(f"Held-out val_acc={acc:.4f} NOT_DOCUMENT_recall={nd_recall:.4f}")

    torch.save(model.state_dict(), CKPT_OUT)
    print("Saved fine-tuned checkpoint to", CKPT_OUT)


if __name__ == "__main__":
    main()
