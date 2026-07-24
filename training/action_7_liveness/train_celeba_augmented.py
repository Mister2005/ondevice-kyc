"""
Action 7 -- Liveness: real CelebA-Spoof training with heavy real-world
augmentation (GPU)
============================================================================
Supersedes both prior liveness models:
  - The original PyTorch model (train.py) was trained on trivially-separable
    blur/noise "spoofs" (scripts/generate_liveness.py) -- meaningless.
  - The notebook-trained Keras MobileNetV3Small model was trained on real
    CelebA-Spoof (AUC ~0.987 on that dataset's own test images) but was
    confirmed on a real device to completely fail to generalize: a genuinely
    live phone selfie (indoor lighting, glasses) scored liveness=0.000 /
    0.001. Root cause hypothesis: CelebA-Spoof's studio-style capture
    distribution does not resemble a real phone selfie, and the model
    overfit to that narrow distribution.

This version trains the same architecture family (MobileNetV3Small, this
time via a pretrained-ImageNet torchvision backbone) with heavy augmentation
specifically targeting the kind of variation a real phone selfie has that
CelebA-Spoof studio images don't: color/white-balance shifts, JPEG
recompression, blur, sensor noise, handheld perspective jitter, and
simulated glasses glare/reflection (the real test selfie had visible glasses
glare, a classic false "screen replay" cue for anti-spoofing models).

Usage:
    python -m training.action_7_liveness.train_celeba_augmented
"""
import io
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFilter
from sklearn.metrics import roc_auc_score
from torch.utils.data import Dataset, DataLoader
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_ROOT = os.path.join(PROJECT_ROOT, "data", "Celeba Spoof", "CelebA_Spoof")
OUT_DIR = os.path.join(PROJECT_ROOT, "models", "action_7")
IMG_SIZE = 224
BATCH_SIZE = 128
EPOCHS = 8
LR = 1e-4
MAX_TRAIN_PER_CLASS = 90000  # balance live/spoof, cap total dataset size

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def parse_label_file(txt_path):
    """CelebA-Spoof convention is 0=live, 1=spoof. Flip to 1=live so the
    model's sigmoid output directly means P(live), matching liveness_score."""
    paths, labels = [], []
    with open(txt_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                paths.append(os.path.join(DATA_ROOT, parts[0]))
                labels.append(1 - int(parts[-1]))
    return paths, labels


def balance_classes(paths, labels, max_per_class):
    by_label = {0: [], 1: []}
    for p, l in zip(paths, labels):
        by_label[l].append(p)
    rng = random.Random(0)
    rng.shuffle(by_label[0])
    rng.shuffle(by_label[1])
    n = min(max_per_class, len(by_label[0]), len(by_label[1]))
    balanced_paths = by_label[0][:n] + by_label[1][:n]
    balanced_labels = [0] * n + [1] * n
    return balanced_paths, balanced_labels


def add_glare_patch(img: Image.Image) -> Image.Image:
    """Simulates glasses/screen glare -- a bright translucent ellipse patch.
    The real failing test selfie had visible glasses glare; anti-spoofing
    models can spuriously read this as a screen-reflection spoof cue if
    training data never shows glare on genuinely live faces."""
    w, h = img.size
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    cx, cy = random.randint(int(w * 0.2), int(w * 0.8)), random.randint(int(h * 0.2), int(h * 0.6))
    rx, ry = random.randint(w // 12, w // 5), random.randint(h // 16, h // 6)
    alpha = random.randint(40, 120)
    draw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=(255, 255, 255, alpha))
    return Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")


def jpeg_recompress(img: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def augment(img: Image.Image) -> Image.Image:
    """Real-world-style augmentation: color/white-balance jitter, blur,
    JPEG recompression, sensor noise, handheld rotation, glare."""
    if random.random() < 0.7:
        # Brightness / contrast / saturation / hue jitter
        from torchvision.transforms import functional as TF
        img = TF.adjust_brightness(img, random.uniform(0.7, 1.3))
        img = TF.adjust_contrast(img, random.uniform(0.7, 1.3))
        img = TF.adjust_saturation(img, random.uniform(0.6, 1.4))
        img = TF.adjust_hue(img, random.uniform(-0.05, 0.05))
    if random.random() < 0.3:
        img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.5, 2.0)))
    if random.random() < 0.4:
        img = jpeg_recompress(img, random.randint(25, 75))
    if random.random() < 0.3:
        img = add_glare_patch(img)
    if random.random() < 0.3:
        angle = random.uniform(-12, 12)
        img = img.rotate(angle, resample=Image.BILINEAR, fillcolor=(128, 128, 128))
    arr = np.asarray(img, dtype=np.float32)
    if random.random() < 0.4:
        noise = np.random.normal(0, random.uniform(3, 15), arr.shape).astype(np.float32)
        arr = np.clip(arr + noise, 0, 255)
    return arr


class LivenessDataset(Dataset):
    def __init__(self, paths, labels, train: bool):
        self.paths = paths
        self.labels = labels
        self.train = train

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
        if self.train:
            arr = augment(img)
        else:
            arr = np.asarray(img, dtype=np.float32)
        arr = (arr / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        tensor = torch.from_numpy(arr.transpose(2, 0, 1).copy())
        return tensor, torch.tensor(self.labels[idx], dtype=torch.float32)


def build_model():
    backbone = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1)
    backbone.classifier[-1] = nn.Linear(backbone.classifier[-1].in_features, 1)
    return backbone


def evaluate(model, device, loader):
    model.eval()
    all_probs, all_labels = [], []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            logits = model(images).squeeze(1)
            probs = torch.sigmoid(logits).cpu().numpy()
            all_probs.extend(probs.tolist())
            all_labels.extend(labels.numpy().tolist())
    auc = roc_auc_score(all_labels, all_probs)
    return auc, np.array(all_probs), np.array(all_labels)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_paths, train_labels = parse_label_file(os.path.join(DATA_ROOT, "metas", "intra_test", "train_label.txt"))
    test_paths, test_labels = parse_label_file(os.path.join(DATA_ROOT, "metas", "intra_test", "test_label.txt"))
    train_paths, train_labels = balance_classes(train_paths, train_labels, MAX_TRAIN_PER_CLASS)
    print(f"Train images: {len(train_paths)} (balanced), Test images: {len(test_paths)}")

    train_ds = LivenessDataset(train_paths, train_labels, train=True)
    test_ds = LivenessDataset(test_paths, test_labels, train=False)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

    model = build_model().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    os.makedirs(OUT_DIR, exist_ok=True)
    best_auc = 0.0

    for epoch in range(EPOCHS):
        model.train()
        t0 = time.time()
        total_loss, total_n = 0.0, 0
        for images, labels in train_loader:
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            optimizer.zero_grad()
            logits = model(images).squeeze(1)
            loss = F.binary_cross_entropy_with_logits(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * images.size(0)
            total_n += images.size(0)
        scheduler.step()

        auc, probs, labels_arr = evaluate(model, device, test_loader)
        live_mean = probs[labels_arr == 1].mean()
        spoof_mean = probs[labels_arr == 0].mean()
        print(f"Epoch {epoch+1}/{EPOCHS}  loss={total_loss/total_n:.4f}  time={time.time()-t0:.1f}s  "
              f"test_AUC={auc:.4f}  live_mean_prob={live_mean:.4f}  spoof_mean_prob={spoof_mean:.4f}")

        if auc > best_auc:
            best_auc = auc
            torch.save(model.state_dict(), os.path.join(OUT_DIR, "liveness_celeba_augmented.pt"))

    print(f"Training complete. Best test AUC: {best_auc:.4f}. Saved to {OUT_DIR}/liveness_celeba_augmented.pt")


if __name__ == "__main__":
    main()
