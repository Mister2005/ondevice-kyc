"""
Action 8 -- Face Match: ArcFace training (GPU)
================================================
Replaces the shipped MobileFaceNet, which had random (untrained) weights, and
the notebook-3 ArcFace embedder, which was confirmed to have fully collapsed
(same-person and different-person cosine similarity both ~0.9998 -- see
memory notes 2026-07-24). Root cause of the collapse: that model trained a
MobileNetV2 from random initialization for only 5 epochs, far too little for
ArcFace to converge.

This version starts from an ImageNet-pretrained MobileNetV2 backbone (much
better initialization) and trains on GPU. Identities are split so that a
held-out set is NEVER seen during training -- the only way to honestly check
whether the embedding generalizes to unseen faces, which is what face
verification actually requires.

Usage:
    python -m training.action_8_face_match.train
"""
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "Celeba Spoof", "CelebA_Spoof", "Data", "train")
OUT_DIR = os.path.join(PROJECT_ROOT, "models", "action_8")
IMG_SIZE = 112
EMBEDDING_DIM = 512
MAX_IMAGES_PER_IDENTITY = 20
HELD_OUT_IDENTITIES = 500
BATCH_SIZE = 128
EPOCHS = 12
LR = 1e-3

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class ArcFaceHead(nn.Module):
    """Additive angular margin loss head (Deng et al., 2019)."""

    def __init__(self, embedding_dim, num_classes, margin=0.5, scale=64.0):
        super().__init__()
        self.margin = margin
        self.scale = scale
        self.weight = nn.Parameter(torch.randn(num_classes, embedding_dim) * 0.01)

    def forward(self, embeddings, labels):
        emb_norm = F.normalize(embeddings, dim=1)
        w_norm = F.normalize(self.weight, dim=1)
        cos_theta = emb_norm @ w_norm.t()
        cos_theta = cos_theta.clamp(-1.0 + 1e-7, 1.0 - 1e-7)

        theta = torch.acos(cos_theta)
        target_logits = torch.cos(theta + self.margin)

        one_hot = F.one_hot(labels, num_classes=cos_theta.size(1)).float()
        logits = one_hot * target_logits + (1.0 - one_hot) * cos_theta
        return logits * self.scale


class FaceEmbedder(nn.Module):
    """MobileNetV2 (ImageNet-pretrained) -> 512-d embedding. Input: (B, 3, 112, 112) raw."""

    def __init__(self, embedding_dim=EMBEDDING_DIM):
        super().__init__()
        backbone = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1)
        self.features = backbone.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(1280, embedding_dim)

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.fc(x)


class IdentityDataset(Dataset):
    def __init__(self, samples, label_map):
        self.samples = samples
        self.label_map = label_map

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, ident = self.samples[idx]
        img = Image.open(path).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
        arr = (np.asarray(img, dtype=np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        tensor = torch.from_numpy(arr.transpose(2, 0, 1))
        return tensor, self.label_map[ident]


def build_sample_lists():
    identities = sorted(
        d for d in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, d, "live"))
    )
    random.Random(0).shuffle(identities)
    held_out_ids = set(identities[:HELD_OUT_IDENTITIES])
    train_ids = identities[HELD_OUT_IDENTITIES:]

    def collect(ident_list):
        samples = []
        for ident in ident_list:
            live_dir = os.path.join(DATA_DIR, ident, "live")
            imgs = [f for f in os.listdir(live_dir) if f.endswith(".jpg")][:MAX_IMAGES_PER_IDENTITY]
            for f in imgs:
                samples.append((os.path.join(live_dir, f), ident))
        return samples

    train_samples = collect(train_ids)
    held_out_samples = collect(sorted(held_out_ids))
    label_map = {ident: i for i, ident in enumerate(train_ids)}
    return train_samples, held_out_samples, label_map


def embed_image(model, device, path):
    img = Image.open(path).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    arr = (np.asarray(img, dtype=np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    tensor = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0).to(device)
    with torch.no_grad():
        emb = model(tensor)
        emb = F.normalize(emb, dim=1)
    return emb.cpu().numpy()[0]


def evaluate_generalization(model, device, held_out_samples, n_identities=15):
    """Same-person vs different-person cosine similarity on identities never
    seen during training. This is the real test of whether the embedding
    generalizes, not just whether training loss went down."""
    by_identity = {}
    for path, ident in held_out_samples:
        by_identity.setdefault(ident, []).append(path)
    idents = [i for i, paths in by_identity.items() if len(paths) >= 2][:n_identities]

    model.eval()
    same_sims, diff_sims = [], []
    embeddings_first = {}
    for ident in idents:
        paths = by_identity[ident]
        e1 = embed_image(model, device, paths[0])
        e2 = embed_image(model, device, paths[1])
        same_sims.append(float(np.dot(e1, e2)))
        embeddings_first[ident] = e1

    idents_list = list(embeddings_first.keys())
    for i in range(len(idents_list) - 1):
        e1 = embeddings_first[idents_list[i]]
        e2 = embeddings_first[idents_list[i + 1]]
        diff_sims.append(float(np.dot(e1, e2)))

    return same_sims, diff_sims


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_samples, held_out_samples, label_map = build_sample_lists()
    print(f"Train identities: {len(label_map)}, train images: {len(train_samples)}, "
          f"held-out identities: {HELD_OUT_IDENTITIES}, held-out images: {len(held_out_samples)}")

    train_ds = IdentityDataset(train_samples, label_map)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                               num_workers=4, pin_memory=True, drop_last=True)

    model = FaceEmbedder().to(device)
    head = ArcFaceHead(EMBEDDING_DIM, len(label_map)).to(device)
    optimizer = torch.optim.Adam(list(model.parameters()) + list(head.parameters()), lr=LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    os.makedirs(OUT_DIR, exist_ok=True)

    for epoch in range(EPOCHS):
        model.train()
        t0 = time.time()
        total_loss, total_correct, total_n = 0.0, 0, 0
        for images, labels in train_loader:
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            optimizer.zero_grad()
            embeddings = model(images)
            logits = head(embeddings, labels)
            loss = F.cross_entropy(logits, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * images.size(0)
            total_correct += (logits.argmax(1) == labels).sum().item()
            total_n += images.size(0)
        scheduler.step()

        same_sims, diff_sims = evaluate_generalization(model, device, held_out_samples)
        print(f"Epoch {epoch+1}/{EPOCHS}  loss={total_loss/total_n:.4f}  "
              f"train_acc={total_correct/total_n:.4f}  time={time.time()-t0:.1f}s  "
              f"held-out same-person sim={np.mean(same_sims):.4f}  "
              f"held-out diff-person sim={np.mean(diff_sims):.4f}  "
              f"gap={np.mean(same_sims)-np.mean(diff_sims):.4f}")

        torch.save(model.state_dict(), os.path.join(OUT_DIR, "face_embedder.pt"))

    print("Training complete. Saved to", os.path.join(OUT_DIR, "face_embedder.pt"))


if __name__ == "__main__":
    main()
