"""
Action 3 -- Document Classifier with a real NOT_DOCUMENT negative class (GPU).

Why this exists: the original Keras classifier was trained ONLY on documents
(3 classes ID_CARD/PASSPORT/UNKNOWN but UNKNOWN had ~no real negatives), so it
classified a plain selfie as ID_CARD with 96% confidence -- i.e. it could not
tell a document from a random photo. That let any random image pass as a
"document". This retrains as a genuine document-vs-not classifier:

  class 0 = ID_CARD      (MIDV-500 non-passport docs: id cards, driving lic, etc.)
  class 1 = PASSPORT     (MIDV-500 passport docs)
  class 2 = NOT_DOCUMENT (CelebA-Spoof faces + synthetic non-documents)

Positives are run through phone-photo capture augmentation so the model
generalizes from MIDV scans/frames to a real phone photo of a card. The
pipeline hard-fails when the predicted class is NOT_DOCUMENT (or confidence is
low), which is what makes "pass a random photo as a document" fail.

Usage:
    python -m training.action_3_doc_classifier.train_pytorch
"""
import glob
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw
from sklearn.metrics import classification_report
from torch.utils.data import Dataset, DataLoader
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights

from training.action_5_tamper.generate_realistic_forgeries import capture_augment

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MIDV_DIR = os.path.join(PROJECT_ROOT, "data", "midv500")
CELEBA_DIR = os.path.join(PROJECT_ROOT, "data", "Celeba Spoof", "CelebA_Spoof", "Data")
OUT_DIR = os.path.join(PROJECT_ROOT, "models", "action_3")
IMG_SIZE = 224
BATCH_SIZE = 128
EPOCHS = 10
LR = 1e-4
# clips/ has ~2400 id + ~900 passport frames; keep negatives comparable to
# total positives (~3300) so the model isn't biased toward NOT_DOCUMENT
# (which would over-reject genuine documents -- the opposite failure).
PER_CLASS = 2400

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

CLASS_NAMES = ["ID_CARD", "PASSPORT", "NOT_DOCUMENT"]


def collect_samples():
    # clips/ video frames: small JPGs, realistic handheld-capture conditions,
    # fast to load. PLUS a cached-JPG version of the original high-resolution
    # .tif scans (data/midv500_tif_cache/, pre-converted by
    # scripts/cache_midv_tifs.py-equivalent one-off) -- added after the real
    # Aadhaar (a sharp, high-resolution phone photo) scored borderline
    # NOT_DOCUMENT: the model had only ever seen low-res video frames as
    # genuine documents, and separately learned "crisp/sharp text" as a
    # NOT_DOCUMENT cue from the UI-mockup negatives (which use real rendered
    # PIL text). Mixing in genuinely sharp, high-quality document photos
    # teaches it that sharpness alone isn't a NOT_DOCUMENT signal.
    doc_paths = glob.glob(os.path.join(MIDV_DIR, "clips", "**", "*.jpg"), recursive=True)
    tif_cache_paths = glob.glob(os.path.join(PROJECT_ROOT, "data", "midv500_tif_cache", "*.jpg"))
    id_paths, passport_paths = [], []
    for p in doc_paths:
        (passport_paths if "passport" in p.lower() else id_paths).append(p)
    for p in tif_cache_paths:
        (passport_paths if "passport" in p.lower() else id_paths).append(p)

    # Negatives: CelebA-Spoof faces (the "selfie as document" attack surface)
    face_paths = glob.glob(os.path.join(CELEBA_DIR, "train", "*", "live", "*.jpg"))
    rng = random.Random(0)
    rng.shuffle(id_paths); rng.shuffle(passport_paths); rng.shuffle(face_paths)

    samples = []
    for p in id_paths[:PER_CLASS]:
        samples.append((p, 0, "doc"))
    for p in passport_paths[:PER_CLASS]:
        samples.append((p, 1, "doc"))
    # NOT_DOCUMENT = raw faces + flat synthetic garbage + procedurally
    # generated UI-mockups (panels/borders/text-blocks with an embedded face
    # thumbnail -- what a screenshot of a phone app looks like). The UI-mockup
    # class was added after a real screenshot of this very app (UI chrome +
    # embedded selfie) was confidently classified as PASSPORT: the original
    # negatives (raw faces, flat color/noise) never taught the model that
    # "structured layout + text + embedded photo" isn't automatically a
    # document -- it needs to see NON-document structured layouts too.
    n_faces = int(PER_CLASS * 0.35)
    n_ui = int(PER_CLASS * 0.45)
    n_synth = PER_CLASS - n_faces - n_ui
    for p in face_paths[:n_faces]:
        samples.append((p, 2, "face"))
    all_docs = id_paths + passport_paths
    for i in range(n_ui):
        face_p = face_paths[(n_faces + i) % len(face_paths)]
        # ~half of mockups also embed a real document thumbnail -- the
        # hardest real case (a result screen showing the doc + selfie both).
        doc_p = all_docs[i % len(all_docs)] if i % 2 == 0 else None
        samples.append(((face_p, doc_p), 2, "ui_mockup"))
    for i in range(n_synth):
        samples.append((f"synthetic_{i}", 2, "synthetic"))
    rng.shuffle(samples)
    return samples


FIELD_NAMES = ["Document Type", "Risk Category", "Face found", "Liveness", "Face match",
               "Tamper", "Doc confidence", "Status", "Result", "Score", "Name", "Date"]
FIELD_VALUES = ["PASS", "REVIEW", "FAIL", "true", "false", "ID_CARD", "PASSPORT",
                "0.827", "0.999", "0.001", "0.743", "Unknown"]


def make_ui_mockup_negative(face_path, seed, doc_path=None):
    """Procedurally generates a generic 'phone app screenshot' layout: an app
    bar, 1-3 panels with border/fill, "Label: value" result-style text lines
    (rendered as real text, not just gray bars -- a real KYC app's result
    screen literally shows this), and usually one or two embedded photo
    thumbnails (a face AND/OR a document crop) -- structurally similar to a
    screenshot from ANY app's result/review screen, so the model learns the
    general concept 'structured layout + embedded photo(s) + label:value
    text != an ID document itself' rather than memorizing this one app.

    This was strengthened after v1 (bars only, single face thumbnail) still
    let real screenshots of THIS app's result screen (label:value text +
    embedded doc AND selfie thumbnails) through as PASSPORT/ID_CARD -- the
    hardest case, since it contains a real document photo inside the frame."""
    rng = np.random.default_rng(seed)
    W = H = IMG_SIZE
    bg = tuple(int(v) for v in rng.integers(210, 256, 3))
    img = Image.new("RGB", (W, H), bg)
    draw = ImageDraw.Draw(img)
    y = 0
    if rng.random() < 0.7:
        bar_h = int(rng.integers(20, 55))
        draw.rectangle([0, 0, W, bar_h], fill=tuple(int(v) for v in rng.integers(0, 200, 3)))
        y = bar_h + int(rng.integers(5, 20))

    def load_thumb(path):
        try:
            return Image.open(path).convert("RGB")
        except Exception:
            return None

    face_thumb = load_thumb(face_path)
    doc_thumb = load_thumb(doc_path) if doc_path else None
    photos_left = [t for t in (face_thumb, doc_thumb) if t is not None]
    random.Random(int(seed)).shuffle(photos_left)

    n_cards = int(rng.integers(2, 5))
    for _ in range(n_cards):
        card_h = int(rng.integers(50, 110))
        if y + card_h > H - 10:
            break
        pad = int(rng.integers(4, 16))
        draw.rectangle([pad, y, W - pad, y + card_h],
                       fill=tuple(int(v) for v in rng.integers(220, 256, 3)),
                       outline=(180, 180, 180))
        text_right_margin = pad + 8
        if photos_left and rng.random() < 0.6:
            thumb = photos_left.pop()
            thumb_size = min(card_h - 10, int(rng.integers(50, 90)))
            if thumb_size > 10:
                fx = W - pad - thumb_size - 5
                fy = y + (card_h - thumb_size) // 2
                img.paste(thumb.resize((thumb_size, thumb_size)), (fx, fy))
                text_right_margin = fx - 4
        n_lines = int(rng.integers(1, 4))
        for li in range(n_lines):
            ly = y + 8 + li * 16
            if ly + 12 >= y + card_h:
                break
            if rng.random() < 0.7:
                name = FIELD_NAMES[int(rng.integers(0, len(FIELD_NAMES)))]
                val = FIELD_VALUES[int(rng.integers(0, len(FIELD_VALUES)))]
                draw.text((pad + 8, ly), f"{name}: {val}",
                          fill=tuple(int(v) for v in rng.integers(20, 100, 3)))
            else:
                lw = int(rng.integers(30, max(31, text_right_margin - pad - 16)))
                draw.rectangle([pad + 8, ly, pad + 8 + lw, ly + 6],
                                fill=tuple(int(v) for v in rng.integers(80, 180, 3)))
        y += card_h + int(rng.integers(6, 18))
    if rng.random() < 0.5 and y + 30 < H:
        draw.rectangle([20, y, W - 20, y + 30], fill=tuple(int(v) for v in rng.integers(50, 200, 3)))
    return np.asarray(img, dtype=np.uint8)


def make_synthetic_negative(seed):
    rng = np.random.default_rng(seed)
    kind = rng.integers(0, 3)
    if kind == 0:  # solid/gradient color
        c = rng.integers(0, 256, 3)
        img = np.ones((IMG_SIZE, IMG_SIZE, 3), np.float32) * c
        img += rng.normal(0, 20, img.shape)
    elif kind == 1:  # random noise
        img = rng.integers(0, 256, (IMG_SIZE, IMG_SIZE, 3)).astype(np.float32)
    else:  # coarse blocks
        small = rng.integers(0, 256, (8, 8, 3)).astype(np.uint8)
        img = np.asarray(Image.fromarray(small).resize((IMG_SIZE, IMG_SIZE), Image.NEAREST), np.float32)
    return np.clip(img, 0, 255).astype(np.uint8)


class DocDataset(Dataset):
    def __init__(self, samples, train):
        self.samples = samples
        self.train = train

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label, kind = self.samples[idx]
        if kind == "synthetic":
            arr = make_synthetic_negative(hash(path) & 0xFFFFFFFF)
        elif kind == "ui_mockup":
            face_p, doc_p = path
            seed = (hash(face_p) ^ hash(doc_p) ^ idx) & 0xFFFFFFFF
            arr = make_ui_mockup_negative(face_p, seed, doc_path=doc_p)
        else:
            try:
                img = Image.open(path).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
            except Exception:
                return self.__getitem__((idx + 1) % len(self))
            arr = np.asarray(img, dtype=np.uint8)
        # Phone-photo capture augmentation on documents (and, lightly, faces)
        # so the classifier generalizes to a real phone capture.
        if self.train and kind in ("doc", "face") and random.random() < 0.7:
            arr = capture_augment(arr)
        arr = (arr.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        return torch.from_numpy(arr.transpose(2, 0, 1).copy()), label


def build_model():
    m = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1)
    m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 3)
    return m


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    samples = collect_samples()
    random.Random(1).shuffle(samples)
    n_val = int(len(samples) * 0.12)
    val_s, train_s = samples[:n_val], samples[n_val:]
    from collections import Counter
    print("Train class balance:", Counter(l for _, l, _ in train_s))
    print(f"Train {len(train_s)}, Val {len(val_s)}")

    train_loader = DataLoader(DocDataset(train_s, True), batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=4, pin_memory=True, drop_last=True)
    val_loader = DataLoader(DocDataset(val_s, False), batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=4, pin_memory=True)

    model = build_model().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    os.makedirs(OUT_DIR, exist_ok=True)
    best_acc = 0.0

    for epoch in range(EPOCHS):
        model.train()
        t0 = time.time(); tot_loss = tot_n = 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad()
            loss = F.cross_entropy(model(x), y)
            loss.backward(); opt.step()
            tot_loss += loss.item() * x.size(0); tot_n += x.size(0)
        sched.step()

        model.eval()
        preds, gts = [], []
        with torch.no_grad():
            for x, y in val_loader:
                p = model(x.to(device)).argmax(1).cpu().numpy()
                preds.extend(p.tolist()); gts.extend(y.numpy().tolist())
        acc = float(np.mean(np.array(preds) == np.array(gts)))
        # Critical metric: recall of NOT_DOCUMENT (must catch non-documents)
        gts_a, preds_a = np.array(gts), np.array(preds)
        nd_recall = float(np.mean(preds_a[gts_a == 2] == 2)) if (gts_a == 2).any() else 0.0
        print(f"Epoch {epoch+1}/{EPOCHS} loss={tot_loss/tot_n:.4f} val_acc={acc:.4f} "
              f"NOT_DOCUMENT_recall={nd_recall:.4f} time={time.time()-t0:.1f}s")
        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), os.path.join(OUT_DIR, "doc_classifier_pt.pt"))

    print(classification_report(gts, preds, target_names=CLASS_NAMES))
    print("Saved to", os.path.join(OUT_DIR, "doc_classifier_pt.pt"))


if __name__ == "__main__":
    main()
