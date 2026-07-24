"""
Realistic forgery generator for Action 5 (Tamper Detector).

Supersedes scripts/generate_forgeries.py, whose "tampered" class was a crude
cv2.putText/rectangle overlay -- trivially separable by hard edges/fonts, and
confirmed (2026-07) to leave the model unable to generalize even to genuine
real-world document photos (fresh MIDV-500 images loaded outside its exact
training preprocessing scored at the tamper ceiling, ~1.0, same as forged
ones). Two suspected causes this version fixes directly:
  1. The "real" class must be built from the SAME raw-load-and-resize pipeline
     used at inference/eval time -- no other preprocessing difference that
     the model could key off instead of actual tamper evidence.
  2. Forgery techniques need to look like real document fraud, not synthetic
     drawing: copy-move, cross-document splice with colour/illumination
     matching, inpainting-based removal, and recapture (photo-of-photo)
     simulation.

Usage:
    python -m training.action_5_tamper.generate_realistic_forgeries
"""
import os
import random

import cv2
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC_DIR = os.path.join(PROJECT_ROOT, "data", "midv500")
OUT_DIR = os.path.join(PROJECT_ROOT, "data", "tamper_kyc")
IMG_SIZE = 224
SAMPLES_PER_SOURCE = 2  # tampered variants generated per source image


def load_and_resize(path):
    img = cv2.imread(path)
    if img is None:
        return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return cv2.resize(img, (IMG_SIZE, IMG_SIZE))


def random_rect(h, w, min_frac=0.08, max_frac=0.3):
    rw = random.randint(int(w * min_frac), int(w * max_frac))
    rh = random.randint(int(h * min_frac), int(h * max_frac))
    x = random.randint(0, w - rw)
    y = random.randint(0, h - rh)
    return x, y, rw, rh


def copy_move(img):
    """Copy a region within the same image and paste it elsewhere -- the
    classic 'edit a digit by copying another digit' forgery."""
    h, w = img.shape[:2]
    x1, y1, rw, rh = random_rect(h, w)
    x2 = random.randint(0, w - rw)
    y2 = random.randint(0, h - rh)
    tampered = img.copy()
    patch = img[y1:y1 + rh, x1:x1 + rw]
    tampered[y2:y2 + rh, x2:x2 + rw] = patch
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[y2:y2 + rh, x2:x2 + rw] = 255
    return tampered, mask


def cross_document_splice(img, other_img):
    """Splice a region from a DIFFERENT document into this one, with
    histogram matching so it isn't trivially detectable by colour alone."""
    h, w = img.shape[:2]
    x, y, rw, rh = random_rect(h, w)
    other_resized = cv2.resize(other_img, (w, h))
    patch = other_resized[y:y + rh, x:x + rw].astype(np.float32)

    dst_region = img[y:y + rh, x:x + rw].astype(np.float32)
    for c in range(3):
        src_mean, src_std = patch[..., c].mean(), patch[..., c].std() + 1e-6
        dst_mean, dst_std = dst_region[..., c].mean(), dst_region[..., c].std() + 1e-6
        patch[..., c] = (patch[..., c] - src_mean) / src_std * dst_std + dst_mean
    patch = np.clip(patch, 0, 255).astype(np.uint8)

    tampered = img.copy()
    tampered[y:y + rh, x:x + rw] = patch
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[y:y + rh, x:x + rw] = 255
    return tampered, mask


def inpaint_removal(img):
    """Remove a region via inpainting -- simulates deleting printed text/a
    photo/stamp, leaving no crude rectangle edge."""
    h, w = img.shape[:2]
    x, y, rw, rh = random_rect(h, w, 0.05, 0.2)
    mask_cv = np.zeros((h, w), dtype=np.uint8)
    mask_cv[y:y + rh, x:x + rw] = 255
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    inpainted = cv2.inpaint(bgr, mask_cv, 5, cv2.INPAINT_TELEA)
    tampered = cv2.cvtColor(inpainted, cv2.COLOR_BGR2RGB)
    return tampered, mask_cv


def capture_augment(img):
    """Simulates the look of a genuine phone photo of a physical document:
    perspective warp, faint moire, mild blur, and JPEG compression.

    CRITICAL DESIGN NOTE: this is applied COMMON-MODE -- to BOTH the genuine
    ("real") and the "tampered" class -- NOT as a tampering signal. An earlier
    version of this generator used exactly these transforms as a standalone
    "recapture" TAMPERED class, which taught the model that photographing a
    physical document == tampered. But that is precisely what every legitimate
    KYC submission is, so the model flagged genuine Aadhaar phone-photos at
    ~0.999 tamper (confirmed on-device, 2026-07-25). Making recapture
    common-mode forces the model to learn the actual localized edit, not the
    fact that the document was photographed."""
    h, w = img.shape[:2]
    out = img
    if random.random() < 0.8:
        src_pts = np.float32([[0, 0], [w, 0], [0, h], [w, h]])
        jitter = w * 0.03
        dst_pts = src_pts + np.random.uniform(-jitter, jitter, src_pts.shape).astype(np.float32)
        M = cv2.getPerspectiveTransform(src_pts, dst_pts)
        out = cv2.warpPerspective(out, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    if random.random() < 0.5:
        yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing='ij')
        freq = random.uniform(0.15, 0.4)
        moire = (np.sin(freq * (xx + yy)) * 6).astype(np.int16)
        out = np.clip(out.astype(np.int16) + moire[..., None], 0, 255).astype(np.uint8)
    if random.random() < 0.6:
        out = cv2.GaussianBlur(out, (3, 3), 0.6)
    if random.random() < 0.5:
        # brightness/glare-ish scaling
        alpha = random.uniform(0.85, 1.2)
        out = np.clip(out.astype(np.float32) * alpha, 0, 255).astype(np.uint8)
    # Always finish with a JPEG round-trip (a phone photo is always JPEG).
    bgr = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
    _, enc = cv2.imencode('.jpg', bgr, [cv2.IMWRITE_JPEG_QUALITY, random.randint(45, 85)])
    return cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


TECHNIQUES = ['copy_move', 'splice', 'inpaint']  # recapture removed -- now common-mode


def generate_one(img, other_img, technique):
    if technique == 'copy_move':
        return copy_move(img)
    if technique == 'splice':
        return cross_document_splice(img, other_img)
    return inpaint_removal(img)


def main():
    real_dir = os.path.join(OUT_DIR, 'real')
    tampered_dir = os.path.join(OUT_DIR, 'tampered')
    masks_dir = os.path.join(OUT_DIR, 'masks')
    for d in (real_dir, tampered_dir, masks_dir):
        os.makedirs(d, exist_ok=True)

    source_paths = []
    for ext in ('*.tif', '*.jpg', '*.png'):
        import glob
        source_paths.extend(glob.glob(os.path.join(SRC_DIR, '**', ext), recursive=True))
    print(f"Found {len(source_paths)} source document images")
    random.Random(0).shuffle(source_paths)

    count = 0
    for i, path in enumerate(source_paths):
        img = load_and_resize(path)
        if img is None:
            continue

        # "Real" class: genuine document, run through phone-photo capture
        # augmentation (common-mode). ~80% get the phone-photo look, ~20%
        # stay clean, so "real" spans both scans and phone captures.
        real_img = capture_augment(img) if random.random() < 0.8 else img
        real_name = f"real_{i:06d}.jpg"
        cv2.imwrite(os.path.join(real_dir, real_name),
                    cv2.cvtColor(real_img, cv2.COLOR_RGB2BGR))

        for k in range(SAMPLES_PER_SOURCE):
            technique = random.choice(TECHNIQUES)
            other_path = source_paths[random.randint(0, len(source_paths) - 1)]
            other_img = load_and_resize(other_path) if technique == 'splice' else None
            if technique == 'splice' and other_img is None:
                technique = 'copy_move'
            tampered, mask = generate_one(img, other_img, technique)
            # Same common-mode capture augmentation on the tampered image, so
            # the ONLY systematic difference from "real" is the localized edit.
            if random.random() < 0.8:
                tampered = capture_augment(tampered)

            name = f"tampered_{i:06d}_{k}_{technique}.jpg"
            cv2.imwrite(os.path.join(tampered_dir, name),
                        cv2.cvtColor(tampered, cv2.COLOR_RGB2BGR))
            cv2.imwrite(os.path.join(masks_dir, os.path.splitext(name)[0] + '.png'), mask)
            count += 1

        if i % 200 == 0:
            print(f"  {i}/{len(source_paths)} source images processed, {count} tampered generated")

    print(f"Done. {len(source_paths)} real + {count} tampered images written to {OUT_DIR}")


if __name__ == "__main__":
    main()
