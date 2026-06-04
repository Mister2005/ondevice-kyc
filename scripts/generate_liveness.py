"""
Liveness Data Generator — Extract Real Faces from MIDV-500
============================================================
Extracts real face crops from MIDV-500 document photographs and generates
spoof variants by simulating print/replay attacks (blur + noise + contrast).

All data is derived from real document photos — no synthetic noise images.

Output structure:
    data/lcc_fasd/
        train/live/   train/spoof/
        val/live/     val/spoof/
        test/live/    test/spoof/

Usage:
    python scripts/generate_liveness.py
"""

import os
import cv2
import numpy as np
import glob
import random
import shutil
from tqdm import tqdm


def create_liveness_data(midv_dir: str, out_dir: str):
    """
    Extract real faces from MIDV-500 and create spoof counterparts.
    
    Live = real face crops from document photographs
    Spoof = simulated print-attack versions (blur + noise + contrast shift)
    
    Split by clip_id to prevent data leakage.
    """
    # Output directories
    splits = ['train', 'val', 'test']
    labels = ['live', 'spoof']
    for s in splits:
        for l in labels:
            os.makedirs(os.path.join(out_dir, s, l), exist_ok=True)

    # Use OpenCV Haar Cascade for face extraction
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )

    # Collect all images from clips
    images = glob.glob(os.path.join(midv_dir, 'clips', '**', '*.jpg'), recursive=True)
    print(f"[LIVENESS] Found {len(images)} MIDV-500 images. Extracting real faces...")

    if len(images) == 0:
        print("[ERROR] No images found in clips directory. Check MIDV-500 download.")
        return

    # Group by clip_id to avoid data leakage between splits
    clips_dict = {}
    for img_path in images:
        # clip_id = doc_type + clip_name (e.g., "01_alb_id_CA")
        parts = img_path.replace('\\', '/').split('/')
        # Find 'clips' in path and take next two levels
        try:
            clips_idx = parts.index('clips')
            clip_id = parts[clips_idx + 1] + "_" + parts[clips_idx + 2]
        except (ValueError, IndexError):
            clip_id = os.path.basename(os.path.dirname(img_path))
        
        if clip_id not in clips_dict:
            clips_dict[clip_id] = []
        clips_dict[clip_id].append(img_path)

    unique_clips = list(clips_dict.keys())
    random.seed(42)
    random.shuffle(unique_clips)

    n_clips = len(unique_clips)
    train_end = int(0.7 * n_clips)
    val_end = int(0.85 * n_clips)

    clip_to_split = {}
    for clip in unique_clips[:train_end]:
        clip_to_split[clip] = 'train'
    for clip in unique_clips[train_end:val_end]:
        clip_to_split[clip] = 'val'
    for clip in unique_clips[val_end:]:
        clip_to_split[clip] = 'test'

    print(f"[LIVENESS] {n_clips} unique clips: "
          f"train={train_end}, val={val_end - train_end}, test={n_clips - val_end}")

    face_count = 0
    skipped = 0

    for clip_id, img_paths in tqdm(clips_dict.items(), desc="Extracting faces"):
        split_name = clip_to_split[clip_id]

        for img_path in img_paths:
            img = cv2.imread(img_path)
            if img is None:
                continue
            
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
            )

            for (x, y, w, h) in faces:
                # Add 20% padding around face
                pad_w, pad_h = int(w * 0.2), int(h * 0.2)
                x1 = max(0, x - pad_w)
                y1 = max(0, y - pad_h)
                x2 = min(img.shape[1], x + w + pad_w)
                y2 = min(img.shape[0], y + h + pad_h)

                face = img[y1:y2, x1:x2]
                if face.size == 0 or face.shape[0] < 20 or face.shape[1] < 20:
                    skipped += 1
                    continue

                # === LIVE face (real document photo) ===
                live_path = os.path.join(out_dir, split_name, 'live', f'face_{face_count:05d}.jpg')
                cv2.imwrite(live_path, face)

                # === SPOOF face (simulated print attack) ===
                spoof_img = face.copy()
                # 1. Gaussian blur (printed photo is less sharp)
                spoof_img = cv2.GaussianBlur(spoof_img, (5, 5), 0)
                # 2. Add sensor noise (camera re-capturing printed photo)
                noise = np.random.normal(0, 15, spoof_img.shape).astype(np.int16)
                spoof_img = np.clip(spoof_img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
                # 3. Reduce contrast + add brightness (washed-out print)
                spoof_img = cv2.convertScaleAbs(spoof_img, alpha=0.8, beta=30)
                # 4. Add moire pattern (screen recapture artifact)
                if random.random() > 0.5:
                    rows, cols = spoof_img.shape[:2]
                    moire = np.zeros_like(spoof_img)
                    for i in range(rows):
                        moire[i, :, :] = int(8 * np.sin(2 * np.pi * i / 6))
                    spoof_img = np.clip(spoof_img.astype(np.int16) + moire.astype(np.int16), 0, 255).astype(np.uint8)

                spoof_path = os.path.join(out_dir, split_name, 'spoof', f'spoof_{face_count:05d}.jpg')
                cv2.imwrite(spoof_path, spoof_img)

                face_count += 1

    # Print summary
    print(f"\n[DONE] Extracted {face_count} live faces + {face_count} spoof faces")
    print(f"[DONE] Skipped {skipped} too-small detections")
    for s in splits:
        live_count = len(os.listdir(os.path.join(out_dir, s, 'live')))
        spoof_count = len(os.listdir(os.path.join(out_dir, s, 'spoof')))
        print(f"  {s}: {live_count} live, {spoof_count} spoof")


if __name__ == '__main__':
    # Clean up any old data
    out_dir = 'data/lcc_fasd'
    for old_dir in ['real', 'spoof', 'train', 'val', 'test']:
        p = os.path.join(out_dir, old_dir)
        if os.path.exists(p):
            shutil.rmtree(p)

    create_liveness_data('data/midv500', out_dir)
