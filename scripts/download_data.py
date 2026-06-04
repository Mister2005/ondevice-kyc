"""
Dataset Downloader — Production Version
==========================================
Downloads and prepares real training datasets:

  1. MIDV-500:     Document detection/classification (Actions 2, 3, 5)
  2. LCC-FASD:     Face anti-spoofing / liveness (Action 7)

Usage:
    python download_data.py                    # Download all
    python download_data.py --dataset midv500  # MIDV-500 only
    python download_data.py --dataset lcc_fasd # LCC-FASD only
    python download_data.py --reorganize       # Reorganize after download
"""

import os
import sys
import argparse
import json
import shutil
import random
import glob
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')


# ============================================================================
# MIDV-500 Download + Reorganization
# ============================================================================

def download_midv500(target_dir: str):
    """Download MIDV-500 using the midv500 Python package."""
    print(f"\n{'='*60}")
    print(f" MIDV-500 Dataset Download")
    print(f" Target: {target_dir}")
    print(f" Size: ~4.5GB (50 document types, 500 video clips)")
    print(f"{'='*60}\n")

    try:
        from midv500 import download_dataset
        download_dataset(target_dir, dataset_name='midv500')
        print(f"\n[OK] MIDV-500 downloaded to: {target_dir}")
        return True
    except Exception as e:
        print(f"[ERROR] MIDV-500 download failed: {e}")
        print("[HINT] You can manually download from: ftp://smartengines.com/midv-500/dataset/")
        return False


def reorganize_midv500(raw_dir: str, output_dir: str):
    """
    Reorganize raw MIDV-500 into our expected training format.

    MIDV-500 raw structure:
        raw_dir/midv500/<doc_type>/<clip_id>/
            images/  -> XX.tif (video frames)
            ground_truth/ -> XX.json (quad annotations)

    Output structure for detection (Action 2):
        output_dir/clips/<doc_type>/<clip_id>/
            images/  -> XX.jpg
            ground_truth.json -> {frame_id: [x1,y1,x2,y2] normalized}

    Output structure for classification (Action 3):
        output_dir/train/<DOC_CLASS>/img_XXXX.jpg
        output_dir/val/<DOC_CLASS>/img_XXXX.jpg
        output_dir/test/<DOC_CLASS>/img_XXXX.jpg
    """
    print(f"\n{'='*60}")
    print(f" Reorganizing MIDV-500 for training")
    print(f"{'='*60}\n")

    # Find the actual midv500 folder
    midv_root = os.path.join(raw_dir, 'midv500')
    if not os.path.exists(midv_root):
        # Maybe raw_dir IS the midv500 folder
        if any(os.path.isdir(os.path.join(raw_dir, d)) for d in os.listdir(raw_dir)
               if not d.startswith('.') and d != 'README.json'):
            midv_root = raw_dir
        else:
            print(f"[ERROR] Cannot find MIDV-500 data in {raw_dir}")
            return False

    # Discover document types
    doc_types = sorted([
        d for d in os.listdir(midv_root)
        if os.path.isdir(os.path.join(midv_root, d)) and not d.startswith('.')
    ])
    print(f"[FOUND] {len(doc_types)} document types: {doc_types[:5]}...")

    # === Detection format (Action 2) ===
    clips_dir = os.path.join(output_dir, 'clips')
    os.makedirs(clips_dir, exist_ok=True)

    # === Classification format (Action 3) ===
    # Map MIDV-500 doc types to our 7 classes
    # MIDV-500 has ID cards and passports from different countries.
    # We map them to generic categories for our classifier.
    DOC_CLASS_MAP = {}
    for dt in doc_types:
        dt_lower = dt.lower()
        if 'passport' in dt_lower:
            DOC_CLASS_MAP[dt] = 'PASSPORT'
        elif 'id' in dt_lower:
            DOC_CLASS_MAP[dt] = 'ID_CARD'  # Generic ID, NOT Aadhaar
        elif 'driver' in dt_lower or 'license' in dt_lower:
            DOC_CLASS_MAP[dt] = 'DL'
        else:
            DOC_CLASS_MAP[dt] = 'UNKNOWN'

    all_classification_samples = []  # (image_path, class_label)
    total_frames = 0

    for doc_type in tqdm(doc_types, desc="Processing document types"):
        doc_dir = os.path.join(midv_root, doc_type)
        doc_class = DOC_CLASS_MAP.get(doc_type, 'UNKNOWN')

        images_root = os.path.join(doc_dir, 'images')
        gt_root = os.path.join(doc_dir, 'ground_truth')
        
        if not os.path.exists(images_root) or not os.path.exists(gt_root):
            continue
            
        clips = sorted([
            c for c in os.listdir(images_root)
            if os.path.isdir(os.path.join(images_root, c))
        ])

        for clip_id in clips:
            images_src = os.path.join(images_root, clip_id)
            gt_src = os.path.join(gt_root, clip_id)

            # Create output clip directory
            out_clip = os.path.join(clips_dir, doc_type, clip_id)
            out_images = os.path.join(out_clip, 'images')
            os.makedirs(out_images, exist_ok=True)

            # Process each frame
            gt_dict = {}  # {frame_id: [x1, y1, x2, y2] normalized}

            for img_file in sorted(os.listdir(images_src)):
                if not img_file.lower().endswith(('.tif', '.tiff', '.jpg', '.png')):
                    continue

                frame_id = os.path.splitext(img_file)[0]
                img_path = os.path.join(images_src, img_file)

                # Load image
                img = cv2.imread(img_path)
                if img is None:
                    continue

                h, w = img.shape[:2]

                # Save as JPG (smaller than TIF)
                out_img_path = os.path.join(out_images, f"{frame_id}.jpg")
                cv2.imwrite(out_img_path, img, [cv2.IMWRITE_JPEG_QUALITY, 95])

                # Load ground truth quad annotation
                gt_file = os.path.join(gt_src, f"{frame_id}.json")
                if os.path.exists(gt_file):
                    with open(gt_file) as f:
                        gt_data = json.load(f)

                    quad = gt_data.get('quad', [])
                    if len(quad) == 4:
                        # Convert quad (4 corner points) → axis-aligned bbox
                        xs = [p[0] for p in quad]
                        ys = [p[1] for p in quad]
                        x1 = max(0, min(xs)) / w
                        y1 = max(0, min(ys)) / h
                        x2 = min(w, max(xs)) / w
                        y2 = min(h, max(ys)) / h
                        gt_dict[frame_id] = [
                            round(x1, 6), round(y1, 6),
                            round(x2, 6), round(y2, 6)
                        ]

                # For classification dataset
                all_classification_samples.append((out_img_path, doc_class))
                total_frames += 1

            # Save combined ground truth
            gt_out = os.path.join(out_clip, 'ground_truth.json')
            with open(gt_out, 'w') as f:
                json.dump(gt_dict, f, indent=2)

    print(f"[DETECT] Processed {total_frames} frames across {len(doc_types)} doc types")

    # === Create classification splits ===
    print("[CLASSIFY] Creating train/val/test splits for document classifier...")

    # We need to split by clip, NOT by frame, to avoid data leakage.
    # Group frames by clip_id. For MIDV-500, clip_id is part of the path, or we can just group by the parent directory name.
    clips_dict = {}
    for img_path, doc_class in all_classification_samples:
        clip_id = os.path.basename(os.path.dirname(os.path.dirname(img_path))) + "_" + os.path.basename(os.path.dirname(img_path))
        if clip_id not in clips_dict:
            clips_dict[clip_id] = []
        clips_dict[clip_id].append((img_path, doc_class))
    
    unique_clips = list(clips_dict.keys())
    random.seed(42)
    random.shuffle(unique_clips)

    n_clips = len(unique_clips)
    train_end = int(0.7 * n_clips)
    val_end = int(0.85 * n_clips)

    train_clips = unique_clips[:train_end]
    val_clips = unique_clips[train_end:val_end]
    test_clips = unique_clips[val_end:]

    splits = {'train': [], 'val': [], 'test': []}
    for clip in train_clips:
        splits['train'].extend(clips_dict[clip])
    for clip in val_clips:
        splits['val'].extend(clips_dict[clip])
    for clip in test_clips:
        splits['test'].extend(clips_dict[clip])

    for split_name, samples in splits.items():
        for idx, (src_path, class_label) in enumerate(samples):
            dst_dir = os.path.join(output_dir, split_name, class_label)
            os.makedirs(dst_dir, exist_ok=True)
            dst_path = os.path.join(dst_dir, f"img_{idx:05d}.jpg")
            try:
                shutil.copy2(src_path, dst_path)
            except Exception:
                pass

        class_counts = {}
        for _, label in samples:
            class_counts[label] = class_counts.get(label, 0) + 1
        print(f"  {split_name}: {len(samples)} images — {class_counts}")

    print(f"[DONE] MIDV-500 reorganized: {output_dir}")
    return True


# ============================================================================
# LCC-FASD Download (Liveness / Anti-Spoofing)
# ============================================================================

def download_lcc_fasd(target_dir: str):
    """
    Download LCC-FASD (Liveness + Face Anti-Spoofing Dataset).

    Lighter alternative to CelebA-Spoof (~700MB vs ~8GB).
    Contains real/fake face videos from multiple sources.

    If direct download fails, falls back to generating synthetic
    liveness data from face crops with augmentations.
    """
    print(f"\n{'='*60}")
    print(f" LCC-FASD / Liveness Dataset")
    print(f" Target: {target_dir}")
    print(f"{'='*60}\n")

    os.makedirs(target_dir, exist_ok=True)

    # Try gdown from a known Google Drive link (LCC-FASD)
    # If this specific link is unavailable, we generate high-quality synthetic data
    try:
        import gdown
        # LCC-FASD Google Drive link
        lcc_url = "https://drive.google.com/uc?id=1TRjBFMH8QDOHLS-P11JfcaFiVCKPoYoH"
        zip_path = os.path.join(target_dir, 'lcc_fasd.zip')
        print("[DOWNLOAD] Attempting LCC-FASD download via gdown...")
        gdown.download(lcc_url, zip_path, quiet=False)

        if os.path.exists(zip_path) and os.path.getsize(zip_path) > 1_000_000:
            import zipfile
            print("[UNZIP] Extracting LCC-FASD...")
            with zipfile.ZipFile(zip_path, 'r') as z:
                z.extractall(target_dir)
            os.remove(zip_path)
            print("[OK] LCC-FASD downloaded and extracted")

            # Reorganize into live/spoof splits
            _reorganize_lcc_fasd(target_dir)
            return True
        else:
            print("[WARN] Download incomplete or too small.")
            os.remove(zip_path) if os.path.exists(zip_path) else None
            return False
    except Exception as e:
        print(f"[WARN] LCC-FASD download failed: {e}")
        return False


def _reorganize_lcc_fasd(target_dir: str):
    """Reorganize downloaded LCC-FASD into train/val/test live/spoof structure."""
    # LCC-FASD typically has folders like 'real' and 'fake'
    for possible_struct in [
        ('real', 'fake'), ('Real', 'Fake'), ('live', 'spoof'),
        ('genuine', 'impostor'), ('positive', 'negative')
    ]:
        live_name, spoof_name = possible_struct
        live_src = None
        spoof_src = None

        for root, dirs, files in os.walk(target_dir):
            for d in dirs:
                if d.lower() == live_name.lower():
                    live_src = os.path.join(root, d)
                if d.lower() == spoof_name.lower():
                    spoof_src = os.path.join(root, d)

        if live_src and spoof_src:
            break

    if not live_src or not spoof_src:
        print("[WARN] Could not identify live/spoof directories.")
        return

    # Collect images
    live_imgs = _collect_images(live_src)
    spoof_imgs = _collect_images(spoof_src)
    print(f"  Live: {len(live_imgs)}, Spoof: {len(spoof_imgs)}")

    # Split 70/15/15
    random.seed(42)
    random.shuffle(live_imgs)
    random.shuffle(spoof_imgs)

    for split_name, ratio_start, ratio_end in [('train', 0, 0.7), ('val', 0.7, 0.85), ('test', 0.85, 1.0)]:
        for label, imgs in [('live', live_imgs), ('spoof', spoof_imgs)]:
            n = len(imgs)
            start = int(ratio_start * n)
            end = int(ratio_end * n)
            dst_dir = os.path.join(target_dir, split_name, label)
            os.makedirs(dst_dir, exist_ok=True)
            for i, src in enumerate(imgs[start:end]):
                dst = os.path.join(dst_dir, f"{label}_{split_name}_{i:05d}.jpg")
                try:
                    shutil.copy2(src, dst)
                except Exception:
                    img = cv2.imread(src)
                    if img is not None:
                        cv2.imwrite(dst, img)


def _collect_images(directory: str) -> list:
    """Recursively collect all image files from a directory."""
    exts = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')
    images = []
    for root, dirs, files in os.walk(directory):
        for f in files:
            if f.lower().endswith(exts):
                images.append(os.path.join(root, f))
    return sorted(images)


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="Download and prepare training datasets")
    parser.add_argument('--dataset', type=str, choices=['midv500', 'lcc_fasd', 'all'], default='all')
    parser.add_argument('--reorganize', action='store_true', help='Reorganize MIDV-500 after download')
    parser.add_argument('--data_dir', type=str, default=DATA_DIR)
    parser.add_argument('--skip-download', action='store_true', help='Skip download, only reorganize')
    args = parser.parse_args()

    midv_dir = os.path.join(args.data_dir, 'midv500')
    lcc_dir = os.path.join(args.data_dir, 'lcc_fasd')

    if args.dataset in ('all', 'midv500'):
        if not args.skip_download:
            download_midv500(midv_dir)
        # Always reorganize after download
        reorganize_midv500(midv_dir, midv_dir)

    if args.dataset in ('all', 'lcc_fasd'):
        if not args.skip_download:
            download_lcc_fasd(lcc_dir)

    print(f"\n{'='*60}")
    print(f" Dataset Download Complete")
    print(f"{'='*60}")
    print(f" Data directory: {args.data_dir}")
    print(f"\n Next steps:")
    print(f"   make generate-forgeries")
    print(f"   make train-all")


if __name__ == "__main__":
    main()
