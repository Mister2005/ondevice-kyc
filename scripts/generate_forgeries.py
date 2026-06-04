"""
Synthetic Forgery Generator
=============================
Generates tampered document images for Action 5 (Tamper Detector) training.
Applies realistic forgery techniques: text replacement, splicing, clone stamping.

Usage:
    python generate_forgeries.py --src data/midv500 --out data/tamper/synthetic --count 1000

Reference: Feature Ticket TICKET-012
"""

import os
import argparse
import random
import numpy as np
import cv2
from tqdm import tqdm


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)


class ForgeryGenerator:
    """Generate synthetic document forgeries for tamper detector training."""
    
    TECHNIQUES = [
        'text_overlay',
        'region_splice',
        'clone_stamp',
        'noise_injection',
        'color_shift',
        'compression_artifact',
    ]
    
    def __init__(self, seed: int = 42):
        set_seed(seed)
    
    def generate(
        self,
        original: np.ndarray,
        technique: str = None,
    ) -> tuple:
        """
        Generate a single forgery from an original image.
        
        Args:
            original: BGR image
            technique: Specific forgery technique, or None for random.
        
        Returns:
            (tampered_image, binary_mask) — mask has 255 where tampered
        """
        if technique is None:
            technique = random.choice(self.TECHNIQUES)
        
        if technique == 'text_overlay':
            return self._text_overlay(original)
        elif technique == 'region_splice':
            return self._region_splice(original)
        elif technique == 'clone_stamp':
            return self._clone_stamp(original)
        elif technique == 'noise_injection':
            return self._noise_injection(original)
        elif technique == 'color_shift':
            return self._color_shift(original)
        elif technique == 'compression_artifact':
            return self._compression_artifact(original)
        else:
            return self._text_overlay(original)
    
    def _text_overlay(self, img: np.ndarray) -> tuple:
        """Overlay fake text on a random region."""
        tampered = img.copy()
        h, w = img.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        
        # Random region to overwrite
        x1 = random.randint(w // 10, w // 2)
        y1 = random.randint(h // 4, h // 2)
        rw = random.randint(w // 5, w // 3)
        rh = random.randint(h // 10, h // 6)
        x2 = min(x1 + rw, w - 1)
        y2 = min(y1 + rh, h - 1)
        
        # White out region
        bg_color = tuple(int(c) for c in np.median(tampered[y1:y2, x1:x2], axis=(0, 1)))
        cv2.rectangle(tampered, (x1, y1), (x2, y2), bg_color, -1)
        
        # Add fake text
        fake_text = random.choice([
            "JOHN DOE", "01/01/1990", "XXXX1234", "MODIFIED", "999999"
        ])
        font_scale = random.uniform(0.4, 1.0)
        thickness = random.randint(1, 2)
        cv2.putText(
            tampered, fake_text, (x1 + 5, y2 - 5),
            cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), thickness
        )
        
        mask[y1:y2, x1:x2] = 255
        return tampered, mask
    
    def _region_splice(self, img: np.ndarray) -> tuple:
        """Splice a region from one part of the image to another."""
        tampered = img.copy()
        h, w = img.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        
        # Source region
        rw, rh = random.randint(30, 80), random.randint(20, 50)
        sx1 = random.randint(0, w - rw - 1)
        sy1 = random.randint(0, h - rh - 1)
        patch = img[sy1:sy1+rh, sx1:sx1+rw].copy()
        
        # Target region (different location)
        tx1 = random.randint(0, w - rw - 1)
        ty1 = random.randint(0, h - rh - 1)
        
        tampered[ty1:ty1+rh, tx1:tx1+rw] = patch
        mask[ty1:ty1+rh, tx1:tx1+rw] = 255
        
        return tampered, mask
    
    def _clone_stamp(self, img: np.ndarray) -> tuple:
        """Clone stamp a circular region."""
        tampered = img.copy()
        h, w = img.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        
        radius = random.randint(15, 40)
        
        # Source center
        sx = random.randint(radius + 5, w - radius - 5)
        sy = random.randint(radius + 5, h - radius - 5)
        
        # Target center
        tx = random.randint(radius + 5, w - radius - 5)
        ty = random.randint(radius + 5, h - radius - 5)
        
        # Create circular mask
        circle_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(circle_mask, (tx, ty), radius, 255, -1)
        
        # Copy source to target
        for c in range(3):
            tampered[:, :, c] = np.where(
                circle_mask > 0,
                np.roll(np.roll(img[:, :, c], ty - sy, axis=0), tx - sx, axis=1),
                tampered[:, :, c]
            )
        
        mask = circle_mask
        return tampered, mask
    
    def _noise_injection(self, img: np.ndarray) -> tuple:
        """Add targeted noise to a region (simulating editing artifacts)."""
        tampered = img.copy()
        h, w = img.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        
        x1 = random.randint(0, w // 2)
        y1 = random.randint(0, h // 2)
        x2 = x1 + random.randint(40, 100)
        y2 = y1 + random.randint(30, 60)
        x2 = min(x2, w)
        y2 = min(y2, h)
        
        noise = np.random.randint(-30, 30, (y2-y1, x2-x1, 3), dtype=np.int16)
        tampered[y1:y2, x1:x2] = np.clip(
            tampered[y1:y2, x1:x2].astype(np.int16) + noise, 0, 255
        ).astype(np.uint8)
        
        mask[y1:y2, x1:x2] = 255
        return tampered, mask
    
    def _color_shift(self, img: np.ndarray) -> tuple:
        """Shift color channels in a region."""
        tampered = img.copy()
        h, w = img.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        
        x1 = random.randint(10, w // 2)
        y1 = random.randint(10, h // 2)
        rw = random.randint(40, 80)
        rh = random.randint(30, 50)
        x2, y2 = min(x1 + rw, w), min(y1 + rh, h)
        
        channel = random.randint(0, 2)
        shift = random.randint(20, 60) * random.choice([-1, 1])
        tampered[y1:y2, x1:x2, channel] = np.clip(
            tampered[y1:y2, x1:x2, channel].astype(np.int16) + shift, 0, 255
        ).astype(np.uint8)
        
        mask[y1:y2, x1:x2] = 255
        return tampered, mask
    
    def _compression_artifact(self, img: np.ndarray) -> tuple:
        """Simulate JPEG compression artifacts in a region."""
        tampered = img.copy()
        h, w = img.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        
        x1 = random.randint(0, w // 2)
        y1 = random.randint(0, h // 2)
        x2 = min(x1 + random.randint(50, 120), w)
        y2 = min(y1 + random.randint(40, 80), h)
        
        region = tampered[y1:y2, x1:x2]
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), random.randint(5, 20)]
        _, encoded = cv2.imencode('.jpg', region, encode_param)
        decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        
        if decoded is not None and decoded.shape == region.shape:
            tampered[y1:y2, x1:x2] = decoded
        
        mask[y1:y2, x1:x2] = 255
        return tampered, mask


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic forgeries for tamper detection")
    parser.add_argument('--src', type=str, default='data/midv500', help='Source image directory')
    parser.add_argument('--out', type=str, default='data/tamper/synthetic', help='Output directory')
    parser.add_argument('--count', type=int, default=1000, help='Number of forgeries to generate')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    
    os.makedirs(os.path.join(args.out, 'tampered'), exist_ok=True)
    os.makedirs(os.path.join(args.out, 'masks'), exist_ok=True)
    os.makedirs(os.path.join(args.out, 'real'), exist_ok=True)
    
    generator = ForgeryGenerator(seed=args.seed)
    
    # Collect source images
    src_images = []
    if os.path.exists(args.src):
        for root, dirs, files in os.walk(args.src):
            for f in files:
                if f.lower().endswith(('.jpg', '.png', '.jpeg')):
                    src_images.append(os.path.join(root, f))
    
    if not src_images:
        print(f"[WARN] No source images found at {args.src}. Using synthetic base images.")
        for i in range(50):
            img = np.random.randint(140, 220, (224, 224, 3), dtype=np.uint8)
            path = os.path.join(args.out, 'real', f'base_{i:04d}.jpg')
            cv2.imwrite(path, img)
            src_images.append(path)
    
    print(f"[FORGE] Source images: {len(src_images)}")
    print(f"[FORGE] Generating {args.count} forgeries...")
    
    for i in tqdm(range(args.count)):
        src_path = random.choice(src_images)
        img = cv2.imread(src_path)
        
        if img is None:
            continue
        
        img = cv2.resize(img, (224, 224))
        
        # Also save original as a "real" sample
        real_path = os.path.join(args.out, 'real', f'real_{i:04d}.jpg')
        cv2.imwrite(real_path, img)
        
        # Generate forgery
        technique = random.choice(ForgeryGenerator.TECHNIQUES)
        tampered, mask = generator.generate(img, technique)
        
        tampered_path = os.path.join(args.out, 'tampered', f'forge_{i:04d}.jpg')
        mask_path = os.path.join(args.out, 'masks', f'forge_{i:04d}.png')
        
        cv2.imwrite(tampered_path, tampered)
        cv2.imwrite(mask_path, mask)
    
    print(f"[DONE] Generated {args.count} forgeries -> {args.out}")
    print(f"  Real:     {args.out}/real/")
    print(f"  Tampered: {args.out}/tampered/")
    print(f"  Masks:    {args.out}/masks/")


if __name__ == "__main__":
    main()
