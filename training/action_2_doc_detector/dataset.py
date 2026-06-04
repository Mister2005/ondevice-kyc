"""
Action 2 — Document Detector: Dataset Loader
=============================================
MIDV-500 dataset loader for SSD document detection training.
Handles video clips → frame extraction → SSD-format bbox targets.

Reference: TRD Section 3 (Action 2), PRD Section 10 (datasets)
"""

import os
import json
import random
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Optional, Tuple, List, Dict
import albumentations as A
from albumentations.pytorch import ToTensorV2


class DocumentDetectionDataset(Dataset):
    """
    MIDV-500 dataset for document detection training.
    
    Expected directory structure:
        data_dir/
            clips/
                <doc_type>/
                    <clip_id>/
                        images/
                            XX.jpg
                        ground_truth.json   # bounding box annotations
    
    If raw MIDV-500 is in a different format, the download script
    (scripts/download_data.py) restructures it.
    """
    
    # Document types in MIDV-500
    DOC_TYPES = [
        'alb_id', 'aze_passport', 'esp_id', 'est_id', 'fin_id',
        'grc_passport', 'lva_passport', 'rus_internalpassport',
        'srb_passport', 'svk_id'
    ]
    
    def __init__(
        self,
        data_dir: str,
        split: str = 'train',
        img_size: int = 480,
        transform: Optional[A.Compose] = None,
        max_samples: Optional[int] = None,
    ):
        """
        Args:
            data_dir: Path to MIDV-500 dataset root.
            split: One of 'train', 'val', 'test'.
            img_size: Resize frames to this size (both dimensions).
            transform: Albumentations transform pipeline.
            max_samples: Limit number of samples (for quick testing).
        """
        self.data_dir = data_dir
        self.split = split
        self.img_size = img_size
        self.transform = transform or self._default_transform(split)
        
        # Collect all samples (image_path, bbox)
        self.samples = self._load_samples()
        
        if max_samples:
            self.samples = self.samples[:max_samples]
        
        print(f"[DocumentDetectionDataset] {split}: {len(self.samples)} samples loaded")
    
    def _load_samples(self) -> List[Dict]:
        """Load all frame + bbox pairs from the dataset."""
        samples = []
        clips_dir = os.path.join(self.data_dir, 'clips')
        
        if not os.path.exists(clips_dir):
            raise FileNotFoundError(f"[ERROR] MIDV-500 not found at {clips_dir}. Please ensure dataset is downloaded.")
        
        all_clips = []
        for doc_type in os.listdir(clips_dir):
            doc_dir = os.path.join(clips_dir, doc_type)
            if not os.path.isdir(doc_dir):
                continue
            for clip_id in os.listdir(doc_dir):
                clip_dir = os.path.join(doc_dir, clip_id)
                if os.path.isdir(clip_dir):
                    all_clips.append(clip_dir)
        
        # Split by clip (not by frame) to avoid data leakage
        random.seed(42)
        random.shuffle(all_clips)
        n = len(all_clips)
        
        if self.split == 'train':
            clips = all_clips[:int(0.7 * n)]
        elif self.split == 'val':
            clips = all_clips[int(0.7 * n):int(0.85 * n)]
        else:  # test
            clips = all_clips[int(0.85 * n):]
        
        for clip_dir in clips:
            gt_path = os.path.join(clip_dir, 'ground_truth.json')
            images_dir = os.path.join(clip_dir, 'images')
            
            if not os.path.exists(images_dir):
                continue
            
            # Load ground truth annotations
            bboxes = {}
            if os.path.exists(gt_path):
                with open(gt_path) as f:
                    bboxes = json.load(f)
            
            for img_name in sorted(os.listdir(images_dir)):
                if not img_name.lower().endswith(('.jpg', '.png', '.jpeg')):
                    continue
                
                img_path = os.path.join(images_dir, img_name)
                frame_id = os.path.splitext(img_name)[0]
                
                # Get bbox for this frame
                bbox = bboxes.get(frame_id, bboxes.get('default', None))
                if bbox is None:
                    continue
                
                samples.append({
                    'image_path': img_path,
                    'bbox': bbox,  # [x_min, y_min, x_max, y_max] normalized
                })
        
        if len(samples) == 0:
            raise ValueError("[ERROR] No samples found in dataset.")
            
        return samples
    
    def _default_transform(self, split: str) -> A.Compose:
        """Default augmentation pipeline."""
        if split == 'train':
            return A.Compose([
                A.Resize(self.img_size, self.img_size),
                A.HorizontalFlip(p=0.3),
                A.Perspective(scale=(0.05, 0.15), p=0.5),
                A.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3, p=0.7),
                A.Rotate(limit=15, p=0.5),
                A.GaussianBlur(blur_limit=(3, 5), p=0.2),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2(),
            ], bbox_params=A.BboxParams(
                format='albumentations',  # [x_min, y_min, x_max, y_max] normalized
                label_fields=['class_labels'],
                min_visibility=0.3,
            ))
        else:
            return A.Compose([
                A.Resize(self.img_size, self.img_size),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2(),
            ], bbox_params=A.BboxParams(
                format='albumentations',
                label_fields=['class_labels'],
                min_visibility=0.3,
            ))
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, dict]:
        sample = self.samples[idx]
        
        # Load image
        img = cv2.imread(sample['image_path'])
        if img is None:
            # Return a random sample if image loading fails
            return self.__getitem__(random.randint(0, len(self) - 1))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Bbox: [x_min, y_min, x_max, y_max] normalized to [0, 1]
        bbox = sample['bbox']
        bbox = [float(max(0, min(1, b))) for b in bbox]
        
        # Skip invalid bounding boxes
        if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
            return self.__getitem__(random.randint(0, len(self) - 1))
        
        # Apply transforms
        transformed = self.transform(
            image=img,
            bboxes=[bbox],
            class_labels=[1],  # 1 = document class
        )
        
        image = transformed['image']
        
        # Build target dict for SSD
        if len(transformed['bboxes']) > 0:
            boxes = torch.tensor(transformed['bboxes'], dtype=torch.float32)
            labels = torch.tensor(transformed['class_labels'], dtype=torch.int64)
        else:
            # No valid bbox after transform — use dummy
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
        
        target = {
            'boxes': boxes,
            'labels': labels,
        }
        
        return image, target


def collate_fn(batch):
    """Custom collate function for variable-size bbox targets."""
    images = []
    targets = []
    for img, tgt in batch:
        images.append(img)
        targets.append(tgt)
    images = torch.stack(images, dim=0)
    return images, targets


def get_dataloaders(
    data_dir: str,
    batch_size: int = 32,
    img_size: int = 480,
    num_workers: int = 4,
    max_samples: Optional[int] = None,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create train/val/test dataloaders."""
    
    train_ds = DocumentDetectionDataset(data_dir, 'train', img_size, max_samples=max_samples)
    val_ds = DocumentDetectionDataset(data_dir, 'val', img_size, max_samples=max_samples)
    test_ds = DocumentDetectionDataset(data_dir, 'test', img_size, max_samples=max_samples)
    
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, collate_fn=collate_fn, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, collate_fn=collate_fn, pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, collate_fn=collate_fn, pin_memory=True,
    )
    
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    # Quick sanity check
    ds = DocumentDetectionDataset("data/midv500", "train", max_samples=10)
    print(f"Dataset size: {len(ds)}")
    
    if len(ds) > 0:
        img, target = ds[0]
        print(f"Image shape: {img.shape}")
        print(f"Boxes: {target['boxes']}")
        print(f"Labels: {target['labels']}")
