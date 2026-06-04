"""
Action 2 — Document Detector: Model Architecture
==================================================
SSD (Single Shot Multibox Detector) with MobileNetV3-Small backbone.
Detects document bounding box in camera frame.

Architecture: SSD + MobileNetV3-Small → 1 class (document)
Target: mAP@0.5 > 0.88 on MIDV-500 test set, <25ms inference, ~3MB TFLite

Reference: TRD Section 3 (Action 2)
"""

import torch
import torch.nn as nn
import torchvision
from torchvision.models.detection import ssd300_vgg16
from torchvision.models.detection.ssd import SSD, SSDHead, DefaultBoxGenerator
from torchvision.models.detection.anchor_utils import DefaultBoxGenerator
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
from typing import Dict, List, Tuple
import numpy as np


class DocumentDetector(nn.Module):
    """
    SSD-based document detector with MobileNetV3-Small backbone.
    
    Designed for single-class detection (document vs background).
    Lightweight enough for on-device inference after INT8 quantization.
    
    Input: (B, 3, 480, 640) — camera frame
    Output: list of dicts with 'boxes', 'scores', 'labels'
    """
    
    def __init__(self, num_classes: int = 2, pretrained_backbone: bool = True):
        """
        Args:
            num_classes: 2 = background + document
            pretrained_backbone: Use ImageNet-pretrained MobileNetV3-Small
        """
        super().__init__()
        
        self.num_classes = num_classes
        
        # MobileNetV3-Small backbone
        if pretrained_backbone:
            backbone_model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1)
        else:
            backbone_model = mobilenet_v3_small(weights=None)
        
        # Extract feature layers for multi-scale detection
        self.backbone = backbone_model.features
        
        # Feature map sizes for SSD anchor generation
        # MobileNetV3-Small features output: (B, 576, H/32, W/32)
        # We'll use intermediate layers for multi-scale detection
        self.feature_layers = nn.ModuleDict({
            'layer_8': nn.Identity(),   # After block 8 — medium features
            'layer_12': nn.Identity(),  # After block 12 — fine features
        })
        
        # Extra layers for smaller feature maps
        self.extras = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(576, 256, 1), nn.ReLU(inplace=True),
                nn.Conv2d(256, 512, 3, stride=2, padding=1), nn.ReLU(inplace=True),
            ),
            nn.Sequential(
                nn.Conv2d(512, 128, 1), nn.ReLU(inplace=True),
                nn.Conv2d(128, 256, 3, stride=2, padding=1), nn.ReLU(inplace=True),
            ),
        ])
        
        # Classification and regression heads
        # Each feature map gets classification (num_classes * num_anchors) + regression (4 * num_anchors) outputs
        num_anchors = [4, 6, 6, 4]  # Anchors per feature level
        
        self.cls_heads = nn.ModuleList([
            nn.Conv2d(576, num_classes * num_anchors[0], 3, padding=1),
            nn.Conv2d(512, num_classes * num_anchors[1], 3, padding=1),
            nn.Conv2d(256, num_classes * num_anchors[2], 3, padding=1),
        ])
        
        self.reg_heads = nn.ModuleList([
            nn.Conv2d(576, 4 * num_anchors[0], 3, padding=1),
            nn.Conv2d(512, 4 * num_anchors[1], 3, padding=1),
            nn.Conv2d(256, 4 * num_anchors[2], 3, padding=1),
        ])
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize classification and regression heads."""
        for modules in [self.cls_heads, self.reg_heads, self.extras]:
            for layer in modules.modules():
                if isinstance(layer, nn.Conv2d):
                    nn.init.xavier_uniform_(layer.weight)
                    if layer.bias is not None:
                        nn.init.zeros_(layer.bias)
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            x: Input tensor (B, 3, H, W)
        
        Returns:
            dict with 'cls_logits' and 'bbox_regression' tensors
        """
        # Extract backbone features
        features = self.backbone(x)  # (B, 576, H/32, W/32)
        
        # Multi-scale feature maps
        feature_maps = [features]
        
        # Extra feature maps
        out = features
        for extra in self.extras:
            out = extra(out)
            feature_maps.append(out)
        
        # Predict classifications and regressions
        cls_preds = []
        reg_preds = []
        
        for feat, cls_head, reg_head in zip(feature_maps, self.cls_heads, self.reg_heads):
            cls = cls_head(feat)
            reg = reg_head(feat)
            
            # Reshape: (B, num_anchors * C, H, W) → (B, H*W*num_anchors, C)
            B = cls.size(0)
            cls = cls.permute(0, 2, 3, 1).contiguous().view(B, -1, self.num_classes)
            reg = reg.permute(0, 2, 3, 1).contiguous().view(B, -1, 4)
            
            cls_preds.append(cls)
            reg_preds.append(reg)
        
        cls_logits = torch.cat(cls_preds, dim=1)     # (B, total_anchors, num_classes)
        bbox_regression = torch.cat(reg_preds, dim=1)  # (B, total_anchors, 4)
        
        return {
            'cls_logits': cls_logits,
            'bbox_regression': bbox_regression,
        }


class SimplifiedDocDetector(nn.Module):
    """
    Simplified document detector for easier TFLite conversion.
    Uses MobileNetV3-Small as feature extractor + simple detection head.
    
    This version is more conversion-friendly and still achieves good accuracy
    for the single-class document detection task.
    """
    
    def __init__(self, pretrained: bool = True):
        super().__init__()
        
        # Backbone
        if pretrained:
            backbone = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1)
        else:
            backbone = mobilenet_v3_small(weights=None)
        
        self.features = backbone.features
        
        # Adaptive pooling to fixed size
        self.pool = nn.AdaptiveAvgPool2d((7, 7))
        
        # Detection head — predicts [x1, y1, x2, y2, confidence]
        self.detector = nn.Sequential(
            nn.Flatten(),
            nn.Linear(576 * 7 * 7, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 5),  # [x1, y1, x2, y2, confidence]
        )
        
        # Sigmoid for normalized outputs
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 3, H, W) input image
        Returns:
            (B, 5) — [x1, y1, x2, y2, confidence], all in [0, 1]
        """
        import torch.nn.functional as F
        features = self.features(x)
        # pooled = self.pool(features) # Removed AdaptiveAvgPool2d for ONNX compatibility
        # Fixed spatial size pooling equivalent to AdaptiveAvgPool2d((7,7)) for 15x20 input
        features_resized = F.interpolate(features, size=(14, 14), mode='bilinear', align_corners=False)
        pooled = F.avg_pool2d(features_resized, kernel_size=2, stride=2)
        
        output = self.detector(pooled)
        return self.sigmoid(output)


def build_model(simplified: bool = True, pretrained: bool = True):
    """Build the document detector model."""
    if simplified:
        return SimplifiedDocDetector(pretrained=pretrained)
    else:
        return DocumentDetector(num_classes=2, pretrained_backbone=pretrained)


if __name__ == "__main__":
    # Test model creation and forward pass
    model = build_model(simplified=True)
    dummy = torch.randn(1, 3, 480, 640)
    
    model.eval()
    with torch.no_grad():
        out = model(dummy)
    
    print(f"Model output shape: {out.shape}")
    print(f"Output values: {out[0].tolist()}")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total params: {total_params:,}")
    print(f"Trainable params: {trainable_params:,}")
