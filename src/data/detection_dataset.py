"""
PyTorch Dataset for RSNA Pneumonia Detection Challenge.

This dataset handles object detection with bounding boxes.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

import albumentations as A
from albumentations.pytorch import ToTensorV2


class PneumoniaDetectionDataset(Dataset):
    """Dataset for pneumonia detection with bounding boxes."""
    
    def __init__(
        self,
        dataframe: pd.DataFrame,
        image_root: Path,
        transforms_fn: Optional[A.Compose] = None,
        image_size: int = 512,
    ):
        """
        Args:
            dataframe: DataFrame with columns: patient_id, image_path, boxes (JSON string)
            image_root: Root directory for images
            transforms_fn: Albumentations transform pipeline
            image_size: Target image size
        """
        self.df = dataframe.reset_index(drop=True)
        self.image_root = image_root
        self.image_size = image_size
        
        if transforms_fn is None:
            self.transforms_fn = A.Compose(
                [
                    A.Resize(image_size, image_size),
                    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                    ToTensorV2(),
                ],
                bbox_params=A.BboxParams(
                    format="pascal_voc",  # x_min, y_min, x_max, y_max
                    label_fields=["labels"],
                ),
            )
        else:
            self.transforms_fn = transforms_fn
    
    def __len__(self) -> int:
        return len(self.df)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Get image and target dictionary for object detection."""
        row = self.df.iloc[idx]
        
        # Load image
        image_path = self.image_root / row["image_path"]
        image = np.array(Image.open(image_path).convert("RGB"))
        original_height, original_width = image.shape[:2]
        
        # Parse bounding boxes
        boxes_str = row.get("boxes", "[]")
        if isinstance(boxes_str, str):
            boxes_list = json.loads(boxes_str)
        else:
            boxes_list = boxes_str if isinstance(boxes_str, list) else []
        
        # Convert boxes from (x, y, width, height) to (x_min, y_min, x_max, y_max)
        boxes = []
        labels = []
        for box in boxes_list:
            x = box["x"]
            y = box["y"]
            w = box["width"]
            h = box["height"]
            
            # Convert to pascal_voc format (x_min, y_min, x_max, y_max)
            x_min = x
            y_min = y
            x_max = x + w
            y_max = y + h
            
            boxes.append([x_min, y_min, x_max, y_max])
            labels.append(1)  # Class 1 = pneumonia
        
        # Apply transforms
        if len(boxes) > 0:
            transformed = self.transforms_fn(image=image, bboxes=boxes, labels=labels)
            image = transformed["image"]
            boxes = transformed["bboxes"]
            labels = transformed["labels"]
        else:
            # No boxes - just transform image
            transformed = self.transforms_fn(image=image, bboxes=[], labels=[])
            image = transformed["image"]
            boxes = []
            labels = []
        
        # Convert to tensors
        if len(boxes) > 0:
            boxes_tensor = torch.tensor(boxes, dtype=torch.float32)
            labels_tensor = torch.tensor(labels, dtype=torch.int64)
        else:
            # Empty tensor for images with no boxes
            boxes_tensor = torch.zeros((0, 4), dtype=torch.float32)
            labels_tensor = torch.zeros((0,), dtype=torch.int64)
        
        # Target dictionary for torchvision detection models
        target = {
            "boxes": boxes_tensor,
            "labels": labels_tensor,
        }
        
        return image, target


def train_transforms_detection(image_size: int = 512) -> A.Compose:
    """Augmentation transforms for training."""
    return A.Compose(
        [
            A.Resize(image_size, image_size),
            A.HorizontalFlip(p=0.5),
            A.Rotate(limit=15, p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
            A.GaussNoise(std_range=(0.04, 0.2), p=0.3),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ],
        bbox_params=A.BboxParams(
            format="pascal_voc",
            label_fields=["labels"],
        ),
    )


def valid_transforms_detection(image_size: int = 512) -> A.Compose:
    """Minimal transforms for validation."""
    return A.Compose(
        [
            A.Resize(image_size, image_size),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ],
        bbox_params=A.BboxParams(
            format="pascal_voc",
            label_fields=["labels"],
        ),
    )

