"""
Train object detection model for RSNA Pneumonia Detection Challenge.

This script trains Faster R-CNN or RetinaNet models on the detection dataset.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
import wandb
from torch import optim
from torch.utils.data import DataLoader
from torchvision import models
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights
from torchvision.models.detection.faster_rcnn import FasterRCNN

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.detection_dataset import (
    PneumoniaDetectionDataset,
    train_transforms_detection,
    valid_transforms_detection,
)
from train import load_config, set_seed


def build_detection_model(config: dict) -> nn.Module:
    """Build object detection model."""
    model_name = config["model"]["name"]
    pretrained = config["model"].get("pretrained", True)
    num_classes = config["model"].get("num_classes", 2)  # background + pneumonia
    
    if model_name == "fasterrcnn_resnet50_fpn":
        if pretrained:
            weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
            model = models.detection.fasterrcnn_resnet50_fpn(weights=weights)
        else:
            model = models.detection.fasterrcnn_resnet50_fpn(weights=None)
        
        # Replace classifier head for our number of classes
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = models.detection.faster_rcnn.FastRCNNPredictor(
            in_features, num_classes
        )
    elif model_name == "retinanet_resnet50_fpn":
        if pretrained:
            weights = models.detection.RetinaNet_ResNet50_FPN_Weights.DEFAULT
            model = models.detection.retinanet_resnet50_fpn(weights=weights)
        else:
            model = models.detection.retinanet_resnet50_fpn(weights=None)
        
        # Replace classifier head
        in_features = model.head.classification_head.cls_logits.in_features
        num_anchors = model.head.classification_head.num_anchors
        model.head.classification_head.num_classes = num_classes
        model.head.classification_head.cls_logits = nn.Conv2d(
            in_features, num_anchors * num_classes, kernel_size=3, stride=1, padding=1
        )
    else:
        raise ValueError(f"Unsupported detection model: {model_name}")
    
    return model


def collate_fn(batch):
    """Custom collate function for object detection (handles variable number of boxes)."""
    images = [item[0] for item in batch]
    targets = [item[1] for item in batch]
    return images, targets


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: optim.Optimizer,
    device: torch.device,
    epoch: int,
) -> float:
    """Train for one epoch."""
    model.train()
    running_loss = 0.0
    num_samples = 0
    
    for batch_idx, (images, targets) in enumerate(loader):
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        
        # Forward pass
        loss_dict = model(images, targets)
        losses = sum(loss for loss in loss_dict.values())
        
        # Backward pass
        optimizer.zero_grad()
        losses.backward()
        optimizer.step()
        
        running_loss += losses.item() * len(images)
        num_samples += len(images)
        
        if (batch_idx + 1) % 10 == 0:
            print(f"  Batch {batch_idx + 1}/{len(loader)}, Loss: {losses.item():.4f}")
    
    return running_loss / num_samples


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> float:
    """Validate model."""
    model.eval()
    running_loss = 0.0
    num_samples = 0
    
    for images, targets in loader:
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        
        # Forward pass
        loss_dict = model(images, targets)
        losses = sum(loss for loss in loss_dict.values())
        
        running_loss += losses.item() * len(images)
        num_samples += len(images)
    
    return running_loss / num_samples


def main():
    parser = argparse.ArgumentParser(description="Train detection model.")
    parser.add_argument("--config", type=str, default="configs/detection_baseline.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    set_seed(config.get("seed", 42))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load data
    data_config = config["data"]
    train_csv = Path(data_config["train_csv"])
    val_csv = Path(data_config["val_csv"])
    image_root = Path(data_config["image_root"])
    image_size = data_config.get("image_size", 512)

    print(f"Loading training data from {train_csv}")
    train_df = pd.read_csv(train_csv)
    print(f"Training samples: {len(train_df)}")

    print(f"Loading validation data from {val_csv}")
    val_df = pd.read_csv(val_csv)
    print(f"Validation samples: {len(val_df)}")

    # Create datasets
    train_ds = PneumoniaDetectionDataset(
        train_df,
        image_root,
        transforms_fn=train_transforms_detection(image_size),
        image_size=image_size,
    )
    val_ds = PneumoniaDetectionDataset(
        val_df,
        image_root,
        transforms_fn=valid_transforms_detection(image_size),
        image_size=image_size,
    )

    # Create data loaders
    train_loader = DataLoader(
        train_ds,
        batch_size=data_config["batch_size"],
        shuffle=True,
        num_workers=data_config.get("num_workers", 4),
        collate_fn=collate_fn,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=data_config["batch_size"],
        shuffle=False,
        num_workers=data_config.get("num_workers", 4),
        collate_fn=collate_fn,
        pin_memory=True,
    )

    # Build model
    model = build_detection_model(config)
    model.to(device)

    # Setup optimizer
    training_config = config["training"]
    optimizer = optim.AdamW(
        model.parameters(),
        lr=training_config["lr"],
        weight_decay=training_config.get("weight_decay", 1e-4),
    )

    # Output directory
    output_dir = Path(config["training"]["output_dir"]) / datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Initialize wandb
    run_name = f"{config['model']['name']}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    wandb.init(
        project="rsna-pneumonia-detection",
        name=run_name,
        config=config,
    )

    # Training loop
    num_epochs = training_config["epochs"]
    best_val_loss = float("inf")
    history = []

    print(f"\nStarting training for {num_epochs} epochs...")
    for epoch in range(1, num_epochs + 1):
        print(f"\nEpoch {epoch}/{num_epochs}")
        
        # Train
        train_loss = train_one_epoch(model, train_loader, optimizer, device, epoch)
        
        # Validate
        val_loss = validate(model, val_loader, device)
        
        print(f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
        
        # Log to wandb
        wandb.log({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
        })
        
        # Save checkpoint
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": config,
            "train_loss": train_loss,
            "val_loss": val_loss,
        }
        torch.save(checkpoint, output_dir / f"checkpoint_epoch_{epoch}.pth")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(checkpoint, output_dir / "best_model.pth")
            print(f"  ✓ New best model saved (val_loss: {val_loss:.4f})")
        
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
        })

    # Save training history
    with open(output_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)

    wandb.finish()
    print(f"\n✓ Training complete! Results saved to {output_dir}")


if __name__ == "__main__":
    import pandas as pd
    
    main()

