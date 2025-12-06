"""
Fine-tune the pre-trained pneumonia detection model on COVID-19 dataset.

This script:
1. Loads a pre-trained model checkpoint
2. Fine-tunes on COVID-19 dataset (COVID-19 positive vs Normal)
3. Evaluates and saves the fine-tuned model
4. Generates ROC curves for evaluation
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import wandb
from sklearn.metrics import roc_auc_score, roc_curve, auc
from torch import nn, optim
from torch import amp
from torch.utils.data import DataLoader

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import PneumoniaDataset, train_transforms, valid_transforms
from train import build_model, load_config, set_seed


def train_one_epoch(
    model: nn.Module,
    loader,
    optimizer: optim.Optimizer,
    scaler,
    device: torch.device,
) -> float:
    """Train for one epoch."""
    model.train()
    running_loss = 0.0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True).unsqueeze(1)

        optimizer.zero_grad()
        with amp.autocast("cuda"):
            logits = model(images)
            loss = F.binary_cross_entropy_with_logits(logits, labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item() * images.size(0)
    return running_loss / len(loader.dataset)


@torch.no_grad()
def validate(model: nn.Module, loader, device: torch.device):
    """Validate and return loss, AUC, and predictions."""
    model.eval()
    losses = []
    all_targets = []
    all_probs = []
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True).unsqueeze(1)
        logits = model(images)
        loss = F.binary_cross_entropy_with_logits(logits, labels)
        probs = torch.sigmoid(logits)

        losses.append(loss.item() * images.size(0))
        all_targets.append(labels.cpu())
        all_probs.append(probs.cpu())

    targets = torch.cat(all_targets).numpy()
    probs = torch.cat(all_probs).numpy()
    try:
        roc_auc = roc_auc_score(targets, probs)
    except ValueError:
        roc_auc = float("nan")
    avg_loss = sum(losses) / len(loader.dataset)
    return avg_loss, roc_auc, targets.flatten(), probs.flatten()


def main():
    parser = argparse.ArgumentParser(description="Fine-tune model on COVID-19 dataset.")
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to pre-trained model checkpoint (best_model.pth)"
    )
    parser.add_argument(
        "--metadata_csv",
        type=str,
        default="data/processed/covid19_metadata.csv",
        help="COVID-19 dataset metadata CSV"
    )
    parser.add_argument(
        "--dataset_root",
        type=str,
        default="data/external/covid19_extracted",
        help="Root directory of COVID-19 dataset"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=10,
        help="Number of fine-tuning epochs"
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-5,
        help="Learning rate for fine-tuning (lower than initial training)"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=32,
        help="Batch size"
    )
    parser.add_argument(
        "--image_size",
        type=int,
        default=224,
        help="Image size"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="outputs/finetuned_covid19",
        help="Output directory for fine-tuned model"
    )
    parser.add_argument(
        "--freeze_backbone",
        action="store_true",
        help="Freeze backbone and only train classifier"
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=None,
        help="Dropout rate for classifier (overrides default 0.2)"
    )
    parser.add_argument(
        "--weight_decay",
        type=float,
        default=1e-4,
        help="Weight decay for regularization (default: 1e-4)"
    )
    parser.add_argument(
        "--early_stopping",
        type=int,
        default=None,
        help="Early stopping patience (stop if no improvement for N epochs)"
    )
    args = parser.parse_args()

    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load pre-trained model
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        print(f"Error: Checkpoint not found: {checkpoint_path}")
        return

    print(f"Loading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    config = checkpoint["config"]
    
    # Build model
    model = build_model(config).to(device)
    model.load_state_dict(checkpoint["model_state"])
    print(f"Loaded pre-trained model: {config['model']['name']}")

    # Update dropout if specified
    if args.dropout is not None:
        print(f"Setting dropout to {args.dropout}...")
        if hasattr(model, 'classifier'):
            # EfficientNet
            if isinstance(model.classifier, torch.nn.Sequential):
                for module in model.classifier:
                    if isinstance(module, torch.nn.Dropout):
                        module.p = args.dropout
        elif hasattr(model, 'fc'):
            # ResNet - add dropout before fc
            if not isinstance(model.fc, torch.nn.Sequential):
                in_features = model.fc.in_features
                model.fc = torch.nn.Sequential(
                    torch.nn.Dropout(p=args.dropout),
                    torch.nn.Linear(in_features, 1)
                )
            else:
                for module in model.fc:
                    if isinstance(module, torch.nn.Dropout):
                        module.p = args.dropout

    # Optionally freeze backbone
    if args.freeze_backbone:
        print("Freezing backbone, only training classifier...")
        for name, param in model.named_parameters():
            if "fc" not in name and "classifier" not in name:
                param.requires_grad = False
    else:
        print("Fine-tuning all layers...")

    # Load COVID-19 dataset
    metadata_path = Path(args.metadata_csv)
    if not metadata_path.exists():
        print(f"Error: Metadata CSV not found: {metadata_path}")
        print("Please run scripts/prepare_covid19_dataset.py first.")
        return

    df = pd.read_csv(metadata_path)
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)

    print(f"\nDataset:")
    print(f"  Train: {len(train_df)} samples")
    print(f"  Validation: {len(val_df)} samples")

    # Create data loaders
    dataset_root = Path(args.dataset_root)
    train_transforms_fn = train_transforms(args.image_size)
    valid_transforms_fn = valid_transforms(args.image_size)

    train_ds = PneumoniaDataset(
        train_df,
        dataset_root,
        train_transforms_fn,
        label_column="opacity"
    )
    val_ds = PneumoniaDataset(
        val_df,
        dataset_root,
        valid_transforms_fn,
        label_column="opacity"
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        drop_last=True,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )

    # Setup optimizer (use lower LR for fine-tuning)
    optimizer = optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay
    )
    scaler = amp.GradScaler("cuda", enabled=True)

    # Output directory
    output_dir = Path(args.output_dir) / datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Initialize wandb
    run_name = f"finetune_covid19_{config['model']['name']}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    wandb.init(
        project="rsna-pneumonia-texture-analysis",
        name=run_name,
        config={
            "task": "fine_tuning_covid19",
            "base_model": config["model"]["name"],
            "checkpoint": str(checkpoint_path),
            "epochs": args.epochs,
            "lr": args.lr,
            "batch_size": args.batch_size,
            "freeze_backbone": args.freeze_backbone,
            "train_samples": len(train_df),
            "val_samples": len(val_df),
        },
        dir=str(output_dir),
    )

    # Training loop
    history = []
    best_auc = -float("inf")
    best_val_targets = None
    best_val_probs = None
    patience_counter = 0

    print(f"\nStarting fine-tuning for {args.epochs} epochs...")
    if args.early_stopping:
        print(f"Early stopping enabled: patience={args.early_stopping} epochs")
    
    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, scaler, device)
        val_loss, val_auc, val_targets, val_probs = validate(model, val_loader, device)
        
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_auc": val_auc
        })
        
        print(f"Epoch {epoch}/{args.epochs}: train_loss={train_loss:.4f} val_loss={val_loss:.4f} val_auc={val_auc:.4f}")

        # Log to wandb
        wandb.log({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_auc": val_auc,
        })

        # Save checkpoint
        torch.save({
            "model_state": model.state_dict(),
            "config": config,
            "finetune_config": vars(args),
        }, output_dir / f"model_epoch_{epoch}.pth")

        # Save best model and check early stopping
        if val_auc > best_auc:
            best_auc = val_auc
            best_val_targets = val_targets
            best_val_probs = val_probs
            patience_counter = 0  # Reset patience
            torch.save({
                "model_state": model.state_dict(),
                "config": config,
                "finetune_config": vars(args),
            }, output_dir / "best_model.pth")
            
            # Log best model artifact
            artifact = wandb.Artifact(f"best_finetuned_model_{run_name}", type="model")
            artifact.add_file(str(output_dir / "best_model.pth"))
            wandb.log_artifact(artifact)
        else:
            patience_counter += 1
        
        # Early stopping
        if args.early_stopping and patience_counter >= args.early_stopping:
            print(f"\nEarly stopping triggered after {epoch} epochs (no improvement for {args.early_stopping} epochs)")
            print(f"Best validation AUC: {best_auc:.4f}")
            break

    # Calculate ROC curve for best model
    if best_val_targets is not None and best_val_probs is not None:
        fpr, tpr, thresholds = roc_curve(best_val_targets, best_val_probs)
        roc_auc = auc(fpr, tpr)
        
        # Save ROC data
        roc_data = {
            "fpr": fpr.tolist(),
            "tpr": tpr.tolist(),
            "thresholds": thresholds.tolist(),
            "auc": float(roc_auc),
        }
        with open(output_dir / "roc_data.json", "w") as f:
            json.dump(roc_data, f, indent=2)

    # Save metrics
    with open(output_dir / "metrics.json", "w") as f:
        json.dump(history, f, indent=2)

    # Log final summary
    wandb.summary.update({
        "best_val_auc": best_auc,
        "final_train_loss": history[-1]["train_loss"],
        "final_val_loss": history[-1]["val_loss"],
    })

    print(f"\n✓ Fine-tuning complete!")
    print(f"  Best validation AUC: {best_auc:.4f}")
    print(f"  Model saved to: {output_dir}")
    print(f"  ROC data saved to: {output_dir / 'roc_data.json'}")

    wandb.finish()


if __name__ == "__main__":
    main()

