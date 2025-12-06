"""
Generate comprehensive ROC curve visualizations for fine-tuned model.

This script:
1. Evaluates original and fine-tuned models on COVID-19 validation set
2. Creates side-by-side ROC comparison (before vs after)
3. Creates combined ROC curve with all models
4. Saves all visualizations to a dedicated folder
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import roc_curve, auc
from torch.utils.data import DataLoader

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import PneumoniaDataset, valid_transforms
from train import build_model

# Set style
sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (12, 10)


@torch.no_grad()
def get_predictions(model, loader, device: torch.device):
    """Get predictions and labels from model."""
    model.eval()
    all_probs = []
    all_labels = []
    
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        
        logits = model(images)
        probs = torch.sigmoid(logits).cpu().numpy()
        all_probs.append(probs)
        all_labels.append(labels.cpu().numpy())
    
    probs = np.concatenate(all_probs, axis=0).flatten()
    labels = np.concatenate(all_labels, axis=0)
    return labels, probs


def plot_side_by_side_roc(original_data: dict, finetuned_data: dict, output_path: Path):
    """Plot side-by-side ROC curves for before and after fine-tuning."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))
    
    # Original model (left)
    orig_fpr = original_data["fpr"]
    orig_tpr = original_data["tpr"]
    orig_auc = original_data["auc"]
    
    ax1.plot(orig_fpr, orig_tpr, color="#2E86AB", lw=3, label=f'Original Model (AUC = {orig_auc:.4f})', alpha=0.8)
    ax1.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', alpha=0.5, label='Random (AUC = 0.50)')
    ax1.set_xlim([0.0, 1.0])
    ax1.set_ylim([0.0, 1.05])
    ax1.set_xlabel('False Positive Rate (1 - Specificity)', fontsize=13, fontweight='bold')
    ax1.set_ylabel('True Positive Rate (Sensitivity)', fontsize=13, fontweight='bold')
    ax1.set_title('Before Fine-Tuning', fontsize=16, fontweight='bold', pad=15)
    ax1.legend(loc="lower right", fontsize=12, framealpha=0.9)
    ax1.grid(True, alpha=0.3)
    
    # Fine-tuned model (right)
    ft_fpr = finetuned_data["fpr"]
    ft_tpr = finetuned_data["tpr"]
    ft_auc = finetuned_data["auc"]
    
    ax2.plot(ft_fpr, ft_tpr, color="#A23B72", lw=3, label=f'Fine-tuned Model (AUC = {ft_auc:.4f})', alpha=0.8)
    ax2.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', alpha=0.5, label='Random (AUC = 0.50)')
    ax2.set_xlim([0.0, 1.0])
    ax2.set_ylim([0.0, 1.05])
    ax2.set_xlabel('False Positive Rate (1 - Specificity)', fontsize=13, fontweight='bold')
    ax2.set_ylabel('True Positive Rate (Sensitivity)', fontsize=13, fontweight='bold')
    ax2.set_title('After Fine-Tuning', fontsize=16, fontweight='bold', pad=15)
    ax2.legend(loc="lower right", fontsize=12, framealpha=0.9)
    ax2.grid(True, alpha=0.3)
    
    # Add improvement annotation
    improvement = ft_auc - orig_auc
    improvement_pct = (improvement / orig_auc) * 100 if orig_auc > 0 else 0
    textstr = f'AUC Improvement: {improvement:+.4f} ({improvement_pct:+.2f}%)'
    props = dict(boxstyle='round', facecolor='lightgreen', alpha=0.8)
    ax2.text(0.6, 0.15, textstr, fontsize=12, verticalalignment='top', bbox=props, fontweight='bold')
    
    plt.suptitle('ROC Curves: Before vs After Fine-Tuning', fontsize=18, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"Saved side-by-side ROC comparison to {output_path}")
    plt.close()


def plot_all_models_roc(all_roc_data: list, output_path: Path):
    """Plot all models' ROC curves on one graph."""
    fig, ax = plt.subplots(figsize=(14, 10))
    
    # Color palette for different models
    colors = {
        "Original": "#2E86AB",  # Blue
        "Fine-tuned": "#A23B72",  # Purple
        "Other": "#F18F01",  # Orange
    }
    
    for data in all_roc_data:
        fpr = data["fpr"]
        tpr = data["tpr"]
        roc_auc = data["auc"]
        label = data["label"]
        color = colors.get(label.split()[0], colors["Other"])
        
        ax.plot(fpr, tpr, color=color, lw=3, label=f'{label} (AUC = {roc_auc:.4f})', alpha=0.8)
    
    # Diagonal line (random classifier)
    ax.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', alpha=0.5, label='Random Classifier (AUC = 0.50)')
    
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate (1 - Specificity)', fontsize=14, fontweight='bold')
    ax.set_ylabel('True Positive Rate (Sensitivity)', fontsize=14, fontweight='bold')
    ax.set_title('ROC Curves: All Models Comparison', fontsize=16, fontweight='bold', pad=20)
    ax.legend(loc="lower right", fontsize=12, framealpha=0.9)
    ax.grid(True, alpha=0.3)
    
    # Add summary statistics
    if len(all_roc_data) >= 2:
        aucs = [d["auc"] for d in all_roc_data]
        best_auc = max(aucs)
        best_model = [d["label"] for d in all_roc_data if d["auc"] == best_auc][0]
        textstr = f'Best Model: {best_model}\nAUC: {best_auc:.4f}'
        props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
        ax.text(0.6, 0.15, textstr, fontsize=12, verticalalignment='top', bbox=props, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"Saved all models ROC comparison to {output_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Generate ROC visualizations for fine-tuned model.")
    parser.add_argument(
        "--original_checkpoint",
        type=str,
        required=True,
        help="Path to original pre-trained model checkpoint"
    )
    parser.add_argument(
        "--finetuned_checkpoint",
        type=str,
        required=True,
        help="Path to fine-tuned model checkpoint"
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
        "--batch_size",
        type=int,
        default=32,
        help="Batch size for evaluation"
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
        default="visualizations/finetuned_model",
        help="Directory to save visualizations"
    )
    parser.add_argument(
        "--additional_checkpoints",
        type=str,
        nargs="*",
        help="Additional model checkpoints to include in the all-models plot"
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {output_dir}")

    # Load COVID-19 validation set
    metadata_path = Path(args.metadata_csv)
    if not metadata_path.exists():
        print(f"Error: Metadata CSV not found: {metadata_path}")
        print("Please run scripts/prepare_covid19_dataset.py first.")
        return

    df = pd.read_csv(metadata_path)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    print(f"Validation set: {len(val_df)} samples")

    # Create validation dataloader
    dataset_root = Path(args.dataset_root)
    valid_transforms_fn = valid_transforms(args.image_size)

    val_ds = PneumoniaDataset(
        val_df,
        dataset_root,
        valid_transforms_fn,
        label_column="opacity"
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )

    all_roc_data = []

    # Evaluate original model
    print("\nEvaluating original model...")
    orig_checkpoint_path = Path(args.original_checkpoint)
    if not orig_checkpoint_path.exists():
        print(f"Error: Original checkpoint not found: {orig_checkpoint_path}")
        return

    orig_checkpoint = torch.load(orig_checkpoint_path, map_location=device)
    orig_config = orig_checkpoint["config"]
    orig_model = build_model(orig_config).to(device)
    orig_model.load_state_dict(orig_checkpoint["model_state"])
    orig_model.eval()

    orig_labels, orig_probs = get_predictions(orig_model, val_loader, device)
    orig_fpr, orig_tpr, _ = roc_curve(orig_labels, orig_probs)
    orig_auc = auc(orig_fpr, orig_tpr)

    print(f"  Original model AUC: {orig_auc:.4f}")

    original_data = {
        "fpr": orig_fpr,
        "tpr": orig_tpr,
        "auc": orig_auc,
        "label": "Original Model"
    }
    all_roc_data.append(original_data)

    # Evaluate fine-tuned model
    print("\nEvaluating fine-tuned model...")
    ft_checkpoint_path = Path(args.finetuned_checkpoint)
    if not ft_checkpoint_path.exists():
        print(f"Error: Fine-tuned checkpoint not found: {ft_checkpoint_path}")
        return

    ft_checkpoint = torch.load(ft_checkpoint_path, map_location=device)
    ft_config = ft_checkpoint["config"]
    ft_model = build_model(ft_config).to(device)
    ft_model.load_state_dict(ft_checkpoint["model_state"])
    ft_model.eval()

    ft_labels, ft_probs = get_predictions(ft_model, val_loader, device)
    ft_fpr, ft_tpr, _ = roc_curve(ft_labels, ft_probs)
    ft_auc = auc(ft_fpr, ft_tpr)

    print(f"  Fine-tuned model AUC: {ft_auc:.4f}")

    finetuned_data = {
        "fpr": ft_fpr,
        "tpr": ft_tpr,
        "auc": ft_auc,
        "label": "Fine-tuned Model"
    }
    all_roc_data.append(finetuned_data)

    # Evaluate additional models if provided
    if args.additional_checkpoints:
        for checkpoint_path in args.additional_checkpoints:
            checkpoint = Path(checkpoint_path)
            if not checkpoint.exists():
                print(f"Warning: Checkpoint not found: {checkpoint}, skipping...")
                continue
            
            print(f"\nEvaluating additional model: {checkpoint.name}...")
            try:
                ckpt = torch.load(checkpoint, map_location=device)
                ckpt_config = ckpt["config"]
                ckpt_model = build_model(ckpt_config).to(device)
                ckpt_model.load_state_dict(ckpt["model_state"])
                ckpt_model.eval()

                ckpt_labels, ckpt_probs = get_predictions(ckpt_model, val_loader, device)
                ckpt_fpr, ckpt_tpr, _ = roc_curve(ckpt_labels, ckpt_probs)
                ckpt_auc = auc(ckpt_fpr, ckpt_tpr)

                print(f"  {checkpoint.name} AUC: {ckpt_auc:.4f}")

                all_roc_data.append({
                    "fpr": ckpt_fpr,
                    "tpr": ckpt_tpr,
                    "auc": ckpt_auc,
                    "label": f"Model: {checkpoint.parent.name}"
                })
            except Exception as e:
                print(f"  Error evaluating {checkpoint.name}: {e}")

    # Calculate improvement
    improvement = ft_auc - orig_auc
    improvement_pct = (improvement / orig_auc) * 100 if orig_auc > 0 else 0
    print(f"\nAUC Improvement: {improvement:+.4f} ({improvement_pct:+.2f}%)")

    # Generate visualizations
    print("\nGenerating visualizations...")

    # 1. Side-by-side comparison
    plot_side_by_side_roc(original_data, finetuned_data, output_dir / "roc_side_by_side_comparison.png")

    # 2. All models on one graph
    plot_all_models_roc(all_roc_data, output_dir / "roc_all_models_comparison.png")

    # Save summary
    summary = {
        "original_auc": float(orig_auc),
        "finetuned_auc": float(ft_auc),
        "improvement": float(improvement),
        "improvement_percent": float(improvement_pct),
        "validation_samples": len(val_df),
        "all_models": [
            {
                "label": d["label"],
                "auc": float(d["auc"])
            }
            for d in all_roc_data
        ]
    }

    with open(output_dir / "roc_comparison_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n✓ Visualizations complete!")
    print(f"  Side-by-side comparison: {output_dir / 'roc_side_by_side_comparison.png'}")
    print(f"  All models comparison: {output_dir / 'roc_all_models_comparison.png'}")
    print(f"  Summary: {output_dir / 'roc_comparison_summary.json'}")


if __name__ == "__main__":
    main()




