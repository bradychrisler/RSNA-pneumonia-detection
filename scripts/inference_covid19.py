"""
Run inference on COVID-19 dataset using the original trained model.

This script:
1. Loads the original trained model (without fine-tuning)
2. Runs inference on COVID-19 dataset
3. Generates statistics and visualizations showing model performance
4. Creates visualizations with sample predictions
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import roc_auc_score, roc_curve, auc, confusion_matrix
from torch.utils.data import DataLoader
from torchvision import transforms
from PIL import Image

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import PneumoniaDataset, valid_transforms
from train import build_model, set_seed

sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (12, 8)


def load_model(checkpoint_path: Path, device: torch.device):
    """Load model from checkpoint."""
    print(f"Loading model from {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    config = checkpoint["config"]
    
    model = build_model(config)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()
    print(f"Model loaded: {config['model']['name']}")
    return model, config


@torch.no_grad()
def predict(model, loader, device: torch.device):
    """Generate predictions for a dataloader."""
    all_probs = []
    all_labels = []
    
    model.eval()
    for batch_idx, (images, labels) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        logits = model(images)
        probs = torch.sigmoid(logits).cpu().numpy()
        all_probs.append(probs)
        all_labels.append(labels.numpy())
        
        if (batch_idx + 1) % 10 == 0:
            print(f"  Processed {batch_idx + 1}/{len(loader)} batches")
    
    probs = np.concatenate(all_probs, axis=0).flatten()
    labels = np.concatenate(all_labels, axis=0).flatten()
    return probs, labels


def plot_predictions_distribution(probs_covid, probs_normal, output_path: Path):
    """Plot distribution of predictions for COVID vs Normal."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # Histogram
    axes[0].hist(probs_normal, bins=50, alpha=0.7, label="Normal", color="blue", density=True)
    axes[0].hist(probs_covid, bins=50, alpha=0.7, label="COVID-19", color="red", density=True)
    axes[0].set_xlabel("Predicted Probability (Pneumonia)", fontsize=12)
    axes[0].set_ylabel("Density", fontsize=12)
    axes[0].set_title("Distribution of Predictions", fontsize=14, fontweight="bold")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Box plot
    data_to_plot = [probs_normal, probs_covid]
    bp = axes[1].boxplot(data_to_plot, labels=["Normal", "COVID-19"], patch_artist=True)
    bp["boxes"][0].set_facecolor("lightblue")
    bp["boxes"][1].set_facecolor("lightcoral")
    axes[1].set_ylabel("Predicted Probability (Pneumonia)", fontsize=12)
    axes[1].set_title("Prediction Statistics", fontsize=14, fontweight="bold")
    axes[1].grid(True, alpha=0.3, axis="y")
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved distribution plot to {output_path}")


def plot_sample_predictions(df_with_preds, dataset_root: Path, output_path: Path, threshold=0.5, n_per_category=6):
    """Plot sample images with their predictions, organized by agreement/disagreement."""
    # Determine model predictions based on threshold
    df_with_preds = df_with_preds.copy()
    df_with_preds["model_pred"] = (df_with_preds["prediction"] >= threshold).astype(int)
    df_with_preds["ground_truth"] = df_with_preds["true_label"].astype(int)
    
    # Categorize predictions
    df_with_preds["category"] = "Unknown"
    df_with_preds.loc[(df_with_preds["ground_truth"] == 1) & (df_with_preds["model_pred"] == 1), "category"] = "True Positive"
    df_with_preds.loc[(df_with_preds["ground_truth"] == 0) & (df_with_preds["model_pred"] == 0), "category"] = "True Negative"
    df_with_preds.loc[(df_with_preds["ground_truth"] == 0) & (df_with_preds["model_pred"] == 1), "category"] = "False Positive"
    df_with_preds.loc[(df_with_preds["ground_truth"] == 1) & (df_with_preds["model_pred"] == 0), "category"] = "False Negative"
    
    # Sample from each category
    categories = ["True Positive", "True Negative", "False Positive", "False Negative"]
    samples_list = []
    
    for category in categories:
        cat_df = df_with_preds[df_with_preds["category"] == category]
        if len(cat_df) > 0:
            # For TP and TN, sample randomly. For FP and FN, sample by prediction confidence
            if category in ["True Positive", "True Negative"]:
                sampled = cat_df.sample(min(n_per_category, len(cat_df)), random_state=42)
            else:  # FP and FN - show most confident mistakes
                if category == "False Positive":
                    sampled = cat_df.nlargest(min(n_per_category, len(cat_df)), "prediction")
                else:  # False Negative
                    sampled = cat_df.nsmallest(min(n_per_category, len(cat_df)), "prediction")
            samples_list.append(sampled)
    
    if not samples_list:
        print("Warning: No samples found to plot")
        return
    
    samples = pd.concat(samples_list, ignore_index=True)
    
    # Create figure with subplots
    n_total = len(samples)
    n_cols = 6
    n_rows = (n_total + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(24, 4 * n_rows))
    if n_rows == 1:
        axes = axes.reshape(1, -1)
    axes = axes.flatten()
    
    for idx, row in samples.iterrows():
        ax = axes[idx]
        img_path = dataset_root / row["image_path"]
        
        try:
            img = Image.open(img_path).convert("RGB")
            ax.imshow(img, cmap="gray" if img.mode == "L" else None)
        except Exception as e:
            ax.text(0.5, 0.5, f"Error loading image\n{str(e)}", 
                   ha="center", va="center", transform=ax.transAxes, fontsize=8)
        
        # Get labels
        gt_label = "COVID" if row["ground_truth"] == 1 else "Normal"
        pred_label = "COVID" if row["model_pred"] == 1 else "Normal"
        pred_prob = row["prediction"]
        category = row["category"]
        
        # Determine colors and symbols
        if category in ["True Positive", "True Negative"]:
            status = "✓ Correct"
            status_color = "green"
            border_color = "green"
        else:
            status = "✗ Incorrect"
            status_color = "red"
            border_color = "red"
        
        # Create title with all information
        title = f"Ground Truth: {gt_label}\n"
        title += f"Model: {pred_label} ({pred_prob:.3f})\n"
        title += f"{status}"
        
        ax.set_title(title, fontsize=9, color=status_color, fontweight="bold")
        ax.axis("off")
        
        # Add border to indicate correctness
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color(border_color)
            spine.set_linewidth(3)
    
    # Hide unused subplots
    for idx in range(n_total, len(axes)):
        axes[idx].axis("off")
    
    plt.suptitle("Model Predictions on COVID-19 Dataset\n(Original Model - No Fine-tuning)", 
                fontsize=18, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.99])
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved sample predictions to {output_path}")
    
    # Print category counts
    print(f"\nCategory breakdown:")
    for cat in categories:
        count = len(df_with_preds[df_with_preds["category"] == cat])
        print(f"  {cat}: {count}")


def plot_comprehensive_examples(df_with_preds, dataset_root: Path, output_path: Path, threshold=0.5, n_per_category=12):
    """Create a comprehensive visualization with examples organized by category."""
    # Determine model predictions
    df_with_preds = df_with_preds.copy()
    df_with_preds["model_pred"] = (df_with_preds["prediction"] >= threshold).astype(int)
    df_with_preds["ground_truth"] = df_with_preds["true_label"].astype(int)
    
    # Categorize predictions
    df_with_preds["category"] = "Unknown"
    df_with_preds.loc[(df_with_preds["ground_truth"] == 1) & (df_with_preds["model_pred"] == 1), "category"] = "True Positive"
    df_with_preds.loc[(df_with_preds["ground_truth"] == 0) & (df_with_preds["model_pred"] == 0), "category"] = "True Negative"
    df_with_preds.loc[(df_with_preds["ground_truth"] == 0) & (df_with_preds["model_pred"] == 1), "category"] = "False Positive"
    df_with_preds.loc[(df_with_preds["ground_truth"] == 1) & (df_with_preds["model_pred"] == 0), "category"] = "False Negative"
    
    categories = ["True Positive", "True Negative", "False Positive", "False Negative"]
    category_titles = {
        "True Positive": "COVID-19 ✓ Correctly Identified",
        "True Negative": "Normal ✓ Correctly Identified",
        "False Positive": "Normal ✗ Incorrectly Labeled as COVID-19",
        "False Negative": "COVID-19 ✗ Missed by Model"
    }
    
    # Create figure with 4 rows (one per category)
    fig = plt.figure(figsize=(24, 20))
    gs = fig.add_gridspec(4, 1, hspace=0.3, wspace=0.1)
    
    for cat_idx, category in enumerate(categories):
        cat_df = df_with_preds[df_with_preds["category"] == category]
        
        if len(cat_df) == 0:
            continue
        
        # Sample from category
        if category in ["True Positive", "True Negative"]:
            sampled = cat_df.sample(min(n_per_category, len(cat_df)), random_state=42)
        else:
            if category == "False Positive":
                sampled = cat_df.nlargest(min(n_per_category, len(cat_df)), "prediction")
            else:  # False Negative
                sampled = cat_df.nsmallest(min(n_per_category, len(cat_df)), "prediction")
        
        # Create subplot for this category
        ax_main = fig.add_subplot(gs[cat_idx, 0])
        ax_main.axis("off")
        ax_main.set_title(category_titles[category], fontsize=16, fontweight="bold", 
                         color="green" if "✓" in category_titles[category] else "red",
                         pad=20)
        
        # Create grid for images in this category
        n_images = len(sampled)
        n_cols = 6
        n_rows = (n_images + n_cols - 1) // n_cols
        
        # Create subgrid for images
        sub_gs = gs[cat_idx, 0].subgridspec(n_rows, n_cols, hspace=0.2, wspace=0.1)
        
        for img_idx, (_, row) in enumerate(sampled.iterrows()):
            row_idx = img_idx // n_cols
            col_idx = img_idx % n_cols
            ax = fig.add_subplot(sub_gs[row_idx, col_idx])
            
            img_path = dataset_root / row["image_path"]
            
            try:
                img = Image.open(img_path).convert("RGB")
                ax.imshow(img, cmap="gray" if img.mode == "L" else None)
            except Exception as e:
                ax.text(0.5, 0.5, f"Error\n{str(e)[:20]}", 
                       ha="center", va="center", transform=ax.transAxes, fontsize=7)
            
            # Get labels
            gt_label = "COVID" if row["ground_truth"] == 1 else "Normal"
            pred_label = "COVID" if row["model_pred"] == 1 else "Normal"
            pred_prob = row["prediction"]
            
            # Create title
            title = f"GT: {gt_label} | Model: {pred_label}\nProb: {pred_prob:.3f}"
            
            ax.set_title(title, fontsize=8, fontweight="bold")
            ax.axis("off")
            
            # Add border
            border_color = "green" if "✓" in category_titles[category] else "red"
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_color(border_color)
                spine.set_linewidth(2)
    
    plt.suptitle("Comprehensive Model Predictions on COVID-19 Dataset\n(Original Model - No Fine-tuning)", 
                fontsize=20, fontweight="bold", y=0.995)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved comprehensive examples to {output_path}")


def plot_roc_curve(labels, probs, output_path: Path):
    """Plot ROC curve."""
    fpr, tpr, thresholds = roc_curve(labels, probs)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(10, 8))
    plt.plot(fpr, tpr, color="darkorange", lw=2, 
             label=f"ROC curve (AUC = {roc_auc:.4f})")
    plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--", label="Random")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate", fontsize=12)
    plt.ylabel("True Positive Rate", fontsize=12)
    plt.title("ROC Curve: Original Model on COVID-19 Data", fontsize=14, fontweight="bold")
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved ROC curve to {output_path}")
    return roc_auc


def plot_confusion_matrix(labels, probs, threshold=0.5, output_path: Path = None):
    """Plot confusion matrix."""
    preds = (probs >= threshold).astype(int)
    cm = confusion_matrix(labels, preds)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", 
                xticklabels=["Normal", "COVID-19"], 
                yticklabels=["Normal", "COVID-19"])
    plt.ylabel("True Label", fontsize=12)
    plt.xlabel("Predicted Label", fontsize=12)
    plt.title(f"Confusion Matrix (Threshold = {threshold:.2f})", fontsize=14, fontweight="bold")
    plt.tight_layout()
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Saved confusion matrix to {output_path}")
    else:
        plt.show()


def main():
    parser = argparse.ArgumentParser(description="Run inference on COVID-19 dataset.")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="outputs/20251126_122837/best_model.pth",
        help="Path to model checkpoint"
    )
    parser.add_argument(
        "--metadata_csv",
        type=str,
        default="data/processed/covid19_metadata.csv",
        help="COVID-19 metadata CSV"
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
        default="visualizations/covid19_inference",
        help="Output directory for visualizations"
    )
    parser.add_argument(
        "--use_val_only",
        action="store_true",
        help="Use only validation set for inference"
    )
    args = parser.parse_args()

    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load model
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    
    model, config = load_model(checkpoint_path, device)

    # Load COVID-19 dataset
    metadata_path = Path(args.metadata_csv)
    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata CSV not found: {metadata_path}")
    
    df = pd.read_csv(metadata_path)
    
    if args.use_val_only:
        df = df[df["split"] == "val"].reset_index(drop=True)
        print(f"Using validation set only: {len(df)} samples")
    else:
        print(f"Using full dataset: {len(df)} samples")
    
    print(f"\nDataset breakdown:")
    print(f"  COVID-19: {len(df[df['label'] == 'covid'])} samples")
    print(f"  Normal: {len(df[df['label'] == 'normal'])} samples")

    # Create dataset and loader
    dataset_root = Path(args.dataset_root)
    test_transforms = valid_transforms(args.image_size)
    
    # Create a copy of df for the dataset (it needs image_path column)
    dataset_df = df.copy()
    
    test_ds = PneumoniaDataset(
        dataset_df,
        dataset_root,
        test_transforms,
        label_column="opacity"
    )
    
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )

    # Run inference
    print(f"\nRunning inference on {len(df)} samples...")
    probs, labels = predict(model, test_loader, device)
    
    # Create results dataframe
    results_df = df.copy()
    results_df["prediction"] = probs
    results_df["true_label"] = labels
    
    # Calculate statistics
    covid_probs = probs[labels == 1.0]
    normal_probs = probs[labels == 0.0]
    
    print(f"\n{'='*60}")
    print("PREDICTION STATISTICS")
    print(f"{'='*60}")
    print(f"\nCOVID-19 cases (n={len(covid_probs)}):")
    print(f"  Mean prediction: {covid_probs.mean():.4f}")
    print(f"  Std prediction: {covid_probs.std():.4f}")
    print(f"  Min prediction: {covid_probs.min():.4f}")
    print(f"  Max prediction: {covid_probs.max():.4f}")
    print(f"  Median prediction: {np.median(covid_probs):.4f}")
    
    print(f"\nNormal cases (n={len(normal_probs)}):")
    print(f"  Mean prediction: {normal_probs.mean():.4f}")
    print(f"  Std prediction: {normal_probs.std():.4f}")
    print(f"  Min prediction: {normal_probs.min():.4f}")
    print(f"  Max prediction: {normal_probs.max():.4f}")
    print(f"  Median prediction: {np.median(normal_probs):.4f}")
    
    # Calculate ROC AUC
    try:
        roc_auc = roc_auc_score(labels, probs)
        print(f"\nROC AUC: {roc_auc:.4f}")
    except ValueError as e:
        print(f"\nCould not calculate ROC AUC: {e}")
        roc_auc = None
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Generate visualizations
    print(f"\nGenerating visualizations...")
    
    # 1. Distribution plot
    plot_predictions_distribution(
        covid_probs, normal_probs,
        output_dir / "prediction_distribution.png"
    )
    
    # 2. ROC curve
    if roc_auc is not None:
        plot_roc_curve(labels, probs, output_dir / "roc_curve.png")
    
    # 3. Confusion matrix
    plot_confusion_matrix(labels, probs, threshold=0.5, 
                         output_path=output_dir / "confusion_matrix.png")
    
    # 4. Sample predictions with agreement/disagreement labels
    plot_sample_predictions(results_df, dataset_root, 
                           output_dir / "sample_predictions.png", 
                           threshold=0.5, n_per_category=6)
    
    # 5. Comprehensive examples organized by category
    plot_comprehensive_examples(results_df, dataset_root,
                               output_dir / "comprehensive_examples.png",
                               threshold=0.5, n_per_category=12)
    
    # Save results
    results_df.to_csv(output_dir / "predictions.csv", index=False)
    print(f"\nSaved predictions to {output_dir / 'predictions.csv'}")
    
    # Save summary statistics
    summary = {
        "model_checkpoint": str(checkpoint_path),
        "model_name": config["model"]["name"],
        "total_samples": len(df),
        "covid_samples": len(covid_probs),
        "normal_samples": len(normal_probs),
        "covid_mean_prediction": float(covid_probs.mean()),
        "covid_std_prediction": float(covid_probs.std()),
        "normal_mean_prediction": float(normal_probs.mean()),
        "normal_std_prediction": float(normal_probs.std()),
        "roc_auc": float(roc_auc) if roc_auc is not None else None,
    }
    
    import json
    with open(output_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    
    print(f"\n{'='*60}")
    print("INFERENCE COMPLETE")
    print(f"{'='*60}")
    print(f"Results saved to: {output_dir}")
    print(f"\nKey findings:")
    print(f"  - Model detects pneumonia in COVID-19 cases with mean probability: {covid_probs.mean():.4f}")
    print(f"  - Normal cases have mean probability: {normal_probs.mean():.4f}")
    if roc_auc:
        print(f"  - ROC AUC: {roc_auc:.4f}")


if __name__ == "__main__":
    main()

