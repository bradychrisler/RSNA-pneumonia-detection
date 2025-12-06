"""
Regenerate visualizations from existing COVID-19 predictions CSV.

This script reads the predictions.csv file and creates enhanced visualizations
showing ground truth, model predictions, and agreement/disagreement.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

plt.rcParams["figure.figsize"] = (12, 8)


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


def main():
    parser = argparse.ArgumentParser(description="Visualize COVID-19 predictions from CSV.")
    parser.add_argument(
        "--predictions_csv",
        type=str,
        default="visualizations/covid19_inference/predictions.csv",
        help="Path to predictions CSV file"
    )
    parser.add_argument(
        "--dataset_root",
        type=str,
        default="data/external/covid19_extracted",
        help="Root directory of COVID-19 dataset"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="visualizations/covid19_inference",
        help="Output directory for visualizations"
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Threshold for binary classification"
    )
    parser.add_argument(
        "--n_per_category",
        type=int,
        default=12,
        help="Number of examples per category"
    )
    args = parser.parse_args()

    # Load predictions
    predictions_path = Path(args.predictions_csv)
    if not predictions_path.exists():
        raise FileNotFoundError(f"Predictions CSV not found: {predictions_path}")
    
    df = pd.read_csv(predictions_path)
    print(f"Loaded {len(df)} predictions from {predictions_path}")
    
    # Ensure required columns exist
    if "true_label" not in df.columns:
        if "opacity" in df.columns:
            df["true_label"] = df["opacity"]
        else:
            raise ValueError("CSV must have 'true_label' or 'opacity' column")
    
    if "prediction" not in df.columns:
        raise ValueError("CSV must have 'prediction' column")
    
    dataset_root = Path(args.dataset_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Generate visualizations
    print("\nGenerating visualizations...")
    
    # 1. Sample predictions
    plot_sample_predictions(
        df, dataset_root,
        output_dir / "sample_predictions_labeled.png",
        threshold=args.threshold,
        n_per_category=args.n_per_category // 2
    )
    
    # 2. Comprehensive examples
    plot_comprehensive_examples(
        df, dataset_root,
        output_dir / "comprehensive_examples.png",
        threshold=args.threshold,
        n_per_category=args.n_per_category
    )
    
    print(f"\nVisualizations saved to {output_dir}")


if __name__ == "__main__":
    main()

