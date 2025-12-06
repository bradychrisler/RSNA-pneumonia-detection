"""
Generate heatmaps for COVID-19 X-rays using the fine-tuned model.

This script:
1. Loads the fine-tuned model
2. Processes multiple COVID-19 positive and Normal X-rays
3. Generates heatmap visualizations
4. Saves to visualizations/finetuned_model/
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
import torch
from PIL import Image

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import importlib.util
spec = importlib.util.spec_from_file_location("predict_full_xray", PROJECT_ROOT / "scripts" / "predict_full_xray.py")
predict_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(predict_module)
tile_image = predict_module.tile_image
predict_tiles = predict_module.predict_tiles
create_heatmap = predict_module.create_heatmap

from train import build_model

plt.rcParams["figure.figsize"] = (16, 12)


def load_and_process_image(image_path: Path) -> np.ndarray:
    """Load and preprocess an image."""
    image = Image.open(image_path)
    if image.mode != 'RGB' and image.mode != 'L':
        image = image.convert('RGB')
    
    image_array = np.array(image)
    if len(image_array.shape) == 3 and image_array.shape[2] == 3:
        # Convert RGB to grayscale for medical images
        image_array = image_array.mean(axis=2).astype(np.uint8)
    
    return image_array


def visualize_single_heatmap(
    image: np.ndarray,
    heatmap: np.ndarray,
    stats: dict,
    title: str,
    ax: plt.Axes,
    show_colorbar: bool = True
):
    """Visualize a single heatmap on a subplot with legend."""
    # Show original image with heatmap overlay
    ax.imshow(image, cmap='gray', alpha=0.7)
    
    # Create custom colormap: white (low) -> yellow -> orange -> red (high)
    from matplotlib.colors import LinearSegmentedColormap
    colors = ['white', 'yellow', 'orange', 'red', 'darkred']
    n_bins = 256
    cmap = LinearSegmentedColormap.from_list('pneumonia', colors, N=n_bins)
    
    overlay = ax.imshow(heatmap, cmap=cmap, alpha=0.5, vmin=0, vmax=1, interpolation='bilinear')
    
    # Add colorbar/legend
    if show_colorbar:
        cbar = plt.colorbar(overlay, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label('Pneumonia Probability', rotation=270, labelpad=15, fontsize=10, fontweight='bold')
        cbar.ax.tick_params(labelsize=9)
        # Add text annotations on colorbar
        cbar.ax.text(1.5, 0.0, '0.0\n(No pneumonia)', ha='left', va='bottom', fontsize=8)
        cbar.ax.text(1.5, 1.0, '1.0\n(High pneumonia)', ha='left', va='top', fontsize=8)
    
    # Enhanced title with more stats
    title_text = f"{title}\nMax: {stats['max_prob']:.3f} | Mean: {stats['mean_prob']:.3f} | Min: {stats['min_prob']:.3f}"
    ax.set_title(title_text, fontsize=10, fontweight='bold', pad=10)
    ax.axis('off')
    return overlay


def generate_heatmap_for_image(
    image_path: Path,
    model: torch.nn.Module,
    device: torch.device,
    tile_size: int = 64,
    stride: int = 32,
    batch_size: int = 32
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Generate heatmap for a single image."""
    # Load image
    image_array = load_and_process_image(image_path)
    
    # Tile the image
    tiles, positions = tile_image(image_array, tile_size=tile_size, stride=stride)
    
    # Run inference
    predictions = predict_tiles(model, tiles, device, batch_size=batch_size, image_size=224)
    
    # Create heatmap
    heatmap, stats = create_heatmap(
        image_array, positions, predictions,
        tile_size=tile_size, stride=stride, method="max"
    )
    
    return image_array, heatmap, stats


def plot_heatmap_grid(
    images_data: list,
    output_path: Path,
    title: str = "Retrained Model Heatmaps"
):
    """Create a grid of heatmap visualizations with legends."""
    n_images = len(images_data)
    n_cols = min(3, n_images)
    n_rows = (n_images + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(7*n_cols, 6.5*n_rows))
    if n_images == 1:
        axes = [axes]
    elif n_rows == 1:
        axes = axes if isinstance(axes, np.ndarray) else [axes]
    else:
        axes = axes.flatten()
    
    for idx, (image, heatmap, stats, img_title) in enumerate(images_data):
        if idx < len(axes):
            # Show colorbar on every subplot for clarity
            overlay = visualize_single_heatmap(image, heatmap, stats, img_title, axes[idx], show_colorbar=True)
    
    # Hide unused subplots
    for idx in range(n_images, len(axes)):
        axes[idx].axis('off')
    
    # Add comprehensive legend/explanation box
    legend_text = (
        'Heatmap Color Scale:\n'
        '• White = Low Probability (0.0-0.3) - No/Low pneumonia detected\n'
        '• Yellow = Moderate Probability (0.3-0.6)\n'
        '• Orange/Red = High Probability (0.6-1.0) - Strong pneumonia signal\n'
        'The overlay shows where the model detects pneumonia. Redder colors = higher confidence.'
    )
    fig.text(0.5, 0.01, legend_text, ha='center', fontsize=9, 
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8), wrap=True)
    
    plt.suptitle(title, fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0.05, 1, 0.98])
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved heatmap grid to {output_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Generate heatmaps using fine-tuned model.")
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
        "--num_samples",
        type=int,
        default=5,
        help="Number of samples per class (default: 5)"
    )
    parser.add_argument(
        "--tile_size",
        type=int,
        default=64,
        help="Tile size for tiling (default: 64)"
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=32,
        help="Stride for sliding window (default: 32)"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=32,
        help="Batch size for inference (default: 32)"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="visualizations/finetuned_model",
        help="Output directory for visualizations"
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {output_dir}")

    # Load fine-tuned model
    print(f"\nLoading fine-tuned model from {args.finetuned_checkpoint}...")
    checkpoint_path = Path(args.finetuned_checkpoint)
    if not checkpoint_path.exists():
        print(f"Error: Checkpoint not found: {checkpoint_path}")
        return

    checkpoint = torch.load(checkpoint_path, map_location=device)
    config = checkpoint["config"]
    model = build_model(config)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()
    print(f"Model loaded: {config['model']['name']}")

    # Load COVID-19 dataset
    metadata_path = Path(args.metadata_csv)
    if not metadata_path.exists():
        print(f"Error: Metadata CSV not found: {metadata_path}")
        return

    df = pd.read_csv(metadata_path)
    dataset_root = Path(args.dataset_root)

    # Get samples for each class
    covid_df = df[(df["split"] == "val") & (df["opacity"] == 1.0)].head(args.num_samples)
    normal_df = df[(df["split"] == "val") & (df["opacity"] == 0.0)].head(args.num_samples)

    print(f"\nProcessing {len(covid_df)} COVID-19 positive samples...")
    print(f"Processing {len(normal_df)} Normal samples...")

    # Process COVID-19 positive samples
    covid_images_data = []
    for idx, row in covid_df.iterrows():
        image_path = dataset_root / row["image_path"]
        if not image_path.exists():
            print(f"Warning: Image not found: {image_path}, skipping...")
            continue
        
        print(f"  Processing: {image_path.name}...")
        try:
            image, heatmap, stats = generate_heatmap_for_image(
                image_path, model, device, args.tile_size, args.stride, args.batch_size
            )
            covid_images_data.append((image, heatmap, stats, f"COVID-19: {image_path.name}"))
        except Exception as e:
            print(f"    Error processing {image_path.name}: {e}")
            continue

    # Process Normal samples
    normal_images_data = []
    for idx, row in normal_df.iterrows():
        image_path = dataset_root / row["image_path"]
        if not image_path.exists():
            print(f"Warning: Image not found: {image_path}, skipping...")
            continue
        
        print(f"  Processing: {image_path.name}...")
        try:
            image, heatmap, stats = generate_heatmap_for_image(
                image_path, model, device, args.tile_size, args.stride, args.batch_size
            )
            normal_images_data.append((image, heatmap, stats, f"Normal: {image_path.name}"))
        except Exception as e:
            print(f"    Error processing {image_path.name}: {e}")
            continue

    # Generate visualizations
    print("\nGenerating visualizations...")

    # COVID-19 positive heatmaps
    if covid_images_data:
        plot_heatmap_grid(
            covid_images_data,
            output_dir / "retrained_covid19_positive_heatmaps.png",
            title="Retrained Model: COVID-19 Positive Cases"
        )

    # Normal heatmaps
    if normal_images_data:
        plot_heatmap_grid(
            normal_images_data,
            output_dir / "retrained_normal_heatmaps.png",
            title="Retrained Model: Normal Cases"
        )

    # Combined comparison
    if covid_images_data and normal_images_data:
        # Take first few from each
        combined_data = (
            covid_images_data[:min(3, len(covid_images_data))] +
            normal_images_data[:min(3, len(normal_images_data))]
        )
        plot_heatmap_grid(
            combined_data,
            output_dir / "retrained_comparison_heatmaps.png",
            title="Retrained Model: COVID-19 vs Normal Comparison"
        )

    print(f"\n✓ Heatmap generation complete!")
    print(f"  Visualizations saved to: {output_dir}")
    if covid_images_data:
        print(f"  - retrained_covid19_positive_heatmaps.png ({len(covid_images_data)} samples)")
    if normal_images_data:
        print(f"  - retrained_normal_heatmaps.png ({len(normal_images_data)} samples)")
    if covid_images_data and normal_images_data:
        print(f"  - retrained_comparison_heatmaps.png (comparison)")


if __name__ == "__main__":
    main()

