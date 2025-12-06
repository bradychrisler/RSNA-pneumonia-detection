"""
Prepare COVID-19 dataset metadata CSV for fine-tuning.

This script:
1. Finds COVID-19 and Normal images from the extracted archive
2. Creates a metadata CSV with image paths and labels
3. Splits into train/validation sets
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


def find_covid19_images(dataset_root: Path) -> tuple[list[Path], list[Path]]:
    """Find COVID-19 positive and Normal images."""
    dataset_base = dataset_root / "COVID-19_Radiography_Dataset"
    
    covid_images = []
    normal_images = []
    
    # Find COVID images
    covid_folder = dataset_base / "COVID" / "images"
    if covid_folder.exists():
        covid_images = sorted([p for p in covid_folder.glob("*.png") if p.is_file()])
        print(f"Found {len(covid_images)} COVID-19 positive images")
    
    # Find Normal images
    normal_folder = dataset_base / "Normal" / "images"
    if normal_folder.exists():
        normal_images = sorted([p for p in normal_folder.glob("*.png") if p.is_file()])
        print(f"Found {len(normal_images)} Normal images")
    
    return covid_images, normal_images


def create_metadata(
    covid_images: list[Path],
    normal_images: list[Path],
    dataset_root: Path,
    test_size: float = 0.2,
    random_state: int = 42,
) -> pd.DataFrame:
    """Create metadata DataFrame with image paths and labels."""
    # Create relative paths from dataset_root
    covid_data = [
        {
            "image_path": str(img.relative_to(dataset_root)),
            "opacity": 1.0,  # COVID-19 = positive (pneumonia)
            "label": "covid"
        }
        for img in covid_images
    ]
    
    normal_data = [
        {
            "image_path": str(img.relative_to(dataset_root)),
            "opacity": 0.0,  # Normal = negative (no pneumonia)
            "label": "normal"
        }
        for img in normal_images
    ]
    
    # Combine and shuffle
    all_data = covid_data + normal_data
    df = pd.DataFrame(all_data)
    df = df.sample(frac=1, random_state=random_state).reset_index(drop=True)
    
    # Create train/validation split
    train_df, val_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df["opacity"]  # Stratify by label to maintain class balance
    )
    
    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    train_df["split"] = "train"
    val_df["split"] = "val"
    
    # Combine back for full metadata
    full_df = pd.concat([train_df, val_df], ignore_index=True)
    
    print(f"\nDataset summary:")
    print(f"  Total images: {len(full_df)}")
    print(f"    COVID-19: {len(covid_data)}")
    print(f"    Normal: {len(normal_data)}")
    print(f"  Train: {len(train_df)} (COVID: {train_df['opacity'].sum():.0f}, Normal: {(train_df['opacity'] == 0).sum():.0f})")
    print(f"  Validation: {len(val_df)} (COVID: {val_df['opacity'].sum():.0f}, Normal: {(val_df['opacity'] == 0).sum():.0f})")
    
    return full_df


def main():
    parser = argparse.ArgumentParser(description="Prepare COVID-19 dataset metadata.")
    parser.add_argument(
        "--dataset_root",
        type=str,
        default="data/external/covid19_extracted",
        help="Root directory of extracted COVID-19 dataset"
    )
    parser.add_argument(
        "--output_csv",
        type=str,
        default="data/processed/covid19_metadata.csv",
        help="Output path for metadata CSV"
    )
    parser.add_argument(
        "--test_size",
        type=float,
        default=0.2,
        help="Fraction of data to use for validation"
    )
    args = parser.parse_args()
    
    dataset_root = Path(args.dataset_root)
    if not dataset_root.exists():
        print(f"Error: Dataset root not found: {dataset_root}")
        print("Please ensure the COVID-19 dataset is extracted.")
        return
    
    print(f"Searching for images in: {dataset_root}")
    covid_images, normal_images = find_covid19_images(dataset_root)
    
    if len(covid_images) == 0 and len(normal_images) == 0:
        print("Error: No images found. Check dataset structure.")
        return
    
    if len(covid_images) == 0:
        print("Warning: No COVID-19 images found.")
    if len(normal_images) == 0:
        print("Warning: No Normal images found.")
    
    # Create metadata
    df = create_metadata(covid_images, normal_images, dataset_root, test_size=args.test_size)
    
    # Save metadata
    output_path = Path(args.output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"\n✓ Metadata saved to: {output_path}")


if __name__ == "__main__":
    main()




