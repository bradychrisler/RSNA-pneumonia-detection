"""
Prepare RSNA Pneumonia Detection Challenge data for training.

This script:
1. Reads DICOM files from the competition dataset
2. Converts DICOM to PNG/JPG for easier handling
3. Processes bounding box annotations
4. Creates train/validation splits
5. Saves processed data in a format ready for training

Usage:
    python scripts/prepare_detection_data.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
from tqdm import tqdm

try:
    import pydicom
except ImportError:
    print("Error: pydicom not installed. Install with: pip install pydicom")
    sys.exit(1)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "detection" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "detection" / "processed"


def read_dicom(dicom_path: Path) -> np.ndarray:
    """Read DICOM file and return as numpy array."""
    try:
        ds = pydicom.dcmread(str(dicom_path))
        img = ds.pixel_array
        
        # Normalize to 0-255
        if img.max() > 255:
            img = ((img - img.min()) / (img.max() - img.min()) * 255).astype(np.uint8)
        else:
            img = img.astype(np.uint8)
        
        # Convert to RGB if grayscale
        if len(img.shape) == 2:
            img = np.stack([img, img, img], axis=-1)
        
        return img
    except Exception as e:
        print(f"Error reading {dicom_path}: {e}")
        return None


def process_annotations(labels_csv: Path) -> Dict[str, List[Dict]]:
    """Process bounding box annotations.
    
    Returns a dictionary mapping patientId to list of bounding boxes.
    Images with Target=0 have empty lists.
    """
    df = pd.read_csv(labels_csv)
    
    # Group by patientId to get all boxes for each image
    annotations = {}
    for patient_id, group in df.groupby("patientId"):
        boxes = []
        # Only include rows with Target == 1 (pneumonia present)
        for _, row in group[group["Target"] == 1].iterrows():
            # Skip if coordinates are NaN (no box)
            if pd.notna(row["x"]) and pd.notna(row["y"]):
                boxes.append({
                    "x": float(row["x"]),
                    "y": float(row["y"]),
                    "width": float(row["width"]),
                    "height": float(row["height"]),
                })
        annotations[patient_id] = boxes
    
    return annotations


def convert_dicom_to_png(
    dicom_dir: Path,
    output_dir: Path,
    annotations: Dict[str, List[Dict]],
    split: str = "train",
    max_images: int = None,
) -> pd.DataFrame:
    """Convert DICOM files to PNG and create metadata."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    dicom_files = list(dicom_dir.glob("*.dcm"))
    if max_images:
        dicom_files = dicom_files[:max_images]
    
    metadata = []
    
    print(f"Converting {len(dicom_files)} DICOM files to PNG...")
    for dicom_path in tqdm(dicom_files):
        patient_id = dicom_path.stem
        
        # Read DICOM
        img_array = read_dicom(dicom_path)
        if img_array is None:
            continue
        
        # Save as PNG
        output_path = output_dir / f"{patient_id}.png"
        Image.fromarray(img_array).save(output_path)
        
        # Get annotations for this patient
        boxes = annotations.get(patient_id, [])
        
        metadata.append({
            "patient_id": patient_id,
            "image_path": str(output_path.relative_to(PROCESSED_DATA_DIR)),
            "dicom_path": str(dicom_path),
            "has_pneumonia": len(boxes) > 0,
            "num_boxes": len(boxes),
            "boxes": json.dumps(boxes),  # Store as JSON string for CSV
            "split": split,
        })
    
    return pd.DataFrame(metadata)


def main():
    parser = argparse.ArgumentParser(description="Prepare RSNA Detection Challenge data.")
    parser.add_argument(
        "--raw_dir",
        type=str,
        default=str(RAW_DATA_DIR),
        help="Directory with raw competition data",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(PROCESSED_DATA_DIR),
        help="Output directory for processed data",
    )
    parser.add_argument(
        "--train_split",
        type=float,
        default=0.8,
        help="Train/validation split ratio",
    )
    parser.add_argument(
        "--max_images",
        type=int,
        default=None,
        help="Maximum number of images to process (for testing)",
    )
    parser.add_argument(
        "--skip_conversion",
        action="store_true",
        help="Skip DICOM to PNG conversion (use existing images)",
    )
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Check for required files
    train_labels_csv = raw_dir / "stage_2_train_labels.csv"
    class_info_csv = raw_dir / "stage_2_detailed_class_info.csv"
    train_images_dir = raw_dir / "stage_2_train_images"
    test_images_dir = raw_dir / "stage_2_test_images"

    if not train_labels_csv.exists():
        print(f"Error: {train_labels_csv} not found")
        print("Please download the competition data first:")
        print("  python scripts/download_detection_data.py")
        return

    print("Processing annotations...")
    annotations = process_annotations(train_labels_csv)
    print(f"Found {len(annotations)} images with pneumonia annotations")
    
    # Also get all patient IDs from labels CSV (including those with Target=0)
    all_labels_df = pd.read_csv(train_labels_csv)
    all_patient_ids = set(all_labels_df["patientId"].unique())
    print(f"Total unique patients in labels: {len(all_patient_ids)}")

    # Process class info
    if class_info_csv.exists():
        class_df = pd.read_csv(class_info_csv)
        print(f"Loaded class info for {len(class_df)} patients")
    else:
        class_df = None
        print("Warning: class info CSV not found, skipping class labels")

    if not args.skip_conversion:
        # Convert train images
        if train_images_dir.exists():
            print("\nProcessing training images...")
            train_output = output_dir / "train_images"
            train_metadata = convert_dicom_to_png(
                train_images_dir,
                train_output,
                annotations,
                split="train",
                max_images=args.max_images,
            )

            # Split into train/val
            if len(train_metadata) > 0:
                train_df, val_df = train_test_split(
                    train_metadata,
                    test_size=1 - args.train_split,
                    random_state=42,
                    stratify=train_metadata["has_pneumonia"] if "has_pneumonia" in train_metadata.columns else None,
                )
                train_df["split"] = "train"
                val_df["split"] = "val"

                # Save metadata
                train_df.to_csv(output_dir / "train_metadata.csv", index=False)
                val_df.to_csv(output_dir / "val_metadata.csv", index=False)
                print(f"\nTrain: {len(train_df)} images")
                print(f"Validation: {len(val_df)} images")
        else:
            print(f"Warning: {train_images_dir} not found")

        # Convert test images
        if test_images_dir.exists():
            print("\nProcessing test images...")
            test_output = output_dir / "test_images"
            test_metadata = convert_dicom_to_png(
                test_images_dir,
                test_output,
                {},
                split="test",
                max_images=args.max_images,
            )
            test_metadata.to_csv(output_dir / "test_metadata.csv", index=False)
            print(f"Test: {len(test_metadata)} images")
        else:
            print(f"Warning: {test_images_dir} not found")

    # Save annotations as JSON for easy access
    with open(output_dir / "annotations.json", "w") as f:
        json.dump(annotations, f, indent=2)

    print(f"\n✓ Data preparation complete!")
    print(f"Processed data saved to: {output_dir}")


if __name__ == "__main__":
    main()

