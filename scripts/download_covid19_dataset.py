"""
Download the COVID-19 Radiography Database from Kaggle.

This script downloads the COVID-19 radiology dataset which contains:
- COVID-19 positive chest X-rays
- Normal chest X-rays
- Other pneumonia cases

Usage:
    python scripts/download_covid19_dataset.py
    python scripts/download_covid19_dataset.py --output data/external/covid19
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

try:
    import kagglehub
except ImportError:
    print("Error: kagglehub is not installed. Please install it with:")
    print("  pip install kagglehub")
    sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description="Download COVID-19 Radiography Database from Kaggle.")
    parser.add_argument(
        "--output",
        type=str,
        default="data/external/covid19",
        help="Output directory for downloaded dataset (default: data/external/covid19)"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="tawsifurrahman/covid19-radiography-database",
        help="Kaggle dataset identifier (default: tawsifurrahman/covid19-radiography-database)"
    )
    args = parser.parse_args()
    
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Downloading dataset: {args.dataset}")
    print(f"Output directory: {output_dir}")
    print("This may take a while depending on your internet connection...")
    
    try:
        # Download the dataset
        path = kagglehub.dataset_download(args.dataset)
        
        print(f"\n✓ Dataset downloaded successfully!")
        print(f"Path to dataset files: {path}")
        
        # Optionally copy or link to output directory
        # For now, just report where it was downloaded
        print(f"\nDataset location: {path}")
        print(f"\nYou can now use this dataset with your model!")
        print(f"\nTo use with your full X-ray prediction script:")
        print(f"  python scripts/predict_full_xray.py --image <path_to_xray> --model outputs/.../best_model.pth")
        
    except Exception as e:
        print(f"\n✗ Error downloading dataset: {e}")
        print("\nMake sure you are authenticated with Kaggle:")
        print("  1. Go to https://www.kaggle.com/settings/account")
        print("  2. Create an API token")
        print("  3. Place kaggle.json at %USERPROFILE%\\.kaggle\\kaggle.json")
        print("\nOr use kagglehub login:")
        print("  kagglehub login")
        sys.exit(1)


if __name__ == "__main__":
    main()






