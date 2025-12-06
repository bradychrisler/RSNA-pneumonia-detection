"""
Download RSNA Pneumonia Detection Challenge dataset from Kaggle.

Usage:
    python scripts/download_detection_data.py
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "detection" / "raw"


def main():
    """Download competition data from Kaggle."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    
    print("Downloading RSNA Pneumonia Detection Challenge dataset...")
    print(f"Data will be saved to: {DATA_DIR}")
    
    try:
        # Download competition data
        cmd = [
            "kaggle",
            "competitions",
            "download",
            "-c",
            "rsna-pneumonia-detection-challenge",
            "-p",
            str(DATA_DIR),
        ]
        
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        print(result.stdout)
        
        print("\n✓ Download complete!")
        print(f"\nFiles downloaded to: {DATA_DIR}")
        print("\nNext steps:")
        print("1. Extract the zip file")
        print("2. Run: python scripts/prepare_detection_data.py")
        
    except subprocess.CalledProcessError as e:
        print(f"Error downloading data: {e}")
        print(f"Error output: {e.stderr}")
        print("\nMake sure you have:")
        print("1. Kaggle API credentials set up (~/.kaggle/kaggle.json)")
        print("2. Accepted the competition rules on Kaggle")
        print("3. Installed kaggle CLI: pip install kaggle")
        sys.exit(1)
    except FileNotFoundError:
        print("Error: kaggle CLI not found.")
        print("Install it with: pip install kaggle")
        print("Then set up credentials: https://www.kaggle.com/settings/account")
        sys.exit(1)


if __name__ == "__main__":
    main()

