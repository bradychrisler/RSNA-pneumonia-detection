"""
Complete pipeline to fine-tune model on COVID-19 data and generate ROC curves.

This script runs:
1. Prepare COVID-19 dataset metadata
2. Fine-tune the model
3. Compare ROC curves

Usage:
    python scripts/run_finetuning_pipeline.py --checkpoint outputs/20251126_122837/best_model.pth
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def run_command(cmd: list[str], description: str) -> bool:
    """Run a command and return success status."""
    print(f"\n{'='*60}")
    print(f"{description}")
    print(f"{'='*60}")
    print(f"Running: {' '.join(cmd)}")
    
    result = subprocess.run(cmd, capture_output=False)
    if result.returncode != 0:
        print(f"Error: {description} failed with return code {result.returncode}")
        return False
    return True


def main():
    parser = argparse.ArgumentParser(description="Run complete fine-tuning pipeline.")
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to pre-trained model checkpoint"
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
        help="Learning rate for fine-tuning"
    )
    parser.add_argument(
        "--skip_prepare",
        action="store_true",
        help="Skip dataset preparation (use existing metadata)"
    )
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        print(f"Error: Checkpoint not found: {checkpoint_path}")
        return 1

    # Step 1: Prepare dataset
    if not args.skip_prepare:
        cmd = [
            sys.executable,
            "scripts/prepare_covid19_dataset.py",
            "--dataset_root", args.dataset_root,
            "--output_csv", "data/processed/covid19_metadata.csv",
        ]
        if not run_command(cmd, "Step 1: Preparing COVID-19 dataset metadata"):
            return 1
    else:
        print("\nSkipping dataset preparation (using existing metadata)")

    # Step 2: Fine-tune model
    cmd = [
        sys.executable,
        "scripts/finetune_covid19.py",
        "--checkpoint", args.checkpoint,
        "--metadata_csv", "data/processed/covid19_metadata.csv",
        "--dataset_root", args.dataset_root,
        "--epochs", str(args.epochs),
        "--lr", str(args.lr),
    ]
    if not run_command(cmd, "Step 2: Fine-tuning model on COVID-19 data"):
        return 1

    # Find the fine-tuned model (most recent in outputs/finetuned_covid19)
    finetuned_dir = Path("outputs/finetuned_covid19")
    if not finetuned_dir.exists():
        print("Error: Fine-tuned model directory not found")
        return 1

    finetuned_runs = sorted(
        [d for d in finetuned_dir.glob("*/") if (d / "best_model.pth").exists()],
        key=lambda x: x.stat().st_mtime,
        reverse=True
    )

    if not finetuned_runs:
        print("Error: No fine-tuned model found")
        return 1

    finetuned_checkpoint = finetuned_runs[0] / "best_model.pth"
    print(f"\nFound fine-tuned model: {finetuned_checkpoint}")

    # Step 3: Compare ROC curves
    cmd = [
        sys.executable,
        "scripts/compare_roc_curves.py",
        "--original_checkpoint", args.checkpoint,
        "--finetuned_checkpoint", str(finetuned_checkpoint),
        "--metadata_csv", "data/processed/covid19_metadata.csv",
        "--dataset_root", args.dataset_root,
    ]
    if not run_command(cmd, "Step 3: Comparing ROC curves"):
        return 1

    print("\n" + "="*60)
    print("Pipeline complete!")
    print("="*60)
    print(f"Fine-tuned model: {finetuned_checkpoint}")
    print(f"ROC comparison: visualizations/roc_comparison_original_vs_finetuned.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
