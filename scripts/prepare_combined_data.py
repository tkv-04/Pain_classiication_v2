"""
Combined Dataset Preparation Script
Merges IFEPI and Kaggle datasets into unified train/val/test splits.

Usage:
    python scripts/prepare_combined_data.py
"""

import os
import sys
import shutil
import random
import json
from pathlib import Path
from collections import Counter

# Seed for reproducibility
SEED = 42
random.seed(SEED)

# Configuration
RAW_DIR = Path("data/raw")
OUTPUT_DIR = Path("data/processed")
VAL_SPLIT = 0.15
TEST_SPLIT = 0.10

LABEL_NAMES = {0: "No Pain", 1: "Mild Pain", 2: "Moderate Pain", 3: "Severe Pain"}
LABEL_FOLDERS = {0: "0_no_pain", 1: "1_mild", 2: "2_moderate", 3: "3_severe"}


def collect_ifepi(data_dir: Path) -> dict:
    """Collect images from IFEPI dataset."""
    print("\n=== IFEPI Dataset ===")
    
    ifepi_dir = data_dir / "ifepi"
    if not ifepi_dir.exists():
        print("  IFEPI directory not found, skipping.")
        return {0: [], 1: [], 2: [], 3: []}
    
    # IFEPI label mapping
    folder_map = {
        "No_Pain": 0, "No Pain": 0, "no_pain": 0,
        "Mild": 1, "mild": 1,
        "Moderate": 2, "moderate": 2,
        "Severe": 3, "severe": 3,
    }
    
    images = {0: [], 1: [], 2: [], 3: []}
    
    for class_dir in sorted(ifepi_dir.iterdir()):
        if not class_dir.is_dir():
            continue
        
        label = folder_map.get(class_dir.name)
        if label is None:
            continue
        
        files = [f for f in class_dir.iterdir() 
                 if f.suffix.lower() in ('.jpg', '.jpeg', '.png', '.bmp', '.webp')]
        images[label].extend(files)
        print(f"  {class_dir.name} → {LABEL_NAMES[label]}: {len(files)} images")
    
    return images


def collect_kaggle(data_dir: Path) -> dict:
    """Collect images from Kaggle Pain Detection dataset."""
    print("\n=== Kaggle Pain Detection Dataset ===")
    
    kaggle_dir = data_dir / "kaggle_pain" / "Pictures"
    if not kaggle_dir.exists():
        # Try alternative paths
        kaggle_dir = data_dir / "kaggle_pain"
        if not kaggle_dir.exists():
            print("  Kaggle directory not found, skipping.")
            return {0: [], 1: [], 2: [], 3: []}
    
    # Kaggle label mapping:
    # Neutral → No Pain
    # Laser Pain → Mild (controlled heat/laser stimulus)
    # Algometer Pain → Moderate (pressure pain)
    # Posed Pain → Severe (exaggerated pain expression)
    kaggle_map = {
        "Neutral": 0,
        "Laser Pain": 1,
        "Algometer Pain": 2,
        "Posed Pain": 3,
    }
    
    images = {0: [], 1: [], 2: [], 3: []}
    
    # Process both Original and Modified folders
    for variant in ["Original", "Modified"]:
        variant_dir = kaggle_dir / variant
        if not variant_dir.exists():
            continue
        
        print(f"\n  [{variant}]")
        
        # Iterate through subject folders (S001, S002, ...)
        for subject_dir in sorted(variant_dir.iterdir()):
            if not subject_dir.is_dir():
                continue
            
            for class_dir in subject_dir.iterdir():
                if not class_dir.is_dir():
                    continue
                
                label = kaggle_map.get(class_dir.name)
                if label is None:
                    # Try partial matching
                    for key, val in kaggle_map.items():
                        if key.lower() in class_dir.name.lower():
                            label = val
                            break
                
                if label is None:
                    continue
                
                files = [f for f in class_dir.iterdir() 
                         if f.suffix.lower() in ('.jpg', '.jpeg', '.png', '.bmp', '.webp')]
                images[label].extend(files)
        
        for label in sorted(images.keys()):
            count = len([f for f in images[label]])
            if count > 0:
                print(f"  {LABEL_NAMES[label]}: {count} images (cumulative)")
    
    return images


def balance_classes(images: dict, max_per_class: int = None) -> dict:
    """Optionally cap each class to avoid extreme imbalance."""
    if max_per_class is None:
        return images
    
    balanced = {}
    for label, files in images.items():
        if len(files) > max_per_class:
            random.shuffle(files)
            balanced[label] = files[:max_per_class]
            print(f"  Capped {LABEL_NAMES[label]}: {len(files)} → {max_per_class}")
        else:
            balanced[label] = files
    
    return balanced


def split_and_copy(images: dict, output_dir: Path):
    """Split images into train/val/test and copy to output directory."""
    print("\n=== Splitting & Copying ===")
    
    # Clear output directory
    if output_dir.exists():
        shutil.rmtree(output_dir)
    
    # Create directories
    for split in ["train", "val", "test"]:
        for label_folder in LABEL_FOLDERS.values():
            (output_dir / split / label_folder).mkdir(parents=True, exist_ok=True)
    
    total_copied = 0
    split_counts = {"train": Counter(), "val": Counter(), "test": Counter()}
    
    for label, files in images.items():
        random.shuffle(files)
        n = len(files)
        n_test = int(n * TEST_SPLIT)
        n_val = int(n * VAL_SPLIT)
        
        splits = {
            "test": files[:n_test],
            "val": files[n_test:n_test + n_val],
            "train": files[n_test + n_val:]
        }
        
        for split_name, split_files in splits.items():
            for i, src_path in enumerate(split_files):
                dst_name = f"img_{total_copied:06d}{src_path.suffix}"
                dst_path = output_dir / split_name / LABEL_FOLDERS[label] / dst_name
                shutil.copy2(str(src_path), str(dst_path))
                total_copied += 1
                split_counts[split_name][label] += 1
    
    # Print summary
    print(f"\n{'='*60}")
    print(f"Dataset Summary")
    print(f"{'='*60}")
    print(f"{'Class':<20} {'Train':>8} {'Val':>8} {'Test':>8} {'Total':>8}")
    print(f"{'-'*60}")
    for label in sorted(LABEL_NAMES.keys()):
        train_c = split_counts["train"][label]
        val_c = split_counts["val"][label]
        test_c = split_counts["test"][label]
        total_c = train_c + val_c + test_c
        print(f"{LABEL_NAMES[label]:<20} {train_c:>8} {val_c:>8} {test_c:>8} {total_c:>8}")
    
    grand_train = sum(split_counts["train"].values())
    grand_val = sum(split_counts["val"].values())
    grand_test = sum(split_counts["test"].values())
    print(f"{'-'*60}")
    print(f"{'TOTAL':<20} {grand_train:>8} {grand_val:>8} {grand_test:>8} {total_copied:>8}")
    
    # Save metadata
    metadata = {
        "total_images": total_copied,
        "classes": LABEL_NAMES,
        "splits": {
            "train": dict(split_counts["train"]),
            "val": dict(split_counts["val"]),
            "test": dict(split_counts["test"]),
        },
        "sources": ["IFEPI (Zenodo)", "Kaggle Pain Detection"],
        "seed": SEED,
    }
    with open(output_dir / "metadata.json", 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"\nSaved to: {output_dir}")
    print(f"Metadata: {output_dir / 'metadata.json'}")


def main():
    print("=" * 60)
    print("Combined Pain Dataset Preparation")
    print("=" * 60)
    
    # Collect from both sources
    ifepi_images = collect_ifepi(RAW_DIR)
    kaggle_images = collect_kaggle(RAW_DIR)
    
    # Merge
    print("\n=== Merging Datasets ===")
    combined = {0: [], 1: [], 2: [], 3: []}
    for label in combined:
        combined[label] = ifepi_images[label] + kaggle_images[label]
        print(f"  {LABEL_NAMES[label]}: {len(ifepi_images[label])} + {len(kaggle_images[label])} = {len(combined[label])}")
    
    total = sum(len(v) for v in combined.values())
    print(f"\n  TOTAL: {total} images")
    
    # Balance (cap the largest class if imbalance > 3x)
    max_count = max(len(v) for v in combined.values())
    min_count = min(len(v) for v in combined.values())
    
    if max_count > min_count * 3:
        print(f"\n  ⚠️  Class imbalance detected ({min_count} vs {max_count})")
        cap = min_count * 3
        print(f"  Capping classes to max {cap} images each")
        combined = balance_classes(combined, max_per_class=cap)
    
    # Split and copy
    split_and_copy(combined, OUTPUT_DIR)
    
    print("\n✅ Dataset preparation complete!")
    print("Next: python training/train.py")


if __name__ == "__main__":
    main()
