"""
Dataset Loader for Pain Classification
Handles loading and unifying multiple datasets:
  1. IFEPI (Zenodo) — Infant pain, 4 levels
  2. Kaggle Pain Detection — Adult pain expressions
  
Provides a unified PyTorch Dataset with consistent labels.
"""

import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from pathlib import Path
from typing import Optional, Tuple, Dict, List
from collections import Counter
import json


# === Label mapping ===
PAIN_LABELS = {
    0: "No Pain",
    1: "Mild Pain", 
    2: "Moderate Pain",
    3: "Severe Pain"
}


class PainDataset(Dataset):
    """
    Unified Pain Classification Dataset.
    
    Expected directory structure after preprocessing:
    
    data/processed/
    ├── train/
    │   ├── 0_no_pain/
    │   │   ├── img_0001.jpg
    │   │   └── ...
    │   ├── 1_mild/
    │   ├── 2_moderate/
    │   └── 3_severe/
    ├── val/
    │   └── (same structure)
    └── test/
        └── (same structure)
    """
    
    def __init__(
        self,
        root_dir: str,
        split: str = "train",
        image_size: int = 224,
        transform=None,
        augment: bool = False
    ):
        self.root_dir = Path(root_dir) / split
        self.split = split
        self.image_size = image_size
        self.augment = augment and split == "train"
        
        # Collect all image paths and labels
        self.samples: List[Tuple[str, int]] = []
        self.class_names = sorted([
            d.name for d in self.root_dir.iterdir() 
            if d.is_dir()
        ])
        
        for class_dir in sorted(self.root_dir.iterdir()):
            if not class_dir.is_dir():
                continue
            
            # Extract class index from folder name (e.g., "0_no_pain" → 0)
            try:
                class_idx = int(class_dir.name.split("_")[0])
            except ValueError:
                # Try matching by name
                name_lower = class_dir.name.lower().replace(" ", "_")
                class_mapping = {
                    "no_pain": 0, "nopain": 0, "no": 0, "none": 0,
                    "mild": 1, "mild_pain": 1,
                    "moderate": 2, "moderate_pain": 2,
                    "severe": 3, "severe_pain": 3,
                }
                class_idx = class_mapping.get(name_lower, -1)
                if class_idx == -1:
                    print(f"Warning: Could not determine class for '{class_dir.name}', skipping.")
                    continue
            
            # Collect images
            for img_path in class_dir.iterdir():
                if img_path.suffix.lower() in ('.jpg', '.jpeg', '.png', '.bmp', '.webp'):
                    self.samples.append((str(img_path), class_idx))
        
        # Set up transforms
        if transform is not None:
            self.transform = transform
        else:
            self.transform = self._default_transform()
        
        # Print dataset info
        label_counts = Counter(label for _, label in self.samples)
        print(f"[{split.upper()}] Loaded {len(self.samples)} images:")
        for cls_idx in sorted(label_counts.keys()):
            print(f"  Class {cls_idx} ({PAIN_LABELS.get(cls_idx, '?')}): {label_counts[cls_idx]}")
    
    def _default_transform(self):
        """Default transforms based on split type."""
        if self.augment:
            return transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize((self.image_size + 20, self.image_size + 20)),
                transforms.RandomCrop(self.image_size),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(15),
                transforms.ColorJitter(
                    brightness=0.2, contrast=0.2,
                    saturation=0.1, hue=0.05
                ),
                transforms.RandomAffine(degrees=0, scale=(0.9, 1.1)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                ),
                transforms.RandomErasing(p=0.1)
            ])
        else:
            return transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize((self.image_size, self.image_size)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ])
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]
        
        # Load image
        img = cv2.imread(img_path)
        if img is None:
            # Return a blank image if loading fails
            img = np.zeros((self.image_size, self.image_size, 3), dtype=np.uint8)
        
        # Convert BGR to RGB
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Apply transforms
        img_tensor = self.transform(img)
        
        return img_tensor, label
    
    def get_class_weights(self) -> torch.Tensor:
        """Compute class weights for imbalanced dataset handling."""
        label_counts = Counter(label for _, label in self.samples)
        total = len(self.samples)
        num_classes = max(label_counts.keys()) + 1
        
        weights = torch.zeros(num_classes)
        for cls_idx, count in label_counts.items():
            weights[cls_idx] = total / (num_classes * count)
        
        return weights
    
    def get_sampler(self) -> WeightedRandomSampler:
        """Create a weighted sampler for balanced training."""
        label_counts = Counter(label for _, label in self.samples)
        total = len(self.samples)
        
        sample_weights = []
        for _, label in self.samples:
            weight = total / (len(label_counts) * label_counts[label])
            sample_weights.append(weight)
        
        return WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(self.samples),
            replacement=True
        )


def prepare_datasets(
    raw_data_dir: str = "data/raw",
    processed_dir: str = "data/processed",
    val_split: float = 0.15,
    test_split: float = 0.10,
    seed: int = 42
):
    """
    Prepare and organize raw datasets into train/val/test splits.
    
    Handles:
    - IFEPI dataset (Zenodo): Expected folders: No_Pain, Mild, Moderate, Severe
    - Kaggle Pain Detection: Expected folder structure varies
    
    Creates:
    data/processed/
    ├── train/
    │   ├── 0_no_pain/
    │   ├── 1_mild/
    │   ├── 2_moderate/
    │   └── 3_severe/
    ├── val/
    └── test/
    """
    import shutil
    import random
    
    random.seed(seed)
    np.random.seed(seed)
    
    raw_path = Path(raw_data_dir)
    processed_path = Path(processed_dir)
    
    # Create output directories
    for split in ["train", "val", "test"]:
        for cls in ["0_no_pain", "1_mild", "2_moderate", "3_severe"]:
            (processed_path / split / cls).mkdir(parents=True, exist_ok=True)
    
    # === Label mapping for different dataset sources ===
    folder_to_label = {
        # IFEPI dataset
        "no_pain": 0, "No_Pain": 0, "no pain": 0, "NoPain": 0,
        "mild": 1, "Mild": 1, "mild_pain": 1, "Mild Pain": 1,
        "moderate": 2, "Moderate": 2, "moderate_pain": 2, "Moderate Pain": 2,
        "severe": 3, "Severe": 3, "severe_pain": 3, "Severe Pain": 3,
        # Kaggle variations
        "pain": 3, "Pain": 3,  # Binary 'pain' → severe
        "no_pain_expressions": 0, "pain_expressions": 2,
    }
    
    label_to_folder = {0: "0_no_pain", 1: "1_mild", 2: "2_moderate", 3: "3_severe"}
    
    # Collect all images with labels
    all_images = {0: [], 1: [], 2: [], 3: []}
    
    # Walk through all subdirectories in raw data
    for source_dir in raw_path.iterdir():
        if not source_dir.is_dir():
            continue
        
        print(f"\nProcessing source: {source_dir.name}")
        
        # Check if this directory has class subdirectories
        subdirs = [d for d in source_dir.iterdir() if d.is_dir()]
        
        if subdirs:
            # Has class subdirectories
            for class_dir in subdirs:
                label = folder_to_label.get(class_dir.name)
                if label is None:
                    # Try partial matching
                    for key, val in folder_to_label.items():
                        if key.lower() in class_dir.name.lower():
                            label = val
                            break
                
                if label is None:
                    print(f"  Skipping unknown class folder: {class_dir.name}")
                    continue
                
                images = list(class_dir.glob("*.jpg")) + list(class_dir.glob("*.jpeg")) + \
                         list(class_dir.glob("*.png")) + list(class_dir.glob("*.bmp"))
                all_images[label].extend(images)
                print(f"  {class_dir.name} → Label {label}: {len(images)} images")
        else:
            # Flat directory with images — might be labeled by filename
            images = list(source_dir.glob("*.jpg")) + list(source_dir.glob("*.jpeg")) + \
                     list(source_dir.glob("*.png"))
            print(f"  Found {len(images)} images in flat directory (skipping — need labeled folders)")
    
    # Print total counts
    print("\n" + "=" * 50)
    print("Total images collected:")
    total = 0
    for label, images in all_images.items():
        print(f"  {PAIN_LABELS[label]}: {len(images)}")
        total += len(images)
    print(f"  TOTAL: {total}")
    
    if total == 0:
        print("\nERROR: No images found! Check your data directory structure.")
        return
    
    # Split and copy
    print(f"\nSplitting into train ({1-val_split-test_split:.0%}) / val ({val_split:.0%}) / test ({test_split:.0%})...")
    
    img_counter = 0
    for label, images in all_images.items():
        random.shuffle(images)
        n = len(images)
        n_test = int(n * test_split)
        n_val = int(n * val_split)
        
        splits = {
            "test": images[:n_test],
            "val": images[n_test:n_test + n_val],
            "train": images[n_test + n_val:]
        }
        
        for split_name, split_images in splits.items():
            for img_path in split_images:
                dst = processed_path / split_name / label_to_folder[label] / f"img_{img_counter:06d}{img_path.suffix}"
                shutil.copy2(str(img_path), str(dst))
                img_counter += 1
            print(f"  {PAIN_LABELS[label]} → {split_name}: {len(split_images)}")
    
    print(f"\nDone! Processed {img_counter} images → {processed_path}")
    
    # Save metadata
    metadata = {
        "total_images": img_counter,
        "classes": PAIN_LABELS,
        "splits": {"train_pct": 1 - val_split - test_split, "val_pct": val_split, "test_pct": test_split},
        "seed": seed,
    }
    with open(processed_path / "metadata.json", 'w') as f:
        json.dump(metadata, f, indent=2)


def create_dataloaders(
    data_dir: str = "data/processed",
    batch_size: int = 32,
    image_size: int = 224,
    num_workers: int = 4,
    use_weighted_sampler: bool = True
) -> Dict[str, DataLoader]:
    """Create train/val/test DataLoaders."""
    
    datasets = {}
    loaders = {}
    
    for split in ["train", "val", "test"]:
        split_dir = Path(data_dir) / split
        if not split_dir.exists():
            print(f"Warning: {split} split not found at {split_dir}")
            continue
        
        ds = PainDataset(
            root_dir=data_dir,
            split=split,
            image_size=image_size,
            augment=(split == "train")
        )
        datasets[split] = ds
        
        if split == "train" and use_weighted_sampler:
            sampler = ds.get_sampler()
            loaders[split] = DataLoader(
                ds, batch_size=batch_size, sampler=sampler,
                num_workers=num_workers, pin_memory=True, drop_last=True
            )
        else:
            loaders[split] = DataLoader(
                ds, batch_size=batch_size, shuffle=(split == "train"),
                num_workers=num_workers, pin_memory=True
            )
    
    return loaders


# CLI entry point
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Prepare pain classification dataset")
    parser.add_argument("--raw-dir", default="data/raw", help="Raw data directory")
    parser.add_argument("--processed-dir", default="data/processed", help="Output directory")
    parser.add_argument("--val-split", type=float, default=0.15)
    parser.add_argument("--test-split", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    
    args = parser.parse_args()
    
    prepare_datasets(
        raw_data_dir=args.raw_dir,
        processed_dir=args.processed_dir,
        val_split=args.val_split,
        test_split=args.test_split,
        seed=args.seed
    )
