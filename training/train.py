"""
Training Script for Pain Classification Model
Trains MobileNetV2 on combined pain datasets with CUDA support.

Usage:
    python training/train.py
    python training/train.py --epochs 100 --lr 0.0005 --arch mobilenet_v3_small
"""

import os
import sys
import time
import json
import argparse
from pathlib import Path
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau, StepLR
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from sklearn.metrics import (
    classification_report, confusion_matrix, 
    f1_score, accuracy_score
)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import yaml

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.model import create_model
from training.dataset import create_dataloaders, PAIN_LABELS


def parse_args():
    parser = argparse.ArgumentParser(description="Train Pain Classification Model")
    
    # Data
    parser.add_argument("--data-dir", default="data/processed", help="Processed data directory")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--num-workers", type=int, default=4)
    
    # Model
    parser.add_argument("--arch", default="mobilenet_v2", 
                       choices=["mobilenet_v2", "mobilenet_v3_small", "mobilenet_v3_large"])
    parser.add_argument("--pretrained", action="store_true", default=True)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--freeze-backbone", action="store_true", default=False)
    
    # Training
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--scheduler", default="cosine", choices=["cosine", "step", "plateau"])
    parser.add_argument("--patience", type=int, default=10, help="Early stopping patience")
    parser.add_argument("--use-class-weights", action="store_true", default=True)
    
    # Fine-tuning
    parser.add_argument("--unfreeze-epoch", type=int, default=5,
                       help="Epoch at which to unfreeze backbone (if frozen)")
    
    # Output
    parser.add_argument("--output-dir", default="models/saved")
    parser.add_argument("--experiment-name", default=None)
    parser.add_argument("--config", default="config.yaml")
    
    return parser.parse_args()


class EarlyStopping:
    """Early stopping to prevent overfitting."""
    
    def __init__(self, patience: int = 10, delta: float = 0.001):
        self.patience = patience
        self.delta = delta
        self.counter = 0
        self.best_score = None
        self.should_stop = False
    
    def __call__(self, val_metric: float) -> bool:
        if self.best_score is None:
            self.best_score = val_metric
        elif val_metric < self.best_score + self.delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        else:
            self.best_score = val_metric
            self.counter = 0
        return self.should_stop


def train_one_epoch(model, loader, criterion, optimizer, device, desc="Train"):
    """Train for one epoch."""
    model.train()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    
    pbar = tqdm(loader, desc=desc, leave=False)
    for images, labels in pbar:
        images = images.to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        running_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        
        pbar.set_postfix(loss=f"{loss.item():.4f}")
    
    epoch_loss = running_loss / len(loader.dataset)
    epoch_acc = accuracy_score(all_labels, all_preds)
    epoch_f1 = f1_score(all_labels, all_preds, average='weighted')
    
    return epoch_loss, epoch_acc, epoch_f1


@torch.no_grad()
def evaluate(model, loader, criterion, device, desc="Val"):
    """Evaluate on validation/test set."""
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    all_probs = []
    
    for images, labels in tqdm(loader, desc=desc, leave=False):
        images = images.to(device)
        labels = labels.to(device)
        
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        running_loss += loss.item() * images.size(0)
        probs = torch.softmax(outputs, dim=1)
        _, preds = torch.max(outputs, 1)
        
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())
    
    epoch_loss = running_loss / len(loader.dataset)
    epoch_acc = accuracy_score(all_labels, all_preds)
    epoch_f1 = f1_score(all_labels, all_preds, average='weighted')
    
    return epoch_loss, epoch_acc, epoch_f1, all_preds, all_labels, all_probs


def save_confusion_matrix(y_true, y_pred, save_path, class_names=None):
    """Save confusion matrix plot."""
    if class_names is None:
        class_names = list(PAIN_LABELS.values())
    
    cm = confusion_matrix(y_true, y_pred)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    ax.set_title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def save_training_curves(history, save_path):
    """Save training curves plot."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Loss
    axes[0].plot(history['train_loss'], label='Train', color='#2563eb')
    axes[0].plot(history['val_loss'], label='Val', color='#ef4444')
    axes[0].set_title('Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Accuracy
    axes[1].plot(history['train_acc'], label='Train', color='#2563eb')
    axes[1].plot(history['val_acc'], label='Val', color='#ef4444')
    axes[1].set_title('Accuracy')
    axes[1].set_xlabel('Epoch')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    # F1 Score
    axes[2].plot(history['train_f1'], label='Train', color='#2563eb')
    axes[2].plot(history['val_f1'], label='Val', color='#ef4444')
    axes[2].set_title('Weighted F1 Score')
    axes[2].set_xlabel('Epoch')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def main():
    args = parse_args()
    
    # === Setup ===
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}")
    print(f"Pain Classification Training")
    print(f"{'='*60}")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    # Experiment directory
    exp_name = args.experiment_name or f"exp_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    exp_dir = Path(args.output_dir) / exp_name
    exp_dir.mkdir(parents=True, exist_ok=True)
    
    # TensorBoard
    writer = SummaryWriter(log_dir=str(exp_dir / "tensorboard"))
    
    # === Data ===
    print(f"\nLoading data from: {args.data_dir}")
    loaders = create_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        image_size=args.image_size,
        num_workers=args.num_workers,
        use_weighted_sampler=True
    )
    
    if "train" not in loaders:
        print("ERROR: Training data not found!")
        return
    
    # === Model ===
    model = create_model(
        num_classes=4,
        architecture=args.arch,
        pretrained=args.pretrained,
        dropout=args.dropout,
        freeze_backbone=args.freeze_backbone
    )
    model = model.to(device)
    
    # === Loss & Optimizer ===
    if args.use_class_weights:
        class_weights = loaders["train"].dataset.get_class_weights().to(device)
        print(f"\nClass weights: {class_weights.cpu().numpy()}")
        criterion = nn.CrossEntropyLoss(weight=class_weights)
    else:
        criterion = nn.CrossEntropyLoss()
    
    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )
    
    # Scheduler
    if args.scheduler == "cosine":
        scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    elif args.scheduler == "step":
        scheduler = StepLR(optimizer, step_size=15, gamma=0.1)
    elif args.scheduler == "plateau":
        scheduler = ReduceLROnPlateau(optimizer, mode='max', patience=5, factor=0.5)
    
    early_stopping = EarlyStopping(patience=args.patience)
    
    # === Training Loop ===
    history = {
        'train_loss': [], 'train_acc': [], 'train_f1': [],
        'val_loss': [], 'val_acc': [], 'val_f1': [],
        'lr': []
    }
    
    best_val_f1 = 0.0
    best_epoch = 0
    
    print(f"\nStarting training for {args.epochs} epochs...")
    print(f"Experiment: {exp_name}")
    print(f"-" * 60)
    
    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()
        
        # Unfreeze backbone at specified epoch
        if args.freeze_backbone and epoch == args.unfreeze_epoch:
            print(f"\n>>> Unfreezing backbone at epoch {epoch}")
            model.unfreeze_backbone()
            # Lower learning rate for fine-tuning
            for param_group in optimizer.param_groups:
                param_group['lr'] = args.lr * 0.1
        
        # Train
        train_loss, train_acc, train_f1 = train_one_epoch(
            model, loaders["train"], criterion, optimizer, device,
            desc=f"Epoch {epoch}/{args.epochs} [Train]"
        )
        
        # Validate
        val_loss, val_acc, val_f1 = 0.0, 0.0, 0.0
        if "val" in loaders:
            val_loss, val_acc, val_f1, _, _, _ = evaluate(
                model, loaders["val"], criterion, device,
                desc=f"Epoch {epoch}/{args.epochs} [Val]"
            )
        
        # Learning rate
        current_lr = optimizer.param_groups[0]['lr']
        if args.scheduler == "plateau":
            scheduler.step(val_f1)
        else:
            scheduler.step()
        
        # Record history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['train_f1'].append(train_f1)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['val_f1'].append(val_f1)
        history['lr'].append(current_lr)
        
        # TensorBoard
        writer.add_scalars('Loss', {'train': train_loss, 'val': val_loss}, epoch)
        writer.add_scalars('Accuracy', {'train': train_acc, 'val': val_acc}, epoch)
        writer.add_scalars('F1', {'train': train_f1, 'val': val_f1}, epoch)
        writer.add_scalar('LR', current_lr, epoch)
        
        epoch_time = time.time() - epoch_start
        
        # Print epoch summary
        print(f"Epoch {epoch:3d}/{args.epochs} | "
              f"Loss: {train_loss:.4f}/{val_loss:.4f} | "
              f"Acc: {train_acc:.3f}/{val_acc:.3f} | "
              f"F1: {train_f1:.3f}/{val_f1:.3f} | "
              f"LR: {current_lr:.6f} | "
              f"Time: {epoch_time:.1f}s")
        
        # Save best model
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_f1': val_f1,
                'val_acc': val_acc,
                'args': vars(args)
            }, exp_dir / "best_model.pth")
            print(f"  ★ New best model (F1: {val_f1:.4f})")
        
        # Early stopping
        if early_stopping(val_f1):
            print(f"\nEarly stopping at epoch {epoch} (no improvement for {args.patience} epochs)")
            break
    
    # === Final Evaluation ===
    print(f"\n{'='*60}")
    print(f"Training Complete!")
    print(f"Best epoch: {best_epoch} (Val F1: {best_val_f1:.4f})")
    print(f"{'='*60}")
    
    # Load best model
    checkpoint = torch.load(exp_dir / "best_model.pth", map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Test evaluation
    if "test" in loaders:
        print("\nTest Set Results:")
        _, test_acc, test_f1, test_preds, test_labels, _ = evaluate(
            model, loaders["test"], criterion, device, desc="Testing"
        )
        
        print(f"  Accuracy: {test_acc:.4f}")
        print(f"  Weighted F1: {test_f1:.4f}")
        print(f"\nClassification Report:")
        print(classification_report(
            test_labels, test_preds, 
            target_names=list(PAIN_LABELS.values())
        ))
        
        # Save confusion matrix
        save_confusion_matrix(
            test_labels, test_preds,
            exp_dir / "confusion_matrix.png"
        )
    
    # Save training curves
    save_training_curves(history, exp_dir / "training_curves.png")
    
    # Save final model for export
    torch.save(model.state_dict(), exp_dir / "final_model.pth")
    
    # Save JIT traced model
    model.eval()
    dummy = torch.randn(1, 3, args.image_size, args.image_size).to(device)
    traced = torch.jit.trace(model, dummy)
    traced.save(str(exp_dir / "pain_model_traced.pt"))
    
    # Save training summary
    summary = {
        "experiment": exp_name,
        "architecture": args.arch,
        "best_epoch": best_epoch,
        "best_val_f1": best_val_f1,
        "total_epochs": epoch,
        "args": vars(args),
        "device": str(device),
    }
    with open(exp_dir / "training_summary.json", 'w') as f:
        json.dump(summary, f, indent=2)
    
    writer.close()
    print(f"\nAll artifacts saved to: {exp_dir}")
    print("Next step: Run `python training/export.py` to export to TFLite/ONNX")


if __name__ == "__main__":
    main()
