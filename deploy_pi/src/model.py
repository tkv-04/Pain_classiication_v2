"""
MobileNetV2 Pain Classification Model
Lightweight CNN for pain level classification (4 classes).
Designed for training on RTX 4060 and deployment on Raspberry Pi 5.
"""

import torch
import torch.nn as nn
import torchvision.models as models
from typing import Optional


class PainModel(nn.Module):
    """
    MobileNetV2-based pain classification model.
    
    Architecture:
        MobileNetV2 backbone (pretrained on ImageNet)
        → Global Average Pooling
        → Dropout
        → FC(1280 → 512) → ReLU → Dropout
        → FC(512 → num_classes)
    
    Input: (B, 3, 224, 224) RGB images
    Output: (B, num_classes) logits
    """
    
    ARCHITECTURES = {
        "mobilenet_v2": models.mobilenet_v2,
        "mobilenet_v3_small": models.mobilenet_v3_small,
        "mobilenet_v3_large": models.mobilenet_v3_large,
    }
    
    def __init__(
        self,
        num_classes: int = 4,
        architecture: str = "mobilenet_v2",
        pretrained: bool = True,
        dropout: float = 0.3,
        freeze_backbone: bool = False
    ):
        super().__init__()
        
        self.num_classes = num_classes
        self.architecture_name = architecture
        
        # Load backbone
        if architecture not in self.ARCHITECTURES:
            raise ValueError(f"Unknown architecture: {architecture}. Choose from {list(self.ARCHITECTURES.keys())}")
        
        weights = "IMAGENET1K_V1" if pretrained else None
        backbone = self.ARCHITECTURES[architecture](weights=weights)
        
        # Extract feature extractor (remove classifier)
        if architecture == "mobilenet_v2":
            self.features = backbone.features
            self.pool = nn.AdaptiveAvgPool2d(1)
            feature_dim = 1280
        elif architecture in ("mobilenet_v3_small", "mobilenet_v3_large"):
            self.features = backbone.features
            self.pool = nn.AdaptiveAvgPool2d(1)
            feature_dim = backbone.classifier[0].in_features
        
        # Freeze backbone if specified
        if freeze_backbone:
            for param in self.features.parameters():
                param.requires_grad = False
        
        # Custom classifier head
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(feature_dim, 512),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(512),
            nn.Dropout(p=dropout * 0.5),
            nn.Linear(512, num_classes)
        )
        
        # Initialize classifier weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize classifier head weights."""
        for m in self.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: (B, 3, 224, 224) input images
            
        Returns:
            (B, num_classes) logits
        """
        x = self.features(x)
        x = self.pool(x)
        x = x.flatten(1)
        x = self.classifier(x)
        return x
    
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Get softmax probabilities."""
        logits = self.forward(x)
        return torch.softmax(logits, dim=1)
    
    def get_trainable_params(self) -> int:
        """Count trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def get_total_params(self) -> int:
        """Count total parameters."""
        return sum(p.numel() for p in self.parameters())
    
    def unfreeze_backbone(self, from_layer: Optional[int] = None):
        """
        Unfreeze backbone layers for fine-tuning.
        
        Args:
            from_layer: Unfreeze layers from this index onwards.
                       None = unfreeze all.
        """
        if from_layer is None:
            for param in self.features.parameters():
                param.requires_grad = True
        else:
            for i, layer in enumerate(self.features):
                if i >= from_layer:
                    for param in layer.parameters():
                        param.requires_grad = True


def create_model(
    num_classes: int = 4,
    architecture: str = "mobilenet_v2",
    pretrained: bool = True,
    dropout: float = 0.3,
    freeze_backbone: bool = False
) -> PainModel:
    """Factory function to create a pain classification model."""
    model = PainModel(
        num_classes=num_classes,
        architecture=architecture,
        pretrained=pretrained,
        dropout=dropout,
        freeze_backbone=freeze_backbone
    )
    print(f"Created {architecture} model:")
    print(f"  Total params: {model.get_total_params():,}")
    print(f"  Trainable params: {model.get_trainable_params():,}")
    print(f"  Classes: {num_classes}")
    return model


# Quick test
if __name__ == "__main__":
    model = create_model(num_classes=4, architecture="mobilenet_v2", pretrained=True)
    
    # Test forward pass
    dummy_input = torch.randn(2, 3, 224, 224)
    output = model(dummy_input)
    print(f"\nInput shape: {dummy_input.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Predictions: {model.predict(dummy_input)}")
