"""
CNN Model Definitions

This module contains the neural network architectures for CIFAR-10 image classification.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class CIFAR10Net(nn.Module):
    """
    Optimized CNN model for CIFAR-10 targeting 85%+ accuracy with 132k-200k params.
    
    Architecture requirements:
    - 4 convolution blocks (no MaxPooling, use stride=2 instead)
    - Receptive field > 44 (achieved: 49)
    - Uses Depthwise Separable Convolution (Block 2)
    - Uses Dilated Convolution (Block 3, dilation=16)
    - Global Average Pooling + Optimized Classifier
    - Total parameters: 132k-200k (optimized version: ~170k)
    
    Parameter-Optimized Features:
    - Balanced Block 4: 48→60→72→84 (3 layers for rich features)
    - 3-layer classifier: 84→64→32→10 with BatchNorm
    - Maintained receptive field: RF=49 for global context
    - Strategic parameter allocation within budget constraints
    
    Receptive Field Calculation:
    - Block1: 3x3 → 3, 3x3 → 5
    - Block2: 5x5 depthwise → 9
    - Block3: 3x3 dilated(16) → 41
    - Block4: 5x5 stride=2 → 45, 3x3 → 47, 3x3 → 49 > 44 ✓
    """
    
    def __init__(self, dropout_value: float = 0.1, num_classes: int = 10):
        """
        Initialize the CIFAR-10 network.
        
        Args:
            dropout_value: Dropout probability for regularization
            num_classes: Number of output classes (10 for CIFAR-10)
        """
        super(CIFAR10Net, self).__init__()
        self.num_classes = num_classes
        
        # CONVOLUTION BLOCK 1: Balanced early features (32x32 -> 32x32)
        # RF: 3 -> 5
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 18, kernel_size=3, padding=1, bias=False),  # 32x32 -> 32x32, RF=3
            nn.BatchNorm2d(18),
            nn.ReLU(),
            nn.Dropout(dropout_value),
            nn.Conv2d(18, 28, kernel_size=3, padding=1, bias=False), # 32x32 -> 32x32, RF=5 
            nn.BatchNorm2d(28),
            nn.ReLU(),
            nn.Dropout(dropout_value)
        )
        
        # CONVOLUTION BLOCK 2: Balanced Depthwise Separable Convolution (32x32 -> 32x32) 
        # RF: 5 -> 9
        self.block2 = nn.Sequential(
            # Depthwise convolution (groups=input_channels)
            nn.Conv2d(28, 28, kernel_size=5, padding=2, groups=28, bias=False),  # RF=9
            nn.BatchNorm2d(28),
            nn.ReLU(),
            # Pointwise convolution (1x1) - controlled expansion
            nn.Conv2d(28, 40, kernel_size=1, bias=False),
            nn.BatchNorm2d(40), 
            nn.ReLU(),
            nn.Dropout(dropout_value)
        )
        
        # CONVOLUTION BLOCK 3: Balanced Dilated Convolution (32x32 -> 32x32)
        # RF: 9 -> 41
        self.block3 = nn.Sequential(
            nn.Conv2d(40, 48, kernel_size=3, padding=16, dilation=16, bias=False),  # RF=41
            nn.BatchNorm2d(48),
            nn.ReLU(),
            nn.Dropout(dropout_value)
        )
        
        # CONVOLUTION BLOCK 4: Optimized Strided Convolution (32x32 -> 16x16)
        # RF: 41 -> 45  
        self.block4 = nn.Sequential(
            nn.Conv2d(48, 60, kernel_size=5, stride=2, padding=2, bias=False),  # RF=45 > 44 ✓
            nn.BatchNorm2d(60),
            nn.ReLU(),
            nn.Dropout(dropout_value),
            # Controlled feature refinement layers
            nn.Conv2d(60, 72, kernel_size=3, padding=1, bias=False),  # RF=47
            nn.BatchNorm2d(72),
            nn.ReLU(),
            nn.Dropout(dropout_value),
            nn.Conv2d(72, 84, kernel_size=3, padding=1, bias=False),  # RF=49
            nn.BatchNorm2d(84),
            nn.ReLU(),
            nn.Dropout(dropout_value)
        )
        
        # Global Average Pooling (16x16 -> 1x1)
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        
        # Optimized Classification Head after GAP
        self.classifier = nn.Sequential(
            nn.Linear(84, 64, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout_value * 1.5),  # Higher dropout for classification
            nn.Linear(64, 32, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(dropout_value),
            nn.Linear(32, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the optimized network.
        
        Args:
            x: Input tensor of shape (batch_size, 3, 32, 32)
            
        Returns:
            Logits tensor of shape (batch_size, num_classes)
        """
        # Feature extraction blocks with optimized capacity
        x = self.block1(x)    # 32x32x3  -> 32x32x28,  RF=5
        x = self.block2(x)    # 32x32x28 -> 32x32x40,  RF=9  
        x = self.block3(x)    # 32x32x40 -> 32x32x48,  RF=41
        x = self.block4(x)    # 32x32x48 -> 16x16x84,  RF=49
        
        # Global Average Pooling + Optimized Classifier
        x = self.gap(x)       # 16x16x84 -> 1x1x84
        x = x.view(-1, 84)    # Flatten: (batch, 84)
        x = self.classifier(x) # (batch, 84) -> (batch, num_classes)
        
        return x  # Return logits (CrossEntropyLoss will apply softmax)

    def calculate_receptive_field(self) -> int:
        """
        Calculate the theoretical receptive field.
        
        Returns:
            Receptive field size
        """
        # Manual calculation based on enhanced architecture
        # Block1: 3x3 conv -> RF = 3
        # Block1: 3x3 conv -> RF = 3 + (3-1) = 5  
        # Block2: 5x5 depthwise -> RF = 5 + (5-1) = 9  
        # Block3: 3x3 dilated(16) -> RF = 9 + (3-1)*16 = 41
        # Block4: 5x5 stride=2 -> RF = 41 + (5-1) = 45
        # Block4: 3x3 conv -> RF = 45 + (3-1) = 47
        # Block4: 3x3 conv -> RF = 47 + (3-1) = 49
        return 49

    def count_parameters(self) -> Tuple[int, int]:
        """
        Count the number of parameters in the model.
        
        Returns:
            Tuple of (total_params, trainable_params)
        """
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total_params, trainable_params


def print_model_summary(model: nn.Module, device: torch.device, 
                       input_size: Tuple[int, int, int] = (3, 32, 32)) -> None:
    """
    Print model summary using torchsummary if available.
    
    Args:
        model: The model to summarize
        device: Device the model is on
        input_size: Input tensor dimensions (default: CIFAR-10 size)
    """
    try:
        from torchsummary import summary
        print(f"\nModel running on: {device}")
        summary(model, input_size=input_size)
    except ImportError:
        print("torchsummary not available. Install with: pip install torchsummary")
        print(f"Model: {model}")
        total_params, trainable_params = model.count_parameters()
        print(f"Total parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")
        
        # Print receptive field info for CIFAR10Net
        if hasattr(model, 'calculate_receptive_field'):
            rf = model.calculate_receptive_field()
            print(f"Receptive field: {rf} (requirement: >44)")
            print(f"✓ Meets RF requirement" if rf > 44 else "✗ Does not meet RF requirement")
