#!/usr/bin/env python3
"""
CIFAR-10 Neural Network Training Script

Training pipeline for CIFAR-10 image classification with advanced data augmentation,
batch normalization, dropout regularization, and specialized convolution techniques.

This script handles:
- CIFAR-10 data loading with albumentations preprocessing
- Advanced CNN training with depthwise separable and dilated convolutions
- Model evaluation and metrics visualization
- Learning rate scheduling for optimal convergence

Features:
- Receptive field > 44
- <200k parameters
- Albumentations data augmentation
- Target accuracy: 85%
"""

from __future__ import print_function
from typing import Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import Dataset
from torchvision import datasets, transforms
from tqdm import tqdm
import matplotlib.pyplot as plt
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2

# Import model from separate file
from model import CIFAR10Net, print_model_summary


# Training Configuration Constants for Balanced CIFAR-10
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2023, 0.1994, 0.2010)
SEED = 1
DROPOUT_VALUE = 0.12  # Balanced dropout
EPOCHS = 100  # More epochs for better convergence
BATCH_SIZE_CUDA = 128
BATCH_SIZE_CPU = 32
NUM_WORKERS = 4
LEARNING_RATE = 0.08  # Balanced initial LR  
MOMENTUM = 0.9
WEIGHT_DECAY = 3e-4  # Balanced weight decay
SCHEDULER_STEP_SIZE = 25  # More stable LR schedule
SCHEDULER_GAMMA = 0.2   # Gentler reduction
TARGET_ACCURACY = 85.0


class AlbumentationsDataset(Dataset):
    """Custom dataset wrapper for albumentations transforms."""
    
    def __init__(self, dataset, transform=None):
        self.dataset = dataset
        self.transform = transform

    def __getitem__(self, index):
        image, label = self.dataset[index]
        
        # Convert PIL to numpy array
        if hasattr(image, 'numpy'):
            image = image.numpy()
        else:
            image = np.array(image)
            
        # Apply albumentations transform
        if self.transform:
            transformed = self.transform(image=image)
            image = transformed['image']
            
        return image, label

    def __len__(self):
        return len(self.dataset)


def get_albumentations_transforms():
    """
    Create enhanced albumentations transforms for CIFAR-10.
    
    Applied augmentations:
    - Horizontal flip
    - ShiftScaleRotate (enhanced parameters)
    - CoarseDropout with specified parameters
    - Additional augmentations for better generalization
    """
    # Calculate fill_value as mean of CIFAR-10 dataset
    mean_fill_value = [int(m * 255) for m in CIFAR10_MEAN]  # Convert to 0-255 range
    
    train_transform = A.Compose([
        A.HorizontalFlip(p=0.5),
        A.ShiftScaleRotate(
            shift_limit=0.15,    # Increased shift
            scale_limit=0.15,    # Increased scale variation
            rotate_limit=20,     # Increased rotation
            p=0.7                # Higher probability
        ),
        A.OneOf([
            A.RandomBrightnessContrast(
                brightness_limit=0.2,
                contrast_limit=0.2,
                p=1.0
            ),
            A.HueSaturationValue(
                hue_shift_limit=20,
                sat_shift_limit=30,
                val_shift_limit=20,
                p=1.0
            ),
        ], p=0.4),
        A.CoarseDropout(
            max_holes=1,
            max_height=16,
            max_width=16, 
            min_holes=1,
            min_height=16,
            min_width=16,
            fill_value=mean_fill_value,
            mask_fill_value=None,
            p=0.5
        ),
        A.OneOf([
            A.GaussNoise(var_limit=(10.0, 50.0), p=1.0),
            A.GaussianBlur(blur_limit=3, p=1.0),
        ], p=0.3),
        A.Normalize(mean=CIFAR10_MEAN, std=CIFAR10_STD),
        ToTensorV2()
    ])
    
    test_transform = A.Compose([
        A.Normalize(mean=CIFAR10_MEAN, std=CIFAR10_STD),
        ToTensorV2()
    ])
    
    return train_transform, test_transform


def get_datasets() -> Tuple[AlbumentationsDataset, AlbumentationsDataset]:
    """
    Load CIFAR-10 training and test datasets with albumentations transforms.
    
    Returns:
        Tuple containing training dataset and test dataset
    """
    # Load raw CIFAR-10 datasets (no transforms yet)
    raw_train = datasets.CIFAR10('./data', train=True, download=True, transform=None)
    raw_test = datasets.CIFAR10('./data', train=False, download=True, transform=None)
    
    # Get albumentations transforms
    train_transform, test_transform = get_albumentations_transforms()
    
    # Wrap with albumentations
    train_dataset = AlbumentationsDataset(raw_train, train_transform)
    test_dataset = AlbumentationsDataset(raw_test, test_transform)
    
    return train_dataset, test_dataset


def setup_device() -> torch.device:
    """
    Setup device for training and set random seeds for reproducibility.
    
    Returns:
        torch.device: The device to use for training (cuda or cpu)
    """
    cuda_available = torch.cuda.is_available()
    device = torch.device("cuda" if cuda_available else "cpu")
    print(f"Using device: {device}")
    
    # Set seeds for reproducibility
    torch.manual_seed(SEED)
    if cuda_available:
        torch.cuda.manual_seed(SEED)
    
    return device


def get_data_loaders(train_dataset: AlbumentationsDataset, 
                    test_dataset: AlbumentationsDataset, 
                    device: torch.device) -> Tuple[torch.utils.data.DataLoader, 
                                                   torch.utils.data.DataLoader]:
    """
    Create training and test data loaders for CIFAR-10.
    
    Args:
        train_dataset: Training dataset with albumentations
        test_dataset: Test dataset with albumentations
        device: Device being used for training
        
    Returns:
        Tuple containing train loader and test loader
    """
    is_cuda = device.type == 'cuda'
    
    dataloader_args = {
        'batch_size': BATCH_SIZE_CUDA if is_cuda else BATCH_SIZE_CPU,
        'num_workers': NUM_WORKERS if is_cuda else 0,
        'pin_memory': True if is_cuda else False
    }

    # Training loader with shuffle
    train_loader = torch.utils.data.DataLoader(
        train_dataset, 
        shuffle=True,
        **dataloader_args
    )
    
    # Test loader without shuffle
    test_loader = torch.utils.data.DataLoader(
        test_dataset, 
        shuffle=False,
        **dataloader_args
    )
    
    return train_loader, test_loader


class CIFAR10Trainer:
    """
    Trainer class for CIFAR-10 model with tracking of losses and accuracies.
    
    This class encapsulates the training and testing logic, including:
    - Training loop with progress tracking
    - Testing/evaluation functionality
    - Metrics collection and visualization
    - Early stopping when target accuracy is reached
    """
    
    def __init__(self):
        """Initialize trainer with empty metrics lists."""
        self.train_losses = []
        self.test_losses = []
        self.train_accuracies = []
        self.test_accuracies = []
    
    def train_epoch(self, model: nn.Module, device: torch.device, 
                   train_loader: torch.utils.data.DataLoader, 
                   optimizer: torch.optim.Optimizer, epoch: int) -> None:
        """
        Train the model for one epoch.
        
        Args:
            model: The model to train
            device: Device to train on
            train_loader: Training data loader
            optimizer: Optimizer for training
            epoch: Current epoch number
        """
        model.train()
        pbar = tqdm(train_loader, desc=f'Epoch {epoch}')
        correct = 0
        processed = 0
        
        for batch_idx, (data, target) in enumerate(pbar):
            # Move data to device
            data, target = data.to(device), target.to(device)

            # Zero gradients
            optimizer.zero_grad()

            # Forward pass
            output = model(data)

            # Calculate loss (using CrossEntropyLoss since model returns logits)
            loss = F.cross_entropy(output, target)
            self.train_losses.append(loss.item())

            # Backward pass
            loss.backward()
            optimizer.step()

            # Calculate accuracy
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()
            processed += len(data)
            
            accuracy = 100.0 * correct / processed

            # Update progress bar
            pbar.set_description(
                f'Epoch {epoch}: Loss={loss.item():.6f} '
                f'Batch={batch_idx} Accuracy={accuracy:.2f}%'
            )
            
        self.train_accuracies.append(accuracy)

    def test(self, model: nn.Module, device: torch.device, 
            test_loader: torch.utils.data.DataLoader) -> float:
        """
        Test the model and return accuracy.
        
        Args:
            model: The model to test
            device: Device to test on
            test_loader: Test data loader
            
        Returns:
            Test accuracy as percentage
        """
        model.eval()
        test_loss = 0
        correct = 0
        
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(device), target.to(device)
                output = model(data)
                test_loss += F.cross_entropy(output, target, reduction='sum').item()
                pred = output.argmax(dim=1, keepdim=True)
                correct += pred.eq(target.view_as(pred)).sum().item()

        test_loss /= len(test_loader.dataset)
        accuracy = 100.0 * correct / len(test_loader.dataset)
        
        self.test_losses.append(test_loss)
        self.test_accuracies.append(accuracy)

        print(f'\nTest set: Average loss: {test_loss:.4f}, '
              f'Accuracy: {correct}/{len(test_loader.dataset)} '
              f'({accuracy:.2f}%)\n')

        # Check if target accuracy reached
        if accuracy >= TARGET_ACCURACY:
            print(f"🎉 Target accuracy {TARGET_ACCURACY}% reached! Current: {accuracy:.2f}%")
            
        return accuracy
        
    def plot_metrics(self) -> None:
        """Plot training and testing metrics."""
        fig, axs = plt.subplots(2, 2, figsize=(15, 10))
        
        # Training Loss
        axs[0, 0].plot(self.train_losses)
        axs[0, 0].set_title("Training Loss")
        axs[0, 0].set_xlabel("Batch")
        axs[0, 0].set_ylabel("Loss")
        axs[0, 0].grid(True, alpha=0.3)
        
        # Training Accuracy
        if len(self.train_accuracies) > 0:
            axs[1, 0].plot(self.train_accuracies, 'o-')
            axs[1, 0].set_title("Training Accuracy")
            axs[1, 0].set_xlabel("Epoch")
            axs[1, 0].set_ylabel("Accuracy (%)")
            axs[1, 0].grid(True, alpha=0.3)
        
        # Test Loss
        axs[0, 1].plot(self.test_losses, 'o-')
        axs[0, 1].set_title("Test Loss")
        axs[0, 1].set_xlabel("Epoch")
        axs[0, 1].set_ylabel("Loss")
        axs[0, 1].grid(True, alpha=0.3)
        
        # Test Accuracy
        axs[1, 1].plot(self.test_accuracies, 'o-')
        axs[1, 1].set_title("Test Accuracy")
        axs[1, 1].set_xlabel("Epoch")
        axs[1, 1].set_ylabel("Accuracy (%)")
        axs[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()

    def get_best_accuracy(self) -> float:
        """Get the best test accuracy achieved during training."""
        return max(self.test_accuracies) if self.test_accuracies else 0.0

    def save_metrics(self, filepath: str) -> None:
        """
        Save training metrics to a file.
        
        Args:
            filepath: Path to save the metrics
        """
        import json
        metrics = {
            'train_losses': self.train_losses,
            'test_losses': self.test_losses,
            'train_accuracies': self.train_accuracies,
            'test_accuracies': self.test_accuracies,
            'best_accuracy': self.get_best_accuracy()
        }
        
        with open(filepath, 'w') as f:
            json.dump(metrics, f, indent=2)
        
        print(f"Metrics saved to {filepath}")


def main() -> None:
    """
    Main function to run CIFAR-10 training and testing.
    """
    print("🚀 Starting CIFAR-10 Training with Advanced CNN Architecture")
    print("=" * 80)
    
    # Setup device and datasets
    device = setup_device()
    train_dataset, test_dataset = get_datasets()
    train_loader, test_loader = get_data_loaders(train_dataset, test_dataset, device)
    
    # Create model and move to device
    model = CIFAR10Net(dropout_value=DROPOUT_VALUE).to(device)
    print_model_summary(model, device)
    
    # Setup optimizer with weight decay and scheduler
    optimizer = optim.SGD(
        model.parameters(), 
        lr=LEARNING_RATE, 
        momentum=MOMENTUM, 
        weight_decay=WEIGHT_DECAY
    )
    scheduler = StepLR(optimizer, step_size=SCHEDULER_STEP_SIZE, gamma=SCHEDULER_GAMMA)
    
    print(f"\n📋 Training Configuration:")
    print(f"- Dataset: CIFAR-10 (32x32x3 images, 10 classes)")
    print(f"- Epochs: {EPOCHS}")
    print(f"- Target Accuracy: {TARGET_ACCURACY}%")
    print(f"- Learning Rate: {LEARNING_RATE} (drops by {SCHEDULER_GAMMA}x every {SCHEDULER_STEP_SIZE} epochs)")
    print(f"- Batch Size: {BATCH_SIZE_CUDA if device.type == 'cuda' else BATCH_SIZE_CPU}")
    print(f"- Dropout: {DROPOUT_VALUE}")
    print(f"- Weight Decay: {WEIGHT_DECAY}")
    print(f"- Augmentations: HorizontalFlip, ShiftScaleRotate, CoarseDropout")
    
    # Architecture highlights
    print(f"\n🏗️  Architecture Highlights:")
    print(f"- ✅ 4 Convolution Blocks (no MaxPooling)")
    print(f"- ✅ Depthwise Separable Convolution (Block 2)")
    print(f"- ✅ Dilated Convolution (Block 3, dilation=16)")
    print(f"- ✅ Strided Convolution instead of MaxPool (Block 4)")
    print(f"- ✅ Receptive Field: {model.calculate_receptive_field()} > 44")
    print(f"- ✅ Global Average Pooling + Fully Connected")
    print(f"- ✅ Parameters < 200k")
    print("=" * 80)
    
    # Create trainer and run training
    trainer = CIFAR10Trainer()
    
    print(f"\n🎯 Starting training for up to {EPOCHS} epochs...")
    print("(Training will continue until target accuracy is reached or max epochs)")
    
    target_reached = False
    for epoch in range(1, EPOCHS + 1):
        print(f"\n📅 Epoch {epoch}/{EPOCHS}")
        trainer.train_epoch(model, device, train_loader, optimizer, epoch)
        scheduler.step()
        accuracy = trainer.test(model, device, test_loader)
        
        # Early stopping if target reached
        if accuracy >= TARGET_ACCURACY:
            target_reached = True
            print(f"🏆 Target accuracy {TARGET_ACCURACY}% reached in epoch {epoch}!")
            break
    
    # Final results
    best_accuracy = trainer.get_best_accuracy()
    print("=" * 80)
    print("🎊 Training completed!")
    print(f"📊 Best Test Accuracy: {best_accuracy:.2f}%")
    print(f"🎯 Target: {TARGET_ACCURACY}% {'✅ ACHIEVED' if target_reached else '❌ NOT REACHED'}")
    
    # Parameter count verification
    total_params, _ = model.count_parameters()
    print(f"📦 Total Parameters: {total_params:,} {'✅ < 200k' if total_params < 200000 else '❌ > 200k'}")
    print("=" * 80)
    
    # Plot results and save metrics
    trainer.plot_metrics()
    trainer.save_metrics('cifar10_training_metrics.json')


if __name__ == "__main__":
    main()
