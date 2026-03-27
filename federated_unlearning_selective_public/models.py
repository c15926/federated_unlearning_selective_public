"""
Model architectures for Federated Unlearning
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import copy


class SmallCNN(nn.Module):
    """Small CNN for MNIST"""
    def __init__(self, in_channels=1, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        # MNIST: 28x28 -> 7x7, CIFAR: 32x32 -> 8x8
        feat_dim = 64 * 7 * 7 if in_channels == 1 else 64 * 8 * 8
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(feat_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


class CNN(nn.Module):
    """CNN for CIFAR-10/100"""
    def __init__(self, in_channels=3, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(in_channels, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout(0.25),
            # Block 2
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout(0.25),
            # Block 3
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout(0.25),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


def get_model(dataset, num_classes):
    """Get model for specific dataset"""
    dataset = dataset.upper()
    if dataset == "MNIST":
        return SmallCNN(in_channels=1, num_classes=num_classes)
    elif dataset in ["CIFAR10", "CIFAR100", "STL10"]:
        return CNN(in_channels=3, num_classes=num_classes)
    else:
        return CNN(in_channels=3, num_classes=num_classes)


def clone_model(model):
    """Deep copy a model"""
    return copy.deepcopy(model)


def get_model_parameters(model):
    """Get model parameters as a list of tensors"""
    return [p.data.clone() for p in model.parameters()]


def set_model_parameters(model, parameters):
    """Set model parameters from a list of tensors"""
    for p, new_p in zip(model.parameters(), parameters):
        p.data.copy_(new_p)


def count_parameters(model):
    """Count number of trainable parameters"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
