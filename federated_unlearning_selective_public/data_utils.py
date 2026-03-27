"""
Data utilities for Federated Unlearning
- Non-IID data partitioning using Dirichlet distribution
- Client data loading
"""

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from typing import List, Tuple, Dict
import os


def get_transforms(dataset_name):
    """Get data transforms for specific dataset"""
    dataset_name = dataset_name.upper()

    if dataset_name == "MNIST":
        transform_train = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
    elif dataset_name == "CIFAR10":
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        ])
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        ])
    elif dataset_name == "CIFAR100":
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
        ])
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
        ])
    else:
        transform_train = transforms.Compose([
            transforms.ToTensor(),
        ])
        transform_test = transforms.Compose([
            transforms.ToTensor(),
        ])

    return transform_train, transform_test


def get_dataset(dataset_name, data_dir, train=True):
    """Get dataset"""
    dataset_name = dataset_name.upper()
    transform_train, transform_test = get_transforms(dataset_name)
    transform = transform_train if train else transform_test

    if dataset_name == "MNIST":
        dataset = datasets.MNIST(
            os.path.join(data_dir, "MNIST"),
            train=train,
            download=True,
            transform=transform
        )
    elif dataset_name == "CIFAR10":
        dataset = datasets.CIFAR10(
            os.path.join(data_dir, "CIFAR10_data"),
            train=train,
            download=True,
            transform=transform
        )
    elif dataset_name == "CIFAR100":
        dataset = datasets.CIFAR100(
            os.path.join(data_dir, "CIFAR100_data"),
            train=train,
            download=True,
            transform=transform
        )
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    return dataset


def dirichlet_partition(dataset, num_clients, alpha, num_classes, seed=42):
    """
    Partition dataset using Dirichlet distribution for Non-IID

    Args:
        dataset: PyTorch dataset
        num_clients: Number of clients
        alpha: Dirichlet concentration parameter (lower = more heterogeneous)
        num_classes: Number of classes
        seed: Random seed

    Returns:
        List of indices for each client
    """
    np.random.seed(seed)

    # Get labels
    if hasattr(dataset, 'targets'):
        labels = np.array(dataset.targets)
    else:
        labels = np.array([dataset[i][1] for i in range(len(dataset))])

    # Partition data by class
    class_indices = [np.where(labels == c)[0] for c in range(num_classes)]

    # Initialize client indices
    client_indices = [[] for _ in range(num_clients)]

    # Assign samples to clients using Dirichlet distribution
    for c in range(num_classes):
        np.random.shuffle(class_indices[c])

        # Sample proportions from Dirichlet
        proportions = np.random.dirichlet([alpha] * num_clients)

        # Ensure minimum proportion to avoid empty clients
        min_proportion = 0.01 / num_clients
        proportions = np.maximum(proportions, min_proportion)
        proportions = proportions / proportions.sum()

        # Split indices according to proportions
        split_points = (np.cumsum(proportions) * len(class_indices[c])).astype(int)[:-1]
        split_indices = np.split(class_indices[c], split_points)

        for client_id, indices in enumerate(split_indices):
            client_indices[client_id].extend(indices.tolist())

    # Shuffle each client's data
    for client_id in range(num_clients):
        np.random.shuffle(client_indices[client_id])

    return client_indices


def iid_partition(dataset, num_clients, seed=42):
    """
    IID partition of dataset

    Args:
        dataset: PyTorch dataset
        num_clients: Number of clients
        seed: Random seed

    Returns:
        List of indices for each client
    """
    np.random.seed(seed)

    num_samples = len(dataset)
    indices = np.arange(num_samples)
    np.random.shuffle(indices)

    # Split evenly
    split_indices = np.array_split(indices, num_clients)
    client_indices = [idx.tolist() for idx in split_indices]

    return client_indices


def get_client_dataloader(dataset, indices, batch_size, shuffle=True):
    """Get dataloader for specific client"""
    subset = Subset(dataset, indices)
    return DataLoader(subset, batch_size=batch_size, shuffle=shuffle, num_workers=2)


def get_client_data_distribution(dataset, indices, num_classes):
    """Get class distribution for client's data"""
    if hasattr(dataset, 'targets'):
        labels = np.array(dataset.targets)
    else:
        labels = np.array([dataset[i][1] for i in range(len(dataset))])

    client_labels = labels[indices]
    distribution = np.zeros(num_classes)

    for label in client_labels:
        distribution[label] += 1

    return distribution


def print_data_distribution(client_indices, dataset, num_classes, num_clients):
    """Print data distribution across clients"""
    print("\n" + "=" * 60)
    print("Data Distribution Across Clients")
    print("=" * 60)

    if hasattr(dataset, 'targets'):
        labels = np.array(dataset.targets)
    else:
        labels = np.array([dataset[i][1] for i in range(len(dataset))])

    for client_id in range(num_clients):
        indices = client_indices[client_id]
        client_labels = labels[indices]

        dist = np.zeros(num_classes, dtype=int)
        for label in client_labels:
            dist[label] += 1

        total = len(indices)
        dominant_class = np.argmax(dist)
        dominant_ratio = dist[dominant_class] / total if total > 0 else 0

        print(f"Client {client_id:2d}: {total:5d} samples | "
              f"Dominant class: {dominant_class:2d} ({dominant_ratio:.1%}) | "
              f"Dist: {dist[:5]}...")

    print("=" * 60)
