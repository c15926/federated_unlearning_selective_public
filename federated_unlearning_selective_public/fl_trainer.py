"""
Federated Learning Trainer
- FedAvg aggregation
- Client local training
- Global model evaluation
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from torch.utils.data import DataLoader, Subset
from typing import List, Dict, Tuple
import copy

from models import get_model, clone_model


class FLClient:
    """Federated Learning Client"""

    def __init__(self, client_id, train_dataset, client_indices, device, config):
        self.client_id = client_id
        self.train_dataset = train_dataset
        self.client_indices = client_indices
        self.device = device
        self.config = config

        # Local model
        self.model = None

        # Data loader
        self.trainloader = DataLoader(
            Subset(train_dataset, client_indices),
            batch_size=config.BATCH_SIZE,
            shuffle=True,
            num_workers=2
        )

    def set_model(self, global_model):
        """Set local model from global model"""
        self.model = clone_model(global_model)
        self.model.to(self.device)

    def get_model(self):
        """Get local model"""
        return self.model

    def get_data_loader(self):
        """Get client's data loader"""
        return self.trainloader

    def get_num_samples(self):
        """Get number of samples"""
        return len(self.client_indices)

    def train(self, epochs):
        """Local training"""
        self.model.train()
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.SGD(
            self.model.parameters(),
            lr=self.config.LEARNING_RATE,
            momentum=self.config.MOMENTUM,
            weight_decay=self.config.WEIGHT_DECAY
        )

        total_loss = 0.0
        num_batches = 0

        for epoch in range(epochs):
            for images, labels in self.trainloader:
                images, labels = images.to(self.device), labels.to(self.device)

                optimizer.zero_grad()
                outputs = self.model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                num_batches += 1

        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
        return avg_loss, len(self.client_indices)

    def evaluate(self, testloader):
        """Evaluate local model"""
        self.model.eval()
        correct = 0
        total = 0

        with torch.no_grad():
            for images, labels in testloader:
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.model(images)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        return correct / total if total > 0 else 0.0


class FLServer:
    """Federated Learning Server"""

    def __init__(self, config, device):
        self.config = config
        self.device = device

        # Global model
        self.global_model = get_model(config.DATASET, config.NUM_CLASSES)
        self.global_model.to(device)

        # Clients
        self.clients: List[FLClient] = []

        # History
        self.history = {
            "round": [],
            "global_accuracy": [],
            "client_accuracies": [],
            "loss": []
        }

    def add_client(self, client: FLClient):
        """Add a client to the federation"""
        self.clients.append(client)

    def get_client(self, client_id):
        """Get specific client"""
        return self.clients[client_id]

    def aggregate_models(self, client_models: List[torch.nn.Module], weights: List[int]):
        """FedAvg aggregation"""
        total_weight = sum(weights)

        global_dict = self.global_model.state_dict()

        # Initialize with zeros
        for key in global_dict.keys():
            global_dict[key] = torch.zeros_like(global_dict[key], dtype=torch.float32)

        # Weighted average
        for model, weight in zip(client_models, weights):
            model_dict = model.state_dict()
            for key in global_dict.keys():
                global_dict[key] += (weight / total_weight) * model_dict[key].float()

        self.global_model.load_state_dict(global_dict)

    def train_round(self, selected_clients=None):
        """Execute one round of federated learning"""
        if selected_clients is None:
            # Select clients based on participation rate
            num_selected = max(1, int(len(self.clients) * self.config.PARTICIPATION_RATE))
            selected_clients = np.random.choice(
                len(self.clients), num_selected, replace=False
            ).tolist()

        client_models = []
        client_weights = []
        total_loss = 0.0

        for client_id in selected_clients:
            client = self.clients[client_id]
            client.set_model(self.global_model)

            loss, num_samples = client.train(self.config.LOCAL_EPOCHS)
            total_loss += loss * num_samples

            client_models.append(client.get_model())
            client_weights.append(num_samples)

        # Aggregate
        self.aggregate_models(client_models, client_weights)

        avg_loss = total_loss / sum(client_weights) if client_weights else 0.0
        return avg_loss, selected_clients

    def evaluate(self, test_dataset):
        """Evaluate global model on test set"""
        self.global_model.eval()
        testloader = DataLoader(test_dataset, batch_size=self.config.BATCH_SIZE, shuffle=False)

        correct = 0
        total = 0

        with torch.no_grad():
            for images, labels in testloader:
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.global_model(images)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        return correct / total if total > 0 else 0.0

    def evaluate_per_client(self, test_dataset):
        """Evaluate global model per client's data"""
        self.global_model.eval()
        per_client_acc = []

        for client in self.clients:
            testloader = DataLoader(
                Subset(test_dataset, client.client_indices),
                batch_size=self.config.BATCH_SIZE,
                shuffle=False
            )

            correct = 0
            total = 0

            with torch.no_grad():
                for images, labels in testloader:
                    images, labels = images.to(self.device), labels.to(self.device)
                    outputs = self.global_model(images)
                    _, predicted = torch.max(outputs.data, 1)
                    total += labels.size(0)
                    correct += (predicted == labels).sum().item()

            per_client_acc.append(correct / total if total > 0 else 0.0)

        return per_client_acc

    def get_global_model(self):
        """Get global model"""
        return self.global_model

    def save_global_model(self, path):
        """Save global model"""
        torch.save(self.global_model.state_dict(), path)

    def load_global_model(self, path):
        """Load global model"""
        self.global_model.load_state_dict(torch.load(path))
