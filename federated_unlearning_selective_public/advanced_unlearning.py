#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Advanced Federated Unlearning Techniques
Target: CIFAR10 Forget >= 70%, Friend >= 70%

Techniques:
1. Focal Loss - Focus on hard samples
2. Two-Stage Unlearning - Aggressive forget then restore
3. Gradient Surgery - Remove conflicting gradients
4. Contrastive Unlearning - Feature-level separation
5. Progressive Unlearning - Gradual forget strength increase
6. Layer-wise Unlearning - Selective layer unlearning
7. Boundary-based Unlearning - Focus on decision boundary
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from torch.utils.data import DataLoader
from typing import List, Dict, Optional, Tuple
from itertools import cycle
from tqdm import tqdm
import copy

from models import clone_model


class FocalLoss(nn.Module):
    """Focal Loss for handling class imbalance and hard samples"""
    def __init__(self, gamma=2.0, alpha=None):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        return focal_loss.mean()


class AdvancedFederatedUnlearner:
    """Advanced Federated Unlearning with multiple techniques"""

    def __init__(
        self,
        model: nn.Module,
        forget_loader: DataLoader,
        friend_loaders: List[DataLoader],
        device: torch.device,
        config,
        teacher_model: Optional[nn.Module] = None,
    ):
        self.device = device
        self.config = config
        self.model = clone_model(model).to(device)

        if teacher_model is not None:
            self.teacher = clone_model(teacher_model).to(device)
        else:
            self.teacher = clone_model(model).to(device)
        self.teacher.eval()

        self.forget_loader = forget_loader
        self.friend_loaders = friend_loaders
        self.baseline_params = [p.detach().clone() for p in self.model.parameters()]
        self.fisher = None

    def compute_fisher(self, data_loader: DataLoader, num_samples: int = 500):
        """Compute Fisher Information Matrix"""
        self.fisher = [torch.zeros_like(p) for p in self.model.parameters()]
        self.model.eval()
        count = 0

        for images, labels in data_loader:
            if count >= num_samples:
                break
            images, labels = images.to(self.device), labels.to(self.device)
            self.model.zero_grad()
            outputs = self.model(images)
            loss = F.cross_entropy(outputs, labels)
            loss.backward()

            for i, p in enumerate(self.model.parameters()):
                if p.grad is not None:
                    self.fisher[i] += p.grad.data ** 2
            count += images.size(0)

        for i in range(len(self.fisher)):
            self.fisher[i] /= max(count, 1)

    # =========================================================
    # Method 1: Focal Loss based Unlearning
    # =========================================================
    def unlearn_focal(
        self,
        epochs: int = 10,
        lr: float = 1e-4,
        gamma_forget: float = 2.0,
        gamma_preserve: float = 1.0,
        lambda_preserve: float = 2.0,
        verbose: bool = True,
    ) -> Dict:
        """
        Focal Loss based unlearning
        - Higher gamma for forget: focus on samples model is confident about
        - Lower gamma for preserve: equal treatment of all samples
        """
        optimizer = optim.Adam(self.model.parameters(), lr=lr)
        forget_iter = cycle(self.forget_loader)
        history = {'epoch': [], 'forget_loss': [], 'preserve_loss': []}

        for epoch in range(1, epochs + 1):
            self.model.train()
            epoch_forget_loss, epoch_preserve_loss = 0.0, 0.0
            num_batches = 0

            main_loader = self.friend_loaders[0] if self.friend_loaders else self.forget_loader
            pbar = tqdm(main_loader, desc=f"Focal Epoch {epoch}/{epochs}", disable=not verbose)

            for x_friend, y_friend in pbar:
                x_forget, y_forget = next(forget_iter)
                x_forget, y_forget = x_forget.to(self.device), y_forget.to(self.device)
                x_friend, y_friend = x_friend.to(self.device), y_friend.to(self.device)

                optimizer.zero_grad()

                # Focal Forget Loss (negative)
                logits_forget = self.model(x_forget)
                ce_forget = F.cross_entropy(logits_forget, y_forget, reduction='none')
                pt_forget = torch.exp(-ce_forget)
                focal_forget = ((pt_forget) ** gamma_forget) * ce_forget  # Focus on confident samples
                loss_forget = -focal_forget.mean()

                # Focal Preserve Loss
                logits_friend = self.model(x_friend)
                ce_friend = F.cross_entropy(logits_friend, y_friend, reduction='none')
                pt_friend = torch.exp(-ce_friend)
                focal_friend = ((1 - pt_friend) ** gamma_preserve) * ce_friend
                loss_preserve = focal_friend.mean()

                # KD Loss
                with torch.no_grad():
                    teacher_logits = self.teacher(x_friend)
                loss_kd = F.kl_div(
                    F.log_softmax(logits_friend / 2.0, dim=1),
                    F.softmax(teacher_logits / 2.0, dim=1),
                    reduction='batchmean'
                ) * 4.0

                total_loss = loss_forget + lambda_preserve * (loss_preserve + 0.5 * loss_kd)
                total_loss.backward()
                optimizer.step()

                epoch_forget_loss += loss_forget.item()
                epoch_preserve_loss += loss_preserve.item()
                num_batches += 1

            history['epoch'].append(epoch)
            history['forget_loss'].append(epoch_forget_loss / num_batches)
            history['preserve_loss'].append(epoch_preserve_loss / num_batches)

        return {'model': self.model, 'history': history}

    # =========================================================
    # Method 2: Two-Stage Unlearning
    # =========================================================
    def unlearn_two_stage(
        self,
        stage1_epochs: int = 5,
        stage2_epochs: int = 10,
        lr: float = 1e-4,
        lambda_forget: float = 2.0,
        lambda_preserve: float = 3.0,
        verbose: bool = True,
    ) -> Dict:
        """
        Two-Stage Unlearning:
        Stage 1: Aggressive forgetting (high λ_forget, low λ_preserve)
        Stage 2: Friend restoration with KD (low λ_forget, high λ_preserve)
        """
        history = {'stage': [], 'epoch': [], 'forget_loss': [], 'preserve_loss': []}

        # Stage 1: Aggressive Forget
        if verbose:
            print("\n[Stage 1] Aggressive Forgetting...")

        optimizer = optim.Adam(self.model.parameters(), lr=lr)
        forget_iter = cycle(self.forget_loader)

        for epoch in range(1, stage1_epochs + 1):
            self.model.train()
            epoch_loss = 0.0
            num_batches = 0

            pbar = tqdm(self.forget_loader, desc=f"Stage1 Epoch {epoch}/{stage1_epochs}", disable=not verbose)
            for x_forget, y_forget in pbar:
                x_forget, y_forget = x_forget.to(self.device), y_forget.to(self.device)

                optimizer.zero_grad()
                logits = self.model(x_forget)

                # Strong negative gradient
                loss = -lambda_forget * F.cross_entropy(logits, y_forget)

                # Light L2 regularization to prevent collapse
                l2_reg = sum(((p - p0) ** 2).sum() for p, p0 in zip(self.model.parameters(), self.baseline_params))
                loss += 0.001 * l2_reg

                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()

                epoch_loss += loss.item()
                num_batches += 1

            history['stage'].append(1)
            history['epoch'].append(epoch)
            history['forget_loss'].append(epoch_loss / num_batches)
            history['preserve_loss'].append(0.0)

        # Stage 2: Friend Restoration
        if verbose:
            print("\n[Stage 2] Friend Restoration...")

        optimizer = optim.Adam(self.model.parameters(), lr=lr * 0.5)

        for epoch in range(1, stage2_epochs + 1):
            self.model.train()
            epoch_preserve_loss = 0.0
            num_batches = 0

            for friend_loader in self.friend_loaders:
                pbar = tqdm(friend_loader, desc=f"Stage2 Epoch {epoch}/{stage2_epochs}", disable=not verbose)
                for x_friend, y_friend in pbar:
                    x_friend, y_friend = x_friend.to(self.device), y_friend.to(self.device)

                    optimizer.zero_grad()

                    logits = self.model(x_friend)
                    loss_ce = F.cross_entropy(logits, y_friend)

                    # Strong Knowledge Distillation
                    with torch.no_grad():
                        teacher_logits = self.teacher(x_friend)
                    loss_kd = F.kl_div(
                        F.log_softmax(logits / 3.0, dim=1),
                        F.softmax(teacher_logits / 3.0, dim=1),
                        reduction='batchmean'
                    ) * 9.0

                    loss = lambda_preserve * (loss_ce + loss_kd)
                    loss.backward()
                    optimizer.step()

                    epoch_preserve_loss += loss.item()
                    num_batches += 1

            history['stage'].append(2)
            history['epoch'].append(epoch)
            history['forget_loss'].append(0.0)
            history['preserve_loss'].append(epoch_preserve_loss / max(num_batches, 1))

        return {'model': self.model, 'history': history}

    # =========================================================
    # Method 3: Gradient Surgery
    # =========================================================
    def unlearn_gradient_surgery(
        self,
        epochs: int = 10,
        lr: float = 1e-4,
        lambda_preserve: float = 2.0,
        verbose: bool = True,
    ) -> Dict:
        """
        Gradient Surgery: Remove conflicting components between forget and preserve gradients
        Based on "Gradient Surgery for Multi-Task Learning" (Yu et al., 2020)
        """
        optimizer = optim.Adam(self.model.parameters(), lr=lr)
        forget_iter = cycle(self.forget_loader)
        history = {'epoch': [], 'conflict_ratio': []}

        for epoch in range(1, epochs + 1):
            self.model.train()
            total_conflicts = 0
            total_updates = 0

            main_loader = self.friend_loaders[0] if self.friend_loaders else self.forget_loader
            pbar = tqdm(main_loader, desc=f"GradSurg Epoch {epoch}/{epochs}", disable=not verbose)

            for x_friend, y_friend in pbar:
                x_forget, y_forget = next(forget_iter)
                x_forget, y_forget = x_forget.to(self.device), y_forget.to(self.device)
                x_friend, y_friend = x_friend.to(self.device), y_friend.to(self.device)

                # Compute forget gradient
                self.model.zero_grad()
                logits_forget = self.model(x_forget)
                loss_forget = -F.cross_entropy(logits_forget, y_forget)
                loss_forget.backward()
                grad_forget = [p.grad.clone() if p.grad is not None else torch.zeros_like(p)
                              for p in self.model.parameters()]

                # Compute preserve gradient
                self.model.zero_grad()
                logits_friend = self.model(x_friend)
                loss_preserve = F.cross_entropy(logits_friend, y_friend)

                with torch.no_grad():
                    teacher_logits = self.teacher(x_friend)
                loss_kd = F.kl_div(
                    F.log_softmax(logits_friend / 2.0, dim=1),
                    F.softmax(teacher_logits / 2.0, dim=1),
                    reduction='batchmean'
                ) * 4.0

                (lambda_preserve * (loss_preserve + 0.5 * loss_kd)).backward()
                grad_preserve = [p.grad.clone() if p.grad is not None else torch.zeros_like(p)
                                for p in self.model.parameters()]

                # Gradient Surgery: Project conflicting gradients
                final_grads = []
                for gf, gp in zip(grad_forget, grad_preserve):
                    # Flatten gradients
                    gf_flat = gf.view(-1)
                    gp_flat = gp.view(-1)

                    # Check for conflict (negative dot product)
                    dot = torch.dot(gf_flat, gp_flat)

                    if dot < 0:
                        # Project forget gradient onto preserve gradient's null space
                        gp_norm = torch.norm(gp_flat) ** 2 + 1e-8
                        proj = (dot / gp_norm) * gp_flat
                        gf_surgered = gf_flat - proj
                        final_grad = (gf_surgered + gp_flat).view(gf.shape)
                        total_conflicts += 1
                    else:
                        final_grad = (gf_flat + gp_flat).view(gf.shape)

                    final_grads.append(final_grad)
                    total_updates += 1

                # Apply surgered gradients
                optimizer.zero_grad()
                for p, g in zip(self.model.parameters(), final_grads):
                    p.grad = g
                optimizer.step()

            conflict_ratio = total_conflicts / max(total_updates, 1)
            history['epoch'].append(epoch)
            history['conflict_ratio'].append(conflict_ratio)

            if verbose:
                print(f"  Conflict ratio: {conflict_ratio:.2%}")

        return {'model': self.model, 'history': history}

    # =========================================================
    # Method 4: Contrastive Unlearning
    # =========================================================
    def unlearn_contrastive(
        self,
        epochs: int = 10,
        lr: float = 1e-4,
        temperature: float = 0.5,
        lambda_preserve: float = 2.0,
        verbose: bool = True,
    ) -> Dict:
        """
        Contrastive Unlearning:
        - Push forget samples away from their class centroids
        - Pull friend samples closer to their class centroids
        """
        optimizer = optim.Adam(self.model.parameters(), lr=lr)
        forget_iter = cycle(self.forget_loader)
        history = {'epoch': [], 'contrastive_loss': []}

        # Get feature extractor (all layers except last)
        def get_features(x):
            # Forward through all layers except classifier
            features = x
            for name, module in self.model.named_children():
                if 'fc' in name or 'classifier' in name or 'linear' in name:
                    break
                features = module(features)
            return features.view(features.size(0), -1)

        for epoch in range(1, epochs + 1):
            self.model.train()
            epoch_loss = 0.0
            num_batches = 0

            main_loader = self.friend_loaders[0] if self.friend_loaders else self.forget_loader
            pbar = tqdm(main_loader, desc=f"Contrastive Epoch {epoch}/{epochs}", disable=not verbose)

            for x_friend, y_friend in pbar:
                x_forget, y_forget = next(forget_iter)
                x_forget, y_forget = x_forget.to(self.device), y_forget.to(self.device)
                x_friend, y_friend = x_friend.to(self.device), y_friend.to(self.device)

                optimizer.zero_grad()

                # Standard classification losses
                logits_forget = self.model(x_forget)
                logits_friend = self.model(x_friend)

                loss_forget = -F.cross_entropy(logits_forget, y_forget)
                loss_preserve = F.cross_entropy(logits_friend, y_friend)

                # Contrastive loss on features
                feat_forget = get_features(x_forget)
                feat_friend = get_features(x_friend)

                # Normalize features
                feat_forget = F.normalize(feat_forget, dim=1)
                feat_friend = F.normalize(feat_friend, dim=1)

                # Push forget features apart (maximize distance)
                sim_forget = torch.mm(feat_forget, feat_forget.t()) / temperature
                contrastive_forget = sim_forget.mean()  # Maximize = minimize negative

                # Pull friend features together within same class
                sim_friend = torch.mm(feat_friend, feat_friend.t()) / temperature
                # Create mask for same-class pairs
                labels_equal = y_friend.unsqueeze(0) == y_friend.unsqueeze(1)
                sim_friend_same = (sim_friend * labels_equal.float()).sum() / (labels_equal.sum() + 1e-8)
                contrastive_friend = -sim_friend_same  # Minimize = maximize similarity

                # KD loss
                with torch.no_grad():
                    teacher_logits = self.teacher(x_friend)
                loss_kd = F.kl_div(
                    F.log_softmax(logits_friend / 2.0, dim=1),
                    F.softmax(teacher_logits / 2.0, dim=1),
                    reduction='batchmean'
                ) * 4.0

                total_loss = (loss_forget + 0.1 * contrastive_forget +
                             lambda_preserve * (loss_preserve + 0.1 * contrastive_friend + 0.5 * loss_kd))

                total_loss.backward()
                optimizer.step()

                epoch_loss += total_loss.item()
                num_batches += 1

            history['epoch'].append(epoch)
            history['contrastive_loss'].append(epoch_loss / num_batches)

        return {'model': self.model, 'history': history}

    # =========================================================
    # Method 5: Progressive Unlearning
    # =========================================================
    def unlearn_progressive(
        self,
        epochs: int = 15,
        lr: float = 1e-4,
        lambda_preserve: float = 2.0,
        verbose: bool = True,
    ) -> Dict:
        """
        Progressive Unlearning:
        - Gradually increase forget strength over epochs
        - Start with strong preservation, end with strong forgetting
        """
        optimizer = optim.Adam(self.model.parameters(), lr=lr)
        forget_iter = cycle(self.forget_loader)
        history = {'epoch': [], 'lambda_f': [], 'lambda_p': []}

        for epoch in range(1, epochs + 1):
            # Progressive schedule
            progress = epoch / epochs
            lambda_f = 0.5 + 2.0 * progress  # 0.5 → 2.5
            lambda_p = lambda_preserve * (1.5 - 0.5 * progress)  # λ_p → 0.5*λ_p

            self.model.train()
            main_loader = self.friend_loaders[0] if self.friend_loaders else self.forget_loader
            pbar = tqdm(main_loader, desc=f"Progressive Epoch {epoch}/{epochs} (λf={lambda_f:.2f}, λp={lambda_p:.2f})",
                       disable=not verbose)

            for x_friend, y_friend in pbar:
                x_forget, y_forget = next(forget_iter)
                x_forget, y_forget = x_forget.to(self.device), y_forget.to(self.device)
                x_friend, y_friend = x_friend.to(self.device), y_friend.to(self.device)

                optimizer.zero_grad()

                # Forget loss
                logits_forget = self.model(x_forget)
                loss_forget = -F.cross_entropy(logits_forget, y_forget)

                # Preserve loss
                logits_friend = self.model(x_friend)
                loss_preserve = F.cross_entropy(logits_friend, y_friend)

                with torch.no_grad():
                    teacher_logits = self.teacher(x_friend)
                loss_kd = F.kl_div(
                    F.log_softmax(logits_friend / 2.0, dim=1),
                    F.softmax(teacher_logits / 2.0, dim=1),
                    reduction='batchmean'
                ) * 4.0

                total_loss = lambda_f * loss_forget + lambda_p * (loss_preserve + 0.5 * loss_kd)
                total_loss.backward()
                optimizer.step()

            history['epoch'].append(epoch)
            history['lambda_f'].append(lambda_f)
            history['lambda_p'].append(lambda_p)

        return {'model': self.model, 'history': history}

    # =========================================================
    # Method 6: Layer-wise Unlearning
    # =========================================================
    def unlearn_layerwise(
        self,
        epochs: int = 10,
        lr: float = 1e-4,
        unlearn_layers: List[str] = None,  # e.g., ['fc', 'layer4']
        lambda_preserve: float = 2.0,
        verbose: bool = True,
    ) -> Dict:
        """
        Layer-wise Unlearning:
        - Only unlearn in specified layers (usually later layers)
        - Freeze earlier layers to preserve general features
        """
        # Default: unlearn only last few layers
        if unlearn_layers is None:
            unlearn_layers = ['fc', 'classifier', 'layer4', 'layer3']

        # Identify parameters to unlearn
        unlearn_params = []
        freeze_params = []

        for name, param in self.model.named_parameters():
            should_unlearn = any(layer in name for layer in unlearn_layers)
            if should_unlearn:
                unlearn_params.append(param)
                param.requires_grad = True
            else:
                freeze_params.append(param)
                param.requires_grad = False

        if verbose:
            print(f"Unlearning {len(unlearn_params)} parameter groups, freezing {len(freeze_params)}")

        optimizer = optim.Adam(unlearn_params, lr=lr)
        forget_iter = cycle(self.forget_loader)
        history = {'epoch': [], 'loss': []}

        for epoch in range(1, epochs + 1):
            self.model.train()
            epoch_loss = 0.0
            num_batches = 0

            main_loader = self.friend_loaders[0] if self.friend_loaders else self.forget_loader
            pbar = tqdm(main_loader, desc=f"Layerwise Epoch {epoch}/{epochs}", disable=not verbose)

            for x_friend, y_friend in pbar:
                x_forget, y_forget = next(forget_iter)
                x_forget, y_forget = x_forget.to(self.device), y_forget.to(self.device)
                x_friend, y_friend = x_friend.to(self.device), y_friend.to(self.device)

                optimizer.zero_grad()

                logits_forget = self.model(x_forget)
                loss_forget = -F.cross_entropy(logits_forget, y_forget)

                logits_friend = self.model(x_friend)
                loss_preserve = F.cross_entropy(logits_friend, y_friend)

                with torch.no_grad():
                    teacher_logits = self.teacher(x_friend)
                loss_kd = F.kl_div(
                    F.log_softmax(logits_friend / 2.0, dim=1),
                    F.softmax(teacher_logits / 2.0, dim=1),
                    reduction='batchmean'
                ) * 4.0

                total_loss = loss_forget + lambda_preserve * (loss_preserve + 0.5 * loss_kd)
                total_loss.backward()
                optimizer.step()

                epoch_loss += total_loss.item()
                num_batches += 1

            history['epoch'].append(epoch)
            history['loss'].append(epoch_loss / num_batches)

        # Restore gradients
        for param in self.model.parameters():
            param.requires_grad = True

        return {'model': self.model, 'history': history}

    # =========================================================
    # Method 7: Boundary-based Unlearning
    # =========================================================
    def unlearn_boundary(
        self,
        epochs: int = 10,
        lr: float = 1e-4,
        margin: float = 1.0,
        lambda_preserve: float = 2.0,
        verbose: bool = True,
    ) -> Dict:
        """
        Boundary-based Unlearning:
        - Focus on samples near decision boundary
        - Use margin-based loss for forget samples
        """
        optimizer = optim.Adam(self.model.parameters(), lr=lr)
        forget_iter = cycle(self.forget_loader)
        history = {'epoch': [], 'boundary_samples': []}

        for epoch in range(1, epochs + 1):
            self.model.train()
            boundary_count = 0
            total_count = 0

            main_loader = self.friend_loaders[0] if self.friend_loaders else self.forget_loader
            pbar = tqdm(main_loader, desc=f"Boundary Epoch {epoch}/{epochs}", disable=not verbose)

            for x_friend, y_friend in pbar:
                x_forget, y_forget = next(forget_iter)
                x_forget, y_forget = x_forget.to(self.device), y_forget.to(self.device)
                x_friend, y_friend = x_friend.to(self.device), y_friend.to(self.device)

                optimizer.zero_grad()

                # Forget with margin-based loss
                logits_forget = self.model(x_forget)
                probs_forget = F.softmax(logits_forget, dim=1)

                # Get confidence of true class
                true_class_probs = probs_forget.gather(1, y_forget.unsqueeze(1)).squeeze()

                # Focus on samples near boundary (confidence < 0.7)
                boundary_mask = true_class_probs < 0.7
                boundary_count += boundary_mask.sum().item()
                total_count += x_forget.size(0)

                # Margin loss: push true class below others by margin
                true_logits = logits_forget.gather(1, y_forget.unsqueeze(1))
                max_other_logits = logits_forget.clone()
                max_other_logits.scatter_(1, y_forget.unsqueeze(1), float('-inf'))
                max_other_logits = max_other_logits.max(dim=1, keepdim=True)[0]

                # We want: max_other > true + margin
                margin_loss = F.relu(true_logits - max_other_logits + margin).mean()
                loss_forget = -margin_loss  # Negative to maximize margin violation

                # Standard preserve loss
                logits_friend = self.model(x_friend)
                loss_preserve = F.cross_entropy(logits_friend, y_friend)

                with torch.no_grad():
                    teacher_logits = self.teacher(x_friend)
                loss_kd = F.kl_div(
                    F.log_softmax(logits_friend / 2.0, dim=1),
                    F.softmax(teacher_logits / 2.0, dim=1),
                    reduction='batchmean'
                ) * 4.0

                total_loss = loss_forget + lambda_preserve * (loss_preserve + 0.5 * loss_kd)
                total_loss.backward()
                optimizer.step()

            boundary_ratio = boundary_count / max(total_count, 1)
            history['epoch'].append(epoch)
            history['boundary_samples'].append(boundary_ratio)

            if verbose:
                print(f"  Boundary samples: {boundary_ratio:.2%}")

        return {'model': self.model, 'history': history}


def get_unlearning_method(method_name: str):
    """Get unlearning method by name"""
    methods = {
        'focal': 'unlearn_focal',
        'two_stage': 'unlearn_two_stage',
        'gradient_surgery': 'unlearn_gradient_surgery',
        'contrastive': 'unlearn_contrastive',
        'progressive': 'unlearn_progressive',
        'layerwise': 'unlearn_layerwise',
        'boundary': 'unlearn_boundary',
    }
    return methods.get(method_name, 'unlearn_focal')
