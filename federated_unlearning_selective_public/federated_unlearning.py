"""
Federated Unlearning with Selective Preservation

Core module implementing:
- Selective unlearning: forget specific client's data
- Friend preservation: maintain performance on friend clients
- EWC regularization: prevent catastrophic forgetting

Loss Function:
    L_total = L_forget + λ_preserve * L_preserve + λ_ewc * L_ewc

    L_forget: Negative cross-entropy on target client (gradient ascent)
    L_preserve: CE + KL divergence on friend clients (knowledge distillation)
    L_ewc: Elastic Weight Consolidation regularization
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from torch.utils.data import DataLoader, Subset
from typing import List, Dict, Tuple, Optional
from itertools import cycle
from tqdm import tqdm
import copy

from models import clone_model


class FederatedUnlearner:
    """
    Federated Unlearning with Selective Preservation

    Unlearns a specific client's data while preserving performance on friend clients.
    """

    def __init__(
        self,
        model: nn.Module,
        forget_loader: DataLoader,
        friend_loaders: List[DataLoader],
        device: torch.device,
        config,
        teacher_model: Optional[nn.Module] = None,
    ):
        """
        Args:
            model: Global model to unlearn from
            forget_loader: DataLoader for client to forget
            friend_loaders: List of DataLoaders for friend clients to preserve
            device: Torch device
            config: Configuration object
            teacher_model: Optional teacher model for distillation (if None, use original model)
        """
        self.device = device
        self.config = config

        # Clone model for unlearning
        self.model = clone_model(model).to(device)

        # Teacher model (original or provided)
        if teacher_model is not None:
            self.teacher = clone_model(teacher_model).to(device)
        else:
            self.teacher = clone_model(model).to(device)
        self.teacher.eval()

        # Data loaders
        self.forget_loader = forget_loader
        self.friend_loaders = friend_loaders

        # Baseline parameters for EWC
        self.baseline_params = [p.detach().clone() for p in self.model.parameters()]

        # Fisher Information Matrix (computed if EWC is used)
        self.fisher = None

    def compute_fisher(self, data_loader: DataLoader, num_samples: int = 500):
        """
        Compute Fisher Information Matrix for EWC

        Args:
            data_loader: DataLoader to compute Fisher from
            num_samples: Number of samples to use
        """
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

        # Normalize
        for i in range(len(self.fisher)):
            self.fisher[i] /= count

    def ewc_loss(self) -> torch.Tensor:
        """Compute EWC regularization loss"""
        if self.fisher is None:
            return torch.tensor(0.0, device=self.device)

        loss = 0.0
        for i, (p, p0, f) in enumerate(zip(
            self.model.parameters(), self.baseline_params, self.fisher
        )):
            loss += (f * (p - p0) ** 2).sum()

        return loss

    def l2_regularization(self) -> torch.Tensor:
        """Simple L2 regularization towards baseline"""
        loss = 0.0
        for p, p0 in zip(self.model.parameters(), self.baseline_params):
            loss += ((p - p0) ** 2).sum()
        return loss

    def kl_divergence_loss(
        self, student_logits: torch.Tensor, teacher_logits: torch.Tensor, T: float = 2.0
    ) -> torch.Tensor:
        """
        Knowledge distillation loss using KL divergence

        Args:
            student_logits: Logits from student model
            teacher_logits: Logits from teacher model
            T: Temperature for softmax
        """
        p = F.log_softmax(student_logits / T, dim=1)
        q = F.softmax(teacher_logits / T, dim=1)
        return F.kl_div(p, q, reduction='batchmean') * (T * T)

    def unlearn(
        self,
        epochs: int = None,
        lr: float = None,
        lambda_forget: float = None,
        lambda_preserve: float = None,
        lambda_ewc: float = None,
        alpha_distill: float = None,
        temperature: float = None,
        use_ewc: bool = True,
        verbose: bool = True,
    ) -> Dict:
        """
        Perform federated unlearning

        Args:
            epochs: Number of unlearning epochs
            lr: Learning rate
            lambda_forget: Weight for forget loss
            lambda_preserve: Weight for preservation loss
            lambda_ewc: Weight for EWC/L2 regularization
            alpha_distill: Weight for knowledge distillation
            temperature: Temperature for KD
            use_ewc: Use EWC (True) or simple L2 (False)
            verbose: Print progress

        Returns:
            Dictionary with training history
        """
        # Use config defaults if not specified
        epochs = epochs or self.config.UNLEARN_EPOCHS
        lr = lr or self.config.UNLEARN_LR
        lambda_forget = lambda_forget if lambda_forget is not None else self.config.LAMBDA_FORGET
        lambda_preserve = lambda_preserve if lambda_preserve is not None else self.config.LAMBDA_PRESERVE
        lambda_ewc = lambda_ewc if lambda_ewc is not None else self.config.LAMBDA_EWC
        alpha_distill = alpha_distill if alpha_distill is not None else self.config.ALPHA_DISTILL
        temperature = temperature or self.config.TEMPERATURE

        # Compute Fisher if using EWC
        if use_ewc and self.fisher is None:
            if verbose:
                print("Computing Fisher Information Matrix...")
            # Use friend data for Fisher computation
            combined_loader = self.friend_loaders[0] if self.friend_loaders else self.forget_loader
            self.compute_fisher(combined_loader)

        # Optimizer
        optimizer = optim.Adam(self.model.parameters(), lr=lr)

        # Create cyclic iterator for forget loader
        forget_iter = cycle(self.forget_loader)

        # Training history
        history = {
            'epoch': [],
            'total_loss': [],
            'forget_loss': [],
            'preserve_loss': [],
            'reg_loss': [],
        }

        # Training loop
        for epoch in range(1, epochs + 1):
            self.model.train()

            epoch_stats = {
                'total_loss': 0.0,
                'forget_loss': 0.0,
                'preserve_loss': 0.0,
                'reg_loss': 0.0,
                'num_batches': 0,
            }

            # Use friend loaders as main iterator
            if self.friend_loaders:
                main_loader = self.friend_loaders[0]  # Primary friend
                other_friend_iters = [cycle(loader) for loader in self.friend_loaders[1:]]
            else:
                main_loader = self.forget_loader
                other_friend_iters = []

            pbar = tqdm(main_loader, desc=f"Epoch {epoch}/{epochs}", disable=not verbose)

            for batch_idx, (x_friend, y_friend) in enumerate(pbar):
                # Get forget batch
                x_forget, y_forget = next(forget_iter)
                x_forget = x_forget.to(self.device)
                y_forget = y_forget.to(self.device)
                x_friend = x_friend.to(self.device)
                y_friend = y_friend.to(self.device)

                # ==========================================
                # 1. Forget Loss (Negative Cross-Entropy)
                # ==========================================
                logits_forget = self.model(x_forget)
                loss_forget = -F.cross_entropy(logits_forget, y_forget)

                # ==========================================
                # 2. Preservation Loss (CE + KD)
                # ==========================================
                logits_friend = self.model(x_friend)

                # Cross-entropy loss
                loss_ce = F.cross_entropy(logits_friend, y_friend)

                # Knowledge distillation loss
                with torch.no_grad():
                    teacher_logits = self.teacher(x_friend)
                loss_kd = self.kl_divergence_loss(logits_friend, teacher_logits, temperature)

                loss_preserve = loss_ce + alpha_distill * loss_kd

                # Add losses from other friend clients
                for friend_iter in other_friend_iters:
                    x_other, y_other = next(friend_iter)
                    x_other = x_other.to(self.device)
                    y_other = y_other.to(self.device)

                    logits_other = self.model(x_other)
                    loss_preserve += F.cross_entropy(logits_other, y_other)

                    with torch.no_grad():
                        teacher_other = self.teacher(x_other)
                    loss_preserve += alpha_distill * self.kl_divergence_loss(
                        logits_other, teacher_other, temperature
                    )

                # ==========================================
                # 3. Regularization Loss (EWC or L2)
                # ==========================================
                if use_ewc:
                    loss_reg = self.ewc_loss()
                else:
                    loss_reg = self.l2_regularization()

                # ==========================================
                # Total Loss
                # ==========================================
                total_loss = (
                    lambda_forget * loss_forget +
                    lambda_preserve * loss_preserve +
                    lambda_ewc * loss_reg
                )

                # Backward pass
                optimizer.zero_grad()
                total_loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                optimizer.step()

                # Update stats
                epoch_stats['total_loss'] += total_loss.item()
                epoch_stats['forget_loss'] += loss_forget.item()
                epoch_stats['preserve_loss'] += loss_preserve.item()
                epoch_stats['reg_loss'] += loss_reg.item()
                epoch_stats['num_batches'] += 1

                # Update progress bar
                pbar.set_postfix({
                    'loss': f"{total_loss.item():.4f}",
                    'forget': f"{loss_forget.item():.4f}",
                    'preserve': f"{loss_preserve.item():.4f}",
                })

            # Epoch summary
            n = max(1, epoch_stats['num_batches'])
            history['epoch'].append(epoch)
            history['total_loss'].append(epoch_stats['total_loss'] / n)
            history['forget_loss'].append(epoch_stats['forget_loss'] / n)
            history['preserve_loss'].append(epoch_stats['preserve_loss'] / n)
            history['reg_loss'].append(epoch_stats['reg_loss'] / n)

            if verbose:
                print(f"[Epoch {epoch}] "
                      f"Total: {history['total_loss'][-1]:.4f} | "
                      f"Forget: {history['forget_loss'][-1]:.4f} | "
                      f"Preserve: {history['preserve_loss'][-1]:.4f} | "
                      f"Reg: {history['reg_loss'][-1]:.4f}")

        return history

    def get_unlearned_model(self) -> nn.Module:
        """Get the unlearned model"""
        return self.model


class FederatedUnlearningEvaluator:
    """
    Evaluator for Federated Unlearning

    Measures:
    - Test accuracy
    - Forget client accuracy (should be low)
    - Friend client accuracy (should be preserved)
    - Membership Inference Attack (MIA) AUC
    """

    def __init__(self, model: nn.Module, device: torch.device):
        self.model = model
        self.device = device

    def evaluate_accuracy(self, data_loader: DataLoader) -> Tuple[float, float]:
        """
        Evaluate accuracy on given data

        Returns:
            (loss, accuracy)
        """
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for images, labels in data_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.model(images)
                loss = F.cross_entropy(outputs, labels)

                total_loss += loss.item() * images.size(0)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        avg_loss = total_loss / total if total > 0 else 0.0
        accuracy = correct / total if total > 0 else 0.0

        return avg_loss, accuracy

    def get_per_sample_losses(self, data_loader: DataLoader) -> np.ndarray:
        """Get per-sample losses for MIA evaluation"""
        self.model.eval()
        losses = []

        with torch.no_grad():
            for images, labels in data_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.model(images)
                loss = F.cross_entropy(outputs, labels, reduction='none')
                losses.extend(loss.cpu().numpy().tolist())

        return np.array(losses)

    def compute_mia_auc(
        self,
        member_loader: DataLoader,
        nonmember_loader: DataLoader,
    ) -> float:
        """
        Compute Membership Inference Attack AUC

        Lower AUC (closer to 0.5) means better unlearning

        Args:
            member_loader: DataLoader for data that was trained on (forget set)
            nonmember_loader: DataLoader for data that was not trained on (test set)

        Returns:
            MIA AUC score
        """
        from sklearn.metrics import roc_auc_score

        member_losses = self.get_per_sample_losses(member_loader)
        nonmember_losses = self.get_per_sample_losses(nonmember_loader)

        # Labels: 1 for member, 0 for non-member
        y_true = np.concatenate([
            np.ones(len(member_losses)),
            np.zeros(len(nonmember_losses))
        ])

        # Scores: negative loss (lower loss = more likely member)
        scores = -np.concatenate([member_losses, nonmember_losses])

        try:
            auc = roc_auc_score(y_true, scores)
        except Exception:
            auc = 0.5

        return auc

    def full_evaluation(
        self,
        test_loader: DataLoader,
        forget_loader: DataLoader,
        friend_loaders: List[DataLoader],
        baseline_model: nn.Module = None,
    ) -> Dict:
        """
        Full evaluation of unlearning

        Args:
            test_loader: Test set DataLoader
            forget_loader: Forget client DataLoader
            friend_loaders: List of friend client DataLoaders
            baseline_model: Original model for comparison

        Returns:
            Dictionary with evaluation results
        """
        results = {}

        # Test accuracy
        test_loss, test_acc = self.evaluate_accuracy(test_loader)
        results['test_loss'] = test_loss
        results['test_accuracy'] = test_acc

        # Forget client accuracy (should be low after unlearning)
        forget_loss, forget_acc = self.evaluate_accuracy(forget_loader)
        results['forget_loss'] = forget_loss
        results['forget_accuracy'] = forget_acc

        # Friend client accuracies (should be preserved)
        friend_accs = []
        for i, loader in enumerate(friend_loaders):
            _, acc = self.evaluate_accuracy(loader)
            friend_accs.append(acc)
            results[f'friend_{i}_accuracy'] = acc
        results['avg_friend_accuracy'] = np.mean(friend_accs) if friend_accs else 0.0

        # MIA AUC
        mia_auc = self.compute_mia_auc(forget_loader, test_loader)
        results['mia_auc'] = mia_auc

        # Comparison with baseline if provided
        if baseline_model is not None:
            baseline_evaluator = FederatedUnlearningEvaluator(baseline_model, self.device)
            _, baseline_test_acc = baseline_evaluator.evaluate_accuracy(test_loader)
            _, baseline_forget_acc = baseline_evaluator.evaluate_accuracy(forget_loader)

            results['baseline_test_accuracy'] = baseline_test_acc
            results['baseline_forget_accuracy'] = baseline_forget_acc
            results['test_accuracy_drop'] = baseline_test_acc - test_acc
            results['forget_accuracy_drop'] = baseline_forget_acc - forget_acc

        return results
