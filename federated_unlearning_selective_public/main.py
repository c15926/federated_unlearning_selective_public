#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Federated Unlearning with Selective Preservation - Main Experiment Script

This script implements:
1. Federated Learning training (FedAvg)
2. Selective unlearning of target client's data
3. Preservation of friend clients' performance
4. Comprehensive evaluation

Usage:
    python main.py --dataset CIFAR10 --forget_client 0 --friend_clients 1,2,3 --lambda_preserve 2.0
"""

import argparse
import os
import json
import random
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from datetime import datetime

from config import get_config
from models import get_model, clone_model, count_parameters
from data_utils import (
    get_dataset, dirichlet_partition, iid_partition,
    print_data_distribution
)
from fl_trainer import FLClient, FLServer
from federated_unlearning import FederatedUnlearner, FederatedUnlearningEvaluator


def seed_everything(seed):
    """Set random seeds for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def parse_args():
    parser = argparse.ArgumentParser(description='Federated Unlearning with Selective Preservation')

    # Dataset
    parser.add_argument('--dataset', type=str, default='CIFAR10',
                        choices=['MNIST', 'CIFAR10', 'CIFAR100'])
    parser.add_argument('--data_dir', type=str, default='../datasets')

    # Federated Learning
    parser.add_argument('--num_clients', type=int, default=10)
    parser.add_argument('--fl_rounds', type=int, default=20)
    parser.add_argument('--local_epochs', type=int, default=2)
    parser.add_argument('--non_iid', action='store_true', default=True)
    parser.add_argument('--dirichlet_alpha', type=float, default=0.5)

    # Unlearning
    parser.add_argument('--forget_client', type=int, default=0,
                        help='Client ID to unlearn')
    parser.add_argument('--friend_clients', type=str, default='1,2,3',
                        help='Comma-separated friend client IDs')
    parser.add_argument('--unlearn_epochs', type=int, default=5)
    parser.add_argument('--unlearn_lr', type=float, default=1e-4)

    # Loss weights
    parser.add_argument('--lambda_forget', type=float, default=1.0)
    parser.add_argument('--lambda_preserve', type=float, default=2.0)
    parser.add_argument('--lambda_ewc', type=float, default=1e-3)
    parser.add_argument('--alpha_distill', type=float, default=0.5)
    parser.add_argument('--temperature', type=float, default=2.0)

    # Training
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=0.01)

    # Device
    parser.add_argument('--gpu', type=int, default=0)

    # Output
    parser.add_argument('--output_dir', type=str, default='./outputs')
    parser.add_argument('--exp_name', type=str, default=None)

    # Misc
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--verbose', action='store_true', default=True)

    return parser.parse_args()


def main():
    args = parse_args()

    # Setup
    seed_everything(args.seed)
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # Parse friend clients
    friend_clients = [int(c) for c in args.friend_clients.split(',')]

    # Get config and update with args
    config = get_config(args.dataset)
    config.NUM_CLIENTS = args.num_clients
    config.FL_ROUNDS = args.fl_rounds
    config.LOCAL_EPOCHS = args.local_epochs
    config.NON_IID = args.non_iid
    config.DIRICHLET_ALPHA = args.dirichlet_alpha
    config.BATCH_SIZE = args.batch_size
    config.LEARNING_RATE = args.lr
    config.FORGET_CLIENT = args.forget_client
    config.FRIEND_CLIENTS = friend_clients
    config.UNLEARN_EPOCHS = args.unlearn_epochs
    config.UNLEARN_LR = args.unlearn_lr
    config.LAMBDA_FORGET = args.lambda_forget
    config.LAMBDA_PRESERVE = args.lambda_preserve
    config.LAMBDA_EWC = args.lambda_ewc
    config.ALPHA_DISTILL = args.alpha_distill
    config.TEMPERATURE = args.temperature
    config.DATA_DIR = args.data_dir

    # Create output directory
    if args.exp_name is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.exp_name = f"{args.dataset}_forget{args.forget_client}_lambda{args.lambda_preserve}_{timestamp}"

    output_dir = os.path.join(args.output_dir, args.exp_name)
    os.makedirs(output_dir, exist_ok=True)

    print("\n" + "=" * 60)
    print("Federated Unlearning with Selective Preservation")
    print("=" * 60)
    print(f"Dataset: {args.dataset}")
    print(f"Num Clients: {args.num_clients}")
    print(f"Forget Client: {args.forget_client}")
    print(f"Friend Clients: {friend_clients}")
    print(f"Lambda Preserve: {args.lambda_preserve}")
    print(f"Non-IID: {args.non_iid} (alpha={args.dirichlet_alpha})")
    print("=" * 60)

    # ==========================================
    # 1. Load Data and Partition
    # ==========================================
    print("\n[Step 1] Loading and partitioning data...")

    train_dataset = get_dataset(args.dataset, args.data_dir, train=True)
    test_dataset = get_dataset(args.dataset, args.data_dir, train=False)

    # Partition data
    if args.non_iid:
        client_indices = dirichlet_partition(
            train_dataset, args.num_clients, args.dirichlet_alpha,
            config.NUM_CLASSES, seed=args.seed
        )
    else:
        client_indices = iid_partition(train_dataset, args.num_clients, seed=args.seed)

    print_data_distribution(client_indices, train_dataset, config.NUM_CLASSES, args.num_clients)

    # ==========================================
    # 2. Federated Learning Training
    # ==========================================
    print("\n[Step 2] Federated Learning Training...")

    # Initialize server
    server = FLServer(config, device)
    print(f"Model parameters: {count_parameters(server.global_model):,}")

    # Add clients
    for client_id in range(args.num_clients):
        client = FLClient(
            client_id, train_dataset, client_indices[client_id],
            device, config
        )
        server.add_client(client)

    # Training rounds
    fl_history = {'round': [], 'loss': [], 'accuracy': []}

    for round_num in range(1, config.FL_ROUNDS + 1):
        loss, selected = server.train_round()
        accuracy = server.evaluate(test_dataset)

        fl_history['round'].append(round_num)
        fl_history['loss'].append(loss)
        fl_history['accuracy'].append(accuracy)

        if args.verbose and round_num % 5 == 0:
            print(f"Round {round_num:3d}/{config.FL_ROUNDS} | "
                  f"Loss: {loss:.4f} | Accuracy: {accuracy:.4f}")

    print(f"\nFL Training Complete! Final Accuracy: {fl_history['accuracy'][-1]:.4f}")

    # Save baseline model
    baseline_model = clone_model(server.global_model)
    baseline_path = os.path.join(output_dir, "baseline_model.pt")
    torch.save(baseline_model.state_dict(), baseline_path)

    # ==========================================
    # 3. Evaluate Baseline (Before Unlearning)
    # ==========================================
    print("\n[Step 3] Evaluating Baseline Model...")

    test_loader = DataLoader(test_dataset, batch_size=config.BATCH_SIZE, shuffle=False)

    # Create data loaders for each client
    forget_loader = DataLoader(
        Subset(train_dataset, client_indices[args.forget_client]),
        batch_size=config.BATCH_SIZE, shuffle=False
    )

    friend_loaders = [
        DataLoader(
            Subset(train_dataset, client_indices[c]),
            batch_size=config.BATCH_SIZE, shuffle=False
        )
        for c in friend_clients
    ]

    baseline_evaluator = FederatedUnlearningEvaluator(baseline_model, device)
    baseline_results = baseline_evaluator.full_evaluation(
        test_loader, forget_loader, friend_loaders
    )

    print(f"\nBaseline Results:")
    print(f"  Test Accuracy: {baseline_results['test_accuracy']:.4f}")
    print(f"  Forget Client Accuracy: {baseline_results['forget_accuracy']:.4f}")
    print(f"  Avg Friend Accuracy: {baseline_results['avg_friend_accuracy']:.4f}")
    print(f"  MIA AUC: {baseline_results['mia_auc']:.4f}")

    # ==========================================
    # 4. Federated Unlearning
    # ==========================================
    print("\n[Step 4] Federated Unlearning...")

    # Create training loaders (with shuffle)
    forget_train_loader = DataLoader(
        Subset(train_dataset, client_indices[args.forget_client]),
        batch_size=config.BATCH_SIZE, shuffle=True
    )

    friend_train_loaders = [
        DataLoader(
            Subset(train_dataset, client_indices[c]),
            batch_size=config.BATCH_SIZE, shuffle=True
        )
        for c in friend_clients
    ]

    # Initialize unlearner
    unlearner = FederatedUnlearner(
        model=baseline_model,
        forget_loader=forget_train_loader,
        friend_loaders=friend_train_loaders,
        device=device,
        config=config,
        teacher_model=baseline_model,  # Use baseline as teacher
    )

    # Perform unlearning
    unlearn_history = unlearner.unlearn(
        epochs=config.UNLEARN_EPOCHS,
        lr=config.UNLEARN_LR,
        lambda_forget=config.LAMBDA_FORGET,
        lambda_preserve=config.LAMBDA_PRESERVE,
        lambda_ewc=config.LAMBDA_EWC,
        alpha_distill=config.ALPHA_DISTILL,
        temperature=config.TEMPERATURE,
        use_ewc=True,
        verbose=args.verbose,
    )

    # Get unlearned model
    unlearned_model = unlearner.get_unlearned_model()

    # Save unlearned model
    unlearned_path = os.path.join(output_dir, "unlearned_model.pt")
    torch.save(unlearned_model.state_dict(), unlearned_path)

    # ==========================================
    # 5. Evaluate After Unlearning
    # ==========================================
    print("\n[Step 5] Evaluating Unlearned Model...")

    unlearned_evaluator = FederatedUnlearningEvaluator(unlearned_model, device)
    unlearned_results = unlearned_evaluator.full_evaluation(
        test_loader, forget_loader, friend_loaders, baseline_model
    )

    print(f"\nUnlearned Model Results:")
    print(f"  Test Accuracy: {unlearned_results['test_accuracy']:.4f} "
          f"(Drop: {unlearned_results['test_accuracy_drop']:.4f})")
    print(f"  Forget Client Accuracy: {unlearned_results['forget_accuracy']:.4f} "
          f"(Drop: {unlearned_results['forget_accuracy_drop']:.4f})")
    print(f"  Avg Friend Accuracy: {unlearned_results['avg_friend_accuracy']:.4f}")
    print(f"  MIA AUC: {unlearned_results['mia_auc']:.4f} "
          f"(Baseline: {baseline_results['mia_auc']:.4f})")

    # ==========================================
    # 6. Summary and Save Results
    # ==========================================
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)

    summary = {
        'config': {
            'dataset': args.dataset,
            'num_clients': args.num_clients,
            'forget_client': args.forget_client,
            'friend_clients': friend_clients,
            'fl_rounds': args.fl_rounds,
            'unlearn_epochs': args.unlearn_epochs,
            'lambda_forget': args.lambda_forget,
            'lambda_preserve': args.lambda_preserve,
            'lambda_ewc': args.lambda_ewc,
            'alpha_distill': args.alpha_distill,
            'non_iid': args.non_iid,
            'dirichlet_alpha': args.dirichlet_alpha,
        },
        'baseline': baseline_results,
        'unlearned': unlearned_results,
        'fl_history': fl_history,
        'unlearn_history': unlearn_history,
    }

    # Key metrics
    forget_drop = baseline_results['forget_accuracy'] - unlearned_results['forget_accuracy']
    friend_preserve = unlearned_results['avg_friend_accuracy']
    mia_improvement = baseline_results['mia_auc'] - unlearned_results['mia_auc']

    print(f"Forget Accuracy Drop: {forget_drop:.4f} (Higher is better)")
    print(f"Friend Accuracy Preserved: {friend_preserve:.4f} (Higher is better)")
    print(f"MIA AUC Improvement: {mia_improvement:.4f} (Higher is better, target: 0.5)")
    print(f"Test Accuracy Drop: {unlearned_results['test_accuracy_drop']:.4f} (Lower is better)")

    # Save results
    results_path = os.path.join(output_dir, "results.json")
    with open(results_path, 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"\nResults saved to: {output_dir}")
    print("=" * 60)

    return summary


if __name__ == "__main__":
    main()
