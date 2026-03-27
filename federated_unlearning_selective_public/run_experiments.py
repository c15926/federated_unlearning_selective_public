#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Run comprehensive experiments for Federated Unlearning with Selective Preservation

Experiments:
1. Lambda sweep (preservation weight)
2. Different forget/friend client combinations
3. Multiple datasets (MNIST, CIFAR10, CIFAR100)
4. Non-IID heterogeneity levels
"""

import subprocess
import os
import json
import argparse
from datetime import datetime
import itertools


def run_command(cmd, gpu_id=0):
    """Run a command and return the result"""
    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = str(gpu_id)
    print(f"\n{'='*60}")
    print(f"Running: {' '.join(cmd)}")
    print(f"{'='*60}")
    result = subprocess.run(cmd, capture_output=False, text=True, env=env)
    return result.returncode


def experiment_lambda_sweep(args):
    """Experiment 1: Lambda preservation weight sweep"""
    print("\n" + "=" * 60)
    print("EXPERIMENT: Lambda Preservation Weight Sweep")
    print("=" * 60)

    lambda_values = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]

    for lambda_val in lambda_values:
        exp_name = f"lambda_sweep/{args.dataset}_lambda{lambda_val}"
        cmd = [
            'python', 'main.py',
            '--dataset', args.dataset,
            '--forget_client', str(args.forget_client),
            '--friend_clients', args.friend_clients,
            '--lambda_preserve', str(lambda_val),
            '--fl_rounds', str(args.fl_rounds),
            '--unlearn_epochs', str(args.unlearn_epochs),
            '--exp_name', exp_name,
            '--gpu', str(args.gpu),
        ]
        run_command(cmd, args.gpu)


def experiment_client_combinations(args):
    """Experiment 2: Different forget/friend client combinations"""
    print("\n" + "=" * 60)
    print("EXPERIMENT: Client Combinations")
    print("=" * 60)

    # Different forget clients with fixed friend clients
    forget_clients = [0, 1, 2, 3, 4]
    friend_configs = ['1,2,3', '2,3,4', '0,2,4']

    for forget_client, friend_clients in itertools.product(forget_clients[:3], friend_configs[:2]):
        # Skip if forget client is in friend clients
        friend_list = [int(c) for c in friend_clients.split(',')]
        if forget_client in friend_list:
            continue

        exp_name = f"client_combo/{args.dataset}_f{forget_client}_fr{'_'.join(friend_clients.split(','))}"
        cmd = [
            'python', 'main.py',
            '--dataset', args.dataset,
            '--forget_client', str(forget_client),
            '--friend_clients', friend_clients,
            '--lambda_preserve', str(args.lambda_preserve),
            '--fl_rounds', str(args.fl_rounds),
            '--unlearn_epochs', str(args.unlearn_epochs),
            '--exp_name', exp_name,
            '--gpu', str(args.gpu),
        ]
        run_command(cmd, args.gpu)


def experiment_datasets(args):
    """Experiment 3: Multiple datasets"""
    print("\n" + "=" * 60)
    print("EXPERIMENT: Multiple Datasets")
    print("=" * 60)

    datasets = ['MNIST', 'CIFAR10', 'CIFAR100']

    for dataset in datasets:
        exp_name = f"datasets/{dataset}_lambda{args.lambda_preserve}"
        cmd = [
            'python', 'main.py',
            '--dataset', dataset,
            '--forget_client', str(args.forget_client),
            '--friend_clients', args.friend_clients,
            '--lambda_preserve', str(args.lambda_preserve),
            '--fl_rounds', str(args.fl_rounds),
            '--unlearn_epochs', str(args.unlearn_epochs),
            '--exp_name', exp_name,
            '--gpu', str(args.gpu),
        ]
        run_command(cmd, args.gpu)


def experiment_noniid(args):
    """Experiment 4: Non-IID heterogeneity levels"""
    print("\n" + "=" * 60)
    print("EXPERIMENT: Non-IID Heterogeneity Levels")
    print("=" * 60)

    alpha_values = [0.1, 0.3, 0.5, 1.0, 10.0]  # Lower = more heterogeneous

    for alpha in alpha_values:
        exp_name = f"noniid/{args.dataset}_alpha{alpha}"
        cmd = [
            'python', 'main.py',
            '--dataset', args.dataset,
            '--forget_client', str(args.forget_client),
            '--friend_clients', args.friend_clients,
            '--lambda_preserve', str(args.lambda_preserve),
            '--dirichlet_alpha', str(alpha),
            '--fl_rounds', str(args.fl_rounds),
            '--unlearn_epochs', str(args.unlearn_epochs),
            '--exp_name', exp_name,
            '--gpu', str(args.gpu),
        ]
        run_command(cmd, args.gpu)


def main():
    parser = argparse.ArgumentParser(description='Run Federated Unlearning Experiments')

    parser.add_argument('--experiment', type=str, default='all',
                        choices=['all', 'lambda', 'clients', 'datasets', 'noniid'])
    parser.add_argument('--dataset', type=str, default='CIFAR10')
    parser.add_argument('--forget_client', type=int, default=0)
    parser.add_argument('--friend_clients', type=str, default='1,2,3')
    parser.add_argument('--lambda_preserve', type=float, default=2.0)
    parser.add_argument('--fl_rounds', type=int, default=20)
    parser.add_argument('--unlearn_epochs', type=int, default=5)
    parser.add_argument('--gpu', type=int, default=0)

    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("FEDERATED UNLEARNING EXPERIMENTS")
    print("=" * 60)
    print(f"Experiment: {args.experiment}")
    print(f"Dataset: {args.dataset}")
    print(f"GPU: {args.gpu}")
    print("=" * 60)

    if args.experiment == 'all':
        experiment_lambda_sweep(args)
        experiment_client_combinations(args)
        experiment_datasets(args)
        experiment_noniid(args)
    elif args.experiment == 'lambda':
        experiment_lambda_sweep(args)
    elif args.experiment == 'clients':
        experiment_client_combinations(args)
    elif args.experiment == 'datasets':
        experiment_datasets(args)
    elif args.experiment == 'noniid':
        experiment_noniid(args)

    print("\n" + "=" * 60)
    print("ALL EXPERIMENTS COMPLETED!")
    print("=" * 60)


if __name__ == "__main__":
    main()
