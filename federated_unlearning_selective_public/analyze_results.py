#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Analyze experimental results for Federated Unlearning with Selective Preservation
"""

import os
import json
import glob
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import argparse
from collections import defaultdict


def load_all_results(output_dir):
    """Load all results from output directory"""
    results = []

    # Find all results.json files
    pattern = os.path.join(output_dir, '**', 'results.json')
    result_files = glob.glob(pattern, recursive=True)

    for result_file in result_files:
        with open(result_file, 'r') as f:
            data = json.load(f)

        # Extract experiment name from path
        exp_name = os.path.basename(os.path.dirname(result_file))
        data['exp_name'] = exp_name

        results.append(data)

    return results


def create_summary_table(results):
    """Create summary table from results"""
    rows = []

    for r in results:
        config = r.get('config', {})
        baseline = r.get('baseline', {})
        unlearned = r.get('unlearned', {})

        row = {
            'exp_name': r.get('exp_name', ''),
            'dataset': config.get('dataset', ''),
            'forget_client': config.get('forget_client', ''),
            'friend_clients': str(config.get('friend_clients', '')),
            'lambda_preserve': config.get('lambda_preserve', ''),
            'dirichlet_alpha': config.get('dirichlet_alpha', ''),

            # Baseline
            'baseline_test_acc': baseline.get('test_accuracy', 0),
            'baseline_forget_acc': baseline.get('forget_accuracy', 0),
            'baseline_friend_acc': baseline.get('avg_friend_accuracy', 0),
            'baseline_mia_auc': baseline.get('mia_auc', 0),

            # Unlearned
            'unlearn_test_acc': unlearned.get('test_accuracy', 0),
            'unlearn_forget_acc': unlearned.get('forget_accuracy', 0),
            'unlearn_friend_acc': unlearned.get('avg_friend_accuracy', 0),
            'unlearn_mia_auc': unlearned.get('mia_auc', 0),

            # Improvements
            'forget_acc_drop': baseline.get('forget_accuracy', 0) - unlearned.get('forget_accuracy', 0),
            'test_acc_drop': baseline.get('test_accuracy', 0) - unlearned.get('test_accuracy', 0),
            'mia_improvement': baseline.get('mia_auc', 0) - unlearned.get('mia_auc', 0),
        }
        rows.append(row)

    df = pd.DataFrame(rows)
    return df


def plot_lambda_sweep(df, output_dir):
    """Plot lambda sweep results"""
    lambda_df = df[df['exp_name'].str.contains('lambda')]
    if lambda_df.empty:
        return

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # Plot 1: Forget accuracy vs lambda
    ax = axes[0, 0]
    ax.plot(lambda_df['lambda_preserve'], lambda_df['unlearn_forget_acc'], 'o-', label='Unlearned')
    ax.axhline(y=lambda_df['baseline_forget_acc'].mean(), color='r', linestyle='--', label='Baseline')
    ax.set_xlabel('Lambda (Preservation Weight)')
    ax.set_ylabel('Forget Client Accuracy')
    ax.set_title('Forget Accuracy vs Lambda')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Plot 2: Friend accuracy vs lambda
    ax = axes[0, 1]
    ax.plot(lambda_df['lambda_preserve'], lambda_df['unlearn_friend_acc'], 'o-', label='Unlearned')
    ax.axhline(y=lambda_df['baseline_friend_acc'].mean(), color='r', linestyle='--', label='Baseline')
    ax.set_xlabel('Lambda (Preservation Weight)')
    ax.set_ylabel('Friend Client Accuracy')
    ax.set_title('Friend Accuracy vs Lambda')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Plot 3: MIA AUC vs lambda
    ax = axes[1, 0]
    ax.plot(lambda_df['lambda_preserve'], lambda_df['unlearn_mia_auc'], 'o-', label='Unlearned')
    ax.axhline(y=0.5, color='g', linestyle='--', label='Ideal (0.5)')
    ax.axhline(y=lambda_df['baseline_mia_auc'].mean(), color='r', linestyle='--', label='Baseline')
    ax.set_xlabel('Lambda (Preservation Weight)')
    ax.set_ylabel('MIA AUC')
    ax.set_title('MIA AUC vs Lambda (Lower is Better)')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Plot 4: Trade-off curve
    ax = axes[1, 1]
    scatter = ax.scatter(
        lambda_df['forget_acc_drop'],
        lambda_df['unlearn_friend_acc'],
        c=lambda_df['lambda_preserve'],
        cmap='viridis',
        s=100
    )
    plt.colorbar(scatter, ax=ax, label='Lambda')
    ax.set_xlabel('Forget Accuracy Drop (Higher is Better)')
    ax.set_ylabel('Friend Accuracy Preserved')
    ax.set_title('Trade-off: Forgetting vs Preservation')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'lambda_sweep_analysis.pdf'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(output_dir, 'lambda_sweep_analysis.png'), dpi=300, bbox_inches='tight')
    plt.close()

    print(f"Saved: lambda_sweep_analysis.pdf/png")


def plot_comparison_bar(df, output_dir):
    """Plot comparison bar charts"""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Prepare data
    metrics = ['test_acc', 'forget_acc', 'friend_acc']
    titles = ['Test Accuracy', 'Forget Accuracy', 'Friend Accuracy']

    for idx, (metric, title) in enumerate(zip(metrics, titles)):
        ax = axes[idx]

        baseline_col = f'baseline_{metric}'
        unlearn_col = f'unlearn_{metric}'

        x = range(len(df))
        width = 0.35

        bars1 = ax.bar([i - width/2 for i in x], df[baseline_col], width, label='Baseline', color='steelblue')
        bars2 = ax.bar([i + width/2 for i in x], df[unlearn_col], width, label='Unlearned', color='coral')

        ax.set_xlabel('Experiment')
        ax.set_ylabel('Accuracy')
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels([f"Exp{i}" for i in x], rotation=45)
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'comparison_bar.pdf'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(output_dir, 'comparison_bar.png'), dpi=300, bbox_inches='tight')
    plt.close()

    print(f"Saved: comparison_bar.pdf/png")


def generate_latex_table(df, output_dir):
    """Generate LaTeX table for paper"""
    # Select key columns
    table_df = df[[
        'dataset', 'lambda_preserve',
        'baseline_forget_acc', 'unlearn_forget_acc',
        'baseline_friend_acc', 'unlearn_friend_acc',
        'baseline_mia_auc', 'unlearn_mia_auc'
    ]].copy()

    # Rename columns
    table_df.columns = [
        'Dataset', '$\\lambda$',
        'Forget (Base)', 'Forget (Ours)',
        'Friend (Base)', 'Friend (Ours)',
        'MIA (Base)', 'MIA (Ours)'
    ]

    # Format percentages
    for col in table_df.columns[2:]:
        table_df[col] = table_df[col].apply(lambda x: f'{x*100:.1f}\\%')

    # Generate LaTeX
    latex = table_df.to_latex(index=False, escape=False)

    # Save
    latex_path = os.path.join(output_dir, 'results_table.tex')
    with open(latex_path, 'w') as f:
        f.write(latex)

    print(f"Saved: results_table.tex")


def main():
    parser = argparse.ArgumentParser(description='Analyze Federated Unlearning Results')
    parser.add_argument('--output_dir', type=str, default='./outputs')
    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("ANALYZING FEDERATED UNLEARNING RESULTS")
    print("=" * 60)

    # Load results
    results = load_all_results(args.output_dir)

    if not results:
        print(f"No results found in {args.output_dir}")
        return

    print(f"Found {len(results)} experiment results")

    # Create summary table
    df = create_summary_table(results)

    # Save summary CSV
    csv_path = os.path.join(args.output_dir, 'summary.csv')
    df.to_csv(csv_path, index=False)
    print(f"Saved: summary.csv")

    # Print summary
    print("\n" + "-" * 60)
    print("SUMMARY")
    print("-" * 60)
    print(df[['exp_name', 'dataset', 'lambda_preserve',
              'forget_acc_drop', 'unlearn_friend_acc', 'unlearn_mia_auc']].to_string())

    # Generate plots
    plot_lambda_sweep(df, args.output_dir)
    plot_comparison_bar(df, args.output_dir)
    generate_latex_table(df, args.output_dir)

    print("\n" + "=" * 60)
    print("ANALYSIS COMPLETE!")
    print("=" * 60)


if __name__ == "__main__":
    main()
