# Federated Unlearning with Selective Preservation

**Selective unlearning in federated learning: forget specific client's data while preserving friend clients' performance**

## Overview

This project implements a novel approach to machine unlearning in federated learning environments. The key innovation is **selective preservation** - when unlearning a target client's data, we actively preserve the performance on "friend" clients.

### Key Features

1. **Friend-Preservation Loss**: Novel loss function that balances forgetting with preservation
2. **EWC Integration**: Elastic Weight Consolidation prevents catastrophic forgetting
3. **Knowledge Distillation**: Teacher-student framework maintains friend client performance
4. **Comprehensive Evaluation**: MIA (Membership Inference Attack) based unlearning verification

---

## Method

### Loss Function

```
L_total = λ_forget * L_forget + λ_preserve * L_preserve + λ_ewc * L_ewc

L_forget:   -CE(model(x_forget), y_forget)           # Negative gradient (gradient ascent)
L_preserve: CE(model(x_friend), y_friend)            # Cross-entropy
            + α * KL(model(x_friend), teacher(x_friend))  # Knowledge distillation
L_ewc:      Σ F_i * (θ - θ*)²                        # Elastic Weight Consolidation
```

### Algorithm

1. **FL Training**: Standard FedAvg training with all clients
2. **Baseline Evaluation**: Evaluate global model on all clients
3. **Selective Unlearning**:
   - Apply negative gradient on forget client's data (increase loss)
   - Apply preservation loss on friend clients' data (maintain accuracy)
   - Use EWC regularization to prevent parameter drift
4. **Evaluation**: Measure forget accuracy drop, friend accuracy preservation, MIA AUC

---

## Installation

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/federated_unlearning_selective.git
cd federated_unlearning_selective

# Create conda environment
conda create -n fed_unlearn python=3.9
conda activate fed_unlearn

# Install dependencies
pip install -r requirements.txt
```

**Requirements:**
- Python 3.9+
- PyTorch 2.0+
- CUDA 11.x or 12.x (optional, for GPU acceleration)
- scikit-learn, matplotlib, tqdm

---

## Quick Start

### 1. Single Experiment

```bash
python main.py \
    --dataset CIFAR10 \
    --forget_client 0 \
    --friend_clients 1,2,3 \
    --lambda_preserve 2.0 \
    --fl_rounds 20 \
    --unlearn_epochs 5 \
    --gpu 0
```

### 2. Run Experiments

```bash
# Lambda sweep experiment
python run_experiments.py --experiment lambda --dataset CIFAR10 --gpu 0

# Client combination experiment
python run_experiments.py --experiment clients --dataset CIFAR10 --gpu 0

# Multiple datasets experiment
python run_experiments.py --experiment datasets --gpu 0

# Non-IID heterogeneity experiment
python run_experiments.py --experiment noniid --dataset CIFAR10 --gpu 0
```

### 3. Analyze Results

```bash
python analyze_results.py --output_dir ./outputs
```

---

## Project Structure

```
federated_unlearning_selective/
├── config.py                 # Configuration settings
├── models.py                 # CNN model architectures
├── data_utils.py             # Data loading, Non-IID partitioning
├── fl_trainer.py             # Federated Learning (FedAvg)
├── federated_unlearning.py   # Core unlearning module
├── advanced_unlearning.py    # Advanced unlearning methods
├── main.py                   # Main experiment script
├── run_experiments.py        # Batch experiment runner
├── analyze_results.py        # Result analysis and visualization
├── requirements.txt          # Python dependencies
└── README.md
```

---

## Key Parameters

| Parameter | Description | Default | Recommended |
|-----------|-------------|---------|-------------|
| `lambda_preserve` | Friend preservation weight | 2.0 | 1.5 ~ 3.0 |
| `lambda_forget` | Forget (negative gradient) weight | 1.0 | 0.5 ~ 1.5 |
| `lambda_ewc` | EWC regularization weight | 1e-3 | 1e-4 ~ 1e-2 |
| `alpha_distill` | Knowledge distillation weight | 0.5 | 0.3 ~ 0.7 |
| `temperature` | KD temperature | 2.0 | 2.0 ~ 4.0 |
| `unlearn_epochs` | Unlearning epochs | 5 | 3 ~ 10 |
| `unlearn_lr` | Unlearning learning rate | 1e-4 | 1e-5 ~ 1e-3 |
| `dirichlet_alpha` | Non-IID heterogeneity | 0.5 | 0.1 ~ 1.0 |

---

## Evaluation Metrics

| Metric | Description | Target |
|--------|-------------|--------|
| **Forget Accuracy Drop** | Baseline - Unlearned accuracy on forget client | Higher ↑ |
| **Friend Accuracy** | Unlearned model accuracy on friend clients | Higher ↑ |
| **Test Accuracy** | Overall test set accuracy | Preserve |
| **MIA AUC** | Membership Inference Attack AUC | → 0.5 |

### MIA AUC Interpretation

- **AUC = 1.0**: Model perfectly remembers training data (no unlearning)
- **AUC = 0.5**: Model cannot distinguish member/non-member (ideal unlearning)
- **AUC < 0.5**: Over-unlearning (model behaves opposite)

---

## Output Format

Results are saved in JSON format:

```json
{
  "config": {
    "dataset": "CIFAR10",
    "forget_client": 0,
    "friend_clients": [1, 2, 3],
    "lambda_preserve": 2.0
  },
  "baseline": {
    "test_accuracy": 0.75,
    "forget_accuracy": 0.78,
    "avg_friend_accuracy": 0.76,
    "mia_auc": 0.72
  },
  "unlearned": {
    "test_accuracy": 0.73,
    "forget_accuracy": 0.45,
    "avg_friend_accuracy": 0.74,
    "mia_auc": 0.55
  }
}
```

---

## Applications

1. **GDPR Compliance**: Handle "right to be forgotten" requests in FL
2. **Medical Data**: Remove patient data while preserving hospital model performance
3. **Financial Services**: Client data deletion without retraining
4. **Model Marketplace**: Selective removal of contributed data

---

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## Citation

If you use this code in your research, please cite:

```bibtex
@article{fedunlearn2025,
  title={Federated Unlearning with Selective Preservation},
  year={2025}
}
```
