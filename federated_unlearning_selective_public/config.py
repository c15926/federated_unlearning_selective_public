"""
Configuration for Federated Unlearning with Selective Preservation
"""


class Config:
    # Dataset
    DATASET = "CIFAR10"  # MNIST, CIFAR10, CIFAR100
    NUM_CLASSES = 10
    DATA_DIR = "./data"

    # Federated Learning
    NUM_CLIENTS = 10
    FL_ROUNDS = 20
    LOCAL_EPOCHS = 2
    PARTICIPATION_RATE = 1.0  # Fraction of clients per round

    # Non-IID settings
    NON_IID = True
    DIRICHLET_ALPHA = 0.5  # Lower = more heterogeneous

    # Training
    BATCH_SIZE = 64
    LEARNING_RATE = 0.01
    MOMENTUM = 0.9
    WEIGHT_DECAY = 1e-4

    # Unlearning
    FORGET_CLIENT = 0  # Target client to unlearn
    FRIEND_CLIENTS = [1, 2, 3]  # Friend clients to preserve
    UNLEARN_EPOCHS = 5
    UNLEARN_LR = 1e-4

    # Loss weights
    LAMBDA_FORGET = 1.0       # Weight for forget loss (negative gradient)
    LAMBDA_PRESERVE = 2.0     # Weight for friend preservation
    LAMBDA_EWC = 1e-3         # Weight for EWC regularization
    ALPHA_DISTILL = 0.5       # Weight for knowledge distillation
    TEMPERATURE = 2.0         # Temperature for KD

    # Device
    DEVICE = "cuda"
    GPU_ID = 0

    # Output
    OUTPUT_DIR = "./outputs"
    SAVE_MODEL = True

    # Reproducibility
    SEED = 42


class MNISTConfig(Config):
    DATASET = "MNIST"
    NUM_CLASSES = 10
    LEARNING_RATE = 0.01
    DIRICHLET_ALPHA = 0.5


class CIFAR10Config(Config):
    DATASET = "CIFAR10"
    NUM_CLASSES = 10
    LEARNING_RATE = 0.01
    DIRICHLET_ALPHA = 0.5
    FL_ROUNDS = 30


class CIFAR100Config(Config):
    DATASET = "CIFAR100"
    NUM_CLASSES = 100
    LEARNING_RATE = 0.01
    DIRICHLET_ALPHA = 0.1
    FL_ROUNDS = 50


def get_config(dataset_name):
    """Get configuration for specific dataset"""
    configs = {
        "MNIST": MNISTConfig,
        "CIFAR10": CIFAR10Config,
        "CIFAR100": CIFAR100Config,
    }
    return configs.get(dataset_name.upper(), Config)()
