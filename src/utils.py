import random
import os
import numpy as np
import torch
from tqdm import tqdm
from torchvision import datasets, models

import src.config as config
from src.conformal import THR, APS, RAPS, SAPS


# ============================================================
# Score Factory Function
# ============================================================

_SCORE_REGISTRY = {
    "thr": THR,
    "THR": THR,
    "aps": APS,
    "APS": APS,
    "raps": RAPS,
    "RAPS": RAPS,
    "saps": SAPS,
    "SAPS": SAPS,
}


def build_score(score_type, **kwargs):
    """
    Build a non-conformity score function by name.
    
    Args:
        score_type: Score function name ("thr", "aps", "raps", "saps", case-insensitive)
        **kwargs: Additional arguments passed to the score class constructor
                  (e.g., penalty=0.05, kreg=1 for RAPS; weight=0.2 for SAPS)
    
    Returns:
        Score function instance
    
    Examples:
        >>> score_fn = build_score("thr")
        >>> score_fn = build_score("raps", penalty=0.05, kreg=1)
        >>> score_fn = build_score("saps", weight=0.2)
    """
    score_type_lower = score_type.lower()
    if score_type_lower not in _SCORE_REGISTRY:
        raise ValueError(f"Unknown score type: {score_type}. "
                        f"Available: {list(_SCORE_REGISTRY.keys())}")
    
    score_class = _SCORE_REGISTRY[score_type_lower]
    return score_class(**kwargs)


# ============================================================
# Utility Functions
# ============================================================


def set_seed(seed):
    """Set random seed for reproducibility."""
    if seed != 0:
        random.seed(seed)
        os.environ["PYTHONHASHSEED"] = str(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    return seed


def produce_noise(labels, epsilon=0.2, num_classes=10):
    """
    Inject symmetric label noise.
    
    Args:
        labels: Original labels (numpy array)
        epsilon: Noise rate (probability of flipping)
        num_classes: Number of classes
    
    Returns:
        Noisy labels
    """
    noisy_labels = labels.copy()
    
    for i in range(len(labels)):
        rand_val = np.random.uniform(0, 1)
        
        if rand_val < epsilon:
            new_label = np.random.choice([i for i in range(num_classes) if i != labels[i]])
            noisy_labels[i] = new_label
    
    return noisy_labels


def split_logits_labels(model, dataloader, device):
    """
    Extract logits and labels from a model given a dataloader.
    
    Args:
        model: PyTorch model
        dataloader: DataLoader
        device: Device to run on
    
    Returns:
        logits_list: Tensor of logits
        labels_list: Tensor of labels
    """
    logits_list = []
    labels_list = []
    with torch.no_grad():
        for images, labels in tqdm(dataloader):
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            logits_list.append(logits)
            labels_list.append(labels)
        logits_list = torch.cat(logits_list).to(device)
        labels_list = torch.cat(labels_list).to(device)
    return logits_list, labels_list


def data_generation(model_name, dataset_name, device, batch_size=1024, num_workers=16):
    """
    Generate logits and labels for a given model and dataset.
    
    Supports:
    - cifar100
    - imagenet
    
    Args:
        model_name: Model architecture (resnet18, resnet50, densenet121, vgg16)
        dataset_name: Dataset name (cifar100, imagenet)
        device: Device to run on
        batch_size: Batch size for data loading
        num_workers: Number of workers for data loading
    
    Returns:
        logits_list: Model logits
        labels_list: True labels
    """
    if dataset_name == "cifar100":
        testset = datasets.CIFAR100(
            root=config.DATA_CIFAR100_ROOT,
            train=False,
            transform=config.TRANSFORM_CIFAR100_TEST
        )
        testloader = torch.utils.data.DataLoader(
            dataset=testset,
            batch_size=batch_size,
            num_workers=num_workers,
            shuffle=True
        )

        if model_name == "resnet18":
            from src.models import resnet18
            model = resnet18()
            model.load_state_dict(torch.load(config.RESNET18_CIFAR100_ROOT))
        elif model_name == "resnet50":
            from src.models import resnet50
            model = resnet50()
            model.load_state_dict(torch.load(config.RESNET50_CIFAR100_ROOT))
        elif model_name == "densenet121":
            from src.models import densenet121
            model = densenet121()
            model.load_state_dict(torch.load(config.DENSENET121_CIFAR100_ROOT))
        elif model_name == "vgg16":
            from src.models import vgg16_bn
            model = vgg16_bn()
            model.load_state_dict(torch.load(config.VGG16_CIFAR100_ROOT))
        else:
            raise ValueError(f"Unknown model: {model_name}")

    elif dataset_name == "imagenet":
        testset = datasets.ImageFolder(
            root=config.DATA_IMAGENET_ROOT,
            transform=config.TRANSFORM_IMAGENET_TEST
        )
        testloader = torch.utils.data.DataLoader(
            dataset=testset,
            batch_size=batch_size,
            num_workers=num_workers,
            shuffle=True
        )

        if model_name == "resnet18":
            model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        elif model_name == "resnet50":
            model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        elif model_name == "densenet121":
            model = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)
        elif model_name == "vgg16":
            model = models.vgg16_bn(weights=models.VGG16_BN_Weights.IMAGENET1K_V1)
        else:
            raise ValueError(f"Unknown model: {model_name}")
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    model.eval()
    model.to(device)
    logits_list, labels_list = split_logits_labels(model, testloader, device)
    return logits_list, labels_list
