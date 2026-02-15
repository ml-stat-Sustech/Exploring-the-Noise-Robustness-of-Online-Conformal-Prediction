import os
from dotenv import load_dotenv
from torchvision import transforms

# Load environment variables from .env file
load_dotenv()


def _get_model_path(model_dir_var, specific_path_var, default_filename):
    """
    Helper to get model path with priority:
    1. Specific path env var
    2. Model dir + default filename
    3. Raise error if neither available
    """
    specific_path = os.getenv(specific_path_var)
    if specific_path:
        return specific_path
    
    model_dir = os.getenv(model_dir_var)
    if model_dir:
        return os.path.join(model_dir, default_filename)
    
    # Fallback to empty string - will be checked at runtime
    return ""


# Dataset roots
DATA_CIFAR100_ROOT = os.getenv("CIFAR100_ROOT")
DATA_IMAGENET_ROOT = os.getenv("IMAGENET_ROOT")

# Model paths (with fallback logic)
RESNET18_CIFAR100_ROOT = _get_model_path(
    "CIFAR100_MODEL_DIR", 
    "CIFAR100_RESNET18_PATH",
    "resnet18_cifar100.pth"
)

RESNET50_CIFAR100_ROOT = _get_model_path(
    "CIFAR100_MODEL_DIR",
    "CIFAR100_RESNET50_PATH", 
    "resnet50_cifar100.pth"
)

DENSENET121_CIFAR100_ROOT = _get_model_path(
    "CIFAR100_MODEL_DIR",
    "CIFAR100_DENSENET121_PATH",
    "densenet121_cifar100.pth"
)

VGG16_CIFAR100_ROOT = _get_model_path(
    "CIFAR100_MODEL_DIR",
    "CIFAR100_VGG16_PATH",
    "vgg16_cifar100.pth"
)


# Image transforms
TRANSFORM_CIFAR100_TEST = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
])

TRANSFORM_IMAGENET_TEST = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])
