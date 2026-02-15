"""
PyTorch model definitions for CIFAR-100.
"""

from .resnet import resnet18, resnet50
from .densenet import densenet121
from .vgg import vgg16_bn

__all__ = ["resnet18", "resnet50", "densenet121", "vgg16_bn"]
