"""
Strongly Adaptive Online Conformal Prediction (SAOCP) implementation.
"""

from .predictor import SAOCP, rSAOCP

__all__ = ["SAOCP", "rSAOCP"]
