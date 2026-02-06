"""
HYDRA Compression Module
========================

Communication-efficient gradient compression for distributed learning.

Components:
- compressors.py: Top-K, QSGD, SignSGD, Adaptive compression
"""

from hydra.compression.compressors import (
    TopKCompressor,
    QSGDCompressor,
    SignSGDCompressor,
    AdaptiveCompressor,
    ErrorFeedbackBuffer,
    CompressionFactory,
)

__all__ = [
    "TopKCompressor",
    "QSGDCompressor",
    "SignSGDCompressor",
    "AdaptiveCompressor",
    "ErrorFeedbackBuffer",
    "CompressionFactory",
]
