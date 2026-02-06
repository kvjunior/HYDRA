"""
HYDRA Byzantine Module
======================

Byzantine-resilient aggregation for distributed learning.

Components:
- aggregators.py: HBA and baseline aggregators
- attacks.py: Byzantine attack implementations
- trust.py: Trust scoring mechanisms
"""

from hydra.byzantine.aggregators import (
    BaseAggregator,
    MeanAggregator,
    KrumAggregator,
    TrimmedMeanAggregator,
    MedianAggregator,
    BulyanAggregator,
    CenteredClippingAggregator,
    HierarchicalByzantineAggregator,
    AggregatorFactory,
)
from hydra.byzantine.attacks import (
    ByzantineAttack,
    SignFlipAttack,
    GaussianAttack,
    LabelFlipAttack,
    ScalingAttack,
    LittleIsEnoughAttack,
    InnerProductAttack,
    AttackFactory,
)
from hydra.byzantine.trust import (
    TrustScorer,
    AdaptiveTrustScorer,
)

__all__ = [
    # Aggregators
    "BaseAggregator",
    "MeanAggregator",
    "KrumAggregator",
    "TrimmedMeanAggregator",
    "MedianAggregator",
    "BulyanAggregator",
    "CenteredClippingAggregator",
    "HierarchicalByzantineAggregator",
    "AggregatorFactory",
    # Attacks
    "ByzantineAttack",
    "SignFlipAttack",
    "GaussianAttack",
    "LabelFlipAttack",
    "ScalingAttack",
    "LittleIsEnoughAttack",
    "InnerProductAttack",
    "AttackFactory",
    # Trust
    "TrustScorer",
    "AdaptiveTrustScorer",
]
