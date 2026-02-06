"""
HYDRA Experiments Module
========================

Real distributed experiments for TPDS evaluation.

Experiments:
1. Strong Scaling: Fixed problem, increasing workers
2. Weak Scaling: Fixed per-worker problem, increasing workers
3. Byzantine Resilience: Accuracy under attacks
4. Communication Analysis: Bandwidth and latency profiling
5. HBA vs Flat: Hierarchical vs flat aggregation comparison
"""

from hydra.experiments.scalability import (
    StrongScalingExperiment,
    WeakScalingExperiment,
)
from hydra.experiments.byzantine_eval import (
    ByzantineResilienceExperiment,
)
from hydra.experiments.communication import (
    CommunicationAnalysisExperiment,
)
from hydra.experiments.runner import (
    ExperimentRunner,
    run_all_experiments,
)

__all__ = [
    "StrongScalingExperiment",
    "WeakScalingExperiment",
    "ByzantineResilienceExperiment",
    "CommunicationAnalysisExperiment",
    "ExperimentRunner",
    "run_all_experiments",
]
