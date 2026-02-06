"""
HYDRA: Hierarchical Yielding Distributed Resilient Architecture
================================================================

A production-grade framework for scalable Byzantine-resilient distributed
graph neural network training.

Target: IEEE Transactions on Parallel and Distributed Systems (TPDS) 2026

Primary Contributions:
1. Hierarchical Byzantine Aggregation (HBA) - O(n√n) message complexity
2. Asynchronous Bounded Staleness (ABS) - Computation/communication overlap
3. Adaptive Gradient Compression - Communication-efficient distributed learning
4. Formal Guarantees - Provable safety, liveness, and accuracy preservation

Example Usage:
    >>> import hydra
    >>> from hydra.distributed import DistributedLauncher, DistributedConfig
    >>> from hydra.byzantine import HierarchicalByzantineAggregator
    >>> from hydra.models import HYDRAGNN
    
    >>> # Configure distributed training
    >>> config = DistributedConfig(world_size=8, use_hierarchy=True)
    >>> launcher = DistributedLauncher(config)
    >>> launcher.launch(train_function)

For detailed usage, see: https://github.com/hydra-distributed/hydra
"""

__version__ = "1.0.0"
__author__ = "HYDRA Team"
__license__ = "MIT"
__target_venue__ = "IEEE TPDS 2026"

# Core imports
from hydra.core.config import (
    HYDRAConfig,
    DistributedConfig,
    TrainingConfig,
    ByzantineConfig,
    CompressionConfig,
)

# Distributed infrastructure
from hydra.distributed.launcher import DistributedLauncher
from hydra.distributed.process_group import ProcessGroupManager
from hydra.distributed.abs import AsynchronousBoundedStaleness

# Byzantine-resilient aggregation
from hydra.byzantine.aggregators import (
    HierarchicalByzantineAggregator,
    BulyanAggregator,
    KrumAggregator,
    TrimmedMeanAggregator,
)

# Gradient compression
from hydra.compression.compressors import (
    TopKCompressor,
    QSGDCompressor,
    AdaptiveCompressor,
)

# Models
from hydra.models.hydra_gnn import HYDRAGNN, HYDRAModelConfig

# Experiments
from hydra.experiments import (
    StrongScalingExperiment,
    WeakScalingExperiment,
    ByzantineResilienceExperiment,
    CommunicationAnalysisExperiment,
)

__all__ = [
    # Version
    "__version__",
    # Config
    "HYDRAConfig",
    "DistributedConfig", 
    "TrainingConfig",
    "ByzantineConfig",
    "CompressionConfig",
    # Distributed
    "DistributedLauncher",
    "ProcessGroupManager",
    "AsynchronousBoundedStaleness",
    # Byzantine
    "HierarchicalByzantineAggregator",
    "BulyanAggregator",
    "KrumAggregator",
    "TrimmedMeanAggregator",
    # Compression
    "TopKCompressor",
    "QSGDCompressor",
    "AdaptiveCompressor",
    # Models
    "HYDRAGNN",
    "HYDRAModelConfig",
    # Experiments
    "StrongScalingExperiment",
    "WeakScalingExperiment",
    "ByzantineResilienceExperiment",
    "CommunicationAnalysisExperiment",
]
