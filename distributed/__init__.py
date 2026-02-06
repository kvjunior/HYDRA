"""
HYDRA Distributed Module
========================

Real multi-process distributed training infrastructure using torch.distributed.

Components:
- launcher.py: Multi-process spawning with fault tolerance
- process_group.py: Process group management for hierarchical communication
- comm.py: Communication primitives with timing
- abs.py: Asynchronous Bounded Staleness implementation
- profiler.py: Network profiling and measurement
"""

from hydra.distributed.launcher import DistributedLauncher
from hydra.distributed.process_group import ProcessGroupManager
from hydra.distributed.comm import (
    all_reduce_gradients,
    broadcast_model,
    gather_updates,
    scatter_data,
)
from hydra.distributed.abs import (
    AsynchronousBoundedStaleness,
    ABSWorker,
    ABSParameterServer,
)
from hydra.distributed.profiler import NetworkProfiler

__all__ = [
    "DistributedLauncher",
    "ProcessGroupManager",
    "all_reduce_gradients",
    "broadcast_model",
    "gather_updates",
    "scatter_data",
    "AsynchronousBoundedStaleness",
    "ABSWorker",
    "ABSParameterServer",
    "NetworkProfiler",
]
