"""
HYDRA Configuration Module
==========================

Centralized configuration management for all HYDRA components.
Supports YAML loading, validation, and hierarchical configuration.
"""

from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Any, Union
from enum import Enum
import os
import yaml
import json


class AggregationStrategy(Enum):
    """Available Byzantine-resilient aggregation strategies."""
    MEAN = "mean"
    KRUM = "krum"
    MULTI_KRUM = "multi_krum"
    TRIMMED_MEAN = "trimmed_mean"
    MEDIAN = "median"
    BULYAN = "bulyan"
    CENTERED_CLIPPING = "centered_clipping"
    HBA = "hba"  # Hierarchical Byzantine Aggregation (HYDRA contribution)


class CompressionMethod(Enum):
    """Available gradient compression methods."""
    NONE = "none"
    TOPK = "topk"
    RANDOMK = "randomk"
    QSGD = "qsgd"
    SIGNSGD = "signsgd"
    ADAPTIVE = "adaptive"  # HYDRA contribution


class Backend(Enum):
    """Distributed communication backends."""
    NCCL = "nccl"
    GLOO = "gloo"
    MPI = "mpi"


@dataclass
class DistributedConfig:
    """
    Configuration for distributed training infrastructure.
    
    Supports single-node multi-GPU and multi-node configurations.
    """
    # World configuration
    world_size: int = 1
    rank: int = 0
    local_rank: int = 0
    
    # Node configuration
    num_nodes: int = 1
    node_rank: int = 0
    gpus_per_node: int = 1
    
    # Network configuration
    master_addr: str = "localhost"
    master_port: int = 29500
    
    # Backend configuration
    backend: str = "nccl"
    init_method: str = "env://"
    
    # Timeout and fault tolerance
    timeout_minutes: int = 30
    retry_count: int = 3
    
    # Hierarchical configuration (for HBA)
    use_hierarchy: bool = True
    cluster_size: Optional[int] = None  # Auto-computed if None
    
    def __post_init__(self):
        """Validate and compute derived values."""
        if self.cluster_size is None:
            # Optimal cluster size is sqrt(world_size)
            import math
            self.cluster_size = max(2, int(math.sqrt(self.world_size)))
        
        # Ensure cluster_size doesn't exceed world_size
        self.cluster_size = min(self.cluster_size, self.world_size)
    
    @property
    def num_clusters(self) -> int:
        """Compute number of clusters for hierarchical aggregation."""
        return (self.world_size + self.cluster_size - 1) // self.cluster_size
    
    @property
    def is_distributed(self) -> bool:
        """Check if running in distributed mode."""
        return self.world_size > 1
    
    @classmethod
    def from_env(cls) -> 'DistributedConfig':
        """Create configuration from environment variables."""
        return cls(
            world_size=int(os.environ.get('WORLD_SIZE', 1)),
            rank=int(os.environ.get('RANK', 0)),
            local_rank=int(os.environ.get('LOCAL_RANK', 0)),
            master_addr=os.environ.get('MASTER_ADDR', 'localhost'),
            master_port=int(os.environ.get('MASTER_PORT', 29500)),
            num_nodes=int(os.environ.get('NUM_NODES', 1)),
            node_rank=int(os.environ.get('NODE_RANK', 0)),
        )
    
    def to_env(self) -> Dict[str, str]:
        """Export configuration to environment variables."""
        return {
            'WORLD_SIZE': str(self.world_size),
            'RANK': str(self.rank),
            'LOCAL_RANK': str(self.local_rank),
            'MASTER_ADDR': self.master_addr,
            'MASTER_PORT': str(self.master_port),
            'NUM_NODES': str(self.num_nodes),
            'NODE_RANK': str(self.node_rank),
        }


@dataclass
class ByzantineConfig:
    """
    Configuration for Byzantine fault tolerance.
    
    THEOREM (Byzantine Bound): Tolerates f < n/3 Byzantine workers.
    """
    # Byzantine workers
    num_byzantine: int = 0
    byzantine_ranks: List[int] = field(default_factory=list)
    
    # Aggregation strategy
    aggregation_strategy: str = "hba"
    local_strategy: str = "bulyan"  # Strategy within clusters
    global_strategy: str = "bulyan"  # Strategy across clusters
    
    # Trust scoring
    use_trust_scoring: bool = True
    trust_decay: float = 0.1
    trust_threshold: float = 0.3
    
    # Detection parameters
    zscore_threshold: float = 3.0
    sign_agreement_threshold: float = 0.3
    
    def __post_init__(self):
        """Validate Byzantine configuration."""
        if not self.byzantine_ranks and self.num_byzantine > 0:
            # Will be assigned during training setup
            pass
    
    def validate_for_world_size(self, world_size: int) -> bool:
        """Check if Byzantine count is within theoretical bounds."""
        max_byzantine = (world_size - 1) // 3
        if self.num_byzantine > max_byzantine:
            return False
        return True
    
    @property
    def byzantine_fraction(self) -> float:
        """Get Byzantine fraction."""
        return self.num_byzantine / max(1, len(self.byzantine_ranks) + 1)


@dataclass
class CompressionConfig:
    """
    Configuration for gradient compression.
    
    Supports Top-K, QSGD, and adaptive compression methods.
    """
    method: str = "topk"
    
    # Top-K parameters
    k_ratio: float = 0.01  # Keep 1% of gradients
    
    # QSGD parameters
    num_levels: int = 256
    
    # Adaptive parameters
    min_k_ratio: float = 0.001
    max_k_ratio: float = 0.1
    adaptation_rate: float = 0.01
    
    # Error feedback
    use_error_feedback: bool = True
    
    @property
    def compression_ratio(self) -> float:
        """Expected compression ratio."""
        if self.method == "none":
            return 1.0
        elif self.method == "topk":
            return 1.0 / self.k_ratio
        elif self.method == "qsgd":
            return 32.0 / 8.0  # float32 to int8
        else:
            return 1.0 / self.k_ratio


@dataclass
class ModelConfig:
    """Configuration for HYDRA GNN model."""
    # Input dimensions
    node_input_dim: int = 8
    edge_input_dim: int = 4
    
    # Hidden dimensions
    hidden_dim: int = 256
    output_dim: int = 2  # Binary classification
    
    # Architecture
    num_layers: int = 3
    num_heads: int = 8
    dropout: float = 0.2
    
    # MGD-specific
    use_mgd: bool = True
    discrepancy_weight: float = 0.5
    
    # Network-awareness
    network_aware: bool = True
    
    # Temporal encoding
    use_temporal: bool = True
    max_sequence_length: int = 50
    
    # Readout
    readout: str = "mean_max"
    
    # Distributed optimization
    gradient_checkpointing: bool = False


@dataclass
class TrainingConfig:
    """Configuration for training loop."""
    # Basic training
    epochs: int = 100
    batch_size: int = 32
    learning_rate: float = 0.001
    weight_decay: float = 1e-5
    
    # Optimizer
    optimizer: str = "adamw"
    lr_scheduler: str = "cosine"
    warmup_epochs: int = 5
    
    # Asynchronous training (ABS)
    use_async: bool = False
    max_staleness: int = 3
    
    # Checkpointing
    checkpoint_dir: str = "checkpoints"
    save_every: int = 10
    
    # Logging
    log_dir: str = "logs"
    log_every: int = 10
    use_tensorboard: bool = True
    use_wandb: bool = False
    
    # Evaluation
    eval_every: int = 1
    
    # Early stopping
    early_stopping_patience: int = 20
    early_stopping_min_delta: float = 0.001


@dataclass
class HYDRAConfig:
    """
    Master configuration for HYDRA framework.
    
    Combines all sub-configurations into a single unified config.
    """
    distributed: DistributedConfig = field(default_factory=DistributedConfig)
    byzantine: ByzantineConfig = field(default_factory=ByzantineConfig)
    compression: CompressionConfig = field(default_factory=CompressionConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    
    # Experiment metadata
    experiment_name: str = "hydra_experiment"
    seed: int = 42
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)
    
    def to_yaml(self, path: str) -> None:
        """Save configuration to YAML file."""
        with open(path, 'w') as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False)
    
    @classmethod
    def from_yaml(cls, path: str) -> 'HYDRAConfig':
        """Load configuration from YAML file."""
        with open(path, 'r') as f:
            data = yaml.safe_load(f)
        
        return cls(
            distributed=DistributedConfig(**data.get('distributed', {})),
            byzantine=ByzantineConfig(**data.get('byzantine', {})),
            compression=CompressionConfig(**data.get('compression', {})),
            model=ModelConfig(**data.get('model', {})),
            training=TrainingConfig(**data.get('training', {})),
            experiment_name=data.get('experiment_name', 'hydra_experiment'),
            seed=data.get('seed', 42),
        )
    
    def validate(self) -> List[str]:
        """Validate configuration and return list of warnings."""
        warnings = []
        
        # Check Byzantine bounds
        if not self.byzantine.validate_for_world_size(self.distributed.world_size):
            max_f = (self.distributed.world_size - 1) // 3
            warnings.append(
                f"Byzantine count {self.byzantine.num_byzantine} exceeds "
                f"theoretical limit {max_f} for world_size={self.distributed.world_size}"
            )
        
        # Check cluster size
        if self.distributed.cluster_size > self.distributed.world_size:
            warnings.append(
                f"Cluster size {self.distributed.cluster_size} exceeds "
                f"world size {self.distributed.world_size}"
            )
        
        # Check compression
        if self.compression.k_ratio > 0.5:
            warnings.append(
                f"High compression ratio {self.compression.k_ratio} may not "
                "provide significant communication savings"
            )
        
        return warnings
