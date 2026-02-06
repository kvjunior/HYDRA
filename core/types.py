"""
HYDRA Type Definitions
======================

Data structures used throughout the HYDRA framework.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Set, Optional, Any, Tuple
from enum import Enum, auto
import torch
from torch import Tensor


@dataclass
class NetworkState:
    """
    Network state at a given time.
    
    Used for network-aware attention modulation in HYDRA GNN.
    """
    latency_ms: float = 0.0          # Round-trip latency
    bandwidth_utilization: float = 0.0  # 0-100%
    packet_loss_rate: float = 0.0    # 0-1
    congestion_level: float = 0.0    # 0-1
    jitter_ms: float = 0.0           # Latency variance
    timestamp: float = 0.0           # Measurement time
    
    def to_tensor(self) -> Tensor:
        """Convert to tensor for model input."""
        return torch.tensor([
            self.latency_ms / 1000.0,  # Normalize to seconds
            self.bandwidth_utilization / 100.0,
            self.packet_loss_rate,
            self.congestion_level,
            self.jitter_ms / 1000.0,
        ], dtype=torch.float32)
    
    @property
    def reliability_score(self) -> float:
        """
        Compute network reliability score in [0, 1].
        
        Higher values indicate better network conditions.
        """
        import math
        
        # Weights for each component
        w_latency = 0.3
        w_bandwidth = 0.2
        w_loss = 0.25
        w_congestion = 0.15
        w_jitter = 0.1
        
        # Transform each metric to [0, 1] where 1 is better
        latency_score = math.exp(-self.latency_ms / 100.0)  # 100ms reference
        bandwidth_score = 1.0 - self.bandwidth_utilization / 100.0
        loss_score = 1.0 - self.packet_loss_rate
        congestion_score = 1.0 - self.congestion_level
        jitter_score = math.exp(-self.jitter_ms / 50.0)  # 50ms reference
        
        return (
            w_latency * latency_score +
            w_bandwidth * bandwidth_score +
            w_loss * loss_score +
            w_congestion * congestion_score +
            w_jitter * jitter_score
        )


@dataclass
class WorkerUpdate:
    """Update from a single distributed worker."""
    rank: int                        # Worker rank
    gradient: Tensor                 # Gradient tensor
    iteration: int                   # Training iteration
    timestamp: float                 # Time of computation
    staleness: int = 0               # Iterations behind current
    network_state: Optional[NetworkState] = None
    
    @property
    def is_stale(self) -> bool:
        """Check if update is stale."""
        return self.staleness > 0
    
    def compute_staleness(self, current_iteration: int) -> int:
        """Compute staleness relative to current iteration."""
        self.staleness = current_iteration - self.iteration
        return self.staleness


@dataclass
class AggregationResult:
    """Result of Byzantine-resilient aggregation."""
    aggregated: Tensor               # Aggregated gradient/model
    num_accepted: int                # Number of accepted updates
    num_rejected: int                # Number of rejected updates
    rejected_ranks: List[int]        # Ranks of rejected workers
    aggregation_time_ms: float       # Time taken for aggregation
    communication_bytes: int         # Bytes communicated
    strategy_used: str               # Name of aggregation strategy
    
    # Trust scores (if available)
    trust_scores: Optional[Dict[int, float]] = None
    
    @property
    def rejection_rate(self) -> float:
        """Compute rejection rate."""
        total = self.num_accepted + self.num_rejected
        return self.num_rejected / max(1, total)
    
    @property
    def is_valid(self) -> bool:
        """Check if aggregation produced valid result."""
        return (
            self.aggregated is not None and
            not torch.isnan(self.aggregated).any() and
            not torch.isinf(self.aggregated).any()
        )


@dataclass
class ClusterState:
    """State of a hierarchical cluster in HBA."""
    cluster_id: int
    member_ranks: List[int]
    aggregator_rank: int
    local_aggregate: Optional[Tensor] = None
    trust_scores: Dict[int, float] = field(default_factory=dict)
    byzantine_detected: Set[int] = field(default_factory=set)
    
    @property
    def size(self) -> int:
        """Number of members in cluster."""
        return len(self.member_ranks)
    
    @property
    def honest_count(self) -> int:
        """Estimated number of honest members."""
        return self.size - len(self.byzantine_detected)
    
    def is_member(self, rank: int) -> bool:
        """Check if rank is a member of this cluster."""
        return rank in self.member_ranks
    
    def is_aggregator(self, rank: int) -> bool:
        """Check if rank is the cluster aggregator."""
        return rank == self.aggregator_rank


@dataclass
class CompressionResult:
    """Result of gradient compression."""
    compressed_values: Tensor        # Non-zero values
    compressed_indices: Tensor       # Indices of non-zero values
    original_size: int               # Original tensor size
    compressed_size: int             # Compressed size (bytes)
    compression_ratio: float         # Actual compression ratio
    compression_time_ms: float       # Time to compress
    
    # Error tracking
    error_norm: float = 0.0          # Norm of compression error
    
    @property
    def bandwidth_savings(self) -> float:
        """Fraction of bandwidth saved."""
        return 1.0 - (self.compressed_size / (self.original_size * 4))


@dataclass
class ScalabilityMetrics:
    """Metrics for scalability experiments."""
    num_workers: int
    total_time_ms: float
    throughput_samples_per_sec: float
    speedup: float                   # Relative to single worker
    efficiency: float                # speedup / num_workers
    communication_bytes: int
    communication_time_ms: float
    computation_time_ms: float
    
    @property
    def communication_fraction(self) -> float:
        """Fraction of time spent in communication."""
        return self.communication_time_ms / max(1.0, self.total_time_ms)


@dataclass
class ByzantineMetrics:
    """Metrics for Byzantine resilience experiments."""
    num_workers: int
    num_byzantine: int
    attack_type: str
    accuracy: float
    f1_score: float
    precision: float
    recall: float
    convergence_iterations: int
    rejected_count: int
    false_positive_rate: float = 0.0  # Honest workers incorrectly rejected
    false_negative_rate: float = 0.0  # Byzantine workers not detected
    
    @property
    def byzantine_fraction(self) -> float:
        """Fraction of Byzantine workers."""
        return self.num_byzantine / max(1, self.num_workers)
    
    @property
    def detection_accuracy(self) -> float:
        """Accuracy of Byzantine detection."""
        return 1.0 - (self.false_positive_rate + self.false_negative_rate) / 2.0


class AttackType(Enum):
    """Types of Byzantine attacks."""
    NONE = auto()
    SIGN_FLIP = auto()           # Flip gradient signs
    GAUSSIAN = auto()            # Random Gaussian noise
    LABEL_FLIP = auto()          # Flip training labels
    GRADIENT_SCALING = auto()    # Scale gradients by large factor
    LITTLE_IS_ENOUGH = auto()    # Subtle targeted attack
    INNER_PRODUCT = auto()       # Maximize inner product with true gradient
    EMPIRE = auto()              # Optimized Byzantine attack


@dataclass
class ExperimentResult:
    """Container for experiment results."""
    experiment_name: str
    config: Dict[str, Any]
    metrics: Dict[str, Any]
    timestamp: str
    duration_seconds: float
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            'experiment_name': self.experiment_name,
            'config': self.config,
            'metrics': self.metrics,
            'timestamp': self.timestamp,
            'duration_seconds': self.duration_seconds,
        }
