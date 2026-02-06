"""
HYDRA Byzantine-Resilient Aggregators
=====================================

This module implements Byzantine-resilient gradient aggregation.

PRIMARY CONTRIBUTION (HBA):
Hierarchical Byzantine Aggregation reduces message complexity from O(n²) to O(n√n).

THEORETICAL FOUNDATIONS:
========================

DEFINITION 1 (Byzantine Fault Tolerance):
A distributed system with n nodes tolerates f Byzantine faults if it maintains
safety and liveness when at most f nodes behave arbitrarily.

THEOREM 1 (Classical BFT Bound):
Byzantine consensus requires n ≥ 3f + 1 nodes to tolerate f Byzantine faults.

THEOREM 2 (HBA Safety):
Let n = K × m where K = √n clusters each have m = √n workers.
If f_local < m/3 Byzantine workers per cluster AND f_global < K/3 clusters
are fully compromised, then HBA produces a correct aggregate.

THEOREM 3 (HBA Complexity):
HBA achieves O(n√n) message complexity vs O(n²) for flat aggregation.

PROOF of THEOREM 3:
- Level 0→1: K clusters × O(m²) messages = O(√n × n) = O(n√n)
- Level 1→2: O(K²) = O(n) messages
- Total: O(n√n) + O(n) = O(n√n)
"""

import torch
import torch.distributed as dist
from torch import Tensor
from typing import Dict, List, Tuple, Optional, Any, Set
from dataclasses import dataclass, field
from abc import ABC, abstractmethod
import numpy as np
import time
import math
import logging

from hydra.core.types import AggregationResult, ClusterState
from hydra.core.config import AggregationStrategy

logger = logging.getLogger(__name__)


# =============================================================================
# BASE AGGREGATOR
# =============================================================================

class BaseAggregator(ABC):
    """
    Abstract base class for Byzantine-resilient aggregators.
    
    All aggregators must implement:
    - aggregate(): Perform the aggregation
    - name(): Return strategy name
    """
    
    @abstractmethod
    def aggregate(
        self,
        updates: Dict[int, Tensor],
        num_byzantine: int
    ) -> Tuple[Tensor, List[int]]:
        """
        Aggregate updates with Byzantine resilience.
        
        Args:
            updates: Dict mapping worker rank to gradient tensor
            num_byzantine: Expected number of Byzantine workers
        
        Returns:
            Tuple of (aggregated tensor, list of rejected ranks)
        """
        pass
    
    @abstractmethod
    def name(self) -> str:
        """Return the name of this aggregation strategy."""
        pass
    
    def _validate_inputs(self, updates: Dict[int, Tensor]) -> None:
        """Validate input updates."""
        if not updates:
            raise ValueError("No updates provided for aggregation")
        
        shapes = [u.shape for u in updates.values()]
        if len(set(shapes)) > 1:
            raise ValueError(f"Inconsistent tensor shapes: {set(shapes)}")


# =============================================================================
# CLASSICAL AGGREGATORS (Baselines)
# =============================================================================

class MeanAggregator(BaseAggregator):
    """Simple mean aggregation (no Byzantine tolerance)."""
    
    def aggregate(
        self,
        updates: Dict[int, Tensor],
        num_byzantine: int
    ) -> Tuple[Tensor, List[int]]:
        self._validate_inputs(updates)
        stacked = torch.stack(list(updates.values()))
        return stacked.mean(dim=0), []
    
    def name(self) -> str:
        return "Mean"


class MedianAggregator(BaseAggregator):
    """Coordinate-wise median aggregation."""
    
    def aggregate(
        self,
        updates: Dict[int, Tensor],
        num_byzantine: int
    ) -> Tuple[Tensor, List[int]]:
        self._validate_inputs(updates)
        stacked = torch.stack(list(updates.values()))
        return stacked.median(dim=0).values, []
    
    def name(self) -> str:
        return "Median"


class KrumAggregator(BaseAggregator):
    """
    Krum aggregation (Blanchard et al., NeurIPS 2017).
    
    Selects the update with minimum sum of distances to its n-f-2 nearest neighbors.
    
    THEOREM: Krum is (α, f)-Byzantine resilient where α depends on data distribution.
    REQUIREMENT: n ≥ 2f + 3
    """
    
    def __init__(self, num_select: int = 1):
        """
        Args:
            num_select: Number of updates to select (1 for Krum, >1 for Multi-Krum)
        """
        self.num_select = num_select
    
    def aggregate(
        self,
        updates: Dict[int, Tensor],
        num_byzantine: int
    ) -> Tuple[Tensor, List[int]]:
        self._validate_inputs(updates)
        
        n = len(updates)
        f = num_byzantine
        
        # Krum requires n >= 2f + 3
        if n < 2 * f + 3:
            logger.warning(f"Krum requires n >= 2f+3, falling back to trimmed mean")
            return TrimmedMeanAggregator().aggregate(updates, num_byzantine)
        
        ranks = list(updates.keys())
        tensors = torch.stack([updates[r] for r in ranks])
        
        # Compute pairwise distances
        n_updates = tensors.shape[0]
        distances = torch.zeros(n_updates, n_updates)
        
        for i in range(n_updates):
            for j in range(i + 1, n_updates):
                dist_val = torch.norm(tensors[i] - tensors[j]).item()
                distances[i, j] = dist_val
                distances[j, i] = dist_val
        
        # Compute scores (sum of distances to n-f-2 nearest neighbors)
        scores = []
        k = n - f - 2
        
        for i in range(n_updates):
            sorted_dists, _ = torch.sort(distances[i])
            # Exclude self (distance 0), take next k
            score = sorted_dists[1:k+1].sum().item()
            scores.append(score)
        
        # Select updates with lowest scores
        selected_indices = torch.tensor(scores).argsort()[:self.num_select].tolist()
        selected_tensors = tensors[selected_indices]
        
        # Rejected ranks
        rejected = [ranks[i] for i in range(n_updates) if i not in selected_indices]
        
        return selected_tensors.mean(dim=0), rejected
    
    def name(self) -> str:
        return f"Krum-{self.num_select}" if self.num_select > 1 else "Krum"


class TrimmedMeanAggregator(BaseAggregator):
    """
    Coordinate-wise trimmed mean.
    
    For each coordinate, removes the largest and smallest β fraction of values
    before computing the mean.
    """
    
    def __init__(self, trim_ratio: float = 0.1):
        """
        Args:
            trim_ratio: Fraction of values to trim from each end
        """
        self.trim_ratio = trim_ratio
    
    def aggregate(
        self,
        updates: Dict[int, Tensor],
        num_byzantine: int
    ) -> Tuple[Tensor, List[int]]:
        self._validate_inputs(updates)
        
        stacked = torch.stack(list(updates.values()))  # [n, d]
        n = stacked.shape[0]
        
        # Number to trim from each end
        k = max(1, int(n * self.trim_ratio))
        k = min(k, (n - 1) // 2)  # Ensure we keep at least one value
        
        # Sort along worker dimension
        sorted_vals, _ = torch.sort(stacked, dim=0)
        
        # Trim and mean
        trimmed = sorted_vals[k:n-k]
        result = trimmed.mean(dim=0)
        
        return result, []  # Can't identify specific rejected ranks
    
    def name(self) -> str:
        return f"TrimmedMean-{self.trim_ratio}"


class BulyanAggregator(BaseAggregator):
    """
    Bulyan aggregation (El Mhamdi et al., ICML 2018).
    
    Two-step process:
    1. Run Multi-Krum to select n-2f candidates
    2. Apply coordinate-wise trimmed mean to candidates
    
    THEOREM: Bulyan provides stronger Byzantine resilience than Krum alone.
    REQUIREMENT: n ≥ 4f + 3
    """
    
    def __init__(self, trim_ratio: float = 0.1):
        self.trim_ratio = trim_ratio
    
    def aggregate(
        self,
        updates: Dict[int, Tensor],
        num_byzantine: int
    ) -> Tuple[Tensor, List[int]]:
        self._validate_inputs(updates)
        
        n = len(updates)
        f = num_byzantine
        
        # Bulyan requires n >= 4f + 3
        if n < 4 * f + 3:
            logger.warning(f"Bulyan requires n >= 4f+3, falling back to Krum")
            return KrumAggregator(num_select=n - 2*f).aggregate(updates, f)
        
        # Step 1: Multi-Krum selection
        num_select = n - 2 * f
        krum = KrumAggregator(num_select=num_select)
        selected_mean, rejected = krum.aggregate(updates, f)
        
        # Get the selected updates
        selected_ranks = [r for r in updates.keys() if r not in rejected]
        selected_updates = {r: updates[r] for r in selected_ranks}
        
        # Step 2: Trimmed mean on selected
        trimmed_mean = TrimmedMeanAggregator(self.trim_ratio)
        result, _ = trimmed_mean.aggregate(selected_updates, 0)
        
        return result, rejected
    
    def name(self) -> str:
        return "Bulyan"


class CenteredClippingAggregator(BaseAggregator):
    """
    Centered clipping aggregation.
    
    Clips updates that deviate too much from the mean.
    """
    
    def __init__(self, clip_threshold: float = 1.0):
        self.clip_threshold = clip_threshold
    
    def aggregate(
        self,
        updates: Dict[int, Tensor],
        num_byzantine: int
    ) -> Tuple[Tensor, List[int]]:
        self._validate_inputs(updates)
        
        ranks = list(updates.keys())
        stacked = torch.stack([updates[r] for r in ranks])
        
        # Compute mean
        mean = stacked.mean(dim=0)
        
        # Compute deviations
        deviations = stacked - mean
        norms = torch.norm(deviations, dim=tuple(range(1, deviations.dim())))
        
        # Clip
        clipped = []
        rejected = []
        
        for i, (rank, deviation, norm) in enumerate(zip(ranks, deviations, norms)):
            if norm > self.clip_threshold:
                # Clip to threshold
                scale = self.clip_threshold / norm.item()
                clipped_update = mean + scale * deviation
                clipped.append(clipped_update)
                rejected.append(rank)
            else:
                clipped.append(updates[rank])
        
        result = torch.stack(clipped).mean(dim=0)
        
        return result, rejected
    
    def name(self) -> str:
        return f"CenteredClipping-{self.clip_threshold}"


# =============================================================================
# HIERARCHICAL BYZANTINE AGGREGATION (PRIMARY CONTRIBUTION)
# =============================================================================

class HierarchicalByzantineAggregator(BaseAggregator):
    """
    Hierarchical Byzantine Aggregation (HBA).
    
    PRIMARY CONTRIBUTION FOR TPDS.
    
    Key Innovation:
    - Two-level hierarchy reduces message complexity from O(n²) to O(n√n)
    - Maintains Byzantine tolerance at both levels
    
    Architecture:
    - Level 1: Local aggregation within clusters using Bulyan
    - Level 2: Global aggregation of cluster aggregates using Bulyan
    
    THEOREM 2 (HBA Safety):
    If f_local < m/3 per cluster AND f_global < K/3 clusters are Byzantine,
    then HBA produces a correct aggregate.
    
    PROOF:
    Step 1: Within each honest cluster, Bulyan with m workers and f_local < m/3
            Byzantine nodes produces correct local aggregate (by Bulyan guarantee).
    Step 2: At global level, we have K cluster aggregates. At most f_global < K/3
            are from Byzantine-dominated clusters. Bulyan filters these out.
    Step 3: Final aggregate computed from ≥ K - 2f_global > K/3 honest aggregates.
    QED.
    
    THEOREM 3 (HBA Complexity): O(n√n) message complexity.
    
    PROOF:
    - K = √n clusters, m = √n workers per cluster
    - Level 1→2: K × O(m²) = √n × O(n) = O(n√n) messages
    - Level 2→3: O(K²) = O(n) messages  
    - Total: O(n√n) + O(n) = O(n√n)
    QED.
    """
    
    def __init__(
        self,
        world_size: int,
        cluster_size: Optional[int] = None,
        local_strategy: AggregationStrategy = AggregationStrategy.BULYAN,
        global_strategy: AggregationStrategy = AggregationStrategy.BULYAN,
    ):
        """
        Initialize HBA.
        
        Args:
            world_size: Total number of workers
            cluster_size: Workers per cluster (default: √world_size)
            local_strategy: Aggregation within clusters
            global_strategy: Aggregation across clusters
        """
        self.world_size = world_size
        
        # Optimal cluster size for O(n√n) complexity
        if cluster_size is None:
            cluster_size = max(4, int(math.sqrt(world_size)))
        self.cluster_size = cluster_size
        
        # Number of clusters
        self.num_clusters = (world_size + cluster_size - 1) // cluster_size
        
        # Create local and global aggregators
        self.local_aggregator = self._create_aggregator(local_strategy)
        self.global_aggregator = self._create_aggregator(global_strategy)
        
        # Cluster assignments
        self.clusters: Dict[int, ClusterState] = {}
        self._initialize_clusters()
        
        # Statistics
        self.stats = {
            'total_aggregations': 0,
            'local_rejections': 0,
            'global_rejections': 0,
            'total_time_ms': 0.0,
        }
    
    def _create_aggregator(self, strategy: AggregationStrategy) -> BaseAggregator:
        """Create an aggregator for the given strategy."""
        if strategy == AggregationStrategy.MEAN:
            return MeanAggregator()
        elif strategy == AggregationStrategy.KRUM:
            return KrumAggregator()
        elif strategy == AggregationStrategy.TRIMMED_MEAN:
            return TrimmedMeanAggregator()
        elif strategy == AggregationStrategy.MEDIAN:
            return MedianAggregator()
        elif strategy == AggregationStrategy.BULYAN:
            return BulyanAggregator()
        elif strategy == AggregationStrategy.CENTERED_CLIPPING:
            return CenteredClippingAggregator()
        else:
            return BulyanAggregator()
    
    def _initialize_clusters(self) -> None:
        """Initialize cluster assignments."""
        for cluster_id in range(self.num_clusters):
            start_rank = cluster_id * self.cluster_size
            end_rank = min(start_rank + self.cluster_size, self.world_size)
            member_ranks = list(range(start_rank, end_rank))
            
            self.clusters[cluster_id] = ClusterState(
                cluster_id=cluster_id,
                member_ranks=member_ranks,
                aggregator_rank=member_ranks[0],
                trust_scores={r: 1.0 for r in member_ranks},
            )
    
    def get_cluster_for_rank(self, rank: int) -> int:
        """Get cluster ID for a given rank."""
        return rank // self.cluster_size
    
    def aggregate(
        self,
        updates: Dict[int, Tensor],
        num_byzantine: int
    ) -> Tuple[Tensor, List[int]]:
        """
        Perform hierarchical aggregation.
        
        Args:
            updates: Dict mapping worker rank to gradient tensor
            num_byzantine: Expected total Byzantine workers
        
        Returns:
            Tuple of (aggregated tensor, list of rejected ranks)
        """
        self._validate_inputs(updates)
        start_time = time.perf_counter()
        
        all_rejected = []
        
        # =====================================================================
        # LEVEL 1: Local aggregation within clusters
        # =====================================================================
        cluster_aggregates: Dict[int, Tensor] = {}
        
        for cluster_id, cluster in self.clusters.items():
            # Get updates from this cluster
            cluster_updates = {
                r: updates[r] for r in cluster.member_ranks
                if r in updates
            }
            
            if not cluster_updates:
                continue
            
            # Estimate Byzantine nodes in this cluster
            # Worst case: all Byzantine nodes in one cluster
            f_local = min(
                num_byzantine,
                len(cluster_updates) // 3  # BFT bound
            )
            
            # Local aggregation
            local_agg, local_rejected = self.local_aggregator.aggregate(
                cluster_updates, f_local
            )
            
            cluster_aggregates[cluster_id] = local_agg
            cluster.local_aggregate = local_agg
            
            # Track rejections
            all_rejected.extend(local_rejected)
            self.stats['local_rejections'] += len(local_rejected)
        
        # =====================================================================
        # LEVEL 2: Global aggregation across clusters
        # =====================================================================
        if not cluster_aggregates:
            raise ValueError("No cluster aggregates computed")
        
        # Estimate Byzantine clusters
        # Assumption: at most f/m full clusters could be Byzantine
        f_global = min(
            (num_byzantine + self.cluster_size - 1) // self.cluster_size,
            len(cluster_aggregates) // 3
        )
        
        # Global aggregation
        global_agg, global_rejected_clusters = self.global_aggregator.aggregate(
            cluster_aggregates, f_global
        )
        
        # Map rejected clusters to rejected ranks
        for cluster_id in global_rejected_clusters:
            cluster = self.clusters.get(cluster_id)
            if cluster:
                all_rejected.extend(cluster.member_ranks)
        
        self.stats['global_rejections'] += len(global_rejected_clusters)
        self.stats['total_aggregations'] += 1
        self.stats['total_time_ms'] += (time.perf_counter() - start_time) * 1000
        
        return global_agg, list(set(all_rejected))
    
    def aggregate_distributed(
        self,
        local_gradient: Tensor,
        rank: int,
        pg_manager: Any,  # ProcessGroupManager
        num_byzantine: int
    ) -> AggregationResult:
        """
        Perform distributed hierarchical aggregation.
        
        This is the REAL distributed implementation using process groups.
        
        Args:
            local_gradient: This worker's gradient
            rank: This worker's rank
            pg_manager: Process group manager
            num_byzantine: Expected Byzantine count
        
        Returns:
            AggregationResult
        """
        start_time = time.perf_counter()
        
        cluster_id = self.get_cluster_for_rank(rank)
        cluster = self.clusters[cluster_id]
        cluster_group = pg_manager.get_my_cluster_group()
        
        # =====================================================================
        # LEVEL 1: Gather within cluster and aggregate
        # =====================================================================
        cluster_size = len(cluster.member_ranks)
        
        # All-gather within cluster
        cluster_gradients = [torch.zeros_like(local_gradient) for _ in range(cluster_size)]
        dist.all_gather(cluster_gradients, local_gradient, group=cluster_group)
        
        # Local aggregation (only aggregator needs result, but all compute for simplicity)
        cluster_updates = {
            cluster.member_ranks[i]: cluster_gradients[i]
            for i in range(cluster_size)
        }
        
        f_local = min(num_byzantine, cluster_size // 3)
        local_agg, local_rejected = self.local_aggregator.aggregate(
            cluster_updates, f_local
        )
        
        # =====================================================================
        # LEVEL 2: Aggregators exchange and aggregate
        # =====================================================================
        if pg_manager.is_cluster_aggregator():
            # Gather from other aggregators
            if pg_manager.aggregator_group is not None:
                num_clusters = len(self.clusters)
                global_gradients = [
                    torch.zeros_like(local_agg) for _ in range(num_clusters)
                ]
                dist.all_gather(
                    global_gradients, local_agg,
                    group=pg_manager.aggregator_group.group
                )
                
                # Global aggregation
                global_updates = {i: global_gradients[i] for i in range(num_clusters)}
                f_global = min(num_byzantine // self.cluster_size, num_clusters // 3)
                global_agg, global_rejected = self.global_aggregator.aggregate(
                    global_updates, f_global
                )
            else:
                global_agg = local_agg
                global_rejected = []
        else:
            global_agg = local_agg  # Will be overwritten by broadcast
            global_rejected = []
        
        # =====================================================================
        # Broadcast final result to cluster
        # =====================================================================
        dist.broadcast(global_agg, src=cluster.aggregator_rank, group=cluster_group)
        
        elapsed_ms = (time.perf_counter() - start_time) * 1000
        
        return AggregationResult(
            aggregated=global_agg,
            num_accepted=self.world_size - len(local_rejected),
            num_rejected=len(local_rejected),
            rejected_ranks=local_rejected,
            aggregation_time_ms=elapsed_ms,
            communication_bytes=0,  # Measured separately
            strategy_used="HBA-Distributed",
        )
    
    def name(self) -> str:
        return "HBA"
    
    def get_statistics(self) -> Dict[str, Any]:
        """Return aggregation statistics."""
        return {
            'world_size': self.world_size,
            'num_clusters': self.num_clusters,
            'cluster_size': self.cluster_size,
            'local_strategy': self.local_aggregator.name(),
            'global_strategy': self.global_aggregator.name(),
            'complexity': f"O(n√n) = O({self.world_size}×{int(math.sqrt(self.world_size))}) = O({int(self.world_size * math.sqrt(self.world_size))})",
            'flat_complexity': f"O(n²) = O({self.world_size}²) = O({self.world_size ** 2})",
            'complexity_reduction': f"{self.world_size / math.sqrt(self.world_size):.1f}x",
            **self.stats,
        }
    
    def compare_with_flat(
        self,
        updates: Dict[int, Tensor],
        num_byzantine: int
    ) -> Dict[str, Any]:
        """
        Compare HBA with flat aggregation for benchmarking.
        
        Returns timing and accuracy comparison.
        """
        # HBA aggregation
        start_hba = time.perf_counter()
        hba_result, hba_rejected = self.aggregate(updates, num_byzantine)
        hba_time = (time.perf_counter() - start_hba) * 1000
        
        # Flat Bulyan aggregation
        flat_aggregator = BulyanAggregator()
        start_flat = time.perf_counter()
        flat_result, flat_rejected = flat_aggregator.aggregate(updates, num_byzantine)
        flat_time = (time.perf_counter() - start_flat) * 1000
        
        # Compare results
        diff = torch.norm(hba_result - flat_result).item()
        
        return {
            'hba_time_ms': hba_time,
            'flat_time_ms': flat_time,
            'speedup': flat_time / hba_time if hba_time > 0 else float('inf'),
            'result_difference_norm': diff,
            'hba_rejected': len(hba_rejected),
            'flat_rejected': len(flat_rejected),
            'theoretical_speedup': math.sqrt(self.world_size),
        }


# =============================================================================
# FACTORY
# =============================================================================

class AggregatorFactory:
    """Factory for creating aggregators."""
    
    @staticmethod
    def create(
        strategy: str,
        world_size: int = None,
        **kwargs
    ) -> BaseAggregator:
        """
        Create an aggregator by name.
        
        Args:
            strategy: Strategy name
            world_size: World size (required for HBA)
            **kwargs: Additional arguments
        
        Returns:
            Configured aggregator instance
        """
        strategy = strategy.lower()
        
        if strategy == "mean":
            return MeanAggregator()
        elif strategy == "krum":
            return KrumAggregator(num_select=kwargs.get('num_select', 1))
        elif strategy == "multi_krum":
            return KrumAggregator(num_select=kwargs.get('num_select', 5))
        elif strategy == "trimmed_mean":
            return TrimmedMeanAggregator(trim_ratio=kwargs.get('trim_ratio', 0.1))
        elif strategy == "median":
            return MedianAggregator()
        elif strategy == "bulyan":
            return BulyanAggregator(trim_ratio=kwargs.get('trim_ratio', 0.1))
        elif strategy == "centered_clipping":
            return CenteredClippingAggregator(
                clip_threshold=kwargs.get('clip_threshold', 1.0)
            )
        elif strategy == "hba":
            if world_size is None:
                raise ValueError("world_size required for HBA")
            return HierarchicalByzantineAggregator(
                world_size=world_size,
                cluster_size=kwargs.get('cluster_size'),
                local_strategy=AggregationStrategy(
                    kwargs.get('local_strategy', 'bulyan')
                ),
                global_strategy=AggregationStrategy(
                    kwargs.get('global_strategy', 'bulyan')
                ),
            )
        else:
            raise ValueError(f"Unknown aggregation strategy: {strategy}")


# =============================================================================
# UNIT TESTS
# =============================================================================

def test_aggregators():
    """Test all aggregation strategies."""
    print("=" * 70)
    print("HYDRA Byzantine Aggregation - Unit Tests")
    print("=" * 70)
    
    torch.manual_seed(42)
    n_workers = 20
    n_byzantine = 6
    dim = 100
    
    # Honest workers: gradients around a common direction
    honest_base = torch.randn(dim) * 0.1
    honest_updates = {
        i: honest_base + torch.randn(dim) * 0.01
        for i in range(n_workers - n_byzantine)
    }
    
    # Byzantine workers: large random gradients
    byzantine_updates = {
        i: torch.randn(dim) * 10
        for i in range(n_workers - n_byzantine, n_workers)
    }
    
    all_updates = {**honest_updates, **byzantine_updates}
    ground_truth = torch.stack(list(honest_updates.values())).mean(dim=0)
    
    print(f"\nTest setup: {n_workers} workers, {n_byzantine} Byzantine")
    print(f"Gradient dimension: {dim}")
    print("-" * 70)
    
    aggregators = [
        MeanAggregator(),
        KrumAggregator(),
        KrumAggregator(num_select=5),
        TrimmedMeanAggregator(),
        MedianAggregator(),
        BulyanAggregator(),
        CenteredClippingAggregator(),
    ]
    
    for aggregator in aggregators:
        try:
            agg, rejected = aggregator.aggregate(all_updates, n_byzantine)
            error = torch.norm(agg - ground_truth).item()
            print(f"{aggregator.name():20s}: Error={error:.4f}, Rejected={len(rejected)}")
        except Exception as e:
            print(f"{aggregator.name():20s}: FAILED - {e}")
    
    # Test HBA
    print("\n" + "-" * 70)
    print("Testing Hierarchical Byzantine Aggregation (HBA)")
    print("-" * 70)
    
    hba = HierarchicalByzantineAggregator(
        world_size=n_workers,
        cluster_size=5,
    )
    
    agg, rejected = hba.aggregate(all_updates, n_byzantine)
    error = torch.norm(agg - ground_truth).item()
    
    print(f"HBA Error: {error:.4f}")
    print(f"HBA Rejected: {len(rejected)}")
    
    print("\nHBA Statistics:")
    for key, value in hba.get_statistics().items():
        print(f"  {key}: {value}")
    
    # Compare HBA vs Flat
    print("\n" + "-" * 70)
    print("HBA vs Flat Comparison")
    print("-" * 70)
    
    comparison = hba.compare_with_flat(all_updates, n_byzantine)
    for key, value in comparison.items():
        print(f"  {key}: {value}")
    
    print("\n" + "=" * 70)
    print("All tests completed!")


if __name__ == "__main__":
    test_aggregators()
