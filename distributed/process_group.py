"""
HYDRA Process Group Manager
===========================

Manages torch.distributed process groups for hierarchical communication.

Supports:
- Global process group (all workers)
- Cluster groups (for HBA local aggregation)
- Aggregator groups (cluster leaders)
- Custom groups for specific communication patterns

This is a PRIMARY CONTRIBUTION for TPDS:
Hierarchical process groups enable O(n√n) message complexity.
"""

import logging
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass
import time
import math

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from hydra.core.config import DistributedConfig
from hydra.core.types import ClusterState

logger = logging.getLogger(__name__)


@dataclass
class ProcessGroupInfo:
    """Information about a process group."""
    group: ProcessGroup
    ranks: List[int]
    size: int
    name: str


class ProcessGroupManager:
    """
    Manages distributed process groups for HYDRA.
    
    Creates hierarchical process groups for HBA:
    - Level 0: Individual workers
    - Level 1: Cluster groups (local aggregation)
    - Level 2: Aggregator group (global aggregation)
    
    THEOREM (HBA Complexity):
    With K = √n clusters of size m = √n, total message complexity is:
    - Intra-cluster: K × O(m²) = O(n√n)
    - Inter-cluster: O(K²) = O(n)
    - Total: O(n√n)
    """
    
    def __init__(self, config: DistributedConfig):
        """
        Initialize the process group manager.
        
        Args:
            config: Distributed configuration
        """
        self.config = config
        self.rank = config.rank
        self.world_size = config.world_size
        
        # Process groups
        self.global_group: Optional[ProcessGroup] = None
        self.cluster_groups: Dict[int, ProcessGroupInfo] = {}
        self.aggregator_group: Optional[ProcessGroupInfo] = None
        
        # Cluster assignment
        self.cluster_states: Dict[int, ClusterState] = {}
        self.my_cluster_id: int = -1
        
        # Statistics
        self.init_time: float = 0.0
        self.comm_times: List[float] = []
        
        self.initialized = False
    
    def initialize(self) -> None:
        """Initialize all process groups."""
        if self.initialized:
            logger.warning("Process groups already initialized")
            return
        
        if not dist.is_initialized():
            raise RuntimeError(
                "torch.distributed must be initialized before ProcessGroupManager"
            )
        
        start_time = time.perf_counter()
        
        # Global group is the default WORLD group
        self.global_group = dist.group.WORLD
        
        # Create hierarchical groups if enabled
        if self.config.use_hierarchy and self.world_size > 1:
            self._create_hierarchical_groups()
        
        self.init_time = time.perf_counter() - start_time
        self.initialized = True
        
        logger.info(
            f"Process groups initialized in {self.init_time:.3f}s. "
            f"Clusters: {len(self.cluster_states)}, "
            f"My cluster: {self.my_cluster_id}"
        )
    
    def _create_hierarchical_groups(self) -> None:
        """Create hierarchical process groups for HBA."""
        n = self.world_size
        cluster_size = self.config.cluster_size
        num_clusters = (n + cluster_size - 1) // cluster_size
        
        logger.info(
            f"Creating {num_clusters} clusters of size ~{cluster_size}"
        )
        
        # Create cluster groups
        aggregator_ranks = []
        
        for cluster_id in range(num_clusters):
            start_rank = cluster_id * cluster_size
            end_rank = min(start_rank + cluster_size, n)
            member_ranks = list(range(start_rank, end_rank))
            
            # First member is the cluster aggregator
            aggregator_rank = member_ranks[0]
            aggregator_ranks.append(aggregator_rank)
            
            # Create process group for this cluster
            # IMPORTANT: All ranks must call new_group collectively
            group = dist.new_group(ranks=member_ranks)
            
            self.cluster_groups[cluster_id] = ProcessGroupInfo(
                group=group,
                ranks=member_ranks,
                size=len(member_ranks),
                name=f"cluster_{cluster_id}",
            )
            
            # Create cluster state
            self.cluster_states[cluster_id] = ClusterState(
                cluster_id=cluster_id,
                member_ranks=member_ranks,
                aggregator_rank=aggregator_rank,
                trust_scores={r: 1.0 for r in member_ranks},
            )
            
            # Track which cluster this rank belongs to
            if self.rank in member_ranks:
                self.my_cluster_id = cluster_id
        
        # Create aggregator group (cluster leaders)
        if len(aggregator_ranks) > 1:
            agg_group = dist.new_group(ranks=aggregator_ranks)
            self.aggregator_group = ProcessGroupInfo(
                group=agg_group,
                ranks=aggregator_ranks,
                size=len(aggregator_ranks),
                name="aggregators",
            )
        
        logger.info(
            f"Created {num_clusters} cluster groups and 1 aggregator group. "
            f"Aggregators: {aggregator_ranks}"
        )
    
    def get_my_cluster(self) -> Optional[ClusterState]:
        """Get the cluster state for this rank."""
        if self.my_cluster_id < 0:
            return None
        return self.cluster_states.get(self.my_cluster_id)
    
    def get_my_cluster_group(self) -> Optional[ProcessGroup]:
        """Get the process group for this rank's cluster."""
        if self.my_cluster_id < 0:
            return None
        info = self.cluster_groups.get(self.my_cluster_id)
        return info.group if info else None
    
    def is_cluster_aggregator(self) -> bool:
        """Check if this rank is a cluster aggregator."""
        cluster = self.get_my_cluster()
        if cluster is None:
            return False
        return cluster.aggregator_rank == self.rank
    
    def get_cluster_for_rank(self, rank: int) -> int:
        """Get cluster ID for a given rank."""
        return rank // self.config.cluster_size
    
    def barrier(self, group: Optional[ProcessGroup] = None) -> None:
        """Synchronize all processes in a group."""
        dist.barrier(group=group)
    
    def all_reduce(
        self,
        tensor: torch.Tensor,
        group: Optional[ProcessGroup] = None,
        op: dist.ReduceOp = dist.ReduceOp.SUM,
        async_op: bool = False
    ) -> Optional[dist.Work]:
        """
        All-reduce a tensor within a group.
        
        Args:
            tensor: Tensor to reduce (modified in-place)
            group: Process group (None for global)
            op: Reduction operation
            async_op: Whether to run asynchronously
        
        Returns:
            Work handle if async_op, else None
        """
        start_time = time.perf_counter()
        
        work = dist.all_reduce(tensor, op=op, group=group, async_op=async_op)
        
        if not async_op:
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            self.comm_times.append(elapsed_ms)
        
        return work
    
    def all_gather(
        self,
        tensor_list: List[torch.Tensor],
        tensor: torch.Tensor,
        group: Optional[ProcessGroup] = None,
        async_op: bool = False
    ) -> Optional[dist.Work]:
        """
        All-gather tensors from all processes in a group.
        
        Args:
            tensor_list: Output list of tensors (one per process)
            tensor: Input tensor from this process
            group: Process group (None for global)
            async_op: Whether to run asynchronously
        
        Returns:
            Work handle if async_op, else None
        """
        return dist.all_gather(
            tensor_list, tensor, group=group, async_op=async_op
        )
    
    def gather(
        self,
        tensor: torch.Tensor,
        gather_list: Optional[List[torch.Tensor]] = None,
        dst: int = 0,
        group: Optional[ProcessGroup] = None,
        async_op: bool = False
    ) -> Optional[dist.Work]:
        """
        Gather tensors to a single process.
        
        Args:
            tensor: Input tensor from this process
            gather_list: Output list (only on dst)
            dst: Destination rank
            group: Process group (None for global)
            async_op: Whether to run asynchronously
        
        Returns:
            Work handle if async_op, else None
        """
        return dist.gather(
            tensor, gather_list, dst=dst, group=group, async_op=async_op
        )
    
    def broadcast(
        self,
        tensor: torch.Tensor,
        src: int,
        group: Optional[ProcessGroup] = None,
        async_op: bool = False
    ) -> Optional[dist.Work]:
        """
        Broadcast tensor from source to all processes.
        
        Args:
            tensor: Tensor to broadcast (modified on non-src)
            src: Source rank
            group: Process group (None for global)
            async_op: Whether to run asynchronously
        
        Returns:
            Work handle if async_op, else None
        """
        return dist.broadcast(tensor, src=src, group=group, async_op=async_op)
    
    def reduce(
        self,
        tensor: torch.Tensor,
        dst: int,
        op: dist.ReduceOp = dist.ReduceOp.SUM,
        group: Optional[ProcessGroup] = None,
        async_op: bool = False
    ) -> Optional[dist.Work]:
        """
        Reduce tensor to a single process.
        
        Args:
            tensor: Tensor to reduce
            dst: Destination rank
            op: Reduction operation
            group: Process group (None for global)
            async_op: Whether to run asynchronously
        
        Returns:
            Work handle if async_op, else None
        """
        return dist.reduce(
            tensor, dst=dst, op=op, group=group, async_op=async_op
        )
    
    def send(
        self,
        tensor: torch.Tensor,
        dst: int,
        group: Optional[ProcessGroup] = None,
        tag: int = 0
    ) -> None:
        """Send tensor to destination rank."""
        dist.send(tensor, dst=dst, group=group, tag=tag)
    
    def recv(
        self,
        tensor: torch.Tensor,
        src: int,
        group: Optional[ProcessGroup] = None,
        tag: int = 0
    ) -> None:
        """Receive tensor from source rank."""
        dist.recv(tensor, src=src, group=group, tag=tag)
    
    def get_world_size(self, group: Optional[ProcessGroup] = None) -> int:
        """Get size of a process group."""
        return dist.get_world_size(group=group)
    
    def get_rank(self, group: Optional[ProcessGroup] = None) -> int:
        """Get rank within a process group."""
        return dist.get_rank(group=group)
    
    def cleanup(self) -> None:
        """Cleanup process groups."""
        if not self.initialized:
            return
        
        # Process groups are cleaned up when dist.destroy_process_group() is called
        self.initialized = False
        logger.info("Process group manager cleaned up")
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get communication statistics."""
        stats = {
            'world_size': self.world_size,
            'num_clusters': len(self.cluster_states),
            'cluster_size': self.config.cluster_size,
            'my_cluster': self.my_cluster_id,
            'is_aggregator': self.is_cluster_aggregator(),
            'init_time_ms': self.init_time * 1000,
        }
        
        if self.comm_times:
            stats['comm_stats'] = {
                'num_ops': len(self.comm_times),
                'total_ms': sum(self.comm_times),
                'avg_ms': sum(self.comm_times) / len(self.comm_times),
                'max_ms': max(self.comm_times),
                'min_ms': min(self.comm_times),
            }
        
        return stats
    
    def get_complexity_analysis(self) -> Dict[str, Any]:
        """
        Analyze theoretical vs. actual communication complexity.
        
        THEOREM (HBA Complexity):
        Hierarchical aggregation achieves O(n√n) vs O(n²) for flat.
        """
        n = self.world_size
        k = len(self.cluster_states) or 1
        m = self.config.cluster_size
        
        # Flat complexity: O(n²)
        flat_messages = n * (n - 1)
        
        # Hierarchical complexity: O(n√n)
        # Level 1: k clusters × m² messages each
        # Level 2: k² messages between aggregators
        level1_messages = k * (m * (m - 1))
        level2_messages = k * (k - 1)
        hba_messages = level1_messages + level2_messages
        
        return {
            'world_size': n,
            'num_clusters': k,
            'cluster_size': m,
            'flat_complexity': {
                'theoretical': f"O(n²) = O({n}²) = O({n*n})",
                'messages': flat_messages,
            },
            'hba_complexity': {
                'theoretical': f"O(n√n) ≈ O({n}×{int(math.sqrt(n))}) = O({int(n * math.sqrt(n))})",
                'level1_messages': level1_messages,
                'level2_messages': level2_messages,
                'total_messages': hba_messages,
            },
            'savings': {
                'message_reduction': 1.0 - hba_messages / max(1, flat_messages),
                'speedup_factor': flat_messages / max(1, hba_messages),
            }
        }


if __name__ == "__main__":
    # Test process group manager
    import torch.distributed as dist
    
    def test_pg_manager(rank: int, config: DistributedConfig):
        """Test process group manager."""
        # Initialize distributed
        dist.init_process_group(
            backend=config.backend,
            init_method=config.init_method,
            world_size=config.world_size,
            rank=rank,
        )
        
        # Create and initialize manager
        pg_manager = ProcessGroupManager(config)
        pg_manager.initialize()
        
        # Print info
        if rank == 0:
            print("\nProcess Group Statistics:")
            for key, value in pg_manager.get_statistics().items():
                print(f"  {key}: {value}")
            
            print("\nComplexity Analysis:")
            for key, value in pg_manager.get_complexity_analysis().items():
                print(f"  {key}: {value}")
        
        # Test all-reduce within cluster
        cluster_group = pg_manager.get_my_cluster_group()
        if cluster_group is not None:
            tensor = torch.ones(10) * (rank + 1)
            pg_manager.all_reduce(tensor, group=cluster_group)
            print(f"Rank {rank}: Cluster all-reduce result = {tensor[0].item():.1f}")
        
        # Cleanup
        pg_manager.cleanup()
        dist.destroy_process_group()
    
    # Run test
    from hydra.distributed.launcher import DistributedLauncher, get_free_port
    
    config = DistributedConfig(
        world_size=4,
        gpus_per_node=4,
        backend='gloo',
        master_port=get_free_port(),
        use_hierarchy=True,
        cluster_size=2,
    )
    
    launcher = DistributedLauncher(config)
    launcher.launch(test_pg_manager)
