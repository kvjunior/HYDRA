"""
HYDRA Communication Primitives
==============================

High-level communication operations with timing and compression support.
"""

import time
import logging
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.distributed import ProcessGroup

logger = logging.getLogger(__name__)


@dataclass
class CommunicationStats:
    """Statistics for a communication operation."""
    operation: str
    size_bytes: int
    time_ms: float
    bandwidth_gbps: float
    
    @property
    def throughput_mbps(self) -> float:
        """Compute throughput in MB/s."""
        if self.time_ms <= 0:
            return 0.0
        return (self.size_bytes / 1e6) / (self.time_ms / 1000)


class CommunicationTimer:
    """Context manager for timing communication operations."""
    
    def __init__(self, name: str, size_bytes: int = 0):
        self.name = name
        self.size_bytes = size_bytes
        self.start_time = 0.0
        self.elapsed_ms = 0.0
    
    def __enter__(self):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.start_time = time.perf_counter()
        return self
    
    def __exit__(self, *args):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.elapsed_ms = (time.perf_counter() - self.start_time) * 1000
    
    def get_stats(self) -> CommunicationStats:
        """Get communication statistics."""
        bandwidth = 0.0
        if self.elapsed_ms > 0:
            bandwidth = (self.size_bytes * 8 / 1e9) / (self.elapsed_ms / 1000)
        
        return CommunicationStats(
            operation=self.name,
            size_bytes=self.size_bytes,
            time_ms=self.elapsed_ms,
            bandwidth_gbps=bandwidth,
        )


def all_reduce_gradients(
    model: nn.Module,
    group: Optional[ProcessGroup] = None,
    async_op: bool = False
) -> Tuple[Optional[dist.Work], CommunicationStats]:
    """
    All-reduce all gradients in a model.
    
    Args:
        model: Model with computed gradients
        group: Process group (None for WORLD)
        async_op: Whether to run asynchronously
    
    Returns:
        Tuple of (work handle if async, communication stats)
    """
    # Collect gradients
    gradients = []
    for param in model.parameters():
        if param.grad is not None:
            gradients.append(param.grad.data)
    
    if not gradients:
        return None, CommunicationStats("all_reduce", 0, 0, 0)
    
    # Flatten for efficient all-reduce
    flat_grads = torch.cat([g.view(-1) for g in gradients])
    size_bytes = flat_grads.numel() * flat_grads.element_size()
    
    # All-reduce
    with CommunicationTimer("all_reduce", size_bytes) as timer:
        work = dist.all_reduce(flat_grads, group=group, async_op=async_op)
        
        if not async_op:
            # Unflatten and update gradients
            offset = 0
            for param in model.parameters():
                if param.grad is not None:
                    numel = param.grad.numel()
                    param.grad.data = flat_grads[offset:offset + numel].view(param.grad.shape)
                    offset += numel
    
    return work, timer.get_stats()


def all_reduce_tensor(
    tensor: Tensor,
    op: dist.ReduceOp = dist.ReduceOp.SUM,
    group: Optional[ProcessGroup] = None,
    async_op: bool = False
) -> Tuple[Optional[dist.Work], CommunicationStats]:
    """
    All-reduce a single tensor.
    
    Args:
        tensor: Tensor to reduce (modified in-place)
        op: Reduction operation
        group: Process group
        async_op: Whether to run asynchronously
    
    Returns:
        Tuple of (work handle if async, communication stats)
    """
    size_bytes = tensor.numel() * tensor.element_size()
    
    with CommunicationTimer("all_reduce", size_bytes) as timer:
        work = dist.all_reduce(tensor, op=op, group=group, async_op=async_op)
    
    return work, timer.get_stats()


def broadcast_model(
    model: nn.Module,
    src: int = 0,
    group: Optional[ProcessGroup] = None
) -> CommunicationStats:
    """
    Broadcast model parameters from source rank.
    
    Args:
        model: Model to broadcast
        src: Source rank
        group: Process group
    
    Returns:
        Communication statistics
    """
    total_bytes = 0
    total_time = 0.0
    
    for param in model.parameters():
        size_bytes = param.numel() * param.element_size()
        total_bytes += size_bytes
        
        with CommunicationTimer("broadcast", size_bytes) as timer:
            dist.broadcast(param.data, src=src, group=group)
        
        total_time += timer.elapsed_ms
    
    bandwidth = 0.0
    if total_time > 0:
        bandwidth = (total_bytes * 8 / 1e9) / (total_time / 1000)
    
    return CommunicationStats(
        operation="broadcast_model",
        size_bytes=total_bytes,
        time_ms=total_time,
        bandwidth_gbps=bandwidth,
    )


def gather_updates(
    tensor: Tensor,
    dst: int = 0,
    group: Optional[ProcessGroup] = None
) -> Tuple[Optional[List[Tensor]], CommunicationStats]:
    """
    Gather tensors from all ranks to destination.
    
    Args:
        tensor: Local tensor
        dst: Destination rank
        group: Process group
    
    Returns:
        Tuple of (list of tensors on dst, communication stats)
    """
    world_size = dist.get_world_size(group)
    rank = dist.get_rank(group)
    size_bytes = tensor.numel() * tensor.element_size() * world_size
    
    gather_list = None
    if rank == dst:
        gather_list = [torch.zeros_like(tensor) for _ in range(world_size)]
    
    with CommunicationTimer("gather", size_bytes) as timer:
        dist.gather(tensor, gather_list, dst=dst, group=group)
    
    return gather_list, timer.get_stats()


def scatter_data(
    scatter_list: Optional[List[Tensor]],
    tensor: Tensor,
    src: int = 0,
    group: Optional[ProcessGroup] = None
) -> CommunicationStats:
    """
    Scatter tensors from source to all ranks.
    
    Args:
        scatter_list: List of tensors to scatter (on src)
        tensor: Output tensor
        src: Source rank
        group: Process group
    
    Returns:
        Communication statistics
    """
    world_size = dist.get_world_size(group)
    size_bytes = tensor.numel() * tensor.element_size() * world_size
    
    with CommunicationTimer("scatter", size_bytes) as timer:
        dist.scatter(tensor, scatter_list, src=src, group=group)
    
    return timer.get_stats()


def all_gather_tensors(
    tensor: Tensor,
    group: Optional[ProcessGroup] = None
) -> Tuple[List[Tensor], CommunicationStats]:
    """
    All-gather tensors from all ranks.
    
    Args:
        tensor: Local tensor
        group: Process group
    
    Returns:
        Tuple of (list of tensors from all ranks, communication stats)
    """
    world_size = dist.get_world_size(group)
    size_bytes = tensor.numel() * tensor.element_size() * world_size
    
    tensor_list = [torch.zeros_like(tensor) for _ in range(world_size)]
    
    with CommunicationTimer("all_gather", size_bytes) as timer:
        dist.all_gather(tensor_list, tensor, group=group)
    
    return tensor_list, timer.get_stats()


def reduce_scatter(
    output: Tensor,
    input_list: List[Tensor],
    op: dist.ReduceOp = dist.ReduceOp.SUM,
    group: Optional[ProcessGroup] = None
) -> CommunicationStats:
    """
    Reduce and scatter operation.
    
    Args:
        output: Output tensor
        input_list: List of input tensors
        op: Reduction operation
        group: Process group
    
    Returns:
        Communication statistics
    """
    size_bytes = sum(t.numel() * t.element_size() for t in input_list)
    
    with CommunicationTimer("reduce_scatter", size_bytes) as timer:
        dist.reduce_scatter(output, input_list, op=op, group=group)
    
    return timer.get_stats()


class GradientAccumulator:
    """
    Accumulates gradients across micro-batches before communication.
    
    Useful for gradient accumulation with large effective batch sizes.
    """
    
    def __init__(self, model: nn.Module, accumulation_steps: int = 1):
        """
        Args:
            model: Model to accumulate gradients for
            accumulation_steps: Number of micro-batches before sync
        """
        self.model = model
        self.accumulation_steps = accumulation_steps
        self.current_step = 0
        
        # Accumulated gradients
        self.accumulated_grads: Dict[str, Tensor] = {}
    
    def accumulate(self) -> bool:
        """
        Accumulate current gradients.
        
        Returns:
            True if accumulation is complete (ready for sync)
        """
        for name, param in self.model.named_parameters():
            if param.grad is not None:
                if name not in self.accumulated_grads:
                    self.accumulated_grads[name] = param.grad.data.clone()
                else:
                    self.accumulated_grads[name] += param.grad.data
        
        self.current_step += 1
        
        return self.current_step >= self.accumulation_steps
    
    def get_accumulated_gradients(self) -> Dict[str, Tensor]:
        """Get accumulated gradients (averaged)."""
        return {
            name: grad / self.accumulation_steps
            for name, grad in self.accumulated_grads.items()
        }
    
    def reset(self) -> None:
        """Reset accumulator."""
        self.accumulated_grads.clear()
        self.current_step = 0
    
    def sync_and_apply(
        self,
        optimizer: torch.optim.Optimizer,
        group: Optional[ProcessGroup] = None
    ) -> CommunicationStats:
        """
        Sync accumulated gradients and apply to model.
        
        Args:
            optimizer: Optimizer for parameter updates
            group: Process group for all-reduce
        
        Returns:
            Communication statistics
        """
        # Set averaged gradients
        for name, param in self.model.named_parameters():
            if name in self.accumulated_grads:
                param.grad = self.accumulated_grads[name] / self.accumulation_steps
        
        # All-reduce
        _, stats = all_reduce_gradients(self.model, group=group)
        
        # Normalize by world size
        world_size = dist.get_world_size(group) if dist.is_initialized() else 1
        for param in self.model.parameters():
            if param.grad is not None:
                param.grad /= world_size
        
        # Step optimizer
        optimizer.step()
        optimizer.zero_grad()
        
        # Reset accumulator
        self.reset()
        
        return stats
