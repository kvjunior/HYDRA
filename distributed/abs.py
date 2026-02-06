"""
HYDRA Asynchronous Bounded Staleness (ABS)
==========================================

Implementation of Asynchronous Bounded Staleness for distributed training.

This is a PRIMARY CONTRIBUTION for TPDS:
ABS enables overlap of computation and communication while bounding divergence.

Reference:
- Ho et al., "More Effective Distributed ML via a Stale Synchronous Parallel 
  Parameter Server", NeurIPS 2013

THEOREM (ABS Convergence):
Under bounded staleness τ and standard smoothness assumptions (L-smooth, 
σ²-bounded variance), ABS converges at rate:

    E[||∇f(x_T)||²] ≤ O(1/√T + τ²σ²/T)

where T is total iterations and τ is the staleness bound.

PROOF SKETCH:
1. Decompose error into optimization error and staleness error
2. Optimization error: Standard SGD analysis gives O(1/√T)
3. Staleness error: Bounded by τ × gradient Lipschitz constant × learning rate
4. Combining: O(1/√T) + O(τ²/T) = O(1/√T + τ²/T)

Full proof in PROOFS.md
"""

import threading
import queue
import time
import logging
from typing import Dict, List, Optional, Any, Callable, Tuple
from dataclasses import dataclass, field
from collections import deque
from abc import ABC, abstractmethod

import torch
import torch.distributed as dist
from torch import Tensor, nn

from hydra.core.config import DistributedConfig
from hydra.core.types import WorkerUpdate

logger = logging.getLogger(__name__)


@dataclass
class ABSConfig:
    """Configuration for Asynchronous Bounded Staleness."""
    max_staleness: int = 3           # Maximum allowed staleness (τ)
    sync_frequency: int = 10         # Force sync every N iterations
    warmup_iterations: int = 100     # Synchronous warmup before async
    timeout_seconds: float = 30.0    # Timeout for waiting on gradients
    
    # Adaptive staleness (HYDRA contribution)
    adaptive_staleness: bool = True
    min_staleness: int = 1
    staleness_adaptation_rate: float = 0.1
    
    # Momentum correction
    momentum_correction: bool = True
    momentum: float = 0.9


@dataclass
class ABSState:
    """State for ABS training."""
    global_iteration: int = 0
    pending_updates: Dict[int, WorkerUpdate] = field(default_factory=dict)
    applied_updates: int = 0
    rejected_updates: int = 0
    stale_updates: int = 0
    
    # Per-worker tracking
    worker_iterations: Dict[int, int] = field(default_factory=dict)
    worker_staleness: Dict[int, List[int]] = field(default_factory=dict)
    
    # Adaptive staleness
    current_staleness_bound: int = 3


class GradientBuffer:
    """
    Thread-safe buffer for asynchronous gradient collection.
    
    Maintains a sliding window of gradients with staleness tracking.
    """
    
    def __init__(self, max_size: int = 100):
        self.max_size = max_size
        self.buffer: deque = deque(maxlen=max_size)
        self.lock = threading.Lock()
        self.condition = threading.Condition(self.lock)
    
    def put(self, update: WorkerUpdate) -> None:
        """Add an update to the buffer."""
        with self.lock:
            self.buffer.append(update)
            self.condition.notify_all()
    
    def get(
        self,
        min_count: int = 1,
        timeout: float = None
    ) -> List[WorkerUpdate]:
        """
        Get updates from buffer.
        
        Args:
            min_count: Minimum number of updates to return
            timeout: Maximum time to wait
        
        Returns:
            List of updates
        """
        with self.condition:
            start_time = time.time()
            
            while len(self.buffer) < min_count:
                remaining = None
                if timeout is not None:
                    elapsed = time.time() - start_time
                    remaining = timeout - elapsed
                    if remaining <= 0:
                        break
                
                self.condition.wait(timeout=remaining)
            
            updates = list(self.buffer)
            self.buffer.clear()
            return updates
    
    def get_immediate(self) -> List[WorkerUpdate]:
        """Get all available updates without waiting."""
        with self.lock:
            updates = list(self.buffer)
            self.buffer.clear()
            return updates
    
    def __len__(self) -> int:
        with self.lock:
            return len(self.buffer)


class AsynchronousBoundedStaleness:
    """
    Asynchronous Bounded Staleness coordinator.
    
    Manages asynchronous gradient updates with staleness bounds:
    - Accepts gradients up to τ iterations old
    - Rejects gradients older than τ
    - Optionally adapts τ based on worker speeds
    
    THEOREM (ABS Convergence):
    Under bounded staleness τ, ABS converges at rate O(1/√T + τ²/T).
    """
    
    def __init__(
        self,
        config: ABSConfig,
        dist_config: DistributedConfig,
        model: nn.Module
    ):
        """
        Initialize ABS coordinator.
        
        Args:
            config: ABS configuration
            dist_config: Distributed configuration
            model: Model being trained
        """
        self.config = config
        self.dist_config = dist_config
        self.model = model
        self.rank = dist_config.rank
        self.world_size = dist_config.world_size
        
        # State
        self.state = ABSState(
            current_staleness_bound=config.max_staleness
        )
        for r in range(self.world_size):
            self.state.worker_iterations[r] = 0
            self.state.worker_staleness[r] = []
        
        # Gradient buffer
        self.gradient_buffer = GradientBuffer()
        
        # Momentum buffer for correction
        if config.momentum_correction:
            self.momentum_buffer: Dict[str, Tensor] = {}
        
        # Running flag
        self._running = False
        self._receiver_thread: Optional[threading.Thread] = None
    
    def start(self) -> None:
        """Start the ABS coordinator."""
        self._running = True
        
        # Start gradient receiver thread
        self._receiver_thread = threading.Thread(
            target=self._gradient_receiver_loop,
            daemon=True
        )
        self._receiver_thread.start()
        
        logger.info(
            f"ABS started with staleness bound τ={self.config.max_staleness}"
        )
    
    def stop(self) -> None:
        """Stop the ABS coordinator."""
        self._running = False
        if self._receiver_thread is not None:
            self._receiver_thread.join(timeout=5.0)
        logger.info("ABS stopped")
    
    def _gradient_receiver_loop(self) -> None:
        """Background thread for receiving gradients."""
        while self._running:
            try:
                # This would use non-blocking receives in real implementation
                # For now, we use polling
                time.sleep(0.001)  # 1ms polling interval
            except Exception as e:
                logger.error(f"Gradient receiver error: {e}")
    
    def submit_gradient(
        self,
        gradient: Dict[str, Tensor],
        iteration: int
    ) -> bool:
        """
        Submit a gradient from this worker.
        
        Args:
            gradient: Dictionary of parameter gradients
            iteration: Training iteration this gradient was computed at
        
        Returns:
            True if gradient was accepted, False if rejected due to staleness
        """
        staleness = self.state.global_iteration - iteration
        
        # Check staleness bound
        if staleness > self.state.current_staleness_bound:
            self.state.rejected_updates += 1
            self.state.stale_updates += 1
            logger.warning(
                f"Rejected gradient from iteration {iteration} "
                f"(staleness={staleness} > τ={self.state.current_staleness_bound})"
            )
            return False
        
        # Flatten gradient for transmission
        flat_gradient = self._flatten_gradient(gradient)
        
        # Create update
        update = WorkerUpdate(
            rank=self.rank,
            gradient=flat_gradient,
            iteration=iteration,
            timestamp=time.time(),
            staleness=staleness,
        )
        
        # Add to buffer
        self.gradient_buffer.put(update)
        self.state.applied_updates += 1
        
        # Track staleness
        self.state.worker_staleness[self.rank].append(staleness)
        if len(self.state.worker_staleness[self.rank]) > 100:
            self.state.worker_staleness[self.rank] = \
                self.state.worker_staleness[self.rank][-100:]
        
        return True
    
    def get_aggregated_gradient(
        self,
        min_gradients: int = None,
        timeout: float = None
    ) -> Tuple[Dict[str, Tensor], int]:
        """
        Get aggregated gradient from available workers.
        
        Args:
            min_gradients: Minimum number of gradients to wait for
            timeout: Maximum time to wait
        
        Returns:
            Tuple of (aggregated gradient dict, number of gradients used)
        """
        if min_gradients is None:
            min_gradients = max(1, self.world_size // 2)
        
        if timeout is None:
            timeout = self.config.timeout_seconds
        
        # Collect updates
        updates = self.gradient_buffer.get(
            min_count=min_gradients,
            timeout=timeout
        )
        
        if not updates:
            # Return zero gradient if no updates available
            return self._zero_gradient(), 0
        
        # Filter by staleness
        valid_updates = [
            u for u in updates
            if u.staleness <= self.state.current_staleness_bound
        ]
        
        if not valid_updates:
            return self._zero_gradient(), 0
        
        # Aggregate gradients
        aggregated = valid_updates[0].gradient.clone()
        for update in valid_updates[1:]:
            aggregated += update.gradient
        aggregated /= len(valid_updates)
        
        # Apply momentum correction if enabled
        if self.config.momentum_correction:
            aggregated = self._apply_momentum_correction(aggregated, valid_updates)
        
        # Unflatten
        gradient_dict = self._unflatten_gradient(aggregated)
        
        # Update global iteration
        self.state.global_iteration += 1
        
        # Adapt staleness bound if enabled
        if self.config.adaptive_staleness:
            self._adapt_staleness_bound(valid_updates)
        
        return gradient_dict, len(valid_updates)
    
    def _flatten_gradient(self, gradient: Dict[str, Tensor]) -> Tensor:
        """Flatten gradient dictionary to single tensor."""
        tensors = []
        for name in sorted(gradient.keys()):
            tensors.append(gradient[name].view(-1))
        return torch.cat(tensors)
    
    def _unflatten_gradient(self, flat: Tensor) -> Dict[str, Tensor]:
        """Unflatten tensor back to gradient dictionary."""
        gradient = {}
        offset = 0
        
        for name, param in sorted(self.model.named_parameters()):
            if param.requires_grad:
                numel = param.numel()
                gradient[name] = flat[offset:offset + numel].view(param.shape)
                offset += numel
        
        return gradient
    
    def _zero_gradient(self) -> Dict[str, Tensor]:
        """Create zero gradient dictionary."""
        return {
            name: torch.zeros_like(param)
            for name, param in self.model.named_parameters()
            if param.requires_grad
        }
    
    def _apply_momentum_correction(
        self,
        gradient: Tensor,
        updates: List[WorkerUpdate]
    ) -> Tensor:
        """
        Apply momentum correction for stale gradients.
        
        Based on: Zheng et al., "Asynchronous Stochastic Gradient Descent 
        with Delay Compensation", ICML 2017
        """
        key = "global"
        
        if key not in self.momentum_buffer:
            self.momentum_buffer[key] = torch.zeros_like(gradient)
        
        # Compute average staleness
        avg_staleness = sum(u.staleness for u in updates) / len(updates)
        
        # Momentum correction factor
        correction = 1.0 / (1.0 + self.config.momentum * avg_staleness)
        
        # Update momentum buffer
        self.momentum_buffer[key] = (
            self.config.momentum * self.momentum_buffer[key] +
            gradient
        )
        
        # Apply correction
        corrected = correction * self.momentum_buffer[key]
        
        return corrected
    
    def _adapt_staleness_bound(self, updates: List[WorkerUpdate]) -> None:
        """
        Adaptively adjust staleness bound based on worker speeds.
        
        HYDRA Contribution: Adaptive τ for heterogeneous workers.
        """
        if not updates:
            return
        
        # Compute staleness statistics
        staleness_values = [u.staleness for u in updates]
        avg_staleness = sum(staleness_values) / len(staleness_values)
        max_staleness = max(staleness_values)
        
        # Adapt bound
        if max_staleness >= self.state.current_staleness_bound:
            # Too many stale gradients, increase bound
            new_bound = min(
                self.config.max_staleness,
                self.state.current_staleness_bound + 1
            )
        elif avg_staleness < self.state.current_staleness_bound / 2:
            # Workers are fast, decrease bound
            new_bound = max(
                self.config.min_staleness,
                self.state.current_staleness_bound - 1
            )
        else:
            new_bound = self.state.current_staleness_bound
        
        if new_bound != self.state.current_staleness_bound:
            logger.info(
                f"Adapted staleness bound: {self.state.current_staleness_bound} -> {new_bound} "
                f"(avg_staleness={avg_staleness:.1f})"
            )
            self.state.current_staleness_bound = new_bound
    
    def should_sync(self) -> bool:
        """Check if forced synchronization is needed."""
        # Sync during warmup
        if self.state.global_iteration < self.config.warmup_iterations:
            return True
        
        # Periodic sync
        if self.state.global_iteration % self.config.sync_frequency == 0:
            return True
        
        return False
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get ABS statistics."""
        stats = {
            'global_iteration': self.state.global_iteration,
            'applied_updates': self.state.applied_updates,
            'rejected_updates': self.state.rejected_updates,
            'stale_updates': self.state.stale_updates,
            'current_staleness_bound': self.state.current_staleness_bound,
            'acceptance_rate': (
                self.state.applied_updates /
                max(1, self.state.applied_updates + self.state.rejected_updates)
            ),
        }
        
        # Per-worker staleness
        for rank, staleness_list in self.state.worker_staleness.items():
            if staleness_list:
                stats[f'worker_{rank}_avg_staleness'] = (
                    sum(staleness_list) / len(staleness_list)
                )
        
        return stats


class ABSWorker:
    """
    Worker-side ABS implementation.
    
    Computes gradients asynchronously and submits to coordinator.
    """
    
    def __init__(
        self,
        rank: int,
        model: nn.Module,
        abs_coordinator: AsynchronousBoundedStaleness
    ):
        self.rank = rank
        self.model = model
        self.coordinator = abs_coordinator
        self.local_iteration = 0
    
    def compute_and_submit(
        self,
        loss: Tensor
    ) -> bool:
        """
        Compute gradient and submit to coordinator.
        
        Args:
            loss: Loss tensor to backpropagate
        
        Returns:
            True if gradient was accepted
        """
        # Compute gradient
        loss.backward()
        
        # Collect gradients
        gradient = {}
        for name, param in self.model.named_parameters():
            if param.grad is not None:
                gradient[name] = param.grad.clone()
        
        # Submit to coordinator
        accepted = self.coordinator.submit_gradient(
            gradient=gradient,
            iteration=self.local_iteration
        )
        
        self.local_iteration += 1
        
        return accepted
    
    def apply_gradient(
        self,
        gradient: Dict[str, Tensor],
        optimizer: torch.optim.Optimizer
    ) -> None:
        """
        Apply aggregated gradient to model.
        
        Args:
            gradient: Gradient dictionary from coordinator
            optimizer: Optimizer for parameter updates
        """
        # Zero existing gradients
        optimizer.zero_grad()
        
        # Set gradients
        for name, param in self.model.named_parameters():
            if name in gradient:
                param.grad = gradient[name]
        
        # Step optimizer
        optimizer.step()


class ABSParameterServer:
    """
    Centralized parameter server for ABS.
    
    Alternative to all-reduce for heterogeneous environments.
    """
    
    def __init__(
        self,
        model: nn.Module,
        abs_config: ABSConfig,
        num_workers: int
    ):
        self.model = model
        self.config = abs_config
        self.num_workers = num_workers
        
        # Current parameters
        self.parameters = {
            name: param.data.clone()
            for name, param in model.named_parameters()
        }
        
        # Gradient accumulator
        self.gradient_accumulator = {
            name: torch.zeros_like(param)
            for name, param in model.named_parameters()
        }
        self.num_accumulated = 0
        
        # Lock for thread safety
        self.lock = threading.Lock()
    
    def push_gradient(
        self,
        worker_id: int,
        gradient: Dict[str, Tensor],
        iteration: int,
        global_iteration: int
    ) -> bool:
        """
        Receive gradient from worker.
        
        Args:
            worker_id: ID of submitting worker
            gradient: Gradient dictionary
            iteration: Worker's local iteration
            global_iteration: Current global iteration
        
        Returns:
            True if accepted
        """
        staleness = global_iteration - iteration
        
        if staleness > self.config.max_staleness:
            return False
        
        with self.lock:
            for name, grad in gradient.items():
                self.gradient_accumulator[name] += grad
            self.num_accumulated += 1
        
        return True
    
    def pull_parameters(self) -> Dict[str, Tensor]:
        """Get current parameters."""
        with self.lock:
            return {
                name: param.clone()
                for name, param in self.parameters.items()
            }
    
    def update_parameters(
        self,
        learning_rate: float
    ) -> bool:
        """
        Update parameters with accumulated gradients.
        
        Args:
            learning_rate: Learning rate for update
        
        Returns:
            True if update was performed
        """
        with self.lock:
            if self.num_accumulated == 0:
                return False
            
            # Average and apply
            for name in self.parameters:
                avg_grad = self.gradient_accumulator[name] / self.num_accumulated
                self.parameters[name] -= learning_rate * avg_grad
                
                # Reset accumulator
                self.gradient_accumulator[name].zero_()
            
            self.num_accumulated = 0
            return True


if __name__ == "__main__":
    # Test ABS implementation
    print("Testing Asynchronous Bounded Staleness (ABS)")
    print("=" * 60)
    
    # Create simple model
    model = nn.Linear(10, 2)
    
    # Create configs
    abs_config = ABSConfig(
        max_staleness=3,
        adaptive_staleness=True,
    )
    
    dist_config = DistributedConfig(
        world_size=1,
        rank=0,
    )
    
    # Create ABS coordinator
    abs_coord = AsynchronousBoundedStaleness(
        config=abs_config,
        dist_config=dist_config,
        model=model,
    )
    
    # Simulate gradient submissions
    print("\nSimulating gradient submissions:")
    
    for i in range(10):
        # Create fake gradient
        gradient = {
            name: torch.randn_like(param)
            for name, param in model.named_parameters()
        }
        
        # Submit with varying staleness
        iteration = max(0, abs_coord.state.global_iteration - (i % 4))
        accepted = abs_coord.submit_gradient(gradient, iteration)
        
        print(f"  Iteration {i}: submitted from iter {iteration}, accepted={accepted}")
        
        # Get aggregated gradient
        if i % 2 == 1:
            agg_grad, count = abs_coord.get_aggregated_gradient(
                min_gradients=1,
                timeout=0.1
            )
            print(f"  -> Aggregated {count} gradients")
    
    # Print statistics
    print("\nABS Statistics:")
    for key, value in abs_coord.get_statistics().items():
        print(f"  {key}: {value}")
    
    print("\n" + "=" * 60)
    print("ABS test completed!")
