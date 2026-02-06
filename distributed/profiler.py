"""
HYDRA Network Profiler
======================

Measures network performance for distributed training:
- Point-to-point latency
- Bandwidth between nodes
- All-reduce performance at various sizes
- Hierarchical communication patterns

These measurements are used for:
1. Performance modeling (TPDS contribution)
2. Adaptive compression tuning
3. Network-aware attention modulation
"""

import time
import json
import logging
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, asdict
from datetime import datetime
import os

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from hydra.distributed.process_group import ProcessGroupManager
from hydra.core.types import NetworkState

logger = logging.getLogger(__name__)


@dataclass
class LatencyMeasurement:
    """Point-to-point latency measurement."""
    src_rank: int
    dst_rank: int
    latency_ms: float
    std_ms: float
    num_trials: int


@dataclass
class BandwidthMeasurement:
    """Bandwidth measurement between ranks."""
    src_rank: int
    dst_rank: int
    bandwidth_gbps: float
    size_mb: float
    time_ms: float


@dataclass
class AllReduceMeasurement:
    """All-reduce performance measurement."""
    size_bytes: int
    time_ms: float
    std_ms: float
    algo_bandwidth_gbps: float
    bus_bandwidth_gbps: float
    num_trials: int


class NetworkProfiler:
    """
    Network profiler for distributed training.
    
    Measures:
    - Point-to-point latency matrix
    - Bandwidth matrix
    - All-reduce scaling behavior
    - Hierarchical communication patterns
    """
    
    def __init__(
        self,
        pg_manager: ProcessGroupManager,
        device: Optional[torch.device] = None
    ):
        """
        Initialize the profiler.
        
        Args:
            pg_manager: Process group manager
            device: Device for tensors (default: current CUDA device or CPU)
        """
        self.pg_manager = pg_manager
        self.rank = pg_manager.rank
        self.world_size = pg_manager.world_size
        
        if device is None:
            if torch.cuda.is_available():
                device = torch.device(f'cuda:{pg_manager.config.local_rank}')
            else:
                device = torch.device('cpu')
        self.device = device
        
        # Measurements
        self.latency_measurements: Dict[Tuple[int, int], LatencyMeasurement] = {}
        self.bandwidth_measurements: Dict[Tuple[int, int], BandwidthMeasurement] = {}
        self.allreduce_measurements: List[AllReduceMeasurement] = []
        
        # Network state cache
        self._network_state_cache: Optional[NetworkState] = None
        self._cache_timestamp: float = 0.0
    
    def measure_latency(
        self,
        num_trials: int = 100,
        warmup_trials: int = 10
    ) -> Dict[Tuple[int, int], LatencyMeasurement]:
        """
        Measure point-to-point latency between all rank pairs.
        
        Args:
            num_trials: Number of measurement trials
            warmup_trials: Warmup trials before measurement
        
        Returns:
            Dictionary mapping (src, dst) to latency measurements
        """
        logger.info(f"Measuring latency with {num_trials} trials...")
        
        # Small tensor for latency measurement
        tensor = torch.ones(1, device=self.device)
        
        for src in range(self.world_size):
            for dst in range(self.world_size):
                if src == dst:
                    continue
                
                self.pg_manager.barrier()
                
                latencies = []
                
                if self.rank == src:
                    # Warmup
                    for _ in range(warmup_trials):
                        dist.send(tensor, dst=dst)
                        dist.recv(tensor, src=dst)
                    
                    # Measure
                    for _ in range(num_trials):
                        if self.device.type == 'cuda':
                            torch.cuda.synchronize()
                        
                        start = time.perf_counter_ns()
                        dist.send(tensor, dst=dst)
                        dist.recv(tensor, src=dst)
                        
                        if self.device.type == 'cuda':
                            torch.cuda.synchronize()
                        
                        latency_ns = time.perf_counter_ns() - start
                        latencies.append(latency_ns / 2e6)  # One-way in ms
                    
                    avg = sum(latencies) / len(latencies)
                    std = (sum((l - avg)**2 for l in latencies) / len(latencies)) ** 0.5
                    
                    self.latency_measurements[(src, dst)] = LatencyMeasurement(
                        src_rank=src,
                        dst_rank=dst,
                        latency_ms=avg,
                        std_ms=std,
                        num_trials=num_trials,
                    )
                    
                elif self.rank == dst:
                    # Warmup
                    for _ in range(warmup_trials):
                        dist.recv(tensor, src=src)
                        dist.send(tensor, dst=src)
                    
                    # Measure
                    for _ in range(num_trials):
                        dist.recv(tensor, src=src)
                        dist.send(tensor, dst=src)
                
                self.pg_manager.barrier()
        
        # Gather all measurements to rank 0
        self._gather_latency_measurements()
        
        return self.latency_measurements
    
    def measure_bandwidth(
        self,
        sizes_mb: List[float] = None,
        num_trials: int = 10
    ) -> Dict[Tuple[int, int], BandwidthMeasurement]:
        """
        Measure bandwidth between all rank pairs.
        
        Args:
            sizes_mb: Tensor sizes to measure (default: [1, 10, 100])
            num_trials: Number of trials per size
        
        Returns:
            Dictionary mapping (src, dst) to bandwidth measurements
        """
        if sizes_mb is None:
            sizes_mb = [1.0, 10.0, 100.0]
        
        logger.info(f"Measuring bandwidth with sizes {sizes_mb} MB...")
        
        for src in range(self.world_size):
            for dst in range(self.world_size):
                if src == dst:
                    continue
                
                self.pg_manager.barrier()
                
                best_bandwidth = 0.0
                best_size = 0.0
                best_time = 0.0
                
                for size_mb in sizes_mb:
                    num_elements = int(size_mb * 1024 * 1024 / 4)  # float32
                    tensor = torch.randn(num_elements, device=self.device)
                    
                    bandwidths = []
                    
                    if self.rank == src:
                        for _ in range(num_trials):
                            if self.device.type == 'cuda':
                                torch.cuda.synchronize()
                            
                            start = time.perf_counter()
                            dist.send(tensor, dst=dst)
                            
                            if self.device.type == 'cuda':
                                torch.cuda.synchronize()
                            
                            elapsed = time.perf_counter() - start
                            bw = (size_mb * 8 / 1000) / elapsed  # Gbps
                            bandwidths.append(bw)
                        
                        avg_bw = sum(bandwidths) / len(bandwidths)
                        if avg_bw > best_bandwidth:
                            best_bandwidth = avg_bw
                            best_size = size_mb
                            best_time = (size_mb * 8 / 1000) / avg_bw * 1000  # ms
                    
                    elif self.rank == dst:
                        recv_tensor = torch.empty(num_elements, device=self.device)
                        for _ in range(num_trials):
                            dist.recv(recv_tensor, src=src)
                    
                    self.pg_manager.barrier()
                
                if self.rank == src:
                    self.bandwidth_measurements[(src, dst)] = BandwidthMeasurement(
                        src_rank=src,
                        dst_rank=dst,
                        bandwidth_gbps=best_bandwidth,
                        size_mb=best_size,
                        time_ms=best_time,
                    )
        
        self._gather_bandwidth_measurements()
        
        return self.bandwidth_measurements
    
    def measure_allreduce(
        self,
        sizes: List[int] = None,
        num_trials: int = 20,
        warmup_trials: int = 5
    ) -> List[AllReduceMeasurement]:
        """
        Measure all-reduce performance at various tensor sizes.
        
        This is critical for understanding distributed training performance.
        
        Args:
            sizes: Tensor sizes (number of float32 elements)
            num_trials: Number of measurement trials
            warmup_trials: Warmup trials
        
        Returns:
            List of all-reduce measurements
        """
        if sizes is None:
            # Default: 1KB to 1GB in powers of 4
            sizes = [256, 1024, 4096, 16384, 65536, 262144,
                    1048576, 4194304, 16777216, 67108864]
        
        logger.info(f"Measuring all-reduce with {len(sizes)} sizes...")
        
        measurements = []
        
        for size in sizes:
            tensor = torch.randn(size, device=self.device)
            
            # Warmup
            for _ in range(warmup_trials):
                t = tensor.clone()
                dist.all_reduce(t)
            
            if self.device.type == 'cuda':
                torch.cuda.synchronize()
            
            times = []
            for _ in range(num_trials):
                t = tensor.clone()
                
                if self.device.type == 'cuda':
                    torch.cuda.synchronize()
                
                start = time.perf_counter_ns()
                dist.all_reduce(t)
                
                if self.device.type == 'cuda':
                    torch.cuda.synchronize()
                
                elapsed_ms = (time.perf_counter_ns() - start) / 1e6
                times.append(elapsed_ms)
            
            avg_time = sum(times) / len(times)
            std_time = (sum((t - avg_time)**2 for t in times) / len(times)) ** 0.5
            
            size_bytes = size * 4  # float32
            
            # Algorithm bandwidth (total data / time)
            algo_bw = (size_bytes / 1e9) / (avg_time / 1000)
            
            # Bus bandwidth (accounting for ring all-reduce: 2(n-1)/n factor)
            bus_factor = 2 * (self.world_size - 1) / self.world_size
            bus_bw = algo_bw * bus_factor
            
            measurement = AllReduceMeasurement(
                size_bytes=size_bytes,
                time_ms=avg_time,
                std_ms=std_time,
                algo_bandwidth_gbps=algo_bw,
                bus_bandwidth_gbps=bus_bw,
                num_trials=num_trials,
            )
            measurements.append(measurement)
            
            if self.rank == 0:
                logger.info(
                    f"  {size_bytes/1e6:.1f} MB: {avg_time:.2f} ms "
                    f"(algo: {algo_bw:.2f} GB/s, bus: {bus_bw:.2f} GB/s)"
                )
        
        self.allreduce_measurements = measurements
        return measurements
    
    def measure_hierarchical(
        self,
        size: int = 1000000,
        num_trials: int = 10
    ) -> Dict[str, Any]:
        """
        Measure hierarchical communication patterns for HBA.
        
        Compares:
        - Flat all-reduce (all workers)
        - Hierarchical: cluster all-reduce + aggregator all-reduce
        
        Args:
            size: Tensor size (float32 elements)
            num_trials: Number of trials
        
        Returns:
            Comparison results
        """
        logger.info("Measuring hierarchical communication patterns...")
        
        tensor = torch.randn(size, device=self.device)
        
        # Measure flat all-reduce
        flat_times = []
        for _ in range(num_trials):
            t = tensor.clone()
            
            if self.device.type == 'cuda':
                torch.cuda.synchronize()
            
            start = time.perf_counter_ns()
            dist.all_reduce(t)
            
            if self.device.type == 'cuda':
                torch.cuda.synchronize()
            
            flat_times.append((time.perf_counter_ns() - start) / 1e6)
        
        flat_avg = sum(flat_times) / len(flat_times)
        
        # Measure hierarchical (if enabled)
        hier_avg = flat_avg  # Default
        
        cluster_group = self.pg_manager.get_my_cluster_group()
        if cluster_group is not None:
            hier_times = []
            
            for _ in range(num_trials):
                t = tensor.clone()
                
                if self.device.type == 'cuda':
                    torch.cuda.synchronize()
                
                start = time.perf_counter_ns()
                
                # Level 1: Cluster all-reduce
                dist.all_reduce(t, group=cluster_group)
                
                # Level 2: Aggregator all-reduce (only aggregators)
                if self.pg_manager.is_cluster_aggregator():
                    if self.pg_manager.aggregator_group is not None:
                        dist.all_reduce(
                            t,
                            group=self.pg_manager.aggregator_group.group
                        )
                
                # Broadcast to cluster
                cluster = self.pg_manager.get_my_cluster()
                if cluster is not None:
                    dist.broadcast(t, src=cluster.aggregator_rank, group=cluster_group)
                
                if self.device.type == 'cuda':
                    torch.cuda.synchronize()
                
                hier_times.append((time.perf_counter_ns() - start) / 1e6)
            
            hier_avg = sum(hier_times) / len(hier_times)
        
        results = {
            'tensor_size_bytes': size * 4,
            'flat_time_ms': flat_avg,
            'hierarchical_time_ms': hier_avg,
            'speedup': flat_avg / hier_avg if hier_avg > 0 else 1.0,
            'world_size': self.world_size,
            'num_clusters': len(self.pg_manager.cluster_states),
            'cluster_size': self.pg_manager.config.cluster_size,
        }
        
        if self.rank == 0:
            logger.info(f"  Flat: {flat_avg:.2f} ms")
            logger.info(f"  Hierarchical: {hier_avg:.2f} ms")
            logger.info(f"  Speedup: {results['speedup']:.2f}x")
        
        return results
    
    def get_network_state(self, force_refresh: bool = False) -> NetworkState:
        """
        Get current network state for model adaptation.
        
        Args:
            force_refresh: Force new measurements
        
        Returns:
            NetworkState object
        """
        cache_timeout = 60.0  # Refresh every 60 seconds
        
        if (
            not force_refresh and
            self._network_state_cache is not None and
            time.time() - self._cache_timestamp < cache_timeout
        ):
            return self._network_state_cache
        
        # Compute average metrics from measurements
        latency = 0.0
        if self.latency_measurements:
            latencies = [m.latency_ms for m in self.latency_measurements.values()]
            latency = sum(latencies) / len(latencies)
        
        bandwidth_util = 0.0  # Would need baseline comparison
        
        packet_loss = 0.0  # Would need actual measurement
        
        congestion = 0.0
        if self.allreduce_measurements:
            # Estimate congestion from variance
            times = [m.std_ms / max(0.01, m.time_ms) for m in self.allreduce_measurements]
            congestion = min(1.0, sum(times) / len(times))
        
        jitter = 0.0
        if self.latency_measurements:
            jitters = [m.std_ms for m in self.latency_measurements.values()]
            jitter = sum(jitters) / len(jitters)
        
        state = NetworkState(
            latency_ms=latency,
            bandwidth_utilization=bandwidth_util * 100,
            packet_loss_rate=packet_loss,
            congestion_level=congestion,
            jitter_ms=jitter,
            timestamp=time.time(),
        )
        
        self._network_state_cache = state
        self._cache_timestamp = time.time()
        
        return state
    
    def _gather_latency_measurements(self) -> None:
        """Gather latency measurements to rank 0."""
        # In a full implementation, this would use dist.gather
        # For now, measurements are local to each rank
        pass
    
    def _gather_bandwidth_measurements(self) -> None:
        """Gather bandwidth measurements to rank 0."""
        pass
    
    def get_summary(self) -> Dict[str, Any]:
        """Get summary of all measurements."""
        summary = {
            'timestamp': datetime.now().isoformat(),
            'world_size': self.world_size,
            'device': str(self.device),
        }
        
        if self.latency_measurements:
            latencies = [m.latency_ms for m in self.latency_measurements.values()]
            summary['latency'] = {
                'min_ms': min(latencies),
                'max_ms': max(latencies),
                'avg_ms': sum(latencies) / len(latencies),
                'num_pairs': len(latencies),
            }
        
        if self.bandwidth_measurements:
            bandwidths = [m.bandwidth_gbps for m in self.bandwidth_measurements.values()]
            summary['bandwidth'] = {
                'min_gbps': min(bandwidths),
                'max_gbps': max(bandwidths),
                'avg_gbps': sum(bandwidths) / len(bandwidths),
            }
        
        if self.allreduce_measurements:
            summary['allreduce'] = [asdict(m) for m in self.allreduce_measurements]
        
        summary['network_state'] = asdict(self.get_network_state())
        
        return summary
    
    def save_profile(self, path: str) -> None:
        """Save profile to JSON file."""
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        
        with open(path, 'w') as f:
            json.dump(self.get_summary(), f, indent=2)
        
        logger.info(f"Profile saved to {path}")
    
    def run_full_profile(self) -> Dict[str, Any]:
        """Run complete network profiling."""
        logger.info("Running full network profile...")
        
        self.measure_latency()
        self.measure_bandwidth()
        self.measure_allreduce()
        
        if self.pg_manager.config.use_hierarchy:
            hier_results = self.measure_hierarchical()
        
        return self.get_summary()
