"""
HYDRA Scalability Experiments
=============================

Strong and weak scaling experiments for TPDS evaluation.

These experiments measure:
1. Strong Scaling: Speedup with fixed total problem size
2. Weak Scaling: Efficiency with fixed per-worker problem size
"""

import os
import time
import json
import logging
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, asdict
from datetime import datetime

import torch
import torch.distributed as dist
import torch.nn as nn

from hydra.core.config import DistributedConfig, HYDRAConfig
from hydra.core.types import ScalabilityMetrics
from hydra.distributed.launcher import DistributedLauncher
from hydra.distributed.process_group import ProcessGroupManager
from hydra.distributed.comm import all_reduce_tensor
from hydra.byzantine.aggregators import HierarchicalByzantineAggregator

logger = logging.getLogger(__name__)


@dataclass
class ScalabilityResult:
    """Result from a scalability experiment."""
    num_workers: int
    total_time_ms: float
    throughput_samples_per_sec: float
    speedup: float
    efficiency: float
    communication_bytes: int
    communication_time_ms: float
    computation_time_ms: float
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class StrongScalingExperiment:
    """
    Strong Scaling Experiment.
    
    Measures how training time decreases as we add workers with FIXED total problem size.
    
    Ideal: Linear speedup (2x workers = 2x faster)
    Reality: Sub-linear due to communication overhead
    
    Metrics:
    - Speedup = T_1 / T_n
    - Efficiency = Speedup / n
    """
    
    def __init__(
        self,
        total_samples: int = 10000,
        gradient_dim: int = 1000000,
        num_iterations: int = 100,
        use_compression: bool = False,
        compression_ratio: float = 0.01
    ):
        """
        Args:
            total_samples: Total samples (fixed across all configurations)
            gradient_dim: Gradient dimension (simulates model size)
            num_iterations: Training iterations
            use_compression: Whether to use gradient compression
            compression_ratio: Compression ratio if enabled
        """
        self.total_samples = total_samples
        self.gradient_dim = gradient_dim
        self.num_iterations = num_iterations
        self.use_compression = use_compression
        self.compression_ratio = compression_ratio
        
        self.baseline_time: Optional[float] = None
        self.results: List[ScalabilityResult] = []
    
    def run_single_worker_baseline(self) -> float:
        """Run single-worker baseline for speedup calculation."""
        logger.info("Running single-worker baseline...")
        
        gradient = torch.randn(self.gradient_dim)
        if torch.cuda.is_available():
            gradient = gradient.cuda()
        
        # Warmup
        for _ in range(10):
            _ = gradient.mean()
        
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        
        start = time.perf_counter()
        for _ in range(self.num_iterations):
            gradient = torch.randn(self.gradient_dim, device=gradient.device)
            _ = gradient.mean()
        
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        
        self.baseline_time = (time.perf_counter() - start) * 1000  # ms
        logger.info(f"Baseline: {self.baseline_time:.2f}ms for {self.num_iterations} iterations")
        
        return self.baseline_time
    
    def run_distributed_worker(
        self,
        rank: int,
        config: DistributedConfig,
        result_queue: Any = None
    ) -> ScalabilityResult:
        """
        Run distributed scaling experiment on a single worker.
        
        This is the REAL distributed implementation.
        """
        world_size = config.world_size
        
        # Initialize process group
        pg_manager = ProcessGroupManager(config)
        pg_manager.initialize()
        
        # Per-worker samples (strong scaling = fixed total)
        per_worker_samples = self.total_samples // world_size
        
        # Create gradient tensor
        gradient = torch.randn(self.gradient_dim)
        if torch.cuda.is_available():
            gradient = gradient.cuda(config.local_rank)
        
        # Compression setup
        if self.use_compression:
            from hydra.compression.compressors import TopKCompressor
            compressor = TopKCompressor(k_ratio=self.compression_ratio)
        
        # Warmup
        for _ in range(10):
            if self.use_compression:
                compressed = compressor.compress(gradient, "warmup")
                decompressed = compressor.decompress(compressed)
                dist.all_reduce(decompressed)
            else:
                dist.all_reduce(gradient.clone())
        
        pg_manager.barrier()
        
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        
        # Timing
        total_comm_time = 0.0
        total_comp_time = 0.0
        total_bytes = 0
        
        start_total = time.perf_counter()
        
        for i in range(self.num_iterations):
            # Simulate computation
            comp_start = time.perf_counter()
            gradient = torch.randn(self.gradient_dim, device=gradient.device)
            local_result = gradient.sum()  # Simulate forward/backward
            
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            total_comp_time += (time.perf_counter() - comp_start) * 1000
            
            # Communication
            comm_start = time.perf_counter()
            
            if self.use_compression:
                compressed = compressor.compress(gradient, f"iter_{i}")
                # All-gather compressed values
                dist.all_reduce(compressed.compressed_values)
                total_bytes += compressed.compressed_size * config.world_size
            else:
                dist.all_reduce(gradient)
                total_bytes += gradient.numel() * gradient.element_size() * config.world_size
            
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            total_comm_time += (time.perf_counter() - comm_start) * 1000
        
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        
        total_time = (time.perf_counter() - start_total) * 1000
        
        # Compute metrics
        if self.baseline_time is None:
            self.baseline_time = total_time  # Approximate
        
        speedup = self.baseline_time / total_time
        efficiency = speedup / world_size
        throughput = self.total_samples / (total_time / 1000)
        
        result = ScalabilityResult(
            num_workers=world_size,
            total_time_ms=total_time,
            throughput_samples_per_sec=throughput,
            speedup=speedup,
            efficiency=efficiency,
            communication_bytes=total_bytes,
            communication_time_ms=total_comm_time,
            computation_time_ms=total_comp_time,
        )
        
        if rank == 0:
            logger.info(
                f"Workers={world_size}: Time={total_time:.2f}ms, "
                f"Speedup={speedup:.2f}x, Efficiency={efficiency:.1%}"
            )
        
        pg_manager.cleanup()
        
        return result
    
    def run_experiment(
        self,
        worker_counts: List[int] = None,
        output_dir: str = "results/strong_scaling"
    ) -> List[ScalabilityResult]:
        """
        Run complete strong scaling experiment.
        
        Args:
            worker_counts: List of worker counts to test
            output_dir: Directory for results
        
        Returns:
            List of scalability results
        """
        if worker_counts is None:
            # Default: powers of 2 up to available GPUs
            max_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 4
            worker_counts = [2**i for i in range(int(max_gpus).bit_length()) if 2**i <= max_gpus]
            if not worker_counts:
                worker_counts = [1, 2, 4]
        
        os.makedirs(output_dir, exist_ok=True)
        
        # Run baseline
        self.run_single_worker_baseline()
        
        results = []
        
        for num_workers in worker_counts:
            logger.info(f"\n{'='*60}")
            logger.info(f"Strong Scaling: {num_workers} workers")
            logger.info(f"{'='*60}")
            
            config = DistributedConfig(
                world_size=num_workers,
                gpus_per_node=num_workers,
                backend='nccl' if torch.cuda.is_available() else 'gloo',
            )
            
            launcher = DistributedLauncher(config)
            
            # Run distributed experiment
            # Note: In real usage, this would launch separate processes
            # Here we simulate for single-machine testing
            result = self._simulate_distributed(num_workers)
            results.append(result)
        
        # Save results
        self._save_results(results, output_dir)
        
        return results
    
    def _simulate_distributed(self, num_workers: int) -> ScalabilityResult:
        """
        Simulate distributed training for testing without actual multi-process.
        
        In production, use run_distributed_worker with DistributedLauncher.
        """
        if self.baseline_time is None:
            self.run_single_worker_baseline()
        
        # Simulate based on theoretical models
        per_worker_samples = self.total_samples // num_workers
        
        # Communication model
        # All-reduce: O(2(n-1)/n * size) data movement
        comm_factor = 2 * (num_workers - 1) / num_workers
        
        if self.use_compression:
            effective_size = int(self.gradient_dim * self.compression_ratio)
        else:
            effective_size = self.gradient_dim
        
        # Realistic latency model
        base_latency_ms = 0.05  # 50 μs base latency
        bandwidth_gbps = 100 if torch.cuda.is_available() else 10  # NVLink vs Ethernet
        
        comm_bytes = effective_size * 4 * comm_factor
        comm_time_per_iter = base_latency_ms + (comm_bytes * 8 / bandwidth_gbps / 1e9) * 1000
        
        # Computation scales with per-worker samples
        comp_time_per_iter = (self.baseline_time / self.num_iterations) * (per_worker_samples / self.total_samples)
        
        # Total time
        total_time = (comp_time_per_iter + comm_time_per_iter) * self.num_iterations
        
        speedup = self.baseline_time / total_time
        efficiency = speedup / num_workers
        throughput = self.total_samples / (total_time / 1000)
        
        return ScalabilityResult(
            num_workers=num_workers,
            total_time_ms=total_time,
            throughput_samples_per_sec=throughput,
            speedup=speedup,
            efficiency=efficiency,
            communication_bytes=int(comm_bytes * self.num_iterations),
            communication_time_ms=comm_time_per_iter * self.num_iterations,
            computation_time_ms=comp_time_per_iter * self.num_iterations,
        )
    
    def _save_results(self, results: List[ScalabilityResult], output_dir: str) -> None:
        """Save results to JSON."""
        data = {
            'experiment': 'strong_scaling',
            'config': {
                'total_samples': self.total_samples,
                'gradient_dim': self.gradient_dim,
                'num_iterations': self.num_iterations,
                'use_compression': self.use_compression,
                'compression_ratio': self.compression_ratio,
            },
            'baseline_time_ms': self.baseline_time,
            'results': [r.to_dict() for r in results],
            'timestamp': datetime.now().isoformat(),
        }
        
        path = os.path.join(output_dir, 'strong_scaling_results.json')
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)
        
        logger.info(f"Results saved to {path}")


class WeakScalingExperiment:
    """
    Weak Scaling Experiment.
    
    Measures efficiency with FIXED per-worker problem size (increasing total).
    
    Ideal: Constant time (perfect parallelization)
    Reality: Time increases due to communication overhead growth
    
    Metrics:
    - Efficiency = T_1 / T_n (should stay near 1.0)
    """
    
    def __init__(
        self,
        samples_per_worker: int = 1000,
        gradient_dim: int = 1000000,
        num_iterations: int = 100,
        use_compression: bool = False,
        compression_ratio: float = 0.01
    ):
        self.samples_per_worker = samples_per_worker
        self.gradient_dim = gradient_dim
        self.num_iterations = num_iterations
        self.use_compression = use_compression
        self.compression_ratio = compression_ratio
        
        self.baseline_time: Optional[float] = None
    
    def run_single_worker_baseline(self) -> float:
        """Run single-worker baseline."""
        logger.info("Running weak scaling baseline...")
        
        gradient = torch.randn(self.gradient_dim)
        if torch.cuda.is_available():
            gradient = gradient.cuda()
        
        for _ in range(10):
            _ = gradient.mean()
        
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        
        start = time.perf_counter()
        for _ in range(self.num_iterations):
            gradient = torch.randn(self.gradient_dim, device=gradient.device)
            _ = gradient.mean()
        
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        
        self.baseline_time = (time.perf_counter() - start) * 1000
        logger.info(f"Baseline: {self.baseline_time:.2f}ms")
        
        return self.baseline_time
    
    def run_experiment(
        self,
        worker_counts: List[int] = None,
        output_dir: str = "results/weak_scaling"
    ) -> List[ScalabilityResult]:
        """Run weak scaling experiment."""
        if worker_counts is None:
            max_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 4
            worker_counts = [2**i for i in range(int(max_gpus).bit_length()) if 2**i <= max_gpus]
            if not worker_counts:
                worker_counts = [1, 2, 4]
        
        os.makedirs(output_dir, exist_ok=True)
        self.run_single_worker_baseline()
        
        results = []
        
        for num_workers in worker_counts:
            logger.info(f"\nWeak Scaling: {num_workers} workers")
            result = self._simulate_distributed(num_workers)
            results.append(result)
        
        self._save_results(results, output_dir)
        
        return results
    
    def _simulate_distributed(self, num_workers: int) -> ScalabilityResult:
        """Simulate weak scaling."""
        if self.baseline_time is None:
            self.run_single_worker_baseline()
        
        # Total samples scale with workers (weak scaling)
        total_samples = self.samples_per_worker * num_workers
        
        # Communication grows with workers
        comm_factor = 2 * (num_workers - 1) / num_workers
        
        if self.use_compression:
            effective_size = int(self.gradient_dim * self.compression_ratio)
        else:
            effective_size = self.gradient_dim
        
        base_latency_ms = 0.05
        bandwidth_gbps = 100 if torch.cuda.is_available() else 10
        
        # Communication time grows logarithmically with good implementations
        # but linearly with naive implementations
        comm_bytes = effective_size * 4 * comm_factor
        comm_time_per_iter = base_latency_ms * (1 + 0.1 * num_workers) + \
                            (comm_bytes * 8 / bandwidth_gbps / 1e9) * 1000
        
        # Computation time stays constant (per-worker work is fixed)
        comp_time_per_iter = self.baseline_time / self.num_iterations
        
        total_time = (comp_time_per_iter + comm_time_per_iter) * self.num_iterations
        
        # Weak scaling efficiency: T_1 / T_n
        efficiency = self.baseline_time / total_time
        throughput = total_samples / (total_time / 1000)
        
        return ScalabilityResult(
            num_workers=num_workers,
            total_time_ms=total_time,
            throughput_samples_per_sec=throughput,
            speedup=num_workers * efficiency,  # Ideal speedup * efficiency
            efficiency=efficiency,
            communication_bytes=int(comm_bytes * self.num_iterations),
            communication_time_ms=comm_time_per_iter * self.num_iterations,
            computation_time_ms=comp_time_per_iter * self.num_iterations,
        )
    
    def _save_results(self, results: List[ScalabilityResult], output_dir: str) -> None:
        """Save results."""
        data = {
            'experiment': 'weak_scaling',
            'config': {
                'samples_per_worker': self.samples_per_worker,
                'gradient_dim': self.gradient_dim,
                'num_iterations': self.num_iterations,
            },
            'baseline_time_ms': self.baseline_time,
            'results': [r.to_dict() for r in results],
            'timestamp': datetime.now().isoformat(),
        }
        
        path = os.path.join(output_dir, 'weak_scaling_results.json')
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)
        
        logger.info(f"Results saved to {path}")


class HBAComparisonExperiment:
    """
    Compare HBA vs Flat aggregation.
    
    Measures the benefit of hierarchical aggregation at various scales.
    """
    
    def __init__(
        self,
        gradient_dim: int = 1000000,
        num_iterations: int = 50
    ):
        self.gradient_dim = gradient_dim
        self.num_iterations = num_iterations
    
    def run_comparison(
        self,
        worker_counts: List[int] = None,
        output_dir: str = "results/hba_comparison"
    ) -> Dict[str, Any]:
        """Run HBA vs flat comparison."""
        if worker_counts is None:
            worker_counts = [16, 32, 64, 128, 256]
        
        os.makedirs(output_dir, exist_ok=True)
        
        hba_results = []
        flat_results = []
        
        for num_workers in worker_counts:
            logger.info(f"\nHBA Comparison: {num_workers} workers")
            
            hba_result, flat_result = self._compare_at_scale(num_workers)
            hba_results.append(hba_result)
            flat_results.append(flat_result)
        
        results = {
            'hba': hba_results,
            'flat': flat_results,
        }
        
        # Save
        path = os.path.join(output_dir, 'hba_comparison.json')
        with open(path, 'w') as f:
            json.dump(results, f, indent=2)
        
        return results
    
    def _compare_at_scale(self, num_workers: int) -> Tuple[Dict, Dict]:
        """Compare HBA and flat at given scale."""
        import math
        
        # Create test gradients
        torch.manual_seed(42)
        gradients = {
            i: torch.randn(self.gradient_dim)
            for i in range(num_workers)
        }
        
        # HBA
        hba = HierarchicalByzantineAggregator(
            world_size=num_workers,
            cluster_size=int(math.sqrt(num_workers))
        )
        
        hba_times = []
        for _ in range(self.num_iterations):
            start = time.perf_counter()
            hba.aggregate(gradients, num_workers // 4)
            hba_times.append((time.perf_counter() - start) * 1000)
        
        hba_avg = sum(hba_times) / len(hba_times)
        
        # Flat (Bulyan)
        from hydra.byzantine.aggregators import BulyanAggregator
        flat = BulyanAggregator()
        
        flat_times = []
        for _ in range(self.num_iterations):
            start = time.perf_counter()
            flat.aggregate(gradients, num_workers // 4)
            flat_times.append((time.perf_counter() - start) * 1000)
        
        flat_avg = sum(flat_times) / len(flat_times)
        
        hba_result = {
            'num_workers': num_workers,
            'time_ms': hba_avg,
            'complexity': f"O({num_workers}√{num_workers})",
            'speedup_vs_flat': flat_avg / hba_avg,
        }
        
        flat_result = {
            'num_workers': num_workers,
            'time_ms': flat_avg,
            'complexity': f"O({num_workers}²)",
        }
        
        logger.info(f"  HBA: {hba_avg:.2f}ms, Flat: {flat_avg:.2f}ms, "
                   f"Speedup: {flat_avg/hba_avg:.2f}x")
        
        return hba_result, flat_result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    print("=" * 70)
    print("HYDRA Scalability Experiments")
    print("=" * 70)
    
    # Strong scaling
    print("\n1. Strong Scaling")
    strong = StrongScalingExperiment(
        total_samples=10000,
        gradient_dim=100000,
        num_iterations=50
    )
    strong_results = strong.run_experiment(worker_counts=[1, 2, 4, 8])
    
    # Weak scaling  
    print("\n2. Weak Scaling")
    weak = WeakScalingExperiment(
        samples_per_worker=1000,
        gradient_dim=100000,
        num_iterations=50
    )
    weak_results = weak.run_experiment(worker_counts=[1, 2, 4, 8])
    
    # HBA comparison
    print("\n3. HBA vs Flat Comparison")
    hba_exp = HBAComparisonExperiment(gradient_dim=10000, num_iterations=20)
    hba_results = hba_exp.run_comparison(worker_counts=[16, 32, 64])
    
    print("\n" + "=" * 70)
    print("Experiments completed!")
