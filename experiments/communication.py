"""
HYDRA Communication Analysis
============================

Experiments to analyze communication efficiency in distributed training.

Measures:
1. All-reduce performance scaling
2. Compression effectiveness
3. Hierarchical vs flat communication patterns
4. Network bottleneck identification
"""

import os
import time
import json
import logging
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, asdict
from datetime import datetime

import torch
import torch.distributed as dist

from hydra.compression.compressors import (
    TopKCompressor,
    QSGDCompressor,
    AdaptiveCompressor,
)

logger = logging.getLogger(__name__)


@dataclass
class CommunicationResult:
    """Result from communication analysis."""
    num_workers: int
    tensor_size_bytes: int
    time_ms: float
    bandwidth_gbps: float
    method: str
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CompressionResult:
    """Result from compression analysis."""
    method: str
    original_bytes: int
    compressed_bytes: int
    compression_ratio: float
    reconstruction_error: float
    compression_time_ms: float
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class CommunicationAnalysisExperiment:
    """
    Communication analysis for distributed training.
    
    Analyzes:
    1. Raw communication performance (all-reduce scaling)
    2. Compression effectiveness (Top-K, QSGD, etc.)
    3. Trade-offs between compression and accuracy
    """
    
    def __init__(
        self,
        base_tensor_size: int = 1000000,
        num_trials: int = 10
    ):
        """
        Args:
            base_tensor_size: Base tensor size for experiments
            num_trials: Number of trials for averaging
        """
        self.base_tensor_size = base_tensor_size
        self.num_trials = num_trials
        
        self.device = torch.device(
            'cuda' if torch.cuda.is_available() else 'cpu'
        )
    
    def analyze_allreduce_scaling(
        self,
        sizes: List[int] = None,
        output_dir: str = "results/communication"
    ) -> List[CommunicationResult]:
        """
        Analyze all-reduce performance at different tensor sizes.
        
        Note: This runs in simulation mode without actual distributed setup.
        For real measurements, use with DistributedLauncher.
        """
        if sizes is None:
            # 1KB to 1GB in powers of 4
            sizes = [256, 1024, 4096, 16384, 65536, 262144,
                    1048576, 4194304, 16777216]
        
        os.makedirs(output_dir, exist_ok=True)
        
        results = []
        
        logger.info("Analyzing all-reduce performance...")
        
        for size in sizes:
            tensor = torch.randn(size, device=self.device)
            size_bytes = size * 4  # float32
            
            # Warmup
            for _ in range(3):
                _ = tensor.clone().sum()
            
            if self.device.type == 'cuda':
                torch.cuda.synchronize()
            
            # Measure local operation (baseline)
            times = []
            for _ in range(self.num_trials):
                t = tensor.clone()
                
                if self.device.type == 'cuda':
                    torch.cuda.synchronize()
                
                start = time.perf_counter_ns()
                _ = t.sum()  # Simulate reduction
                
                if self.device.type == 'cuda':
                    torch.cuda.synchronize()
                
                elapsed_ms = (time.perf_counter_ns() - start) / 1e6
                times.append(elapsed_ms)
            
            avg_time = sum(times) / len(times)
            bandwidth = (size_bytes / 1e9) / (avg_time / 1000)  # GB/s
            
            result = CommunicationResult(
                num_workers=1,
                tensor_size_bytes=size_bytes,
                time_ms=avg_time,
                bandwidth_gbps=bandwidth,
                method="local_baseline",
            )
            results.append(result)
            
            logger.info(
                f"  Size={size_bytes/1e6:.1f}MB: "
                f"time={avg_time:.3f}ms, bandwidth={bandwidth:.2f}GB/s"
            )
        
        # Save results
        self._save_results(results, output_dir, "allreduce_scaling")
        
        return results
    
    def analyze_compression(
        self,
        compression_ratios: List[float] = None,
        output_dir: str = "results/communication"
    ) -> List[CompressionResult]:
        """
        Analyze compression effectiveness.
        """
        if compression_ratios is None:
            compression_ratios = [1.0, 0.1, 0.05, 0.01, 0.005, 0.001]
        
        os.makedirs(output_dir, exist_ok=True)
        
        results = []
        gradient = torch.randn(self.base_tensor_size, device=self.device)
        original_bytes = gradient.numel() * gradient.element_size()
        
        logger.info("Analyzing compression effectiveness...")
        
        for ratio in compression_ratios:
            if ratio >= 1.0:
                # No compression baseline
                result = CompressionResult(
                    method="none",
                    original_bytes=original_bytes,
                    compressed_bytes=original_bytes,
                    compression_ratio=1.0,
                    reconstruction_error=0.0,
                    compression_time_ms=0.0,
                )
            else:
                # Top-K compression
                compressor = TopKCompressor(k_ratio=ratio, device=self.device)
                
                if self.device.type == 'cuda':
                    torch.cuda.synchronize()
                
                start = time.perf_counter()
                comp_result = compressor.compress(gradient, "test")
                
                if self.device.type == 'cuda':
                    torch.cuda.synchronize()
                
                compression_time = (time.perf_counter() - start) * 1000
                
                # Decompress and measure error
                reconstructed = compressor.decompress(comp_result)
                error = torch.norm(gradient - reconstructed).item()
                error_relative = error / torch.norm(gradient).item()
                
                # Compressed size: values + indices
                compressed_bytes = (
                    comp_result.compressed_values.numel() * 4 +  # float32 values
                    comp_result.compressed_indices.numel() * 4   # int32 indices
                )
                
                result = CompressionResult(
                    method=f"topk_{ratio}",
                    original_bytes=original_bytes,
                    compressed_bytes=compressed_bytes,
                    compression_ratio=original_bytes / compressed_bytes,
                    reconstruction_error=error_relative,
                    compression_time_ms=compression_time,
                )
            
            results.append(result)
            
            logger.info(
                f"  Ratio={ratio:.1%}: "
                f"compression={result.compression_ratio:.1f}x, "
                f"error={result.reconstruction_error:.4f}"
            )
        
        # Also test QSGD
        qsgd = QSGDCompressor(num_levels=256, device=self.device)
        
        start = time.perf_counter()
        quant, scale, signs = qsgd.compress(gradient, "test")
        compression_time = (time.perf_counter() - start) * 1000
        
        reconstructed = qsgd.decompress(quant, scale, signs)
        error = torch.norm(gradient - reconstructed).item()
        error_relative = error / torch.norm(gradient).item()
        
        compressed_bytes = quant.numel() * 1 + signs.numel() * 1 + 4  # int8 + float scale
        
        qsgd_result = CompressionResult(
            method="qsgd_256",
            original_bytes=original_bytes,
            compressed_bytes=compressed_bytes,
            compression_ratio=original_bytes / compressed_bytes,
            reconstruction_error=error_relative,
            compression_time_ms=compression_time,
        )
        results.append(qsgd_result)
        
        logger.info(
            f"  QSGD: "
            f"compression={qsgd_result.compression_ratio:.1f}x, "
            f"error={qsgd_result.reconstruction_error:.4f}"
        )
        
        self._save_results(results, output_dir, "compression_analysis")
        
        return results
    
    def analyze_compression_accuracy_tradeoff(
        self,
        output_dir: str = "results/communication"
    ) -> Dict[str, Any]:
        """
        Analyze trade-off between compression and training accuracy.
        
        Simulates training with different compression levels.
        """
        os.makedirs(output_dir, exist_ok=True)
        
        logger.info("Analyzing compression-accuracy trade-off...")
        
        # Simple linear regression task
        torch.manual_seed(42)
        X = torch.randn(1000, 100, device=self.device)
        true_w = torch.randn(100, device=self.device)
        y = X @ true_w + torch.randn(1000, device=self.device) * 0.1
        
        results = {}
        compression_levels = [1.0, 0.1, 0.01, 0.001]
        
        for ratio in compression_levels:
            # Initialize
            w = torch.randn(100, device=self.device, requires_grad=True)
            
            if ratio < 1.0:
                compressor = TopKCompressor(k_ratio=ratio, device=self.device)
            
            losses = []
            lr = 0.01
            
            for epoch in range(100):
                # Forward
                pred = X @ w
                loss = ((pred - y) ** 2).mean()
                losses.append(loss.item())
                
                # Backward
                loss.backward()
                
                # Compress gradient if applicable
                if ratio < 1.0:
                    comp_result = compressor.compress(w.grad, f"epoch_{epoch}")
                    compressed_grad = compressor.decompress(comp_result)
                    w.grad.data = compressed_grad
                
                # Update
                with torch.no_grad():
                    w -= lr * w.grad
                    w.grad.zero_()
            
            final_error = torch.norm(w - true_w).item()
            
            results[f"ratio_{ratio}"] = {
                'compression_ratio': ratio,
                'final_loss': losses[-1],
                'parameter_error': final_error,
                'convergence_loss': losses,
            }
            
            logger.info(
                f"  Ratio={ratio:.1%}: "
                f"final_loss={losses[-1]:.4f}, "
                f"param_error={final_error:.4f}"
            )
        
        # Save
        path = os.path.join(output_dir, "compression_tradeoff.json")
        # Convert tensors to lists for JSON
        save_results = {}
        for k, v in results.items():
            save_results[k] = {
                'compression_ratio': v['compression_ratio'],
                'final_loss': v['final_loss'],
                'parameter_error': v['parameter_error'],
            }
        
        with open(path, 'w') as f:
            json.dump(save_results, f, indent=2)
        
        return results
    
    def run_full_analysis(
        self,
        output_dir: str = "results/communication"
    ) -> Dict[str, Any]:
        """Run complete communication analysis."""
        os.makedirs(output_dir, exist_ok=True)
        
        logger.info("=" * 70)
        logger.info("Communication Analysis")
        logger.info("=" * 70)
        
        results = {}
        
        # All-reduce scaling
        logger.info("\n1. All-reduce Scaling")
        results['allreduce'] = [
            r.to_dict() for r in self.analyze_allreduce_scaling(output_dir=output_dir)
        ]
        
        # Compression analysis
        logger.info("\n2. Compression Analysis")
        results['compression'] = [
            r.to_dict() for r in self.analyze_compression(output_dir=output_dir)
        ]
        
        # Trade-off analysis
        logger.info("\n3. Compression-Accuracy Trade-off")
        results['tradeoff'] = self.analyze_compression_accuracy_tradeoff(output_dir=output_dir)
        
        return results
    
    def _save_results(
        self,
        results: List[Any],
        output_dir: str,
        name: str
    ) -> None:
        """Save results to JSON."""
        data = {
            'experiment': name,
            'config': {
                'base_tensor_size': self.base_tensor_size,
                'num_trials': self.num_trials,
                'device': str(self.device),
            },
            'results': [r.to_dict() if hasattr(r, 'to_dict') else r for r in results],
            'timestamp': datetime.now().isoformat(),
        }
        
        path = os.path.join(output_dir, f'{name}_results.json')
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)
        
        logger.info(f"Results saved to {path}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    experiment = CommunicationAnalysisExperiment(
        base_tensor_size=100000,
        num_trials=5,
    )
    
    results = experiment.run_full_analysis()
    
    print("\n" + "=" * 70)
    print("Communication Analysis Complete")
    print("=" * 70)
