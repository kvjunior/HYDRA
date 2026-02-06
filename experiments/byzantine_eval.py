"""
HYDRA Byzantine Resilience Evaluation
=====================================

Experiments to evaluate Byzantine-resilient aggregation under various attacks.

Measures:
1. Accuracy maintenance under attacks
2. Convergence rate with Byzantine workers
3. Attack detection accuracy
4. Comparison of aggregation strategies
"""

import os
import time
import json
import logging
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, asdict
from datetime import datetime

import torch
import torch.nn as nn
import numpy as np

from hydra.core.types import ByzantineMetrics, AttackType
from hydra.byzantine.aggregators import (
    BaseAggregator,
    MeanAggregator,
    KrumAggregator,
    TrimmedMeanAggregator,
    BulyanAggregator,
    HierarchicalByzantineAggregator,
    AggregatorFactory,
)
from hydra.byzantine.attacks import (
    ByzantineAttack,
    SignFlipAttack,
    GaussianAttack,
    LittleIsEnoughAttack,
    AttackFactory,
    ByzantineWorkerSimulator,
)

logger = logging.getLogger(__name__)


@dataclass
class ByzantineResult:
    """Result from Byzantine resilience experiment."""
    num_workers: int
    num_byzantine: int
    byzantine_fraction: float
    attack_type: str
    aggregator: str
    accuracy: float
    f1_score: float
    convergence_iterations: int
    rejected_count: int
    false_positive_rate: float
    false_negative_rate: float
    time_ms: float
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ByzantineResilienceExperiment:
    """
    Comprehensive Byzantine resilience evaluation.
    
    Tests various:
    - Attack types (sign flip, Gaussian, sophisticated)
    - Byzantine fractions (0%, 10%, 20%, 30%)
    - Aggregation strategies (Mean, Krum, Bulyan, HBA)
    """
    
    def __init__(
        self,
        num_workers: int = 20,
        gradient_dim: int = 10000,
        num_iterations: int = 100,
        learning_rate: float = 0.01
    ):
        """
        Args:
            num_workers: Total number of workers
            gradient_dim: Dimension of gradients
            num_iterations: Training iterations to simulate
            learning_rate: Learning rate for convergence test
        """
        self.num_workers = num_workers
        self.gradient_dim = gradient_dim
        self.num_iterations = num_iterations
        self.learning_rate = learning_rate
        
        self.results: List[ByzantineResult] = []
    
    def run_single_experiment(
        self,
        aggregator: BaseAggregator,
        attack_type: str,
        num_byzantine: int,
        seed: int = 42
    ) -> ByzantineResult:
        """
        Run a single Byzantine resilience experiment.
        
        Simulates distributed training with Byzantine workers and measures
        how well the aggregator maintains convergence.
        """
        torch.manual_seed(seed)
        np.random.seed(seed)
        
        # Byzantine worker assignment
        byzantine_ranks = list(range(self.num_workers - num_byzantine, self.num_workers))
        
        simulator = ByzantineWorkerSimulator(
            byzantine_ranks=byzantine_ranks,
            attack_type=attack_type,
        )
        
        # True gradient direction (what honest workers compute)
        true_direction = torch.randn(self.gradient_dim)
        true_direction = true_direction / torch.norm(true_direction)
        
        # Simulated model parameters
        params = torch.randn(self.gradient_dim) * 0.1
        target_params = torch.zeros(self.gradient_dim)  # Optimal is zero
        
        # Tracking
        param_errors = []
        gradient_errors = []
        convergence_iteration = self.num_iterations
        total_rejected = 0
        false_positives = 0
        false_negatives = 0
        
        start_time = time.perf_counter()
        
        for iteration in range(self.num_iterations):
            # Generate gradients
            # Honest workers: gradient pointing toward optimum + noise
            honest_gradients = {}
            for rank in range(self.num_workers):
                if rank not in byzantine_ranks:
                    # Gradient = params - target + noise
                    grad = params - target_params + torch.randn(self.gradient_dim) * 0.01
                    honest_gradients[rank] = grad
            
            # All gradients (including Byzantine)
            all_gradients = {}
            for rank in range(self.num_workers):
                if rank in byzantine_ranks:
                    # Byzantine: base on average honest gradient
                    honest_mean = torch.stack(list(honest_gradients.values())).mean(dim=0)
                    malicious = simulator.attack.attack(
                        honest_mean,
                        all_gradients=honest_gradients
                    )
                    all_gradients[rank] = malicious
                else:
                    all_gradients[rank] = honest_gradients[rank]
            
            # Aggregate
            aggregated, rejected = aggregator.aggregate(all_gradients, num_byzantine)
            total_rejected += len(rejected)
            
            # Track detection accuracy
            for rank in rejected:
                if rank in byzantine_ranks:
                    pass  # True positive
                else:
                    false_positives += 1
            
            for rank in byzantine_ranks:
                if rank not in rejected:
                    false_negatives += 1
            
            # Update parameters
            params = params - self.learning_rate * aggregated
            
            # Track error
            error = torch.norm(params - target_params).item()
            param_errors.append(error)
            
            # Check convergence (error < threshold)
            if error < 0.1 and convergence_iteration == self.num_iterations:
                convergence_iteration = iteration
            
            # Gradient error (deviation from true gradient)
            true_gradient = params - target_params
            grad_error = torch.norm(aggregated - true_gradient).item()
            gradient_errors.append(grad_error)
        
        elapsed_ms = (time.perf_counter() - start_time) * 1000
        
        # Compute metrics
        final_error = param_errors[-1]
        converged = final_error < 0.5
        
        # Accuracy: based on final parameter error
        accuracy = max(0, 1.0 - final_error / param_errors[0])
        
        # F1 score: harmonic mean of precision and recall for convergence
        precision = 1.0 if converged else 0.0
        recall = convergence_iteration / self.num_iterations
        f1 = 2 * precision * recall / (precision + recall + 1e-8)
        
        # Detection rates
        total_detections = total_rejected
        actual_byzantine = num_byzantine * self.num_iterations
        actual_honest = (self.num_workers - num_byzantine) * self.num_iterations
        
        fpr = false_positives / max(1, actual_honest)
        fnr = false_negatives / max(1, actual_byzantine)
        
        result = ByzantineResult(
            num_workers=self.num_workers,
            num_byzantine=num_byzantine,
            byzantine_fraction=num_byzantine / self.num_workers,
            attack_type=attack_type,
            aggregator=aggregator.name(),
            accuracy=accuracy,
            f1_score=f1,
            convergence_iterations=convergence_iteration,
            rejected_count=total_rejected,
            false_positive_rate=fpr,
            false_negative_rate=fnr,
            time_ms=elapsed_ms,
        )
        
        return result
    
    def run_attack_sweep(
        self,
        attack_types: List[str] = None,
        output_dir: str = "results/byzantine"
    ) -> List[ByzantineResult]:
        """
        Run experiments across different attack types.
        """
        if attack_types is None:
            attack_types = ["sign_flip", "gaussian", "little_is_enough"]
        
        os.makedirs(output_dir, exist_ok=True)
        
        results = []
        num_byzantine = self.num_workers // 4  # 25% Byzantine
        
        aggregators = [
            MeanAggregator(),
            KrumAggregator(),
            TrimmedMeanAggregator(),
            BulyanAggregator(),
            HierarchicalByzantineAggregator(world_size=self.num_workers),
        ]
        
        for attack_type in attack_types:
            logger.info(f"\nAttack: {attack_type}")
            
            for aggregator in aggregators:
                result = self.run_single_experiment(
                    aggregator=aggregator,
                    attack_type=attack_type,
                    num_byzantine=num_byzantine,
                )
                results.append(result)
                
                logger.info(
                    f"  {aggregator.name():15s}: "
                    f"accuracy={result.accuracy:.2%}, "
                    f"convergence={result.convergence_iterations}"
                )
        
        self.results = results
        self._save_results(results, output_dir, "attack_sweep")
        
        return results
    
    def run_fraction_sweep(
        self,
        fractions: List[float] = None,
        attack_type: str = "sign_flip",
        output_dir: str = "results/byzantine"
    ) -> List[ByzantineResult]:
        """
        Run experiments across different Byzantine fractions.
        """
        if fractions is None:
            fractions = [0.0, 0.1, 0.2, 0.3]  # Up to theoretical limit
        
        os.makedirs(output_dir, exist_ok=True)
        
        results = []
        
        aggregators = [
            MeanAggregator(),
            KrumAggregator(),
            BulyanAggregator(),
            HierarchicalByzantineAggregator(world_size=self.num_workers),
        ]
        
        for fraction in fractions:
            num_byzantine = int(self.num_workers * fraction)
            logger.info(f"\nByzantine fraction: {fraction:.0%} ({num_byzantine} workers)")
            
            for aggregator in aggregators:
                result = self.run_single_experiment(
                    aggregator=aggregator,
                    attack_type=attack_type,
                    num_byzantine=num_byzantine,
                )
                results.append(result)
                
                logger.info(
                    f"  {aggregator.name():15s}: "
                    f"accuracy={result.accuracy:.2%}"
                )
        
        self._save_results(results, output_dir, "fraction_sweep")
        
        return results
    
    def run_full_evaluation(
        self,
        output_dir: str = "results/byzantine"
    ) -> Dict[str, List[ByzantineResult]]:
        """Run comprehensive Byzantine evaluation."""
        os.makedirs(output_dir, exist_ok=True)
        
        logger.info("=" * 70)
        logger.info("Byzantine Resilience Evaluation")
        logger.info("=" * 70)
        
        results = {}
        
        # Attack sweep
        logger.info("\n1. Attack Type Sweep")
        results['attack_sweep'] = self.run_attack_sweep(output_dir=output_dir)
        
        # Fraction sweep
        logger.info("\n2. Byzantine Fraction Sweep")
        results['fraction_sweep'] = self.run_fraction_sweep(output_dir=output_dir)
        
        # Summary
        self._generate_summary(results, output_dir)
        
        return results
    
    def _save_results(
        self,
        results: List[ByzantineResult],
        output_dir: str,
        name: str
    ) -> None:
        """Save results to JSON."""
        data = {
            'experiment': name,
            'config': {
                'num_workers': self.num_workers,
                'gradient_dim': self.gradient_dim,
                'num_iterations': self.num_iterations,
            },
            'results': [r.to_dict() for r in results],
            'timestamp': datetime.now().isoformat(),
        }
        
        path = os.path.join(output_dir, f'{name}_results.json')
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)
        
        logger.info(f"Results saved to {path}")
    
    def _generate_summary(
        self,
        all_results: Dict[str, List[ByzantineResult]],
        output_dir: str
    ) -> None:
        """Generate summary statistics."""
        summary = {
            'timestamp': datetime.now().isoformat(),
            'best_aggregator_by_attack': {},
            'best_aggregator_by_fraction': {},
        }
        
        # Best by attack
        attack_results = all_results.get('attack_sweep', [])
        for attack in set(r.attack_type for r in attack_results):
            attack_specific = [r for r in attack_results if r.attack_type == attack]
            best = max(attack_specific, key=lambda r: r.accuracy)
            summary['best_aggregator_by_attack'][attack] = {
                'aggregator': best.aggregator,
                'accuracy': best.accuracy,
            }
        
        # Best by fraction
        fraction_results = all_results.get('fraction_sweep', [])
        for frac in set(r.byzantine_fraction for r in fraction_results):
            frac_specific = [r for r in fraction_results if r.byzantine_fraction == frac]
            best = max(frac_specific, key=lambda r: r.accuracy)
            summary['best_aggregator_by_fraction'][f"{frac:.0%}"] = {
                'aggregator': best.aggregator,
                'accuracy': best.accuracy,
            }
        
        path = os.path.join(output_dir, 'summary.json')
        with open(path, 'w') as f:
            json.dump(summary, f, indent=2)
        
        logger.info(f"Summary saved to {path}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    experiment = ByzantineResilienceExperiment(
        num_workers=20,
        gradient_dim=1000,
        num_iterations=50,
    )
    
    results = experiment.run_full_evaluation()
    
    print("\n" + "=" * 70)
    print("Byzantine Evaluation Complete")
    print("=" * 70)
