"""
HYDRA Trust Scoring Module
==========================

Implements trust scoring mechanisms for Byzantine worker detection.

Trust scores are updated based on:
1. Gradient consistency with aggregate
2. Historical behavior
3. Network reliability
4. Statistical deviation from peers
"""

import torch
from torch import Tensor
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from collections import deque
import numpy as np
import logging

logger = logging.getLogger(__name__)


@dataclass
class TrustState:
    """Trust state for a single worker."""
    rank: int
    score: float = 1.0
    history: deque = field(default_factory=lambda: deque(maxlen=100))
    num_accepted: int = 0
    num_rejected: int = 0
    consecutive_rejections: int = 0
    
    @property
    def acceptance_rate(self) -> float:
        """Compute acceptance rate."""
        total = self.num_accepted + self.num_rejected
        return self.num_accepted / max(1, total)


class TrustScorer:
    """
    Trust scoring for Byzantine worker detection.
    
    Updates trust scores using exponential moving average:
    trust_t = α * score_t + (1 - α) * trust_{t-1}
    
    Score components:
    1. Cosine similarity with aggregate
    2. Norm ratio (should be close to 1)
    3. Sign agreement with majority
    """
    
    def __init__(
        self,
        num_workers: int,
        decay_rate: float = 0.1,
        threshold: float = 0.3,
        history_length: int = 100
    ):
        """
        Args:
            num_workers: Total number of workers
            decay_rate: EMA decay rate (α)
            threshold: Trust threshold for rejection
            history_length: Length of history to maintain
        """
        self.num_workers = num_workers
        self.decay_rate = decay_rate
        self.threshold = threshold
        self.history_length = history_length
        
        # Initialize trust states
        self.trust_states: Dict[int, TrustState] = {
            rank: TrustState(
                rank=rank,
                history=deque(maxlen=history_length)
            )
            for rank in range(num_workers)
        }
    
    def compute_score(
        self,
        gradient: Tensor,
        aggregate: Tensor,
        all_gradients: Dict[int, Tensor]
    ) -> float:
        """
        Compute trust score for a single gradient.
        
        Args:
            gradient: Worker's gradient
            aggregate: Aggregated gradient
            all_gradients: All gradients for comparison
        
        Returns:
            Trust score in [0, 1]
        """
        scores = []
        
        # 1. Cosine similarity with aggregate
        cos_sim = torch.nn.functional.cosine_similarity(
            gradient.view(1, -1),
            aggregate.view(1, -1)
        ).item()
        # Map from [-1, 1] to [0, 1]
        cos_score = (cos_sim + 1) / 2
        scores.append(cos_score)
        
        # 2. Norm ratio
        grad_norm = torch.norm(gradient).item()
        agg_norm = torch.norm(aggregate).item()
        norm_ratio = grad_norm / max(agg_norm, 1e-6)
        # Penalize both too small and too large
        norm_score = np.exp(-abs(np.log(max(norm_ratio, 1e-6))))
        scores.append(norm_score)
        
        # 3. Sign agreement with majority
        if len(all_gradients) > 1:
            all_grads = torch.stack(list(all_gradients.values()))
            majority_sign = torch.sign(all_grads.mean(dim=0))
            grad_sign = torch.sign(gradient)
            sign_agreement = (grad_sign == majority_sign).float().mean().item()
            scores.append(sign_agreement)
        
        # Weighted average
        weights = [0.4, 0.3, 0.3][:len(scores)]
        total_weight = sum(weights)
        score = sum(s * w for s, w in zip(scores, weights)) / total_weight
        
        return float(np.clip(score, 0, 1))
    
    def update(
        self,
        gradients: Dict[int, Tensor],
        aggregate: Tensor
    ) -> Dict[int, float]:
        """
        Update trust scores for all workers.
        
        Args:
            gradients: Worker gradients
            aggregate: Aggregated gradient
        
        Returns:
            Updated trust scores
        """
        scores = {}
        
        for rank, gradient in gradients.items():
            if rank not in self.trust_states:
                self.trust_states[rank] = TrustState(
                    rank=rank,
                    history=deque(maxlen=self.history_length)
                )
            
            state = self.trust_states[rank]
            
            # Compute current score
            current_score = self.compute_score(gradient, aggregate, gradients)
            
            # Update with EMA
            state.score = (
                self.decay_rate * current_score +
                (1 - self.decay_rate) * state.score
            )
            
            # Update history
            state.history.append(current_score)
            
            # Track acceptance/rejection
            if state.score >= self.threshold:
                state.num_accepted += 1
                state.consecutive_rejections = 0
            else:
                state.num_rejected += 1
                state.consecutive_rejections += 1
            
            scores[rank] = state.score
        
        return scores
    
    def get_trusted_ranks(self) -> List[int]:
        """Get list of trusted worker ranks."""
        return [
            rank for rank, state in self.trust_states.items()
            if state.score >= self.threshold
        ]
    
    def get_suspected_byzantine(self) -> List[int]:
        """Get list of suspected Byzantine ranks."""
        return [
            rank for rank, state in self.trust_states.items()
            if state.score < self.threshold
        ]
    
    def get_trust_scores(self) -> Dict[int, float]:
        """Get current trust scores."""
        return {rank: state.score for rank, state in self.trust_states.items()}
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get trust scoring statistics."""
        scores = [s.score for s in self.trust_states.values()]
        
        return {
            'num_workers': len(self.trust_states),
            'num_trusted': len(self.get_trusted_ranks()),
            'num_suspected': len(self.get_suspected_byzantine()),
            'mean_score': np.mean(scores) if scores else 0,
            'min_score': min(scores) if scores else 0,
            'max_score': max(scores) if scores else 0,
            'threshold': self.threshold,
        }
    
    def reset(self) -> None:
        """Reset all trust states."""
        for state in self.trust_states.values():
            state.score = 1.0
            state.history.clear()
            state.num_accepted = 0
            state.num_rejected = 0
            state.consecutive_rejections = 0


class AdaptiveTrustScorer(TrustScorer):
    """
    Adaptive trust scorer that adjusts threshold based on network conditions.
    
    HYDRA contribution: Network-aware trust scoring.
    """
    
    def __init__(
        self,
        num_workers: int,
        initial_threshold: float = 0.3,
        min_threshold: float = 0.1,
        max_threshold: float = 0.5,
        adaptation_rate: float = 0.05
    ):
        super().__init__(
            num_workers=num_workers,
            threshold=initial_threshold
        )
        
        self.min_threshold = min_threshold
        self.max_threshold = max_threshold
        self.adaptation_rate = adaptation_rate
        self.initial_threshold = initial_threshold
        
        # Track aggregate quality
        self.aggregate_history: deque = deque(maxlen=50)
    
    def adapt_threshold(
        self,
        aggregate_quality: float,
        network_reliability: float = 1.0
    ) -> None:
        """
        Adapt trust threshold based on conditions.
        
        Args:
            aggregate_quality: Quality metric of current aggregate
            network_reliability: Network reliability score [0, 1]
        """
        self.aggregate_history.append(aggregate_quality)
        
        if len(self.aggregate_history) < 10:
            return
        
        # Compute trend
        recent = list(self.aggregate_history)[-10:]
        earlier = list(self.aggregate_history)[-20:-10] if len(self.aggregate_history) >= 20 else recent
        
        recent_mean = np.mean(recent)
        earlier_mean = np.mean(earlier)
        
        # Adjust threshold
        if recent_mean < earlier_mean * 0.95:
            # Quality declining, increase threshold
            self.threshold = min(
                self.max_threshold,
                self.threshold + self.adaptation_rate
            )
        elif recent_mean > earlier_mean * 1.05:
            # Quality improving, can relax threshold
            self.threshold = max(
                self.min_threshold,
                self.threshold - self.adaptation_rate * 0.5
            )
        
        # Adjust for network conditions
        if network_reliability < 0.5:
            # Poor network, be more lenient
            self.threshold = max(
                self.min_threshold,
                self.threshold - self.adaptation_rate
            )
    
    def update(
        self,
        gradients: Dict[int, Tensor],
        aggregate: Tensor,
        network_reliability: float = 1.0
    ) -> Dict[int, float]:
        """Update with adaptive threshold adjustment."""
        scores = super().update(gradients, aggregate)
        
        # Compute aggregate quality (consistency of scores)
        score_values = list(scores.values())
        if score_values:
            aggregate_quality = 1.0 - np.std(score_values)
            self.adapt_threshold(aggregate_quality, network_reliability)
        
        return scores
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get statistics including adaptive info."""
        stats = super().get_statistics()
        stats.update({
            'adaptive_threshold': self.threshold,
            'initial_threshold': self.initial_threshold,
            'threshold_range': (self.min_threshold, self.max_threshold),
        })
        return stats


class ReputationSystem:
    """
    Long-term reputation tracking for workers.
    
    Maintains reputation across training sessions and can persist to disk.
    """
    
    def __init__(
        self,
        num_workers: int,
        persistence_path: Optional[str] = None
    ):
        self.num_workers = num_workers
        self.persistence_path = persistence_path
        
        # Reputation scores (long-term)
        self.reputation: Dict[int, float] = {
            rank: 1.0 for rank in range(num_workers)
        }
        
        # Session statistics
        self.session_stats: Dict[int, Dict[str, int]] = {
            rank: {'good': 0, 'bad': 0} for rank in range(num_workers)
        }
        
        # Load from disk if available
        if persistence_path:
            self._load()
    
    def update_reputation(
        self,
        rank: int,
        behavior_good: bool,
        weight: float = 0.01
    ) -> None:
        """
        Update reputation based on observed behavior.
        
        Args:
            rank: Worker rank
            behavior_good: Whether behavior was good
            weight: Update weight
        """
        if rank not in self.reputation:
            self.reputation[rank] = 1.0
            self.session_stats[rank] = {'good': 0, 'bad': 0}
        
        if behavior_good:
            self.reputation[rank] = min(1.0, self.reputation[rank] + weight)
            self.session_stats[rank]['good'] += 1
        else:
            self.reputation[rank] = max(0.0, self.reputation[rank] - weight * 2)
            self.session_stats[rank]['bad'] += 1
    
    def get_reputation(self, rank: int) -> float:
        """Get reputation score for a worker."""
        return self.reputation.get(rank, 1.0)
    
    def get_reliable_workers(self, min_reputation: float = 0.5) -> List[int]:
        """Get list of reliable workers."""
        return [
            rank for rank, rep in self.reputation.items()
            if rep >= min_reputation
        ]
    
    def _save(self) -> None:
        """Save reputation to disk."""
        if self.persistence_path is None:
            return
        
        import json
        data = {
            'reputation': self.reputation,
            'session_stats': self.session_stats,
        }
        with open(self.persistence_path, 'w') as f:
            json.dump(data, f)
    
    def _load(self) -> None:
        """Load reputation from disk."""
        if self.persistence_path is None:
            return
        
        import json
        import os
        
        if not os.path.exists(self.persistence_path):
            return
        
        try:
            with open(self.persistence_path, 'r') as f:
                data = json.load(f)
            self.reputation = {int(k): v for k, v in data['reputation'].items()}
            self.session_stats = {int(k): v for k, v in data['session_stats'].items()}
        except Exception as e:
            logger.warning(f"Failed to load reputation: {e}")


def test_trust_scoring():
    """Test trust scoring functionality."""
    print("=" * 70)
    print("Trust Scoring Tests")
    print("=" * 70)
    
    torch.manual_seed(42)
    
    num_workers = 10
    num_byzantine = 3
    dim = 100
    
    # Create trust scorer
    scorer = AdaptiveTrustScorer(num_workers=num_workers)
    
    # Simulate multiple rounds
    print("\nSimulating 20 rounds with Byzantine workers...")
    
    for round_idx in range(20):
        # Create honest gradients
        honest_base = torch.randn(dim) * 0.1
        gradients = {}
        
        for rank in range(num_workers):
            if rank < num_workers - num_byzantine:
                # Honest
                gradients[rank] = honest_base + torch.randn(dim) * 0.01
            else:
                # Byzantine (sign flip)
                gradients[rank] = -honest_base + torch.randn(dim) * 0.5
        
        # Compute aggregate (simple mean for testing)
        aggregate = torch.stack(list(gradients.values())).mean(dim=0)
        
        # Update trust scores
        scores = scorer.update(gradients, aggregate)
        
        if (round_idx + 1) % 5 == 0:
            suspected = scorer.get_suspected_byzantine()
            print(f"  Round {round_idx + 1}: Suspected Byzantine = {suspected}, "
                  f"Threshold = {scorer.threshold:.3f}")
    
    print("\nFinal Statistics:")
    for key, value in scorer.get_statistics().items():
        print(f"  {key}: {value}")
    
    print("\nTrust Scores:")
    for rank, score in sorted(scorer.get_trust_scores().items()):
        byzantine = "Byzantine" if rank >= num_workers - num_byzantine else "Honest"
        print(f"  Rank {rank} ({byzantine}): {score:.4f}")
    
    print("\n" + "=" * 70)
    print("Trust scoring tests completed!")


if __name__ == "__main__":
    test_trust_scoring()
