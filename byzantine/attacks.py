"""
HYDRA Byzantine Attack Implementations
======================================

Implements various Byzantine attack strategies for evaluating robustness.

Attack Categories:
1. Untargeted attacks: Random disruption
2. Targeted attacks: Specific malicious objectives
3. Adaptive attacks: Attacks that try to evade detection

References:
- Blanchard et al., "Machine Learning with Adversaries", NeurIPS 2017
- Baruch et al., "A Little Is Enough", NeurIPS 2019
- Xie et al., "Fall of Empires", ICML 2020
"""

import torch
from torch import Tensor
from typing import Dict, List, Optional, Any, Callable
from dataclasses import dataclass
from abc import ABC, abstractmethod
from enum import Enum, auto
import numpy as np
import logging

logger = logging.getLogger(__name__)


class AttackType(Enum):
    """Types of Byzantine attacks."""
    NONE = auto()
    SIGN_FLIP = auto()
    GAUSSIAN = auto()
    LABEL_FLIP = auto()
    SCALING = auto()
    LITTLE_IS_ENOUGH = auto()
    INNER_PRODUCT = auto()
    EMPIRE = auto()
    MIMIC = auto()


@dataclass
class AttackConfig:
    """Configuration for Byzantine attacks."""
    attack_type: AttackType = AttackType.NONE
    
    # Gaussian attack
    gaussian_std: float = 10.0
    
    # Scaling attack
    scale_factor: float = -10.0
    
    # Little is enough
    lie_factor: float = 1.5
    
    # Empire attack
    empire_epsilon: float = 0.1
    
    # Adaptive
    stealth_factor: float = 0.9  # Stay within this percentile


class ByzantineAttack(ABC):
    """Base class for Byzantine attacks."""
    
    @abstractmethod
    def attack(
        self,
        gradient: Tensor,
        honest_gradients: Optional[List[Tensor]] = None
    ) -> Tensor:
        """
        Apply attack to gradient.
        
        Args:
            gradient: Original gradient
            honest_gradients: Other honest gradients (for adaptive attacks)
        
        Returns:
            Attacked gradient
        """
        pass
    
    @abstractmethod
    def name(self) -> str:
        """Return attack name."""
        pass


class NoAttack(ByzantineAttack):
    """No attack (honest worker)."""
    
    def attack(
        self,
        gradient: Tensor,
        honest_gradients: Optional[List[Tensor]] = None
    ) -> Tensor:
        return gradient
    
    def name(self) -> str:
        return "None"


class SignFlipAttack(ByzantineAttack):
    """
    Sign flip attack.
    
    Flips the sign of all gradient components.
    Effect: Gradient descent becomes gradient ascent.
    """
    
    def attack(
        self,
        gradient: Tensor,
        honest_gradients: Optional[List[Tensor]] = None
    ) -> Tensor:
        return -gradient
    
    def name(self) -> str:
        return "SignFlip"


class GaussianAttack(ByzantineAttack):
    """
    Gaussian noise attack.
    
    Replaces gradient with random Gaussian noise.
    """
    
    def __init__(self, std: float = 10.0):
        self.std = std
    
    def attack(
        self,
        gradient: Tensor,
        honest_gradients: Optional[List[Tensor]] = None
    ) -> Tensor:
        return torch.randn_like(gradient) * self.std
    
    def name(self) -> str:
        return f"Gaussian(σ={self.std})"


class ScalingAttack(ByzantineAttack):
    """
    Scaling attack.
    
    Scales gradient by a large factor (positive or negative).
    """
    
    def __init__(self, scale: float = -10.0):
        self.scale = scale
    
    def attack(
        self,
        gradient: Tensor,
        honest_gradients: Optional[List[Tensor]] = None
    ) -> Tensor:
        return gradient * self.scale
    
    def name(self) -> str:
        return f"Scaling({self.scale})"


class LabelFlipAttack(ByzantineAttack):
    """
    Label flip attack (for classification).
    
    Computes gradient as if labels were flipped.
    This is applied at data level, not gradient level.
    """
    
    def attack(
        self,
        gradient: Tensor,
        honest_gradients: Optional[List[Tensor]] = None
    ) -> Tensor:
        # At gradient level, this manifests as sign flip with some noise
        return -gradient + torch.randn_like(gradient) * 0.1
    
    def name(self) -> str:
        return "LabelFlip"


class LittleIsEnoughAttack(ByzantineAttack):
    """
    "A Little Is Enough" attack (Baruch et al., NeurIPS 2019).
    
    Carefully crafted attack that stays within statistical bounds
    but still causes model divergence.
    
    Key insight: Push gradient just outside the "good" region
    while staying within detection thresholds.
    
    THEOREM: With f Byzantine workers, the attack can shift
    the aggregated gradient by O(f·σ/√n) where σ is the
    honest gradient variance.
    """
    
    def __init__(self, num_byzantine: int, num_honest: int, factor: float = 1.5):
        """
        Args:
            num_byzantine: Number of Byzantine workers
            num_honest: Number of honest workers
            factor: Attack strength multiplier
        """
        self.num_byzantine = num_byzantine
        self.num_honest = num_honest
        self.factor = factor
    
    def attack(
        self,
        gradient: Tensor,
        honest_gradients: Optional[List[Tensor]] = None
    ) -> Tensor:
        if honest_gradients is None or len(honest_gradients) == 0:
            # Fallback to sign flip
            return -gradient
        
        # Compute mean and std of honest gradients
        stacked = torch.stack(honest_gradients)
        mean = stacked.mean(dim=0)
        std = stacked.std(dim=0).clamp(min=1e-6)
        
        # Attack: push in opposite direction, scaled by std
        # Stay within bounds that pass statistical tests
        n = self.num_honest
        f = self.num_byzantine
        
        # Compute attack vector
        z = self.factor * std * np.sqrt((n - f) / f)
        attack_gradient = mean - z * torch.sign(mean)
        
        return attack_gradient
    
    def name(self) -> str:
        return f"LittleIsEnough(z={self.factor})"


class InnerProductAttack(ByzantineAttack):
    """
    Inner product manipulation attack.
    
    Crafts gradient to maximize negative inner product with true gradient.
    """
    
    def __init__(self, scale: float = 1.0):
        self.scale = scale
    
    def attack(
        self,
        gradient: Tensor,
        honest_gradients: Optional[List[Tensor]] = None
    ) -> Tensor:
        if honest_gradients is None or len(honest_gradients) == 0:
            return -gradient * self.scale
        
        # Estimate true gradient direction
        mean_gradient = torch.stack(honest_gradients).mean(dim=0)
        
        # Attack in opposite direction
        return -mean_gradient * self.scale
    
    def name(self) -> str:
        return f"InnerProduct({self.scale})"


class EmpireAttack(ByzantineAttack):
    """
    EMPIRE attack (Xie et al., "Fall of Empires", ICML 2020).
    
    Optimized Byzantine attack that finds the worst-case perturbation
    within a budget constraint.
    
    Solves: max ||aggregated - true_mean|| s.t. ||attack|| ≤ ε
    """
    
    def __init__(self, epsilon: float = 0.1, num_iterations: int = 10):
        self.epsilon = epsilon
        self.num_iterations = num_iterations
    
    def attack(
        self,
        gradient: Tensor,
        honest_gradients: Optional[List[Tensor]] = None
    ) -> Tensor:
        if honest_gradients is None or len(honest_gradients) == 0:
            return -gradient
        
        # Compute honest mean
        stacked = torch.stack(honest_gradients)
        mean = stacked.mean(dim=0)
        
        # Find direction of maximum variance
        centered = stacked - mean
        
        # Use SVD to find principal direction
        if gradient.dim() == 1:
            U, S, V = torch.svd(centered)
            principal = V[:, 0]
        else:
            # Flatten for SVD
            flat = centered.view(centered.size(0), -1)
            U, S, V = torch.svd(flat)
            principal = V[:, 0].view(gradient.shape)
        
        # Attack along principal direction
        attack_gradient = mean - self.epsilon * principal * torch.norm(mean)
        
        return attack_gradient
    
    def name(self) -> str:
        return f"EMPIRE(ε={self.epsilon})"


class MimicAttack(ByzantineAttack):
    """
    Mimic attack for evading detection.
    
    Makes Byzantine gradient look similar to honest gradients
    while still being malicious.
    """
    
    def __init__(self, stealth_factor: float = 0.9):
        self.stealth_factor = stealth_factor
    
    def attack(
        self,
        gradient: Tensor,
        honest_gradients: Optional[List[Tensor]] = None
    ) -> Tensor:
        if honest_gradients is None or len(honest_gradients) == 0:
            return -gradient * 0.5
        
        stacked = torch.stack(honest_gradients)
        mean = stacked.mean(dim=0)
        std = stacked.std(dim=0).clamp(min=1e-6)
        
        # Create malicious gradient that looks like an outlier but valid
        # Sample from the tail of the distribution
        malicious = mean - self.stealth_factor * 3 * std * torch.sign(mean)
        
        return malicious
    
    def name(self) -> str:
        return f"Mimic({self.stealth_factor})"


class AdaptiveAttack(ByzantineAttack):
    """
    Adaptive attack that tries to evade specific defenses.
    
    Analyzes the defense mechanism and crafts attacks accordingly.
    """
    
    def __init__(
        self,
        defense_type: str = "krum",
        num_byzantine: int = 1,
        num_honest: int = 10
    ):
        self.defense_type = defense_type
        self.num_byzantine = num_byzantine
        self.num_honest = num_honest
    
    def attack(
        self,
        gradient: Tensor,
        honest_gradients: Optional[List[Tensor]] = None
    ) -> Tensor:
        if honest_gradients is None or len(honest_gradients) == 0:
            return -gradient
        
        stacked = torch.stack(honest_gradients)
        mean = stacked.mean(dim=0)
        
        if self.defense_type == "krum":
            # Against Krum: stay close to cluster but shift center
            return self._attack_krum(gradient, honest_gradients, mean)
        elif self.defense_type == "trimmed_mean":
            # Against trimmed mean: attack untrimmed coordinates
            return self._attack_trimmed_mean(gradient, honest_gradients, mean)
        elif self.defense_type == "bulyan":
            # Against Bulyan: evade Krum selection first
            return self._attack_bulyan(gradient, honest_gradients, mean)
        else:
            return -gradient
    
    def _attack_krum(
        self,
        gradient: Tensor,
        honest_gradients: List[Tensor],
        mean: Tensor
    ) -> Tensor:
        """Attack Krum by staying within distance threshold."""
        stacked = torch.stack(honest_gradients)
        
        # Compute pairwise distances among honest
        distances = []
        for i in range(len(honest_gradients)):
            for j in range(i + 1, len(honest_gradients)):
                d = torch.norm(honest_gradients[i] - honest_gradients[j]).item()
                distances.append(d)
        
        if not distances:
            return -gradient
        
        # Stay within max distance
        max_dist = max(distances)
        
        # Create attack that shifts mean but stays within cluster
        attack_dir = -mean / torch.norm(mean).clamp(min=1e-6)
        attack_gradient = mean + attack_dir * max_dist * 0.8
        
        return attack_gradient
    
    def _attack_trimmed_mean(
        self,
        gradient: Tensor,
        honest_gradients: List[Tensor],
        mean: Tensor
    ) -> Tensor:
        """Attack trimmed mean by pushing untrimmed coordinates."""
        stacked = torch.stack(honest_gradients)
        
        # Find coordinates with low variance (less likely to be trimmed)
        std = stacked.std(dim=0)
        low_var_mask = std < std.median()
        
        # Attack low variance coordinates strongly
        attack = mean.clone()
        attack[low_var_mask] = -mean[low_var_mask] * 5
        
        return attack
    
    def _attack_bulyan(
        self,
        gradient: Tensor,
        honest_gradients: List[Tensor],
        mean: Tensor
    ) -> Tensor:
        """Attack Bulyan by evading both Krum and trimmed mean."""
        # Combine strategies
        krum_attack = self._attack_krum(gradient, honest_gradients, mean)
        tm_attack = self._attack_trimmed_mean(gradient, honest_gradients, mean)
        
        # Weighted combination
        return 0.6 * krum_attack + 0.4 * tm_attack
    
    def name(self) -> str:
        return f"Adaptive({self.defense_type})"


class AttackFactory:
    """Factory for creating Byzantine attacks."""
    
    @staticmethod
    def create(
        attack_type: str,
        config: Optional[AttackConfig] = None,
        **kwargs
    ) -> ByzantineAttack:
        """
        Create a Byzantine attack by name.
        
        Args:
            attack_type: Attack type name
            config: Attack configuration
            **kwargs: Additional arguments
        
        Returns:
            ByzantineAttack instance
        """
        attack_type = attack_type.lower()
        
        if attack_type in ["none", "honest"]:
            return NoAttack()
        elif attack_type == "sign_flip":
            return SignFlipAttack()
        elif attack_type == "gaussian":
            std = kwargs.get('std', config.gaussian_std if config else 10.0)
            return GaussianAttack(std=std)
        elif attack_type == "scaling":
            scale = kwargs.get('scale', config.scale_factor if config else -10.0)
            return ScalingAttack(scale=scale)
        elif attack_type == "label_flip":
            return LabelFlipAttack()
        elif attack_type == "little_is_enough":
            return LittleIsEnoughAttack(
                num_byzantine=kwargs.get('num_byzantine', 1),
                num_honest=kwargs.get('num_honest', 10),
                factor=kwargs.get('factor', config.lie_factor if config else 1.5),
            )
        elif attack_type == "inner_product":
            return InnerProductAttack(scale=kwargs.get('scale', 1.0))
        elif attack_type == "empire":
            return EmpireAttack(
                epsilon=kwargs.get('epsilon', config.empire_epsilon if config else 0.1)
            )
        elif attack_type == "mimic":
            return MimicAttack(
                stealth_factor=kwargs.get('stealth_factor', 
                                         config.stealth_factor if config else 0.9)
            )
        elif attack_type == "adaptive":
            return AdaptiveAttack(
                defense_type=kwargs.get('defense_type', 'krum'),
                num_byzantine=kwargs.get('num_byzantine', 1),
                num_honest=kwargs.get('num_honest', 10),
            )
        else:
            raise ValueError(f"Unknown attack type: {attack_type}")
    
    @staticmethod
    def get_all_attacks() -> List[str]:
        """Get list of all available attack types."""
        return [
            "none", "sign_flip", "gaussian", "scaling", "label_flip",
            "little_is_enough", "inner_product", "empire", "mimic", "adaptive"
        ]


class ByzantineWorkerSimulator:
    """
    Simulates Byzantine workers for evaluation.
    
    Can coordinate multiple Byzantine workers for sophisticated attacks.
    """
    
    def __init__(
        self,
        num_workers: int,
        num_byzantine: int,
        attack_type: str = "sign_flip",
        byzantine_ranks: Optional[List[int]] = None,
        **attack_kwargs
    ):
        """
        Args:
            num_workers: Total number of workers
            num_byzantine: Number of Byzantine workers
            attack_type: Type of attack to use
            byzantine_ranks: Specific ranks to make Byzantine
            **attack_kwargs: Arguments for attack creation
        """
        self.num_workers = num_workers
        self.num_byzantine = num_byzantine
        self.attack_type = attack_type
        
        # Assign Byzantine ranks
        if byzantine_ranks is None:
            # Assign to highest ranks
            byzantine_ranks = list(range(num_workers - num_byzantine, num_workers))
        self.byzantine_ranks = set(byzantine_ranks)
        
        # Create attack
        self.attack = AttackFactory.create(
            attack_type,
            num_byzantine=num_byzantine,
            num_honest=num_workers - num_byzantine,
            **attack_kwargs
        )
    
    def is_byzantine(self, rank: int) -> bool:
        """Check if a rank is Byzantine."""
        return rank in self.byzantine_ranks
    
    def apply_attack(
        self,
        gradient: Tensor,
        rank: int,
        all_gradients: Optional[Dict[int, Tensor]] = None
    ) -> Tensor:
        """
        Apply attack if rank is Byzantine.
        
        Args:
            gradient: Worker's gradient
            rank: Worker's rank
            all_gradients: All gradients (for adaptive attacks)
        
        Returns:
            Potentially attacked gradient
        """
        if not self.is_byzantine(rank):
            return gradient
        
        # Get honest gradients for adaptive attacks
        honest_gradients = None
        if all_gradients is not None:
            honest_gradients = [
                g for r, g in all_gradients.items()
                if r not in self.byzantine_ranks
            ]
        
        return self.attack.attack(gradient, honest_gradients)
    
    def simulate_round(
        self,
        honest_gradients: Dict[int, Tensor]
    ) -> Dict[int, Tensor]:
        """
        Simulate a full round with Byzantine workers.
        
        Args:
            honest_gradients: Gradients from honest workers
        
        Returns:
            All gradients including Byzantine ones
        """
        all_gradients = {}
        
        # Get list of honest gradients for attack computation
        honest_list = list(honest_gradients.values())
        
        for rank in range(self.num_workers):
            if rank in honest_gradients:
                all_gradients[rank] = honest_gradients[rank]
            elif self.is_byzantine(rank):
                # Generate Byzantine gradient
                template = honest_list[0] if honest_list else torch.zeros(100)
                all_gradients[rank] = self.attack.attack(template, honest_list)
        
        return all_gradients


def test_attacks():
    """Test Byzantine attack implementations."""
    print("=" * 70)
    print("Byzantine Attack Tests")
    print("=" * 70)
    
    torch.manual_seed(42)
    
    # Create honest gradients
    dim = 100
    num_honest = 10
    honest_base = torch.randn(dim) * 0.1
    honest_gradients = [
        honest_base + torch.randn(dim) * 0.01
        for _ in range(num_honest)
    ]
    
    true_mean = torch.stack(honest_gradients).mean(dim=0)
    
    print(f"\nHonest gradients: {num_honest}, dim={dim}")
    print(f"True mean norm: {torch.norm(true_mean):.4f}")
    print("-" * 70)
    
    # Test each attack
    attacks = [
        AttackFactory.create("none"),
        AttackFactory.create("sign_flip"),
        AttackFactory.create("gaussian", std=10.0),
        AttackFactory.create("scaling", scale=-5.0),
        AttackFactory.create("little_is_enough", num_byzantine=3, num_honest=10),
        AttackFactory.create("inner_product"),
        AttackFactory.create("empire", epsilon=0.1),
        AttackFactory.create("mimic"),
    ]
    
    for attack in attacks:
        attacked = attack.attack(honest_base, honest_gradients)
        
        # Compute attack effectiveness
        cosine_sim = torch.nn.functional.cosine_similarity(
            attacked.unsqueeze(0), true_mean.unsqueeze(0)
        ).item()
        
        norm_ratio = torch.norm(attacked).item() / torch.norm(true_mean).item()
        
        print(f"{attack.name():25s}: cos_sim={cosine_sim:+.3f}, norm_ratio={norm_ratio:.2f}")
    
    print("\n" + "=" * 70)
    print("Attack tests completed!")


if __name__ == "__main__":
    test_attacks()
