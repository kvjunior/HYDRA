"""
HYDRA Graph Neural Network
==========================

GNN architecture for distributed learning with:
1. Multigraph Discrepancy (MGD) layers
2. Network-aware attention mechanism
3. Distributed-friendly design

NOTE: For TPDS, the GNN architecture is SECONDARY to distributed systems contributions.
The model is provided for completeness of the experimental evaluation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
import math
import logging

# PyG imports (optional - graceful fallback)
try:
    from torch_geometric.nn import MessagePassing, global_mean_pool, global_max_pool
    from torch_geometric.utils import softmax
    HAS_PYG = True
except ImportError:
    HAS_PYG = False
    MessagePassing = nn.Module

logger = logging.getLogger(__name__)


@dataclass
class HYDRAModelConfig:
    """Configuration for HYDRA GNN model."""
    # Input dimensions
    node_input_dim: int = 8
    edge_input_dim: int = 4
    
    # Hidden dimensions
    hidden_dim: int = 256
    output_dim: int = 2
    
    # Architecture
    num_layers: int = 3
    num_heads: int = 8
    dropout: float = 0.2
    
    # MGD-specific
    use_mgd: bool = True
    discrepancy_weight: float = 0.5
    
    # Network-awareness
    network_aware: bool = True
    network_state_dim: int = 5
    
    # Readout
    readout: str = "mean_max"
    
    # Distributed optimization
    gradient_checkpointing: bool = False


class MGDLayer(MessagePassing if HAS_PYG else nn.Module):
    """
    Multigraph Discrepancy Layer.
    
    Computes node representations by modeling behavioral differences:
    
        h_v^(l+1) = σ(W_self · h_v^(l) + Σ_{u∈N(v)} α_vu · [h_u^(l) + λ·Δ_vu])
    
    where Δ_vu = h_v^(l) - h_u^(l) is the discrepancy vector.
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_heads: int = 8,
        dropout: float = 0.2,
        discrepancy_weight: float = 0.5,
        **kwargs
    ):
        if HAS_PYG:
            kwargs.setdefault('aggr', 'add')
            super().__init__(node_dim=0, **kwargs)
        else:
            super().__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_heads = num_heads
        self.dropout = dropout
        self.discrepancy_weight = discrepancy_weight
        
        self.head_dim = out_channels // num_heads
        assert self.head_dim * num_heads == out_channels
        
        # Projections
        self.W_self = nn.Linear(in_channels, out_channels, bias=False)
        self.W_neighbor = nn.Linear(in_channels, out_channels, bias=False)
        self.W_discrepancy = nn.Linear(in_channels, out_channels, bias=False)
        
        # Attention parameters
        self.att_self = nn.Parameter(torch.Tensor(1, num_heads, self.head_dim))
        self.att_neighbor = nn.Parameter(torch.Tensor(1, num_heads, self.head_dim))
        self.att_discrepancy = nn.Parameter(torch.Tensor(1, num_heads, self.head_dim))
        
        # Output
        self.out_proj = nn.Linear(out_channels, out_channels)
        self.layer_norm = nn.LayerNorm(out_channels)
        self.bias = nn.Parameter(torch.Tensor(out_channels))
        
        self._reset_parameters()
    
    def _reset_parameters(self):
        nn.init.xavier_uniform_(self.W_self.weight)
        nn.init.xavier_uniform_(self.W_neighbor.weight)
        nn.init.xavier_uniform_(self.W_discrepancy.weight)
        nn.init.xavier_uniform_(self.att_self)
        nn.init.xavier_uniform_(self.att_neighbor)
        nn.init.xavier_uniform_(self.att_discrepancy)
        nn.init.zeros_(self.bias)
    
    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_attr: Optional[Tensor] = None,
        network_modulation: Optional[Tensor] = None
    ) -> Tensor:
        """
        Forward pass.
        
        Args:
            x: Node features [N, in_channels]
            edge_index: Edge indices [2, E]
            edge_attr: Edge features [E, edge_dim] (optional)
            network_modulation: Network-aware modulation factor (optional)
        
        Returns:
            Updated node features [N, out_channels]
        """
        N = x.size(0)
        H = self.num_heads
        D = self.head_dim
        
        # Self transformation
        x_self = self.W_self(x).view(N, H, D)
        x_neighbor = self.W_neighbor(x).view(N, H, D)
        x_disc = self.W_discrepancy(x).view(N, H, D)
        
        if HAS_PYG:
            # Use PyG message passing
            alpha_self = (x_self * self.att_self).sum(dim=-1)
            alpha_neighbor = (x_neighbor * self.att_neighbor).sum(dim=-1)
            
            self._x_self = x_self
            self._x_neighbor = x_neighbor
            self._x_disc = x_disc
            self._network_mod = network_modulation
            
            out = self.propagate(
                edge_index,
                x=(x_neighbor, x_self),
                x_disc=(x_disc, x_disc),
                alpha=(alpha_neighbor, alpha_self),
                size=None
            )
        else:
            # Simple fallback without PyG
            out = self._simple_forward(x_self, x_neighbor, x_disc, edge_index, N, H, D)
        
        # Reshape and project
        out = out.view(N, -1)
        out = self.out_proj(out)
        out = out + self.bias
        
        # Residual and normalization
        if x.size(-1) == self.out_channels:
            out = out + x
        
        out = self.layer_norm(out)
        out = F.dropout(out, p=self.dropout, training=self.training)
        
        return out
    
    def _simple_forward(
        self,
        x_self: Tensor,
        x_neighbor: Tensor,
        x_disc: Tensor,
        edge_index: Tensor,
        N: int,
        H: int,
        D: int
    ) -> Tensor:
        """Simple forward without PyG message passing."""
        src, dst = edge_index
        
        # Compute attention
        alpha = (x_self[dst] * self.att_self).sum(dim=-1) + \
                (x_neighbor[src] * self.att_neighbor).sum(dim=-1)
        
        # Add discrepancy attention
        discrepancy = x_disc[dst] - x_disc[src]
        alpha_disc = (discrepancy * self.att_discrepancy).sum(dim=-1)
        alpha = alpha + self.discrepancy_weight * alpha_disc
        
        alpha = F.leaky_relu(alpha, 0.2)
        
        # Softmax per destination node
        alpha = alpha - alpha.max()
        alpha = torch.exp(alpha)
        
        # Aggregate
        out = torch.zeros(N, H, D, device=x_self.device)
        message = x_neighbor[src] + self.discrepancy_weight * discrepancy
        
        # Scatter add
        out.scatter_add_(0, dst.view(-1, 1, 1).expand(-1, H, D), 
                        alpha.unsqueeze(-1) * message)
        
        # Normalize
        deg = torch.zeros(N, H, 1, device=x_self.device)
        deg.scatter_add_(0, dst.view(-1, 1, 1).expand(-1, H, 1), alpha.unsqueeze(-1))
        out = out / (deg + 1e-6)
        
        return out
    
    def message(
        self,
        x_j: Tensor,
        x_i: Tensor,
        x_disc_j: Tensor,
        x_disc_i: Tensor,
        alpha_j: Tensor,
        alpha_i: Tensor,
        index: Tensor,
        ptr: Optional[Tensor]
    ) -> Tensor:
        """Compute discrepancy-aware messages (PyG interface)."""
        alpha = alpha_i + alpha_j
        
        discrepancy = x_disc_i - x_disc_j
        alpha_disc = (discrepancy * self.att_discrepancy).sum(dim=-1)
        alpha = alpha + self.discrepancy_weight * alpha_disc
        
        alpha = F.leaky_relu(alpha, 0.2)
        alpha = softmax(alpha, index, ptr)
        
        if self._network_mod is not None:
            alpha = alpha * self._network_mod.unsqueeze(-1)
        
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)
        
        message = x_j + self.discrepancy_weight * (x_i - x_j)
        return alpha.unsqueeze(-1) * message


class NetworkStateEncoder(nn.Module):
    """
    Encodes network state for attention modulation.
    
    Network state includes:
    - Latency
    - Bandwidth utilization
    - Packet loss rate
    - Congestion level
    - Jitter
    """
    
    def __init__(
        self,
        input_dim: int = 5,
        hidden_dim: int = 32,
        output_dim: int = 1
    ):
        super().__init__()
        
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
            nn.Sigmoid(),
        )
    
    def forward(self, network_state: Tensor) -> Tensor:
        """
        Encode network state to modulation factor.
        
        Args:
            network_state: [batch_size, 5] tensor
        
        Returns:
            Modulation factor in [0, 1]
        """
        return self.encoder(network_state)


class HYDRAGNN(nn.Module):
    """
    HYDRA Graph Neural Network.
    
    Multi-layer GNN with MGD layers for graph classification.
    """
    
    def __init__(self, config: HYDRAModelConfig):
        super().__init__()
        self.config = config
        
        # Input projection
        self.input_proj = nn.Linear(config.node_input_dim, config.hidden_dim)
        
        # Edge encoder (if edge features used)
        if config.edge_input_dim > 0:
            self.edge_encoder = nn.Linear(config.edge_input_dim, config.hidden_dim)
        else:
            self.edge_encoder = None
        
        # MGD layers
        self.layers = nn.ModuleList()
        for i in range(config.num_layers):
            layer = MGDLayer(
                in_channels=config.hidden_dim,
                out_channels=config.hidden_dim,
                num_heads=config.num_heads,
                dropout=config.dropout,
                discrepancy_weight=config.discrepancy_weight,
            )
            self.layers.append(layer)
        
        # Network state encoder
        if config.network_aware:
            self.network_encoder = NetworkStateEncoder(
                input_dim=config.network_state_dim,
                output_dim=1,
            )
        else:
            self.network_encoder = None
        
        # Readout
        if config.readout == "mean_max":
            readout_dim = config.hidden_dim * 2
        else:
            readout_dim = config.hidden_dim
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(readout_dim, config.hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, config.output_dim),
        )
    
    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_attr: Optional[Tensor] = None,
        batch: Optional[Tensor] = None,
        network_state: Optional[Tensor] = None
    ) -> Tensor:
        """
        Forward pass.
        
        Args:
            x: Node features [N, node_dim]
            edge_index: Edge indices [2, E]
            edge_attr: Edge features [E, edge_dim]
            batch: Batch assignment [N]
            network_state: Network state [batch_size, 5]
        
        Returns:
            Logits [batch_size, output_dim]
        """
        # Input projection
        h = self.input_proj(x)
        
        # Network modulation
        network_mod = None
        if self.network_encoder is not None and network_state is not None:
            network_mod = self.network_encoder(network_state)
        
        # Message passing layers
        for layer in self.layers:
            h = layer(h, edge_index, edge_attr, network_mod)
        
        # Readout
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        
        if self.config.readout == "mean_max":
            if HAS_PYG:
                h_mean = global_mean_pool(h, batch)
                h_max = global_max_pool(h, batch)
            else:
                # Simple fallback
                h_mean = self._simple_pool(h, batch, "mean")
                h_max = self._simple_pool(h, batch, "max")
            h = torch.cat([h_mean, h_max], dim=-1)
        elif self.config.readout == "mean":
            if HAS_PYG:
                h = global_mean_pool(h, batch)
            else:
                h = self._simple_pool(h, batch, "mean")
        else:
            if HAS_PYG:
                h = global_max_pool(h, batch)
            else:
                h = self._simple_pool(h, batch, "max")
        
        # Classification
        return self.classifier(h)
    
    def _simple_pool(
        self,
        x: Tensor,
        batch: Tensor,
        mode: str
    ) -> Tensor:
        """Simple pooling without PyG."""
        num_graphs = batch.max().item() + 1
        out = []
        
        for i in range(num_graphs):
            mask = batch == i
            if mode == "mean":
                out.append(x[mask].mean(dim=0))
            else:
                out.append(x[mask].max(dim=0)[0])
        
        return torch.stack(out)
    
    def get_embeddings(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_attr: Optional[Tensor] = None,
        batch: Optional[Tensor] = None
    ) -> Tensor:
        """Get graph embeddings without classification."""
        h = self.input_proj(x)
        
        for layer in self.layers:
            h = layer(h, edge_index, edge_attr)
        
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        
        if self.config.readout == "mean_max":
            if HAS_PYG:
                h_mean = global_mean_pool(h, batch)
                h_max = global_max_pool(h, batch)
            else:
                h_mean = self._simple_pool(h, batch, "mean")
                h_max = self._simple_pool(h, batch, "max")
            h = torch.cat([h_mean, h_max], dim=-1)
        else:
            if HAS_PYG:
                h = global_mean_pool(h, batch)
            else:
                h = self._simple_pool(h, batch, "mean")
        
        return h
    
    def count_parameters(self) -> Dict[str, int]:
        """Count model parameters."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        return {
            'total': total,
            'trainable': trainable,
            'frozen': total - trainable,
        }


def create_hydra_model(
    node_dim: int = 8,
    edge_dim: int = 4,
    hidden_dim: int = 256,
    output_dim: int = 2,
    num_layers: int = 3,
    **kwargs
) -> HYDRAGNN:
    """Create a HYDRA model with specified configuration."""
    config = HYDRAModelConfig(
        node_input_dim=node_dim,
        edge_input_dim=edge_dim,
        hidden_dim=hidden_dim,
        output_dim=output_dim,
        num_layers=num_layers,
        **kwargs
    )
    return HYDRAGNN(config)


def test_hydra_model():
    """Test HYDRA model."""
    print("=" * 70)
    print("HYDRA GNN Model Tests")
    print("=" * 70)
    
    torch.manual_seed(42)
    
    # Create test data
    num_nodes = 100
    num_edges = 500
    node_dim = 8
    edge_dim = 4
    
    x = torch.randn(num_nodes, node_dim)
    edge_index = torch.randint(0, num_nodes, (2, num_edges))
    edge_attr = torch.randn(num_edges, edge_dim)
    batch = torch.zeros(num_nodes, dtype=torch.long)
    
    # Test model creation
    print("\n1. Model Creation")
    config = HYDRAModelConfig(
        node_input_dim=node_dim,
        edge_input_dim=edge_dim,
        hidden_dim=64,
        output_dim=2,
        num_layers=2,
        num_heads=4,
    )
    model = HYDRAGNN(config)
    
    params = model.count_parameters()
    print(f"   Total parameters: {params['total']:,}")
    print(f"   Trainable: {params['trainable']:,}")
    
    # Test forward pass
    print("\n2. Forward Pass")
    model.eval()
    with torch.no_grad():
        logits = model(x, edge_index, edge_attr, batch)
    print(f"   Input: nodes={num_nodes}, edges={num_edges}")
    print(f"   Output: {logits.shape}")
    
    # Test with network state
    print("\n3. Network-Aware Forward")
    network_state = torch.tensor([[0.1, 0.8, 0.02, 0.1, 0.05]])
    with torch.no_grad():
        logits_aware = model(x, edge_index, edge_attr, batch, network_state)
    print(f"   Output with network state: {logits_aware.shape}")
    
    # Test embeddings
    print("\n4. Embedding Extraction")
    with torch.no_grad():
        embeddings = model.get_embeddings(x, edge_index, edge_attr, batch)
    print(f"   Embedding shape: {embeddings.shape}")
    
    # Test gradient flow
    print("\n5. Gradient Flow")
    model.train()
    logits = model(x, edge_index, edge_attr, batch)
    loss = logits.sum()
    loss.backward()
    
    has_grad = all(p.grad is not None for p in model.parameters() if p.requires_grad)
    print(f"   All parameters have gradients: {has_grad}")
    
    print("\n" + "=" * 70)
    print("HYDRA GNN tests completed!")
    print(f"PyTorch Geometric available: {HAS_PYG}")


if __name__ == "__main__":
    test_hydra_model()
