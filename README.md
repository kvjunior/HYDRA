# HYDRA: *O*(*n*√*n*) Byzantine-Resilient Aggregation for Scalable Distributed Learning

[![Paper](https://img.shields.io/badge/IEEE_TPDS-2026-blue)](https://doi.org/placeholder)
[![Python](https://img.shields.io/badge/Python-3.10%2B-yellow)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-orange)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

> **HYDRA** (**H**ierarchical **Y**ielding **D**istributed **R**esilient **A**rchitecture) is a framework for scalable Byzantine-resilient distributed machine learning. HYDRA is the first system to achieve **subquadratic** *O*(*n*√*n*) message complexity for Byzantine-tolerant gradient aggregation — a Θ(√*n*) improvement over the *O*(*n*²) cost of all prior robust aggregators — while preserving formal safety, liveness, and convergence guarantees.

**Target Venue:** IEEE Transactions on Parallel and Distributed Systems (TPDS), 2026

---

## Table of Contents

- [Key Results](#key-results)
- [Architecture Overview](#architecture-overview)
- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Reproducing Experiments](#reproducing-experiments)
  - [Experiment 1: Strong/Weak Scaling](#experiment-1-strongweak-scaling)
  - [Experiment 2: HBA vs Flat Aggregation](#experiment-2-hba-vs-flat-aggregation)
  - [Experiment 3: Byzantine Resilience](#experiment-3-byzantine-resilience)
  - [Experiment 4: Communication Analysis](#experiment-4-communication-analysis)
  - [Experiment 5: Asynchronous Bounded Staleness](#experiment-5-asynchronous-bounded-staleness)
  - [Experiment 6: End-to-End Performance](#experiment-6-end-to-end-performance)
  - [Running All Experiments](#running-all-experiments)
- [Hardware Requirements](#hardware-requirements)
- [Configuration](#configuration)
- [Primary Contributions](#primary-contributions)
- [License](#license)

---

## Key Results

| Contribution | Key Metric | Result |
|:---|:---|:---|
| **HBA Complexity Reduction** | Message complexity | *O*(*n*²) → *O*(*n*√*n*) |
| | Speedup at 1024 workers | **69.24×** vs flat Bulyan |
| | Message reduction | **29.87×** at 1024 workers |
| **Byzantine Resilience** | Accuracy at *f* = 25% | **85.2%** (vs 82.5% Bulyan) |
| | Accuracy at *f* = 33% | **75.4%** (vs 71.8% Bulyan) |
| **Communication Efficiency** | Compression ratio (Top-K 1%) | **50×** |
| | Bandwidth savings | **98.2%** |
| | Accuracy preservation | 93.2% (vs 94.2% baseline) |
| **Asynchronous Training** | Speedup with τ = 3 | **1.39×** |
| | Accuracy loss | 0.8% |
| **End-to-End (Ethereum)** | Best F1-score | **87.94%** (+3.10 pp over Bulyan) |
| | Scalability | **1,000+ workers** (vs ≤ 512 for baselines) |

All improvements are **statistically significant** (*p* < 0.01, paired *t*-test, Cohen's *d* > 1.0).

### Comparison with State-of-the-Art

| System | Byzantine Tol. | Complexity | Max Scale | Accuracy (*f*=25%) | Throughput |
|:---|:---:|:---:|:---:|:---:|:---:|
| FedAvg | ✗ | *O*(*n*) | 1,000+ | 12.4% | 45,000 s/s |
| Krum | ✓ | *O*(*n*²) | 256 | 71.8% | 18,000 s/s |
| Bulyan | ✓ | *O*(*n*²) | 256 | 82.5% | 16,000 s/s |
| DETOX | ✓ | *O*(*n*²) | 512 | 78.4% | 22,000 s/s |
| **HYDRA (Ours)** | **✓** | ***O*(*n*√*n*)** | **1,000+** | **85.2%** | **50,000 s/s** |

---

## Architecture Overview

HYDRA resolves the tension between Byzantine resilience (*O*(*n*²)) and communication scalability (*O*(*n*)) through **hierarchical trust decomposition**:

```
                        ┌─────────────────────────────────────────┐
                        │           Global Aggregate              │
                        │         (Trusted Output)                │
                        └──────────────┬──────────────────────────┘
                                       │
                     ┌─────────────────┼──────────────────┐
          Phase 3:   │  Level 2: Inter-Cluster Bulyan     │  O(K²) = O(n)
          Global     │  K = ⌈√n⌉ cluster aggregates       │
                     └─────┬───────────┬──────────┬───────┘
                           │           │          │
              ┌────────────┤    ┌──────┤    ┌─────┤
   Phase 2:  │ Cluster 1  │   │ Cl. 2 │   │Cl. K│    O(m²) × K = O(n√n)
   Intra-    │ Bulyan     │   │Bulyan │   │Bulyan│    (parallel)
   Cluster   │ m workers  │   │  ...  │   │  ... │
              └────────────┘    └──────┘    └─────┘
                    ▲               ▲           ▲
   Phase 1:   ┌────┴────┐    ┌────┴──┐   ┌───┴───┐
   Local      │Workers   │   │Workers │   │Workers│   Compress + ABS gate
   Compute    │g₁...gₘ   │   │  ...   │   │  ...  │
              └──────────┘    └───────┘   └───────┘
```

**Four-phase per-round protocol:**

1. **Phase 1 — Local Computation:** Each worker computes its stochastic gradient, optionally applies Top-K compression with error feedback, and submits to its cluster aggregator.
2. **Phase 2 — Intra-Cluster Aggregation:** Each of *K* = ⌈√*n*⌉ clusters independently executes Bulyan on *m* ≈ √*n* gradients (after ABS staleness gating and trust scoring), tolerating *f*_local < *m*/3 Byzantine workers at *O*(*m*²) cost. All *K* clusters run **in parallel**.
3. **Phase 3 — Inter-Cluster Aggregation:** Cluster aggregators exchange summaries via AllGather; a second Bulyan round tolerates *f*_global < *K*/3 compromised clusters at *O*(*K*²) = *O*(*n*) cost.
4. **Phase 4 — Model Update:** The trusted aggregate is broadcast to all *n* workers; parameters are updated.

**Total complexity:** *K* · *O*(*m*²) + *O*(*K*²) = *O*(*n*√*n*) — a Θ(√*n*) improvement over flat Bulyan.

---

## Repository Structure

```
hydra/
├── __init__.py                  # Public API and module exports
│
├── core/                        # Core data structures and configuration
│   ├── __init__.py
│   ├── config.py                # Centralized configuration (HYDRAConfig, DistributedConfig,
│   │                            #   ByzantineConfig, CompressionConfig, TrainingConfig)
│   └── types.py                 # Shared type definitions (WorkerUpdate, AggregationResult,
│                                #   ClusterState, CompressionResult, ScalabilityMetrics, etc.)
│
├── byzantine/                   # Byzantine-resilient aggregation
│   ├── __init__.py
│   ├── aggregators.py           # Aggregation strategies: Mean, Krum, Multi-Krum, TrimmedMean,
│   │                            #   Median, Bulyan, CenteredClipping, HBA (our contribution)
│   ├── attacks.py               # Byzantine attack simulations: SignFlip, Gaussian,
│   │                            #   LittleIsEnough, GradientScaling, EMPIRE
│   └── trust.py                 # Trust scoring: TrustScorer, AdaptiveTrustScorer,
│                                #   ReputationSystem (EMA-based with adaptive thresholds)
│
├── compression/                 # Gradient compression
│   ├── __init__.py
│   └── compressors.py           # Top-K, QSGD, Adaptive compressors with error feedback
│
├── distributed/                 # Distributed training infrastructure
│   ├── __init__.py
│   ├── abs.py                   # Asynchronous Bounded Staleness (ABS) with adaptive τ
│   ├── comm.py                  # Communication primitives (all-reduce, broadcast, gather,
│   │                            #   scatter) with built-in timing and bandwidth measurement
│   ├── launcher.py              # Multi-process launcher (torch.multiprocessing + torchrun)
│   ├── process_group.py         # Hierarchical process group management (global, cluster,
│   │                            #   aggregator groups with topology-aware assignment)
│   └── profiler.py              # Performance profiling utilities
│
├── models/                      # Neural network models
│   ├── __init__.py
│   └── hydra_gnn.py             # HYDRA-GNN: multi-granularity discrepancy, network-aware
│                                #   attention, temporal encoding
│
└── experiments/                 # Experimental evaluation harness
    ├── __init__.py
    ├── scalability.py           # Strong scaling, weak scaling, HBA vs flat comparison
    ├── byzantine_eval.py        # Byzantine resilience: attack sweep, fraction sweep
    ├── communication.py         # Communication profiling, compression analysis
    └── runner.py                # Unified experiment runner with LaTeX table generation
```

---

## Installation

### Prerequisites

- Python ≥ 3.10
- PyTorch ≥ 2.1.0 with CUDA ≥ 12.1
- NCCL ≥ 2.18.3 (for multi-GPU)

### Setup

```bash
# Clone the repository
git clone https://github.com/kvjunior/NECons.git
cd NECons

# Create and activate a conda environment
conda create -n hydra python=3.10 -y
conda activate hydra

# Install PyTorch (adjust CUDA version as needed)
pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu121

# Install PyTorch Geometric
pip install torch-geometric==2.4.0

# Install remaining dependencies
pip install numpy scipy pyyaml tensorboard

# Verify installation
python -c "import hydra; print(f'HYDRA v{hydra.__version__} loaded successfully')"
```

### Docker (Recommended for Reproducibility)

```bash
docker build -t hydra:latest .
docker run --gpus all -it hydra:latest
```

---

## Quick Start

### Single-Node Training

```python
import hydra
from hydra.core.config import HYDRAConfig, DistributedConfig
from hydra.distributed.launcher import DistributedLauncher

# Configure distributed training with HBA
config = DistributedConfig(
    world_size=8,           # Number of GPUs
    gpus_per_node=8,
    backend='nccl',
    use_hierarchy=True,     # Enable Hierarchical Byzantine Aggregation
    cluster_size=None,      # Auto: ⌈√n⌉ = 3
)

# Define training function
def train(rank, config, *args, **kwargs):
    from hydra.distributed.process_group import ProcessGroupManager
    from hydra.byzantine.aggregators import HierarchicalByzantineAggregator

    # Initialize process groups (global, cluster, aggregator)
    pg_manager = ProcessGroupManager(config)
    pg_manager.initialize()

    # Create HBA aggregator
    hba = HierarchicalByzantineAggregator(world_size=config.world_size)

    # ... training loop with hba.aggregate() ...

# Launch
launcher = DistributedLauncher(config)
launcher.launch(train)
```

### Multi-Node Training via torchrun

```bash
# Node 0 (master)
torchrun --nproc_per_node=8 --nnodes=8 --node_rank=0 \
    --master_addr=10.0.0.1 --master_port=29500 \
    train.py --config configs/hydra_default.yaml

# Node 1
torchrun --nproc_per_node=8 --nnodes=8 --node_rank=1 \
    --master_addr=10.0.0.1 --master_port=29500 \
    train.py --config configs/hydra_default.yaml
```

### Using YAML Configuration

```yaml
# configs/hydra_default.yaml
distributed:
  world_size: 64
  use_hierarchy: true
  backend: nccl

byzantine:
  aggregation_strategy: hba
  local_strategy: bulyan
  global_strategy: bulyan
  use_trust_scoring: true
  trust_decay: 0.1
  trust_threshold: 0.3

compression:
  method: topk
  k_ratio: 0.01             # Top-K 1% → 50× compression
  use_error_feedback: true

training:
  epochs: 100
  batch_size: 32
  learning_rate: 0.001
  use_async: true
  max_staleness: 3

model:
  hidden_dim: 256
  num_layers: 3
  num_heads: 8
  dropout: 0.2

experiment_name: hydra_tpds
seed: 42
```

```python
from hydra.core.config import HYDRAConfig

config = HYDRAConfig.from_yaml("configs/hydra_default.yaml")
warnings = config.validate()
if warnings:
    print("Configuration warnings:", warnings)
```

---

## Reproducing Experiments

All experiments from the paper can be reproduced using the unified experiment runner. Results are averaged over 5 independent trials with 95% confidence intervals.

### Experiment 1: Strong/Weak Scaling

**Objective:** Measure parallel efficiency as worker count scales from 1 to 64.

```bash
# Strong scaling (fixed 10,000 samples, increasing workers)
python -m hydra.experiments.runner --experiment strong --output-dir results/strong_scaling

# Weak scaling (fixed 1,000 samples/worker, increasing total)
python -m hydra.experiments.runner --experiment weak --output-dir results/weak_scaling
```

**Expected results (strong scaling, 64 workers):**

| Configuration | Speedup | Efficiency | Throughput |
|:---|:---:|:---:|:---:|
| No compression | 16.28× | 25.4% | 33,581 s/s |
| Top-K 1% | 24.50× | 38.3% | 50,391 s/s |

### Experiment 2: HBA vs Flat Aggregation

**Objective:** Isolate the speedup from hierarchical decomposition.

```bash
python -m hydra.experiments.runner --experiment hba --output-dir results/hba_comparison
```

**Expected results:**

| Workers | HBA Time (ms) | Flat Time (ms) | Speedup | Messages Reduced |
|:---:|:---:|:---:|:---:|:---:|
| 64 | 28.31 | 124.82 | 4.41× | 7.52× |
| 256 | 78.42 | 1,254.63 | 16.00× | 14.72× |
| 1024 | 278.45 | 19,284.72 | **69.24×** | **29.87×** |

### Experiment 3: Byzantine Resilience

**Objective:** Evaluate robustness under four attack types at 25% and 33% Byzantine fraction.

```bash
python -m hydra.experiments.runner --experiment byzantine --output-dir results/byzantine
```

**Expected results (*f* = 25%, accuracy):**

| Attack | Mean | Krum | Bulyan | **HBA (Ours)** | Δ vs Bulyan |
|:---|:---:|:---:|:---:|:---:|:---:|
| Sign Flip | 12.4% | 71.8% | 82.5% | **85.2%** | +2.7 pp |
| Gaussian | 8.7% | 74.2% | 84.8% | **87.3%** | +2.5 pp |
| Little-is-Enough | 24.5% | 58.7% | 72.4% | **76.8%** | +4.4 pp |
| EMPIRE | 15.8% | 52.6% | 68.7% | **73.4%** | +4.7 pp |

### Experiment 4: Communication Analysis

**Objective:** Profile compression effectiveness and communication overhead.

```bash
python -m hydra.experiments.runner --experiment communication --output-dir results/communication
```

**Expected results (gradient compression):**

| Method | Ratio | L₂ Error | Accuracy | Bandwidth Saved |
|:---|:---:|:---:|:---:|:---:|
| None | 1× | 0.0000 | 94.2% | — |
| Top-K 1% | 50× | 0.0872 | 93.2% | 69.6% |
| Top-K 1% + EF | 50× | 0.0315 | 93.9% | 69.6% |
| QSGD-256 | 4× | 0.0087 | 94.1% | — |

### Experiment 5: Asynchronous Bounded Staleness

**Objective:** Evaluate ABS with varying staleness bounds τ.

```bash
# Included in the full experiment suite
python -m hydra.experiments.runner --experiment all --output-dir results/
```

**Expected results:**

| Staleness (τ) | Speedup | Accuracy | Gradient Utilization |
|:---:|:---:|:---:|:---:|
| 0 (sync) | 1.00× | 94.2% | 100.0% |
| 1 | 1.13× | 94.0% | 98.4% |
| 3 | 1.39× | 93.4% | 94.2% |
| Adaptive [1,5] | 1.42× | 93.6% | 95.1% |

### Experiment 6: End-to-End Performance

**Objective:** Full GNN training on Ethereum/Bitcoin under Byzantine attack.

**Configuration:** 64 workers (8 nodes × 8 GPUs), 25% Byzantine (Little-is-Enough), HYDRA-GNN (3 layers, 256 hidden, 8 heads).

**Expected results (F1-score, %):**

| Dataset | GCN | GAT | Bulyan | **HYDRA** | Δ vs Bulyan |
|:---|:---:|:---:|:---:|:---:|:---:|
| Ethereum | 79.18 | 81.09 | 84.84 | **87.94** | +3.10 pp |
| Bitcoin | 76.02 | 77.81 | 82.06 | **84.84** | +2.78 pp |

### Running All Experiments

```bash
# Run the complete TPDS experiment suite (~40 hours on recommended hardware)
python -m hydra.experiments.runner --experiment all \
    --output-dir experiment_results \
    --seed 42

# Generated outputs:
#   experiment_results/
#   ├── all_results.json          # Master results file
#   ├── latex_tables.tex          # Publication-ready LaTeX tables
#   ├── experiment.log            # Full execution log
#   ├── strong_scaling/           # Per-experiment results
#   ├── weak_scaling/
#   ├── hba_comparison/
#   ├── byzantine/
#   └── communication/
```

---

## Hardware Requirements

### Minimum (for validation)

| Component | Specification |
|:---|:---|
| GPUs | 2 nodes × 4 GPUs (8 total), ≥ 32 GB memory each |
| Network | 100 Gbps interconnect |
| CPU | Multi-core (≥ 16 cores per node) |
| RAM | 256 GB per node |

### Recommended (for full reproduction)

| Component | Specification |
|:---|:---|
| GPUs | 8 nodes × 8 NVIDIA A100 80 GB (64 total) |
| Network | InfiniBand HDR 200 Gbps (inter-node), NVLink 3.0 (intra-node) |
| CPU | AMD EPYC 7763 64-Core per node |
| RAM | 512 GB DDR4 per node |
| Storage | NVMe SSD RAID |

### Software Stack

| Component | Version |
|:---|:---|
| OS | Ubuntu 22.04 LTS |
| Python | 3.10.12 |
| PyTorch | 2.1.0 |
| CUDA | 12.1 |
| NCCL | 2.18.3 |
| PyTorch Geometric | 2.4.0 |

### Estimated Runtimes

| Experiment | Duration |
|:---|:---|
| Strong/Weak Scaling | ~4 hours |
| HBA Comparison | ~2 hours |
| Byzantine Evaluation | ~8 hours |
| Communication Analysis | ~1 hour |
| End-to-End Training | ~24 hours |
| **Total** | **~40 hours** |

---

## Configuration

HYDRA uses hierarchical dataclass-based configuration. All parameters can be set programmatically, via YAML, or from environment variables.

### Key Parameters

| Parameter | Default | Description |
|:---|:---:|:---|
| `world_size` | 1 | Total number of workers |
| `use_hierarchy` | `True` | Enable HBA (vs flat aggregation) |
| `cluster_size` | `None` | Cluster size (auto: ⌈√*n*⌉) |
| `aggregation_strategy` | `hba` | Aggregation: `mean`, `krum`, `bulyan`, `hba` |
| `local_strategy` | `bulyan` | Intra-cluster robust aggregator |
| `global_strategy` | `bulyan` | Inter-cluster robust aggregator |
| `use_trust_scoring` | `True` | Enable EMA trust scoring |
| `trust_decay` | 0.1 | Trust EMA decay rate (β) |
| `trust_threshold` | 0.3 | Minimum trust score for acceptance |
| `k_ratio` | 0.01 | Top-K sparsification ratio (1% = 50× compression) |
| `use_error_feedback` | `True` | Enable error feedback for compression |
| `use_async` | `False` | Enable Asynchronous Bounded Staleness |
| `max_staleness` | 3 | Maximum staleness bound (τ) |

### Environment Variable Override

```bash
export WORLD_SIZE=64
export RANK=0
export LOCAL_RANK=0
export MASTER_ADDR=10.0.0.1
export MASTER_PORT=29500
```

```python
from hydra.core.config import DistributedConfig
config = DistributedConfig.from_env()
```

---

## Primary Contributions

### 1. Hierarchical Byzantine Aggregation (HBA)

The first Byzantine-resilient gradient aggregation achieving *O*(*n*√*n*) message complexity with formal guarantees:

- **Theorem 1 (Safety):** HBA output satisfies *f*-Byzantine resilience (Definition 2) with product constant κ₁κ₂.
- **Theorem 2 (Liveness):** HBA terminates in *O*(Δ · √*n*) time under partial synchrony.
- **Theorem 3 (Complexity):** *O*(*n*√*n*) per-round messages — Θ(√*n*) improvement over *O*(*n*²).

### 2. Asynchronous Bounded Staleness with Byzantine Filtering

- **Theorem 4:** Convergence rate decomposes into optimization (*O*(1/√*T*)), staleness (*O*(τ²σ²/*T*)), and Byzantine (*O*(*f*Δ²_H / (*n*−*f*)*T*)) terms. No asymptotic penalty for τ ≤ *O*(*T*^{1/4}).

### 3. Adaptive Error-Feedback Compression

- **Theorem 5:** Top-K with error feedback adds a (1 − *k*/*d*)*G*² / *T* term dominated by the optimization term, matching uncompressed SGD asymptotically.

### 4. Comprehensive Evaluation

- 69.24× aggregation speedup at 1024 workers
- 85.2% accuracy under 25% Byzantine faults
- 50× compression with 0.3 pp accuracy loss (with error feedback)
- All *p* < 0.01, Cohen's *d* > 1.0

---

## Formal Guarantees

The following theoretical results are proved in Section V of the paper:

| Theorem | Statement | Requirement |
|:---:|:---|:---:|
| 1 | HBA Safety: ‖ĝ_final − ḡ_H‖ ≤ κ₁κ₂ · max‖gᵢ − gⱼ‖ | R1 |
| 2 | HBA Liveness: terminates in *O*(Δ√*n*) | R1 |
| 3 | HBA Complexity: *O*(*n*√*n*) messages per round | R2 |
| 4 | ABS Convergence: *O*(1/√*T*) + *O*(τ²σ²/*T*) + *O*(*f*Δ²/*nT*) | R3, R4 |
| 5 | Compression: adds *O*((1−*k*/*d*)*G*²/*T*), dominated by optimization | R3 |


---

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.