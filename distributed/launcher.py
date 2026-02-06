"""
HYDRA Distributed Launcher
==========================

Real multi-process distributed training launcher using torch.distributed.

Supports:
- Single-node multi-GPU training
- Multi-node distributed training
- Fault-tolerant process management
- Automatic GPU assignment
"""

import os
import sys
import socket
import signal
import logging
import traceback
from typing import Optional, Callable, Dict, Any, List
from dataclasses import dataclass
from datetime import datetime
import time

import torch
import torch.multiprocessing as mp

from hydra.core.config import DistributedConfig

logger = logging.getLogger(__name__)


def get_free_port() -> int:
    """Find a free port on localhost."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(('', 0))
        s.setsockname()
        return s.getsockname()[1]


def get_local_ip() -> str:
    """Get the local IP address for multi-node communication."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


def setup_distributed_logging(rank: int, log_dir: str = "logs") -> None:
    """Setup logging for distributed workers."""
    os.makedirs(log_dir, exist_ok=True)
    
    # Create handler for this rank
    log_file = os.path.join(log_dir, f"worker_{rank}.log")
    
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format=f'[Rank {rank}] %(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler() if rank == 0 else logging.NullHandler(),
        ]
    )


class DistributedLauncher:
    """
    Launcher for distributed training processes.
    
    Handles:
    - Process spawning via torch.multiprocessing
    - Environment variable setup
    - GPU assignment
    - Graceful shutdown and error handling
    
    Example:
        >>> config = DistributedConfig(world_size=4)
        >>> launcher = DistributedLauncher(config)
        >>> launcher.launch(train_function)
    """
    
    def __init__(self, config: DistributedConfig):
        """
        Initialize the launcher.
        
        Args:
            config: Distributed configuration
        """
        self.config = config
        self.processes: List[mp.Process] = []
        self._shutdown_requested = False
        
        # Setup signal handlers
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
    
    def _signal_handler(self, signum, frame):
        """Handle shutdown signals."""
        logger.info(f"Received signal {signum}, initiating shutdown...")
        self._shutdown_requested = True
        self.shutdown()
    
    def launch(
        self,
        worker_fn: Callable,
        args: tuple = (),
        kwargs: Optional[Dict[str, Any]] = None
    ) -> None:
        """
        Launch distributed training.
        
        Args:
            worker_fn: Function to run on each worker. 
                       Signature: worker_fn(rank, config, *args, **kwargs)
            args: Additional positional arguments for worker_fn
            kwargs: Additional keyword arguments for worker_fn
        """
        kwargs = kwargs or {}
        
        if self.config.world_size == 1:
            # Single process mode
            logger.info("Running in single-process mode")
            self._run_worker(0, worker_fn, args, kwargs)
            return
        
        # Multi-process mode
        logger.info(f"Launching {self.config.world_size} distributed workers")
        
        # Set master address and port
        if self.config.master_addr == "localhost":
            os.environ['MASTER_ADDR'] = 'localhost'
        else:
            os.environ['MASTER_ADDR'] = self.config.master_addr
        
        if self.config.master_port == 0:
            self.config.master_port = get_free_port()
        os.environ['MASTER_PORT'] = str(self.config.master_port)
        
        logger.info(
            f"Master: {os.environ['MASTER_ADDR']}:{os.environ['MASTER_PORT']}"
        )
        
        # Spawn processes
        mp.set_start_method('spawn', force=True)
        
        for rank in range(self.config.world_size):
            p = mp.Process(
                target=self._run_worker,
                args=(rank, worker_fn, args, kwargs)
            )
            p.start()
            self.processes.append(p)
            logger.info(f"Started worker {rank} (PID: {p.pid})")
        
        # Wait for all processes
        self._wait_for_processes()
    
    def _run_worker(
        self,
        rank: int,
        worker_fn: Callable,
        args: tuple,
        kwargs: Dict[str, Any]
    ) -> None:
        """Run worker function in a process."""
        try:
            # Create rank-specific config
            config = DistributedConfig(
                world_size=self.config.world_size,
                rank=rank,
                local_rank=rank % self.config.gpus_per_node,
                num_nodes=self.config.num_nodes,
                node_rank=rank // self.config.gpus_per_node,
                gpus_per_node=self.config.gpus_per_node,
                master_addr=self.config.master_addr,
                master_port=self.config.master_port,
                backend=self.config.backend,
                timeout_minutes=self.config.timeout_minutes,
                use_hierarchy=self.config.use_hierarchy,
                cluster_size=self.config.cluster_size,
            )
            
            # Setup environment
            for key, value in config.to_env().items():
                os.environ[key] = value
            
            # Setup logging
            setup_distributed_logging(rank)
            
            # Initialize distributed
            if config.world_size > 1:
                self._init_distributed(config)
            
            # Set device
            if torch.cuda.is_available():
                torch.cuda.set_device(config.local_rank)
            
            logger.info(
                f"Worker {rank} initialized on device "
                f"cuda:{config.local_rank if torch.cuda.is_available() else 'cpu'}"
            )
            
            # Run worker function
            worker_fn(rank, config, *args, **kwargs)
            
            # Cleanup
            if config.world_size > 1:
                self._cleanup_distributed()
                
        except Exception as e:
            logger.error(f"Worker {rank} failed: {e}")
            logger.error(traceback.format_exc())
            raise
    
    def _init_distributed(self, config: DistributedConfig) -> None:
        """Initialize torch.distributed process group."""
        import torch.distributed as dist
        
        logger.info(
            f"Initializing process group: rank={config.rank}, "
            f"world_size={config.world_size}, backend={config.backend}"
        )
        
        dist.init_process_group(
            backend=config.backend,
            init_method=config.init_method,
            world_size=config.world_size,
            rank=config.rank,
            timeout=torch.distributed.timedelta(minutes=config.timeout_minutes)
        )
        
        logger.info("Process group initialized successfully")
    
    def _cleanup_distributed(self) -> None:
        """Cleanup distributed process group."""
        import torch.distributed as dist
        
        if dist.is_initialized():
            dist.destroy_process_group()
            logger.info("Process group destroyed")
    
    def _wait_for_processes(self) -> None:
        """Wait for all worker processes to complete."""
        failed = []
        
        for i, p in enumerate(self.processes):
            p.join()
            if p.exitcode != 0:
                failed.append((i, p.exitcode))
        
        if failed:
            logger.error(f"Workers failed: {failed}")
            raise RuntimeError(f"Distributed training failed: {failed}")
        
        logger.info("All workers completed successfully")
    
    def shutdown(self) -> None:
        """Shutdown all worker processes."""
        logger.info("Shutting down distributed workers...")
        
        for p in self.processes:
            if p.is_alive():
                p.terminate()
        
        for p in self.processes:
            p.join(timeout=5)
            if p.is_alive():
                p.kill()
        
        self.processes.clear()
        logger.info("All workers terminated")


class TorchrunLauncher:
    """
    Alternative launcher using torchrun for elastic training.
    
    Supports:
    - Elastic scaling
    - Automatic fault recovery
    - Integration with Slurm/PBS
    """
    
    def __init__(self, config: DistributedConfig):
        self.config = config
    
    def get_launch_command(
        self,
        script_path: str,
        args: List[str] = None
    ) -> List[str]:
        """
        Generate torchrun launch command.
        
        Args:
            script_path: Path to training script
            args: Additional script arguments
        
        Returns:
            Command as list of strings
        """
        args = args or []
        
        cmd = [
            "torchrun",
            f"--nproc_per_node={self.config.gpus_per_node}",
            f"--nnodes={self.config.num_nodes}",
            f"--node_rank={self.config.node_rank}",
            f"--master_addr={self.config.master_addr}",
            f"--master_port={self.config.master_port}",
        ]
        
        if self.config.num_nodes > 1:
            cmd.extend([
                "--rdzv_backend=c10d",
                f"--rdzv_endpoint={self.config.master_addr}:{self.config.master_port}",
            ])
        
        cmd.append(script_path)
        cmd.extend(args)
        
        return cmd
    
    def launch(self, script_path: str, args: List[str] = None) -> int:
        """
        Launch training using torchrun.
        
        Returns:
            Exit code from torchrun
        """
        import subprocess
        
        cmd = self.get_launch_command(script_path, args)
        logger.info(f"Launching: {' '.join(cmd)}")
        
        result = subprocess.run(cmd)
        return result.returncode


def check_distributed_availability() -> Dict[str, Any]:
    """Check availability of distributed backends and hardware."""
    import torch.distributed as dist
    
    info = {
        'torch_version': torch.__version__,
        'cuda_available': torch.cuda.is_available(),
        'cuda_device_count': torch.cuda.device_count() if torch.cuda.is_available() else 0,
        'nccl_available': dist.is_nccl_available(),
        'gloo_available': dist.is_gloo_available(),
        'mpi_available': dist.is_mpi_available(),
    }
    
    if info['cuda_available']:
        info['cuda_devices'] = [
            {
                'index': i,
                'name': torch.cuda.get_device_name(i),
                'memory_gb': torch.cuda.get_device_properties(i).total_memory / 1e9,
            }
            for i in range(info['cuda_device_count'])
        ]
    
    return info


if __name__ == "__main__":
    # Test the launcher
    def test_worker(rank: int, config: DistributedConfig):
        """Simple test worker."""
        import torch.distributed as dist
        
        logger.info(f"Worker {rank} running on device {config.local_rank}")
        
        if config.world_size > 1:
            # Test all-reduce
            tensor = torch.ones(10) * (rank + 1)
            if torch.cuda.is_available():
                tensor = tensor.cuda()
            
            dist.all_reduce(tensor)
            logger.info(f"Worker {rank} all-reduce result: {tensor[:3].tolist()}")
        
        logger.info(f"Worker {rank} completed")
    
    # Print availability
    print("Distributed Backend Availability:")
    for key, value in check_distributed_availability().items():
        print(f"  {key}: {value}")
    
    # Launch test
    config = DistributedConfig(
        world_size=2,
        gpus_per_node=2,
        backend='gloo',  # Use gloo for CPU testing
        master_port=get_free_port(),
    )
    
    launcher = DistributedLauncher(config)
    launcher.launch(test_worker)
