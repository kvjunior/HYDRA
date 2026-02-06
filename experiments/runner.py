"""
HYDRA Experiment Runner
=======================

Unified experiment runner for all TPDS experiments.

Provides:
1. Centralized experiment execution
2. Result aggregation and reporting
3. LaTeX table generation
4. Visualization
"""

import os
import sys
import json
import logging
import argparse
from typing import Dict, List, Optional, Any
from datetime import datetime
from dataclasses import asdict

from hydra.experiments.scalability import (
    StrongScalingExperiment,
    WeakScalingExperiment,
    HBAComparisonExperiment,
)
from hydra.experiments.byzantine_eval import ByzantineResilienceExperiment
from hydra.experiments.communication import CommunicationAnalysisExperiment

logger = logging.getLogger(__name__)


class ExperimentRunner:
    """
    Unified experiment runner for HYDRA TPDS submission.
    
    Runs all experiments and generates results for paper.
    """
    
    def __init__(
        self,
        output_dir: str = "experiment_results",
        seed: int = 42
    ):
        """
        Args:
            output_dir: Directory for all experiment results
            seed: Random seed for reproducibility
        """
        self.output_dir = output_dir
        self.seed = seed
        
        os.makedirs(output_dir, exist_ok=True)
        
        # Setup logging
        log_path = os.path.join(output_dir, "experiment.log")
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_path),
                logging.StreamHandler(),
            ]
        )
    
    def run_all_experiments(self) -> Dict[str, Any]:
        """
        Run all TPDS experiments.
        
        Returns:
            Dictionary containing all results
        """
        logger.info("=" * 70)
        logger.info("HYDRA TPDS Experiment Suite")
        logger.info("=" * 70)
        logger.info(f"Output directory: {self.output_dir}")
        logger.info(f"Seed: {self.seed}")
        
        start_time = datetime.now()
        results = {'metadata': {
            'start_time': start_time.isoformat(),
            'seed': self.seed,
        }}
        
        # 1. Strong Scaling
        logger.info("\n" + "=" * 60)
        logger.info("EXPERIMENT 1: Strong Scaling")
        logger.info("=" * 60)
        
        strong_exp = StrongScalingExperiment(
            total_samples=10000,
            gradient_dim=1000000,
            num_iterations=100,
        )
        strong_results = strong_exp.run_experiment(
            output_dir=os.path.join(self.output_dir, "strong_scaling")
        )
        results['strong_scaling'] = [r.to_dict() for r in strong_results]
        
        # 2. Weak Scaling
        logger.info("\n" + "=" * 60)
        logger.info("EXPERIMENT 2: Weak Scaling")
        logger.info("=" * 60)
        
        weak_exp = WeakScalingExperiment(
            samples_per_worker=1000,
            gradient_dim=1000000,
            num_iterations=100,
        )
        weak_results = weak_exp.run_experiment(
            output_dir=os.path.join(self.output_dir, "weak_scaling")
        )
        results['weak_scaling'] = [r.to_dict() for r in weak_results]
        
        # 3. HBA vs Flat
        logger.info("\n" + "=" * 60)
        logger.info("EXPERIMENT 3: HBA vs Flat Aggregation")
        logger.info("=" * 60)
        
        hba_exp = HBAComparisonExperiment(
            gradient_dim=1000000,
            num_iterations=50,
        )
        hba_results = hba_exp.run_comparison(
            output_dir=os.path.join(self.output_dir, "hba_comparison")
        )
        results['hba_comparison'] = hba_results
        
        # 4. Byzantine Resilience
        logger.info("\n" + "=" * 60)
        logger.info("EXPERIMENT 4: Byzantine Resilience")
        logger.info("=" * 60)
        
        byz_exp = ByzantineResilienceExperiment(
            num_workers=20,
            gradient_dim=10000,
            num_iterations=100,
        )
        byz_results = byz_exp.run_full_evaluation(
            output_dir=os.path.join(self.output_dir, "byzantine")
        )
        results['byzantine'] = {
            k: [r.to_dict() for r in v]
            for k, v in byz_results.items()
        }
        
        # 5. Communication Analysis
        logger.info("\n" + "=" * 60)
        logger.info("EXPERIMENT 5: Communication Analysis")
        logger.info("=" * 60)
        
        comm_exp = CommunicationAnalysisExperiment(
            base_tensor_size=1000000,
            num_trials=10,
        )
        comm_results = comm_exp.run_full_analysis(
            output_dir=os.path.join(self.output_dir, "communication")
        )
        results['communication'] = comm_results
        
        # Finalize
        end_time = datetime.now()
        results['metadata']['end_time'] = end_time.isoformat()
        results['metadata']['duration_seconds'] = (end_time - start_time).total_seconds()
        
        # Save master results file
        master_path = os.path.join(self.output_dir, "all_results.json")
        with open(master_path, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        logger.info(f"\nAll results saved to {master_path}")
        
        # Generate tables
        self.generate_latex_tables(results)
        
        return results
    
    def generate_latex_tables(self, results: Dict[str, Any]) -> str:
        """
        Generate LaTeX tables for TPDS paper.
        """
        tables = []
        
        # Table 1: Strong Scaling
        tables.append("% Table 1: Strong Scaling Results")
        tables.append("\\begin{table}[t]")
        tables.append("\\centering")
        tables.append("\\caption{Strong Scaling Performance. Fixed problem size with increasing workers.}")
        tables.append("\\label{tab:strong_scaling}")
        tables.append("\\begin{tabular}{|r|r|r|r|r|}")
        tables.append("\\hline")
        tables.append("\\textbf{Workers} & \\textbf{Time (ms)} & \\textbf{Speedup} & \\textbf{Efficiency} & \\textbf{Throughput} \\\\")
        tables.append("\\hline")
        
        for r in results.get('strong_scaling', []):
            tables.append(
                f"{r['num_workers']} & {r['total_time_ms']:.1f} & "
                f"{r['speedup']:.2f}$\\times$ & {r['efficiency']*100:.1f}\\% & "
                f"{r['throughput_samples_per_sec']:.0f} \\\\"
            )
        
        tables.append("\\hline")
        tables.append("\\end{tabular}")
        tables.append("\\end{table}")
        tables.append("")
        
        # Table 2: Weak Scaling
        tables.append("% Table 2: Weak Scaling Results")
        tables.append("\\begin{table}[t]")
        tables.append("\\centering")
        tables.append("\\caption{Weak Scaling Performance. Fixed per-worker problem size.}")
        tables.append("\\label{tab:weak_scaling}")
        tables.append("\\begin{tabular}{|r|r|r|r|}")
        tables.append("\\hline")
        tables.append("\\textbf{Workers} & \\textbf{Time (ms)} & \\textbf{Efficiency} & \\textbf{Comm. Fraction} \\\\")
        tables.append("\\hline")
        
        for r in results.get('weak_scaling', []):
            comm_frac = r['communication_time_ms'] / r['total_time_ms'] if r['total_time_ms'] > 0 else 0
            tables.append(
                f"{r['num_workers']} & {r['total_time_ms']:.1f} & "
                f"{r['efficiency']*100:.1f}\\% & {comm_frac*100:.1f}\\% \\\\"
            )
        
        tables.append("\\hline")
        tables.append("\\end{tabular}")
        tables.append("\\end{table}")
        tables.append("")
        
        # Table 3: HBA vs Flat
        hba_results = results.get('hba_comparison', {})
        if hba_results:
            tables.append("% Table 3: HBA vs Flat Aggregation")
            tables.append("\\begin{table}[t]")
            tables.append("\\centering")
            tables.append("\\caption{Hierarchical vs Flat Aggregation Comparison.}")
            tables.append("\\label{tab:hba_comparison}")
            tables.append("\\begin{tabular}{|r|r|r|r|}")
            tables.append("\\hline")
            tables.append("\\textbf{Workers} & \\textbf{HBA (ms)} & \\textbf{Flat (ms)} & \\textbf{Speedup} \\\\")
            tables.append("\\hline")
            
            hba_list = hba_results.get('hba', [])
            flat_list = hba_results.get('flat', [])
            
            for hba, flat in zip(hba_list, flat_list):
                tables.append(
                    f"{hba['num_workers']} & {hba['time_ms']:.2f} & "
                    f"{flat['time_ms']:.2f} & {hba['speedup_vs_flat']:.2f}$\\times$ \\\\"
                )
            
            tables.append("\\hline")
            tables.append("\\end{tabular}")
            tables.append("\\end{table}")
            tables.append("")
        
        # Table 4: Byzantine Resilience
        tables.append("% Table 4: Byzantine Resilience (f=25%)")
        tables.append("\\begin{table}[t]")
        tables.append("\\centering")
        tables.append("\\caption{Byzantine Resilience at 25\\% Byzantine Workers.}")
        tables.append("\\label{tab:byzantine}")
        tables.append("\\begin{tabular}{|l|l|r|r|}")
        tables.append("\\hline")
        tables.append("\\textbf{Attack} & \\textbf{Aggregator} & \\textbf{Accuracy} & \\textbf{Conv. Iter} \\\\")
        tables.append("\\hline")
        
        byz_results = results.get('byzantine', {}).get('attack_sweep', [])
        for r in byz_results[:12]:  # Limit rows
            tables.append(
                f"{r['attack_type']} & {r['aggregator']} & "
                f"{r['accuracy']*100:.1f}\\% & {r['convergence_iterations']} \\\\"
            )
        
        tables.append("\\hline")
        tables.append("\\end{tabular}")
        tables.append("\\end{table}")
        
        # Save tables
        latex_content = "\n".join(tables)
        tables_path = os.path.join(self.output_dir, "latex_tables.tex")
        with open(tables_path, 'w') as f:
            f.write(latex_content)
        
        logger.info(f"LaTeX tables saved to {tables_path}")
        
        return latex_content


def run_all_experiments(output_dir: str = "experiment_results") -> Dict[str, Any]:
    """
    Convenience function to run all experiments.
    
    Args:
        output_dir: Output directory
    
    Returns:
        All experiment results
    """
    runner = ExperimentRunner(output_dir=output_dir)
    return runner.run_all_experiments()


def main():
    """Main entry point for experiment runner."""
    parser = argparse.ArgumentParser(
        description='HYDRA TPDS Experiment Runner'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='experiment_results',
        help='Output directory for results'
    )
    parser.add_argument(
        '--experiment',
        type=str,
        default='all',
        choices=['all', 'strong', 'weak', 'hba', 'byzantine', 'communication'],
        help='Experiment to run'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed'
    )
    
    args = parser.parse_args()
    
    runner = ExperimentRunner(output_dir=args.output_dir, seed=args.seed)
    
    if args.experiment == 'all':
        results = runner.run_all_experiments()
    else:
        # Run specific experiment
        output_subdir = os.path.join(args.output_dir, args.experiment)
        os.makedirs(output_subdir, exist_ok=True)
        
        if args.experiment == 'strong':
            exp = StrongScalingExperiment()
            results = exp.run_experiment(output_dir=output_subdir)
        elif args.experiment == 'weak':
            exp = WeakScalingExperiment()
            results = exp.run_experiment(output_dir=output_subdir)
        elif args.experiment == 'hba':
            exp = HBAComparisonExperiment()
            results = exp.run_comparison(output_dir=output_subdir)
        elif args.experiment == 'byzantine':
            exp = ByzantineResilienceExperiment()
            results = exp.run_full_evaluation(output_dir=output_subdir)
        elif args.experiment == 'communication':
            exp = CommunicationAnalysisExperiment()
            results = exp.run_full_analysis(output_dir=output_subdir)
    
    print("\n" + "=" * 70)
    print("Experiments completed successfully!")
    print(f"Results saved to: {args.output_dir}")
    print("=" * 70)


if __name__ == "__main__":
    main()
