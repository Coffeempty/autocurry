"""Main training script for the AutoCurriculum baseline solver."""
import os
import argparse
import tempfile
from typing import Dict, List
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from stable_baselines3.common.callbacks import EvalCallback, StopTrainingOnRewardThreshold

from autocurriculum.solver import Solver, SolverConfig
from autocurriculum.curriculum import FixedCurriculum
from autocurriculum.evaluation import Evaluator, plot_success_rates, plot_difficulty_vs_performance, create_capability_heatmap, save_results_json
from autocurriculum.config import set_seeds


def main():
    parser = argparse.ArgumentParser(description='Train baseline solver on fixed curriculum')
    parser.add_argument('--total-timesteps', type=int, default=1_000_000, help='Total timesteps for training')
    parser.add_argument('--eval-freq', type=int, default=50_000, help='Evaluation frequency')
    parser.add_argument('--save-freq', type=int, default=100_000, help='Model save frequency')
    parser.add_argument('--wandb', action='store_true', help='Log to wandb')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--device', type=str, default='auto', help='Device to use (auto, cuda, cpu)')
    parser.add_argument('--output-dir', type=str, default='results', help='Output directory')
    parser.add_argument('--sampling-strategy', type=str, default='uniform',
                       choices=['uniform', 'difficulty_weighted', 'progressive'],
                       help='Task sampling strategy during training')
    parser.add_argument('--timesteps-per-task', type=int, default=20_000,
                       help='Timesteps to train on each task before switching')
    
    args = parser.parse_args()
    
    # Setup
    set_seeds(args.seed)
    
    # Create output directories
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, 'checkpoints'), exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, 'visualizations'), exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, 'logs'), exist_ok=True)
    
    # Initialize wandb if requested
    if args.wandb:
        import wandb
        wandb.init(
            project="autocurriculum-baseline",
            config={
                "total_timesteps": args.total_timesteps,
                "eval_freq": args.eval_freq,
                "save_freq": args.save_freq,
                "sampling_strategy": args.sampling_strategy,
                "timesteps_per_task": args.timesteps_per_task,
                "seed": args.seed
            }
        )
    
    # Load curriculum
    print("Loading fixed curriculum...")
    curriculum = FixedCurriculum()
    train_tasks = curriculum.get_training_set()
    test_tasks = curriculum.get_test_set()
    
    print(f"Curriculum loaded: {len(train_tasks)} training tasks, {len(test_tasks)} test tasks")
    print(f"Curriculum statistics: {curriculum.get_curriculum_stats()}")
    
    # Visualize curriculum
    print("Generating curriculum visualizations...")
    curriculum.visualize_curriculum(os.path.join(args.output_dir, 'visualizations', 'curriculum'))
    
    # Initialize solver
    print("Initializing solver...")
    config = SolverConfig(
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        vf_coef=0.5,
        max_grad_norm=0.5,
        device=args.device,
        seed=args.seed
    )
    
    # Initialize with the first training task to set up the model
    env = train_tasks[0] if train_tasks else test_tasks[0]  # Fallback to first test task if no training tasks
    solver = Solver(config)
    
    # Training loop with periodic evaluation
    print("Starting training...")
    
    # Train on curriculum
    solver.train_on_curriculum(
        train_tasks,
        timesteps_per_task=args.timesteps_per_task,
        sampling_strategy=args.sampling_strategy
    )
    
    # Final evaluation on training and test sets
    print("Evaluating on training set...")
    train_evaluator = Evaluator(solver)
    train_results = train_evaluator.evaluate_task_set(train_tasks, n_episodes_per_task=20)
    
    print("Evaluating on test set...")
    test_evaluator = Evaluator(solver)
    test_results = test_evaluator.evaluate_task_set(test_tasks, n_episodes_per_task=20)
    
    # Evaluate by difficulty
    print("Evaluating by difficulty...")
    difficulty_tasks = {
        'easy': curriculum.get_by_difficulty('easy'),
        'medium': curriculum.get_by_difficulty('medium'),
        'hard': curriculum.get_by_difficulty('hard'),
        'very_hard': curriculum.get_by_difficulty('very_hard')
    }
    
    difficulty_results = test_evaluator.evaluate_by_difficulty(difficulty_tasks)
    
    # Calculate generalization gap
    generalization_gap = train_results['avg_success_rate'] - test_results['avg_success_rate']
    
    # Save final model
    final_model_path = os.path.join(args.output_dir, 'checkpoints', 'baseline_final.zip')
    solver.save(final_model_path)
    
    # Generate visualizations
    print("Generating visualizations...")
    
    # Success rates by difficulty
    plot_success_rates(difficulty_results, 
                     os.path.join(args.output_dir, 'visualizations', 'success_rates_by_difficulty.png'))
    
    # Performance vs difficulty
    plot_difficulty_vs_performance(difficulty_results,
                                 os.path.join(args.output_dir, 'visualizations', 'difficulty_vs_performance.png'))
    
    # Capability heatmap
    create_capability_heatmap(solver, test_tasks,
                             os.path.join(args.output_dir, 'visualizations', 'capability_heatmap.png'))
    
    # Save evaluation results
    final_results = {
        'train_results': train_results,
        'test_results': test_results,
        'difficulty_results': difficulty_results,
        'generalization_gap': generalization_gap
    }
    
    save_results_json(final_results, os.path.join(args.output_dir, 'results.json'))
    
    # Generate evaluation report
    test_evaluator.generate_report(
        difficulty_results,
        os.path.join(args.output_dir, 'evaluation_report.md')
    )
    
    # Print summary
    print("\n" + "="*50)
    print("TRAINING COMPLETED")
    print("="*50)
    print(f"Final Results:")
    print(f"  - Training Success Rate: {train_results['avg_success_rate']:.3f}")
    print(f"  - Test Success Rate: {test_results['avg_success_rate']:.3f}")
    print(f"  - Generalization Gap: {generalization_gap:.3f}")
    print(f"  - Model saved to: {final_model_path}")
    
    if 'easy' in difficulty_results:
        print(f"  - Easy tasks success rate: {difficulty_results['easy']['avg_success_rate']:.3f}")
    if 'medium' in difficulty_results:
        print(f"  - Medium tasks success rate: {difficulty_results['medium']['avg_success_rate']:.3f}")
    if 'hard' in difficulty_results:
        print(f"  - Hard tasks success rate: {difficulty_results['hard']['avg_success_rate']:.3f}")
    if 'very_hard' in difficulty_results:
        print(f"  - Very Hard tasks success rate: {difficulty_results['very_hard']['avg_success_rate']:.3f}")
    
    print(f"  - Results saved to: {args.output_dir}")
    
    # Close wandb if initialized
    if args.wandb:
        wandb.finish()


if __name__ == '__main__':
    main()