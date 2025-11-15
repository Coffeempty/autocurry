"""Comprehensive evaluation framework for the AutoCurriculum baseline solver."""
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from dataclasses import dataclass
from typing import Dict, List, Optional, Union
import wandb
from autocurriculum.solver import Solver, EpisodeMetrics
from autocurriculum.tasks import ParametricTask
from autocurriculum.curriculum import FixedCurriculum


@dataclass
class TaskEvaluationResult:
    """Result of evaluating a solver on a single task."""
    task: ParametricTask
    success_rate: float
    avg_reward: float
    avg_episode_length: float
    success_episodes: List[int]
    episode_rewards: Optional[List[float]] = None
    episode_lengths: Optional[List[float]] = None
    trajectories: Optional[List] = None  # Optional: save trajectories


class Evaluator:
    """Evaluator for solvers on tasks and task sets."""
    
    def __init__(self, solver: Solver):
        """Initialize evaluator with a solver."""
        self.solver = solver
    
    def evaluate_single_task(self, 
                            task: ParametricTask, 
                            n_episodes: int = 50) -> TaskEvaluationResult:
        """Evaluate on one task."""
        if self.solver.model is None:
            raise ValueError("Solver model is not trained. Cannot evaluate.")
        
        # Use the solver's evaluate method
        results = self.solver.evaluate_on_task(task, n_episodes)
        
        return TaskEvaluationResult(
            task=task,
            success_rate=results['success_rate'],
            avg_reward=results['avg_reward'],
            avg_episode_length=results['avg_episode_length'],
            success_episodes=results['success_rate'] * n_episodes,  # This needs to be corrected
            episode_rewards=results.get('episode_rewards'),
            episode_lengths=results.get('episode_lengths')
        )
    
    def evaluate_task_set(self, 
                         tasks: List[ParametricTask], 
                         n_episodes_per_task: int = 20) -> Dict:
        """Evaluate on multiple tasks, return aggregated metrics."""
        results = {
            'task_results': [],
            'avg_success_rate': 0.0,
            'avg_reward': 0.0,
            'avg_episode_length': 0.0,
            'std_success_rate': 0.0,
            'std_reward': 0.0,
            'std_episode_length': 0.0
        }
        
        success_rates = []
        avg_rewards = []
        avg_lengths = []
        
        for task in tasks:
            task_result = self.evaluate_single_task(task, n_episodes_per_task)
            results['task_results'].append(task_result)
            
            success_rates.append(task_result.success_rate)
            avg_rewards.append(task_result.avg_reward)
            avg_lengths.append(task_result.avg_episode_length)
        
        if success_rates:  # Check if list is not empty
            results['avg_success_rate'] = np.mean(success_rates)
            results['avg_reward'] = np.mean(avg_rewards)
            results['avg_episode_length'] = np.mean(avg_lengths)
            
            results['std_success_rate'] = np.std(success_rates)
            results['std_reward'] = np.std(avg_rewards)
            results['std_episode_length'] = np.std(avg_lengths)
        
        return results
    
    def evaluate_by_difficulty(self, 
                              tasks_by_difficulty: Dict[str, List[ParametricTask]]) -> Dict:
        """Evaluate grouped by difficulty level."""
        results = {}
        
        for difficulty, tasks in tasks_by_difficulty.items():
            if tasks:  # Only evaluate if there are tasks for this difficulty
                difficulty_results = self.evaluate_task_set(tasks)
                results[difficulty] = difficulty_results
        
        return results
    
    def compare_solvers(self, 
                       solvers: List[Solver], 
                       tasks: List[ParametricTask]) -> pd.DataFrame:
        """Compare multiple solvers on same tasks."""
        comparison_data = []
        
        for i, solver in enumerate(solvers):
            evaluator = Evaluator(solver)
            results = evaluator.evaluate_task_set(tasks)
            
            comparison_data.append({
                'solver_id': i,
                'avg_success_rate': results['avg_success_rate'],
                'avg_reward': results['avg_reward'],
                'avg_episode_length': results['avg_episode_length'],
                'std_success_rate': results['std_success_rate'],
                'std_reward': results['std_reward'],
                'std_episode_length': results['std_episode_length']
            })
        
        return pd.DataFrame(comparison_data)
    
    def generate_report(self, 
                       results: Dict, 
                       save_path: str):
        """Generate markdown report with plots."""
        with open(save_path, 'w') as f:
            f.write("# AutoCurriculum Baseline Solver Evaluation Report\n\n")
            
            f.write("## Summary Statistics\n")
            if 'avg_success_rate' in results:
                f.write(f"- Average Success Rate: {results['avg_success_rate']:.3f}\n")
                f.write(f"- Average Reward: {results['avg_reward']:.3f}\n")
                f.write(f"- Average Episode Length: {results['avg_episode_length']:.1f}\n")
            
            f.write("\n## Per Difficulty Breakdown\n")
            for difficulty, diff_results in results.items():
                if isinstance(diff_results, dict) and 'avg_success_rate' in diff_results:
                    f.write(f"### {difficulty.title()}\n")
                    f.write(f"- Success Rate: {diff_results['avg_success_rate']:.3f}\n")
                    f.write(f"- Average Reward: {diff_results['avg_reward']:.3f}\n")
                    f.write(f"- Average Episode Length: {diff_results['avg_episode_length']:.1f}\n\n")
        
        print(f"Report saved to {save_path}")


def measure_generalization_gap(train_results: Dict, 
                               test_results: Dict) -> float:
    """Compute gap between train and test performance."""
    train_success = train_results.get('avg_success_rate', 0)
    test_success = test_results.get('avg_success_rate', 0)
    
    return train_success - test_success


def measure_sample_efficiency(training_history: List) -> Dict:
    """Analyze learning speed and sample efficiency."""
    if not training_history:
        return {'slope': 0, 'final_performance': 0}
    
    # For simplicity, we'll measure the slope of improvement
    # In practice, you'd want more sophisticated metrics
    steps = [entry['step'] for entry in training_history if 'step' in entry]
    rewards = [entry.get('reward', 0) for entry in training_history if 'reward' in entry]
    
    if len(rewards) < 2:
        return {'slope': 0, 'final_performance': rewards[0] if rewards else 0}
    
    # Calculate simple linear regression slope
    if len(set(steps)) > 1:  # Make sure we have different step values
        from scipy import stats
        slope, _, _, _, _ = stats.linregress(steps, rewards)
    else:
        slope = 0
    
    return {
        'slope': slope,
        'final_performance': rewards[-1] if rewards else 0,
        'max_performance': max(rewards) if rewards else 0,
        'convergence_rate': None  # Would require more complex analysis
    }


def plot_success_rates(results: Dict, save_path: str):
    """Plot success rates across different conditions."""
    if 'task_results' in results:
        # Single task set results
        success_rates = [tr.success_rate for tr in results['task_results']]
        plt.figure(figsize=(10, 6))
        plt.hist(success_rates, bins=20, edgecolor='black')
        plt.title('Distribution of Success Rates Across Tasks')
        plt.xlabel('Success Rate')
        plt.ylabel('Number of Tasks')
        plt.grid(True, alpha=0.3)
        plt.savefig(save_path)
        plt.close()
    elif all(isinstance(v, dict) and 'avg_success_rate' in v for v in results.values()):
        # Results by difficulty
        difficulties = list(results.keys())
        success_rates = [results[d]['avg_success_rate'] for d in difficulties]
        
        plt.figure(figsize=(10, 6))
        bars = plt.bar(difficulties, success_rates)
        plt.title('Average Success Rates by Difficulty')
        plt.xlabel('Difficulty Level')
        plt.ylabel('Average Success Rate')
        plt.ylim(0, 1)
        
        # Add value labels on bars
        for bar, rate in zip(bars, success_rates):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                    f'{rate:.2f}', ha='center', va='bottom')
        
        plt.grid(True, alpha=0.3)
        plt.savefig(save_path)
        plt.close()


def plot_learning_curves(training_history: List, save_path: str):
    """Plot learning curves from training history."""
    if not training_history:
        return
    
    # Extract metrics over time
    steps = [entry['step'] for entry in training_history if 'step' in entry]
    
    # Plot different metrics if available
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Plot 1: Episode reward
    rewards = [entry.get('episode_reward', 0) for entry in training_history if 'episode_reward' in entry]
    if rewards:
        axes[0, 0].plot(steps[:len(rewards)], rewards)
        axes[0, 0].set_title('Episode Reward Over Time')
        axes[0, 0].set_xlabel('Steps')
        axes[0, 0].set_ylabel('Reward')
        axes[0, 0].grid(True, alpha=0.3)
    
    # Plot 2: Success rate (if available)
    success_rates = [entry.get('success_rate', 0) for entry in training_history if 'success_rate' in entry]
    if success_rates:
        axes[0, 1].plot(steps[:len(success_rates)], success_rates)
        axes[0, 1].set_title('Success Rate Over Time')
        axes[0, 1].set_xlabel('Steps')
        axes[0, 1].set_ylabel('Success Rate')
        axes[0, 1].set_ylim(0, 1)
        axes[0, 1].grid(True, alpha=0.3)
    
    # Plot 3: Episode length
    lengths = [entry.get('episode_length', 0) for entry in training_history if 'episode_length' in entry]
    if lengths:
        axes[1, 0].plot(steps[:len(lengths)], lengths)
        axes[1, 0].set_title('Episode Length Over Time')
        axes[1, 0].set_xlabel('Steps')
        axes[1, 0].set_ylabel('Length')
        axes[1, 0].grid(True, alpha=0.3)
    
    # Plot 4: Loss (if available)
    losses = [entry.get('loss', 0) for entry in training_history if 'loss' in entry]
    if losses:
        axes[1, 1].plot(steps[:len(losses)], losses)
        axes[1, 1].set_title('Training Loss Over Time')
        axes[1, 1].set_xlabel('Steps')
        axes[1, 1].set_ylabel('Loss')
        axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def plot_difficulty_vs_performance(results: Dict, save_path: str):
    """Plot difficulty vs performance."""
    if all(isinstance(v, dict) and 'avg_success_rate' in v for v in results.values()):
        # Results organized by difficulty
        difficulties = list(results.keys())
        success_rates = [results[d]['avg_success_rate'] for d in difficulties]
        
        # Create a mapping of difficulty to numerical value
        difficulty_map = {'easy': 1, 'medium': 2, 'hard': 3, 'very_hard': 4}
        numerical_difficulties = [difficulty_map.get(d.lower(), 0) for d in difficulties]
        
        plt.figure(figsize=(10, 6))
        plt.scatter(numerical_difficulties, success_rates, s=100)
        plt.title('Performance vs Difficulty')
        plt.xlabel('Difficulty Level (Numerical)')
        plt.ylabel('Success Rate')
        plt.xticks(ticks=[1, 2, 3, 4], labels=['Easy', 'Medium', 'Hard', 'Very Hard'])
        plt.ylim(0, 1)
        plt.grid(True, alpha=0.3)
        
        # Add labels to points
        for i, txt in enumerate(difficulties):
            plt.annotate(f"{success_rates[i]:.2f}", 
                        (numerical_difficulties[i], success_rates[i]),
                        textcoords="offset points", xytext=(0,10), ha='center')
        
        plt.savefig(save_path)
        plt.close()


def create_capability_heatmap(solver: Solver, tasks: List[ParametricTask], save_path: str):
    """Create a heatmap showing solver's capabilities across tasks."""
    if not tasks:
        return
    
    # Evaluate solver on all tasks
    evaluator = Evaluator(solver)
    task_results = []
    
    for task in tasks:
        result = evaluator.evaluate_single_task(task, n_episodes=10)  # Fewer episodes for speed
        task_results.append(result.success_rate)
    
    # Create a simple grid visualization
    # Group tasks by grid size and number of objects for the heatmap
    unique_sizes = sorted(list(set([t.grid_size for t in tasks])))
    unique_obj_counts = sorted(list(set([t.num_objects for t in tasks])))
    
    # Create a 2D grid of success rates
    heatmap_data = np.zeros((len(unique_sizes), len(unique_obj_counts)))
    
    for i, size in enumerate(unique_sizes):
        for j, obj_count in enumerate(unique_obj_counts):
            # Find tasks matching this size and object count
            matching_results = [
                task_results[k] 
                for k, task in enumerate(tasks) 
                if task.grid_size == size and task.num_objects == obj_count
            ]
            
            if matching_results:
                # Use average if multiple tasks match
                heatmap_data[i, j] = np.mean(matching_results)
            else:
                heatmap_data[i, j] = 0  # No tasks with this combination
    
    # Create the heatmap
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        heatmap_data, 
        xticklabels=unique_obj_counts, 
        yticklabels=unique_sizes,
        annot=True, 
        fmt='.2f', 
        cmap='RdYlGn',
        center=0.5,
        vmin=0, 
        vmax=1
    )
    plt.title('Success Rate Heatmap (Grid Size vs Object Count)')
    plt.xlabel('Number of Objects')
    plt.ylabel('Grid Size')
    plt.savefig(save_path)
    plt.close()


def save_results_json(results: Dict, filepath: str):
    """Save evaluation results to JSON file."""
    import json
    
    # Convert any numpy types to native Python types for JSON serialization
    def convert_types(obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, list):
            return [convert_types(item) for item in obj]
        elif isinstance(obj, dict):
            return {key: convert_types(value) for key, value in obj.items()}
        else:
            return obj
    
    serializable_results = convert_types(results)
    
    with open(filepath, 'w') as f:
        json.dump(serializable_results, f, indent=2)
    
    print(f"Results saved to {filepath}")