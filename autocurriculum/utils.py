"""Utility functions for task management in AutoCurriculum system."""
import pickle
import numpy as np
from typing import List, Dict, Callable, Optional, Union
from .tasks import ParametricTask
from .config import Config


class TaskLibrary:
    """Manages a collection of tasks with scoring and sampling capabilities."""
    
    def __init__(self, max_size: int = 1000):
        """Initialize the task library."""
        self.max_size = max_size
        self.tasks: List[ParametricTask] = []
        self.scores: List[float] = []  # Scores for each task (e.g., solver performance)
        self.metadata: List[Dict] = []  # Additional metadata for each task
    
    def add(self, task: ParametricTask, score: Optional[float] = None, 
            metadata: Optional[Dict] = None) -> bool:
        """Add a task to the library if it's not already present.
        
        Args:
            task: The task to add
            score: Performance score (higher = harder for solver)
            metadata: Additional metadata about the task
            
        Returns:
            bool: True if task was added, False if duplicate
        """
        # Check if task already exists in library
        if task in self.tasks:
            return False
        
        # Add task and its data
        self.tasks.append(task)
        self.scores.append(score if score is not None else 0.5)  # Default to neutral score
        self.metadata.append(metadata or {})
        
        # If library exceeds max size, remove oldest tasks
        if len(self.tasks) > self.max_size:
            # Remove oldest tasks (first in list)
            remove_count = len(self.tasks) - self.max_size
            self.tasks = self.tasks[remove_count:]
            self.scores = self.scores[remove_count:]
            self.metadata = self.metadata[remove_count:]
        
        return True
    
    def sample(self, n: int = 1, strategy: str = 'uniform') -> Union[ParametricTask, List[ParametricTask]]:
        """Sample tasks from the library according to the specified strategy.
        
        Args:
            n: Number of tasks to sample
            strategy: Sampling strategy ('uniform', 'difficulty_based', 'diverse')
            
        Returns:
            Single task or list of tasks depending on n
        """
        if not self.tasks:
            return [] if n > 1 else None
        
        if n > len(self.tasks):
            n = len(self.tasks)  # Return all tasks if requesting more than available
        
        if strategy == 'uniform':
            indices = np.random.choice(len(self.tasks), size=n, replace=n <= len(self.tasks))
            selected_tasks = [self.tasks[i] for i in indices]
        elif strategy == 'difficulty_based':
            # Sample based on scores (prefer harder tasks if scores are error rates)
            weights = np.array(self.scores)
            # Normalize weights to probabilities
            weights = weights / weights.sum() if weights.sum() > 0 else np.ones(len(self.scores)) / len(self.scores)
            indices = np.random.choice(len(self.tasks), size=n, p=weights, replace=n <= len(self.tasks))
            selected_tasks = [self.tasks[i] for i in indices]
        elif strategy == 'diverse':
            # Select diverse tasks based on similarity measure
            selected_tasks = []
            if self.tasks:
                # Start with a random task
                first_idx = np.random.randint(len(self.tasks))
                selected_tasks.append(self.tasks[first_idx])
                
                # For remaining tasks, select those that are most dissimilar
                for _ in range(1, n):
                    best_idx = None
                    best_avg_similarity = float('inf')
                    
                    for i, candidate_task in enumerate(self.tasks):
                        if candidate_task in selected_tasks:
                            continue
                            
                        # Calculate average similarity to already selected tasks
                        total_similarity = 0
                        for selected_task in selected_tasks:
                            total_similarity += task_similarity(selected_task, candidate_task)
                        avg_similarity = total_similarity / len(selected_tasks)
                        
                        if avg_similarity < best_avg_similarity:
                            best_avg_similarity = avg_similarity
                            best_idx = i
                    
                    if best_idx is not None:
                        selected_tasks.append(self.tasks[best_idx])
        else:
            raise ValueError(f"Unknown sampling strategy: {strategy}")
        
        return selected_tasks if n > 1 else selected_tasks[0] if selected_tasks else None
    
    def get_by_difficulty(self, min_d: float, max_d: float) -> List[ParametricTask]:
        """Filter tasks by difficulty range."""
        filtered_tasks = []
        for task in self.tasks:
            difficulty = task.get_difficulty()
            if min_d <= difficulty <= max_d:
                filtered_tasks.append(task)
        return filtered_tasks
    
    def compute_diversity(self) -> float:
        """Compute diversity metric of the task library (0-1 scale)."""
        if len(self.tasks) < 2:
            return 0.0
        
        # Calculate pairwise similarities between all tasks
        total_similarity = 0.0
        comparisons = 0
        
        for i in range(len(self.tasks)):
            for j in range(i + 1, len(self.tasks)):
                similarity = task_similarity(self.tasks[i], self.tasks[j])
                total_similarity += similarity
                comparisons += 1
        
        # Return average dissimilarity (1 - average_similarity) as diversity
        if comparisons > 0:
            avg_similarity = total_similarity / comparisons
            return 1.0 - avg_similarity
        else:
            return 0.0
    
    def save(self, filepath: str) -> None:
        """Serialize and save the task library to disk."""
        data = {
            'tasks': self.tasks,
            'scores': self.scores,
            'metadata': self.metadata,
            'max_size': self.max_size
        }
        with open(filepath, 'wb') as f:
            pickle.dump(data, f)
    
    def load(self, filepath: str) -> None:
        """Load a task library from disk."""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        
        self.tasks = data['tasks']
        self.scores = data['scores']
        self.metadata = data['metadata']
        self.max_size = data.get('max_size', 1000)  # Maintain backward compatibility
    
    def get_statistics(self) -> Dict:
        """Return statistics about the task library."""
        if not self.tasks:
            return {
                'total_tasks': 0,
                'avg_difficulty': 0.0,
                'avg_score': 0.0,
                'diversity': 0.0,
                'difficulty_range': (0.0, 0.0)
            }
        
        difficulties = [task.get_difficulty() for task in self.tasks]
        scores = [s for s in self.scores if s is not None]
        
        return {
            'total_tasks': len(self.tasks),
            'avg_difficulty': sum(difficulties) / len(difficulties),
            'avg_score': sum(scores) / len(scores) if scores else 0.0,
            'diversity': self.compute_diversity(),
            'difficulty_range': (min(difficulties), max(difficulties)),
            'score_range': (min(scores) if scores else 0.0, max(scores) if scores else 0.0)
        }


def task_similarity(task1: ParametricTask, task2: ParametricTask) -> float:
    """Calculate similarity between two tasks (0-1 scale, where 1 is identical)."""
    # Calculate similarity across different dimensions
    
    # Grid size similarity (normalized)
    size_sim = 1.0 - abs(task1.grid_size - task2.grid_size) / max(
        Config.GRID_SIZE_RANGE[1] - Config.GRID_SIZE_RANGE[0], 1
    )
    
    # Number of objects similarity
    obj_sim = 1.0 - abs(task1.num_objects - task2.num_objects) / max(Config.MAX_OBJECTS, 1)
    
    # Object types similarity (Jaccard similarity)
    set1 = set(task1.object_types)
    set2 = set(task2.object_types)
    intersection = len(set1.intersection(set2))
    union = len(set1.union(set2))
    type_sim = intersection / union if union > 0 else 0.0
    
    # Goal type similarity
    goal_sim = 1.0 if task1.goal_type == task2.goal_type else 0.0
    
    # Goal distance similarity
    dist_sim = 1.0 - abs(task1.goal_distance - task2.goal_distance) / max(Config.GRID_SIZE_RANGE[1], 1)
    
    # Weighted average of all similarities
    similarity = (
        0.25 * size_sim +
        0.2 * obj_sim +
        0.25 * type_sim +
        0.2 * goal_sim +
        0.1 * dist_sim
    )
    
    return max(0.0, min(1.0, similarity))  # Clamp to [0, 1]


def compute_novelty(task: ParametricTask, task_library: TaskLibrary) -> float:
    """Calculate how novel a task is compared to the tasks in the library."""
    if not task_library.tasks:
        return 1.0  # Completely novel if library is empty
    
    # Calculate similarity to all tasks in library
    similarities = [task_similarity(task, lib_task) for lib_task in task_library.tasks]
    
    # Novelty is inversely related to average similarity
    avg_similarity = sum(similarities) / len(similarities)
    novelty = 1.0 - avg_similarity
    
    return max(0.0, min(1.0, novelty))  # Clamp to [0, 1]


def visualize_task(task: ParametricTask, save_path: Optional[str] = None) -> None:
    """Render task as image and optionally save to file."""
    import matplotlib.pyplot as plt
    import numpy as np
    
    # Create a simple visualization
    fig, ax = plt.subplots(figsize=(8, 8))
    
    # Create a grid representation
    grid_size = task.grid_size
    grid = np.zeros((grid_size, grid_size))
    
    # For visualization, just show the concept - place a few elements based on task
    # Agent starts at top-left
    ax.plot(1, 1, 'ro', markersize=15, label='Agent')
    
    # Place objects based on task description
    for i, obj_type in enumerate(task.object_types):
        # Place objects in a simple pattern for visualization
        x = (i % (grid_size - 2)) + 1
        y = (i // (grid_size - 2)) + 1
        if x < grid_size - 1 and y < grid_size - 1:
            ax.plot(y, x, marker=get_marker_for_object(obj_type), 
                   markersize=12, label=f'{obj_type.capitalize()}')
    
    # Draw grid
    ax.set_xticks(np.arange(-.5, grid_size, 1), minor=True)
    ax.set_yticks(np.arange(-.5, grid_size, 1), minor=True)
    ax.grid(which="minor", color="gray", linestyle='-', linewidth=0.5)
    ax.set_xlim(-0.5, grid_size - 0.5)
    ax.set_ylim(-0.5, grid_size - 0.5)
    
    # Add title with task info
    title = f"Task: {task.goal_type} goal, Size: {task.grid_size}x{task.grid_size}"
    title += f", Objects: {task.num_objects}, Difficulty: {task.get_difficulty():.2f}"
    ax.set_title(title)
    
    # Add legend if there are items
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(handles, labels, loc='upper right', bbox_to_anchor=(1.15, 1))
    
    ax.invert_yaxis()  # Invert y-axis to match grid coordinates
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
    
    plt.show()


def get_marker_for_object(obj_type: str) -> str:
    """Get appropriate marker for object type."""
    markers = {
        'ball': 'o',
        'key': 's',
        'box': 's',
        'door': 'D'
    }
    return markers.get(obj_type, 'x')


def batch_evaluate(tasks: List[ParametricTask], metric_fn: Callable[[ParametricTask], float]) -> List[float]:
    """Evaluate tasks in batch using provided metric function."""
    return [metric_fn(task) for task in tasks]