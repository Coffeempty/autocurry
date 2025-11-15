"""Fixed curriculum definitions for baseline solver."""
import os
from dataclasses import dataclass
from typing import Dict, List, Optional
import matplotlib.pyplot as plt
import numpy as np
from autocurriculum.tasks import ParametricTask, get_example_tasks
from autocurriculum.config import Config


@dataclass
class CurriculumsDifficulty:
    """Constants for curriculum difficulty levels."""
    EASY = 'easy'
    MEDIUM = 'medium'
    HARD = 'hard'
    VERY_HARD = 'very_hard'


class FixedCurriculum:
    """Fixed curriculum with hand-designed tasks organized by difficulty."""
    
    def __init__(self):
        """Initialize the fixed curriculum with hand-designed tasks."""
        # Create hand-crafted tasks organized by difficulty
        self.tasks = {
            CurriculumsDifficulty.EASY: self._create_easy_tasks(),
            CurriculumsDifficulty.MEDIUM: self._create_medium_tasks(),
            CurriculumsDifficulty.HARD: self._create_hard_tasks(),
            CurriculumsDifficulty.VERY_HARD: self._create_very_hard_tasks()
        }
    
    def _create_easy_tasks(self) -> List[ParametricTask]:
        """Create easy tasks - simple navigation and single object interaction."""
        tasks = []
        
        # Simple reach task
        tasks.append(ParametricTask(
            grid_size=6,
            num_objects=1,
            object_types=['ball'],
            goal_type='reach',
            goal_distance=3
        ))
        
        # Simple pickup task
        tasks.append(ParametricTask(
            grid_size=7,
            num_objects=1,
            object_types=['ball'],
            goal_type='pickup',
            goal_distance=2
        ))
        
        # Small grid with minimal obstacles
        tasks.append(ParametricTask(
            grid_size=5,
            num_objects=2,
            object_types=['ball', 'box'],
            goal_type='reach',
            goal_distance=2
        ))
        
        # Navigate to specific location
        tasks.append(ParametricTask(
            grid_size=8,
            num_objects=1,
            object_types=['ball'],
            goal_type='reach',
            goal_distance=4
        ))
        
        # Push single object
        tasks.append(ParametricTask(
            grid_size=6,
            num_objects=2,
            object_types=['box', 'ball'],
            goal_type='push',
            goal_distance=2
        ))
        
        return tasks
    
    def _create_medium_tasks(self) -> List[ParametricTask]:
        """Create medium difficulty tasks - multi-step interactions."""
        tasks = []
        
        # Unlock door with key
        tasks.append(ParametricTask(
            grid_size=8,
            num_objects=2,
            object_types=['key', 'door'],
            goal_type='unlock',
            goal_distance=3
        ))
        
        # Navigate around obstacle
        tasks.append(ParametricTask(
            grid_size=9,
            num_objects=3,
            object_types=['box', 'box', 'ball'],
            goal_type='reach',
            goal_distance=5
        ))
        
        # Multi-step task - get key then unlock door
        tasks.append(ParametricTask(
            grid_size=10,
            num_objects=2,
            object_types=['key', 'door'],
            goal_type='sequence',
            goal_distance=4
        ))
        
        # Push object to goal location
        tasks.append(ParametricTask(
            grid_size=8,
            num_objects=3,
            object_types=['box', 'ball', 'box'],
            goal_type='push',
            goal_distance=3
        ))
        
        # Multiple objects with specific interaction
        tasks.append(ParametricTask(
            grid_size=9,
            num_objects=4,
            object_types=['ball', 'key', 'box', 'door'],
            goal_type='pickup',
            goal_distance=4
        ))
        
        return tasks
    
    def _create_hard_tasks(self) -> List[ParametricTask]:
        """Create hard tasks - sequential reasoning and complex spatial."""
        tasks = []
        
        # Complex unlock sequence
        tasks.append(ParametricTask(
            grid_size=12,
            num_objects=3,
            object_types=['key', 'door', 'ball'],
            goal_type='sequence',
            goal_distance=6
        ))
        
        # Navigate through maze-like obstacles
        tasks.append(ParametricTask(
            grid_size=11,
            num_objects=5,
            object_types=['box', 'box', 'key', 'door', 'ball'],  # Changed to ensure variety
            goal_type='reach',
            goal_distance=7
        ))
        
        # Multiple sequential actions required
        tasks.append(ParametricTask(
            grid_size=13,
            num_objects=4,
            object_types=['key', 'door', 'ball', 'box'],
            goal_type='sequence',
            goal_distance=8
        ))
        
        # Spatial reasoning task
        tasks.append(ParametricTask(
            grid_size=10,
            num_objects=4,
            object_types=['box', 'ball', 'key', 'door'],
            goal_type='push',
            goal_distance=5
        ))
        
        # Complex multi-object interaction
        tasks.append(ParametricTask(
            grid_size=12,
            num_objects=5,
            object_types=['key', 'door', 'box', 'ball', 'key'],
            goal_type='sequence',
            goal_distance=6
        ))
        
        return tasks
    
    def _create_very_hard_tasks(self) -> List[ParametricTask]:
        """Create very hard tasks - complex conditional logic."""
        tasks = []
        
        # Complex sequential task with branching logic
        tasks.append(ParametricTask(
            grid_size=15,
            num_objects=5,
            object_types=['key', 'door', 'ball', 'box', 'key'],
            goal_type='sequence',
            goal_distance=10
        ))
        
        # Large map with many obstacles and requirements
        tasks.append(ParametricTask(
            grid_size=14,
            num_objects=5,  # Reduced from 6 to respect MAX_OBJECTS
            object_types=['key', 'door', 'box', 'ball', 'key'],
            goal_type='sequence',
            goal_distance=9
        ))
        
        # Multiple conditional paths to success
        tasks.append(ParametricTask(
            grid_size=13,
            num_objects=5,
            object_types=['key', 'door', 'ball', 'box', 'key'],
            goal_type='sequence',  # Complex goal requiring multiple conditions
            goal_distance=8
        ))
        
        # Advanced spatial reasoning
        tasks.append(ParametricTask(
            grid_size=15,
            num_objects=5,
            object_types=['box', 'ball', 'key', 'door', 'box'],
            goal_type='sequence',
            goal_distance=11
        ))

        # Most complex task requiring all skills
        tasks.append(ParametricTask(
            grid_size=15,
            num_objects=5,
            object_types=['key', 'door', 'box', 'ball', 'key'],
            goal_type='sequence',
            goal_distance=12
        ))
        
        return tasks
    
    def get_all_tasks(self) -> List[ParametricTask]:
        """Get all tasks in the curriculum."""
        all_tasks = []
        for difficulty_tasks in self.tasks.values():
            all_tasks.extend(difficulty_tasks)
        return all_tasks
    
    def get_by_difficulty(self, difficulty: str) -> List[ParametricTask]:
        """Get tasks by difficulty level."""
        return self.tasks.get(difficulty, [])
    
    def get_training_set(self) -> List[ParametricTask]:
        """Get training set (70% of all tasks)."""
        all_tasks = self.get_all_tasks()
        # For reproducibility, sort tasks by difficulty and then by other attributes
        sorted_tasks = sorted(all_tasks, key=lambda t: (t.get_difficulty(), t.grid_size, t.num_objects))
        split_idx = int(0.7 * len(sorted_tasks))
        return sorted_tasks[:split_idx]
    
    def get_test_set(self) -> List[ParametricTask]:
        """Get test set (30% of all tasks)."""
        all_tasks = self.get_all_tasks()
        # For reproducibility, sort tasks by difficulty and then by other attributes
        sorted_tasks = sorted(all_tasks, key=lambda t: (t.get_difficulty(), t.grid_size, t.num_objects))
        split_idx = int(0.7 * len(sorted_tasks))
        return sorted_tasks[split_idx:]
    
    def get_curriculum_stats(self) -> Dict:
        """Get statistics about the curriculum."""
        all_tasks = self.get_all_tasks()
        stats = {
            'total_tasks': len(all_tasks),
            'tasks_by_difficulty': {},
            'avg_difficulty': np.mean([task.get_difficulty() for task in all_tasks]),
            'difficulty_range': (
                min([task.get_difficulty() for task in all_tasks]),
                max([task.get_difficulty() for task in all_tasks])
            ),
            'avg_grid_size': np.mean([task.grid_size for task in all_tasks]),
            'avg_num_objects': np.mean([task.num_objects for task in all_tasks])
        }
        
        for difficulty, tasks in self.tasks.items():
            stats['tasks_by_difficulty'][difficulty] = {
                'count': len(tasks),
                'avg_difficulty': np.mean([task.get_difficulty() for task in tasks]) if tasks else 0,
                'avg_grid_size': np.mean([task.grid_size for task in tasks]) if tasks else 0
            }
        
        return stats
    
    def visualize_curriculum(self, save_dir: str) -> None:
        """Render all tasks and save to directory."""
        os.makedirs(save_dir, exist_ok=True)
        
        all_tasks = self.get_all_tasks()
        for i, task in enumerate(all_tasks):
            task_id = f"task_{i:03d}_diff_{task.get_difficulty():.2f}_{task.goal_type}"
            save_path = os.path.join(save_dir, f"{task_id}.png")
            
            # Create a simple visualization
            fig, ax = plt.subplots(figsize=(6, 6))
            
            grid_size = task.grid_size
            ax.set_xlim(0, grid_size)
            ax.set_ylim(0, grid_size)
            
            # Draw grid lines
            for x in range(grid_size + 1):
                ax.axhline(x, color='gray', linewidth=0.5)
                ax.axvline(x, color='gray', linewidth=0.5)
            
            # Draw agent starting position
            ax.plot(0.5, 0.5, 'bo', markersize=12, label='Agent Start')
            
            # Draw goal area (approximate)
            if task.goal_distance > 0:
                goal_x = min(task.goal_distance, grid_size//2)
                goal_y = min(task.goal_distance, grid_size//2)
                ax.plot(goal_x + 0.5, goal_y + 0.5, 'g*', markersize=15, label='Goal Area')
            
            # Draw objects
            for j, obj_type in enumerate(task.object_types):
                x = 1 + (j % (grid_size - 2))
                y = 1 + (j // (grid_size - 2))
                if x < grid_size and y < grid_size:
                    marker = 'o' if obj_type == 'ball' else 's' if obj_type in ['box', 'key'] else 'D'
                    ax.plot(x + 0.5, y + 0.5, marker=marker, markersize=10, 
                           label=f'{obj_type}' if j == 0 else "")
            
            ax.set_title(f"Task {i+1}: {task.goal_type} (Difficulty: {task.get_difficulty():.2f})")
            ax.legend()
            ax.invert_yaxis()  # Invert y-axis to match grid coordinates
            
            plt.savefig(save_path, bbox_inches='tight', dpi=100)
            plt.close()


# For backward compatibility
def get_fixed_curriculum() -> FixedCurriculum:
    """Get the default fixed curriculum."""
    return FixedCurriculum()