"""Task representation and generation for AutoCurriculum system."""
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Union
import numpy as np
from .config import Config


@dataclass
class ParametricTask:
    """Represents a parameterized gridworld task."""
    
    grid_size: int
    num_objects: int
    object_types: List[str]
    goal_type: str
    goal_distance: int = 1  # Minimum distance from agent to goal
    seed: Optional[int] = None
    
    def __post_init__(self):
        """Validate task parameters after initialization."""
        if self.grid_size < Config.GRID_SIZE_RANGE[0]:
            raise ValueError(f"Grid size must be >= {Config.GRID_SIZE_RANGE[0]}")
        if self.grid_size > Config.GRID_SIZE_RANGE[1]:
            raise ValueError(f"Grid size must be <= {Config.GRID_SIZE_RANGE[1]}")
            
        if self.num_objects > Config.MAX_OBJECTS:
            raise ValueError(f"Number of objects cannot exceed {Config.MAX_OBJECTS}")
            
        if len(self.object_types) != self.num_objects:
            raise ValueError("Number of object types must match num_objects")
            
        for obj_type in self.object_types:
            if obj_type not in Config.VALID_OBJECT_TYPES:
                raise ValueError(f"Invalid object type: {obj_type}")
                
        if self.goal_type not in Config.VALID_GOAL_TYPES:
            raise ValueError(f"Invalid goal type: {self.goal_type}")
            
        # Ensure goal distance is reasonable
        if self.goal_distance > self.grid_size - 2:  # -2 to account for agent and goal positions
            self.goal_distance = self.grid_size - 2
        if self.goal_distance < 1:
            self.goal_distance = 1
    
    def to_dict(self) -> Dict:
        """Convert task to dictionary for serialization."""
        return {
            'grid_size': self.grid_size,
            'num_objects': self.num_objects,
            'object_types': self.object_types.copy(),
            'goal_type': self.goal_type,
            'goal_distance': self.goal_distance,
            'seed': self.seed
        }
    
    @classmethod
    def from_dict(cls, data: Dict) -> 'ParametricTask':
        """Create task from dictionary."""
        return cls(
            grid_size=data['grid_size'],
            num_objects=data['num_objects'],
            object_types=data['object_types'],
            goal_type=data['goal_type'],
            goal_distance=data.get('goal_distance', 1),
            seed=data.get('seed')
        )
    
    def to_vector(self) -> np.ndarray:
        """Convert task to numpy array encoding for neural networks."""
        # Convert categorical values to one-hot encoded vectors
        size_norm = self.grid_size / Config.GRID_SIZE_RANGE[1]
        
        # One-hot encode object types (up to MAX_OBJECTS)
        obj_vectors = []
        for i in range(Config.MAX_OBJECTS):
            obj_vec = np.zeros(len(Config.VALID_OBJECT_TYPES))
            if i < len(self.object_types):
                obj_idx = Config.VALID_OBJECT_TYPES.index(self.object_types[i])
                obj_vec[obj_idx] = 1
            obj_vectors.extend(obj_vec)
        
        # One-hot encode goal type
        goal_vec = np.zeros(len(Config.VALID_GOAL_TYPES))
        goal_idx = Config.VALID_GOAL_TYPES.index(self.goal_type)
        goal_vec[goal_idx] = 1
        
        # Normalize and combine all features
        vector = np.array([
            size_norm,
            self.num_objects / Config.MAX_OBJECTS,
            self.goal_distance / Config.GRID_SIZE_RANGE[1]
        ])
        
        vector = np.concatenate([vector, obj_vectors, goal_vec])
        return vector.astype(np.float32)
    
    def __hash__(self) -> int:
        """Hash function for deduplication."""
        return hash((
            self.grid_size,
            self.num_objects,
            tuple(self.object_types),
            self.goal_type,
            self.goal_distance
        ))
    
    def get_difficulty(self) -> float:
        """Estimate task difficulty score (0-1)."""
        # Base difficulty from grid size and number of objects
        size_factor = (self.grid_size - Config.GRID_SIZE_RANGE[0]) / (
            Config.GRID_SIZE_RANGE[1] - Config.GRID_SIZE_RANGE[0]
        )
        
        object_factor = self.num_objects / Config.MAX_OBJECTS
        
        # Goal complexity factor
        goal_complexity_map = {
            'reach': 0.1,
            'pickup': 0.3,
            'push': 0.5,
            'unlock': 0.7,
            'sequence': 0.9
        }
        goal_factor = goal_complexity_map.get(self.goal_type, 0.5)
        
        # Distance factor (farther goals are harder)
        distance_factor = self.goal_distance / Config.GRID_SIZE_RANGE[1]
        
        # Combine factors with weights
        difficulty = (
            0.3 * size_factor + 
            0.2 * object_factor + 
            0.4 * goal_factor + 
            0.1 * distance_factor
        )
        
        return min(1.0, max(0.0, difficulty))


class TaskGenerator:
    """Generates and manipulates ParametricTask instances."""
    
    def __init__(self):
        """Initialize the task generator."""
        # Config is a global instance, not a class to instantiate
        self.config = Config
    
    def generate_random(self, constraints: Optional[Dict] = None) -> ParametricTask:
        """Generate a random valid task."""
        if constraints is None:
            constraints = {}
        
        # Determine grid size
        min_size = constraints.get('min_grid_size', Config.GRID_SIZE_RANGE[0])
        max_size = constraints.get('max_grid_size', Config.GRID_SIZE_RANGE[1])
        grid_size = random.randint(min_size, max_size)
        
        # Determine number of objects
        max_objects = min(Config.MAX_OBJECTS, grid_size // 2)  # Ensure objects can fit
        num_objects = random.randint(1, max_objects)
        
        # Select object types randomly
        object_types = []
        for _ in range(num_objects):
            obj_type = random.choice(Config.VALID_OBJECT_TYPES)
            object_types.append(obj_type)
        
        # Select goal type
        goal_type = random.choice(Config.VALID_GOAL_TYPES)
        
        # Calculate goal distance based on grid size
        goal_distance = random.randint(1, max(1, grid_size // 2))
        
        # Create task and validate difficulty constraints if provided
        task = ParametricTask(
            grid_size=grid_size,
            num_objects=num_objects,
            object_types=object_types,
            goal_type=goal_type,
            goal_distance=goal_distance
        )
        
        # Check difficulty constraints
        min_diff = constraints.get('min_difficulty', 0.0)
        max_diff = constraints.get('max_difficulty', 1.0)
        difficulty = task.get_difficulty()
        
        # Regenerate if difficulty is outside constraints (up to 10 attempts)
        attempts = 0
        while (difficulty < min_diff or difficulty > max_diff) and attempts < 10:
            task = self.generate_random(constraints)
            difficulty = task.get_difficulty()
            attempts += 1
        
        return task
    
    def generate_batch(self, n: int, constraints: Optional[Dict] = None) -> List[ParametricTask]:
        """Generate a batch of tasks."""
        tasks = []
        attempts = 0
        max_attempts = n * 10  # Prevent infinite loops
        
        while len(tasks) < n and attempts < max_attempts:
            task = self.generate_random(constraints)
            # Ensure no duplicates
            if task not in tasks:
                tasks.append(task)
            attempts += 1
        
        if len(tasks) < n:
            print(f"Warning: Could only generate {len(tasks)} unique tasks out of requested {n}")
        
        return tasks
    
    def mutate(self, task: ParametricTask, mutation_rate: float = 0.3) -> ParametricTask:
        """Create a mutated copy of the task."""
        # Create a copy of the original task
        mutated_task = ParametricTask(
            grid_size=task.grid_size,
            num_objects=task.num_objects,
            object_types=task.object_types.copy(),
            goal_type=task.goal_type,
            goal_distance=task.goal_distance
        )
        
        # Randomly mutate different aspects based on mutation rate
        if random.random() < mutation_rate:
            # Mutate grid size
            grid_change = random.choice([-2, -1, 1, 2])
            new_size = max(Config.GRID_SIZE_RANGE[0], 
                          min(Config.GRID_SIZE_RANGE[1], mutated_task.grid_size + grid_change))
            mutated_task.grid_size = new_size
        
        if random.random() < mutation_rate:
            # Mutate number of objects
            obj_change = random.choice([-1, 0, 1])
            new_obj_count = max(1, min(Config.MAX_OBJECTS, mutated_task.num_objects + obj_change))
            mutated_task.num_objects = new_obj_count
            
            # Adjust object types accordingly
            current_types = mutated_task.object_types.copy()
            if new_obj_count > len(current_types):
                # Add new random objects
                for _ in range(new_obj_count - len(current_types)):
                    current_types.append(random.choice(Config.VALID_OBJECT_TYPES))
            elif new_obj_count < len(current_types):
                # Remove random objects
                current_types = current_types[:new_obj_count]
            mutated_task.object_types = current_types
        
        if random.random() < mutation_rate:
            # Mutate goal type
            possible_goals = [g for g in Config.VALID_GOAL_TYPES if g != mutated_task.goal_type]
            if possible_goals:
                mutated_task.goal_type = random.choice(possible_goals)
        
        if random.random() < mutation_rate:
            # Mutate goal distance
            distance_change = random.choice([-1, 1])
            new_distance = max(1, min(mutated_task.grid_size - 2, mutated_task.goal_distance + distance_change))
            mutated_task.goal_distance = new_distance
        
        return mutated_task
    
    def crossover(self, task1: ParametricTask, task2: ParametricTask) -> ParametricTask:
        """Create a new task combining aspects of both parent tasks."""
        # Randomly combine parameters from both tasks
        new_grid_size = random.choice([task1.grid_size, task2.grid_size])
        new_num_objects = random.choice([task1.num_objects, task2.num_objects])
        
        # Combine object types, keeping up to the number of objects needed
        combined_types = task1.object_types + task2.object_types
        if len(combined_types) > new_num_objects:
            # Randomly select from the combined list
            new_object_types = random.sample(combined_types, new_num_objects)
        else:
            # Use all combined types and pad with random selections if needed
            new_object_types = combined_types[:]
            while len(new_object_types) < new_num_objects:
                new_object_types.append(random.choice(Config.VALID_OBJECT_TYPES))
        
        new_goal_type = random.choice([task1.goal_type, task2.goal_type])
        new_goal_distance = random.choice([task1.goal_distance, task2.goal_distance])
        
        return ParametricTask(
            grid_size=new_grid_size,
            num_objects=new_num_objects,
            object_types=new_object_types,
            goal_type=new_goal_type,
            goal_distance=new_goal_distance
        )


# Example hand-crafted tasks for testing
def get_example_tasks():
    """Function to generate example tasks after Config is properly initialized."""
    # Import here to ensure Config is fully initialized
    from .config import Config
    return [
        # Simple reach task
        ParametricTask(
            grid_size=5,
            num_objects=1,
            object_types=['ball'],
            goal_type='reach',
            goal_distance=2
        ),
        # Simple pickup task
        ParametricTask(
            grid_size=6,
            num_objects=1,
            object_types=['ball'],
            goal_type='pickup',
            goal_distance=3
        ),
        # Unlock task with key and door
        ParametricTask(
            grid_size=8,
            num_objects=2,
            object_types=['key', 'door'],
            goal_type='unlock',
            goal_distance=4
        ),
        # Push task
        ParametricTask(
            grid_size=7,
            num_objects=2,
            object_types=['box', 'ball'],
            goal_type='push',
            goal_distance=3
        ),
        # Sequence task (complex)
        ParametricTask(
            grid_size=10,
            num_objects=3,
            object_types=['key', 'door', 'ball'],
            goal_type='sequence',
            goal_distance=5
        ),
        # Larger map with many objects
        ParametricTask(
            grid_size=12,
            num_objects=4,
            object_types=['ball', 'key', 'box', 'door'],
            goal_type='reach',
            goal_distance=6
        ),
        # Minimal task
        ParametricTask(
            grid_size=5,
            num_objects=1,
            object_types=['ball'],
            goal_type='reach',
            goal_distance=1
        ),
        # Medium complexity
        ParametricTask(
            grid_size=8,
            num_objects=2,
            object_types=['ball', 'box'],
            goal_type='push',
            goal_distance=4
        ),
        # Complex goal type
        ParametricTask(
            grid_size=15,
            num_objects=5,
            object_types=['key', 'door', 'ball', 'box', 'key'],
            goal_type='sequence',
            goal_distance=7
        )
    ]