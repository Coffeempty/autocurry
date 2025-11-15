"""GridWorld environment wrapper for parametric tasks."""
import gymnasium as gym
import numpy as np
from gymnasium import spaces
from typing import Dict, Tuple, Optional, Any
import matplotlib.pyplot as plt
from .tasks import ParametricTask
from .config import Config


class GridWorldEnv(gym.Env):
    """A gymnasium environment wrapper for ParametricTask."""
    
    def __init__(self, task: ParametricTask):
        """Initialize the environment with a specific task."""
        super().__init__()
        self.task = task
        
        # Define action and observation spaces
        self.action_space = spaces.Discrete(7)  # [up, down, left, right, pickup, drop, toggle]
        
        # Observation: grid representation + agent info
        # Grid state: (grid_size, grid_size, 5) - object type at each position
        # Agent position: (2,) - x, y coordinates
        # Inventory: (len(VALID_OBJECT_TYPES),) - count of each object type
        grid_space = spaces.Box(
            low=0, 
            high=len(Config.VALID_OBJECT_TYPES) + 2,  # +2 for wall and empty space
            shape=(task.grid_size, task.grid_size), 
            dtype=np.int32
        )
        
        agent_pos_space = spaces.Box(
            low=0, 
            high=task.grid_size - 1, 
            shape=(2,), 
            dtype=np.int32
        )
        
        inventory_space = spaces.Box(
            low=0, 
            high=task.num_objects, 
            shape=(len(Config.VALID_OBJECT_TYPES),), 
            dtype=np.int32
        )
        
        self.observation_space = spaces.Dict({
            'grid': grid_space,
            'agent_pos': agent_pos_space,
            'inventory': inventory_space
        })
        
        # Initialize state variables
        self.agent_pos = None
        self.inventory = None
        self.grid = None
        self.step_count = 0
        self.max_steps = Config.MAX_EPISODE_STEPS
        
        # Object mapping for state representation
        self.obj_type_to_id = {obj: i+1 for i, obj in enumerate(Config.VALID_OBJECT_TYPES)}
        self.obj_id_to_type = {i+1: obj for i, obj in enumerate(Config.VALID_OBJECT_TYPES)}
        self.WALL_ID = len(Config.VALID_OBJECT_TYPES) + 1
        self.EMPTY_ID = 0
        
        # Reset environment to initial state
        self.reset()
    
    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None) -> Tuple[Dict, Dict]:
        """Reset the environment to initial state."""
        super().reset(seed=seed)
        
        # Set random seed if provided in task
        if self.task.seed is not None:
            np.random.seed(self.task.seed)
        
        # Initialize grid - empty with walls around perimeter
        self.grid = np.zeros((self.task.grid_size, self.task.grid_size), dtype=np.int32)
        
        # Add walls around the perimeter
        self.grid[0, :] = self.WALL_ID  # Top wall
        self.grid[-1, :] = self.WALL_ID  # Bottom wall
        self.grid[:, 0] = self.WALL_ID  # Left wall
        self.grid[:, -1] = self.WALL_ID  # Right wall
        
        # Initialize agent position in top-left area
        self.agent_pos = np.array([1, 1], dtype=np.int32)
        
        # Initialize empty inventory
        self.inventory = np.zeros(len(Config.VALID_OBJECT_TYPES), dtype=np.int32)
        
        # Place objects randomly on the grid
        self._place_objects()
        
        # Place goal based on task requirements
        self._place_goal()
        
        self.step_count = 0
        
        # Return initial observation and info
        observation = self._get_observation()
        info = self._get_info()
        
        return observation, info
    
    def _place_objects(self):
        """Place objects on the grid according to task requirements."""
        # Available positions (excluding walls and agent start)
        available_positions = []
        for x in range(1, self.task.grid_size - 1):
            for y in range(1, self.task.grid_size - 1):
                if not (x == 1 and y == 1):  # Don't place on agent start
                    available_positions.append((x, y))
        
        # Randomly select positions for objects
        selected_positions = np.random.choice(
            len(available_positions), 
            size=min(len(available_positions), self.task.num_objects), 
            replace=False
        )
        
        for i, pos_idx in enumerate(selected_positions):
            x, y = available_positions[pos_idx]
            if i < len(self.task.object_types):
                obj_type = self.task.object_types[i]
                obj_id = self.obj_type_to_id[obj_type]
                self.grid[x, y] = obj_id
    
    def _place_goal(self):
        """Place the goal according to task requirements."""
        # For now, we'll place a goal at a distance from the agent
        # The actual goal checking happens in is_goal_reached()
        pass  # Goal is checked based on task-specific conditions
    
    def step(self, action: int) -> Tuple[Dict, float, bool, bool, Dict]:
        """Execute one step of the environment."""
        self.step_count += 1
        
        # Default reward and termination
        reward = Config.DEFAULT_REWARD_SCHEME['step']  # Small negative reward per step
        terminated = False
        truncated = False
        
        # Execute action
        if action == 0:  # Up
            new_pos = [self.agent_pos[0] - 1, self.agent_pos[1]]
        elif action == 1:  # Down
            new_pos = [self.agent_pos[0] + 1, self.agent_pos[1]]
        elif action == 2:  # Left
            new_pos = [self.agent_pos[0], self.agent_pos[1] - 1]
        elif action == 3:  # Right
            new_pos = [self.agent_pos[0], self.agent_pos[1] + 1]
        elif action == 4:  # Pickup
            reward += self._pickup_action()
        elif action == 5:  # Drop
            reward += self._drop_action()
        elif action == 6:  # Toggle (for doors, switches, etc.)
            reward += self._toggle_action()
        else:
            raise ValueError(f"Invalid action: {action}")
        
        # Validate movement and update position if valid
        if action < 4:  # Movement actions
            x, y = new_pos[0], new_pos[1]
            if (0 < x < self.task.grid_size - 1 and 
                0 < y < self.task.grid_size - 1 and 
                self.grid[x, y] != self.WALL_ID):
                # Check if position has an object that blocks movement
                obj_id = self.grid[x, y]
                if obj_id == 0 or self._can_move_through_object(obj_id):  # Empty or passable
                    self.agent_pos = np.array([x, y], dtype=np.int32)
        
        # Check if goal is reached
        if self.is_goal_reached():
            reward = Config.DEFAULT_REWARD_SCHEME['goal']
            terminated = True
        
        # Check for truncation (max steps exceeded)
        if self.step_count >= self.max_steps:
            truncated = True
            terminated = True
        
        # Prepare observation and info
        observation = self._get_observation()
        info = self._get_info()
        
        return observation, reward, terminated, truncated, info
    
    def _can_move_through_object(self, obj_id: int) -> bool:
        """Check if agent can move through the specified object."""
        obj_type = self.obj_id_to_type.get(obj_id)
        if obj_type in ['ball']:  # Some objects might be passable
            return True
        return False  # Default to not passable
    
    def _pickup_action(self) -> float:
        """Handle pickup action."""
        x, y = self.agent_pos
        obj_id = self.grid[x, y]
        
        if obj_id != 0 and obj_id != self.WALL_ID:
            obj_type = self.obj_id_to_type[obj_id]
            obj_idx = Config.VALID_OBJECT_TYPES.index(obj_type)
            self.inventory[obj_idx] += 1
            self.grid[x, y] = 0  # Remove object from grid
            return 0.1  # Small positive reward for picking up
        return 0.0
    
    def _drop_action(self) -> float:
        """Handle drop action."""
        # Find first non-zero item in inventory and drop it at current position
        for obj_idx, count in enumerate(self.inventory):
            if count > 0:
                self.inventory[obj_idx] -= 1
                obj_id = obj_idx + 1
                x, y = self.agent_pos
                self.grid[x, y] = obj_id
                return -0.05  # Small negative reward for dropping
        return 0.0
    
    def _toggle_action(self) -> float:
        """Handle toggle action (for doors, switches)."""
        # For doors specifically, we might implement opening/closing logic
        x, y = self.agent_pos
        obj_id = self.grid[x, y]
        
        if obj_id != 0 and obj_id != self.WALL_ID:
            obj_type = self.obj_id_to_type[obj_id]
            if obj_type == 'door' and self._has_key():
                self.grid[x, y] = 0  # Open the door (remove it)
                return 0.5  # Reward for opening door
        
        return 0.0
    
    def _has_key(self) -> bool:
        """Check if agent has a key in inventory."""
        key_idx = Config.VALID_OBJECT_TYPES.index('key')
        return self.inventory[key_idx] > 0
    
    def _get_observation(self) -> Dict:
        """Get the current observation."""
        return {
            'grid': self.grid.copy(),
            'agent_pos': self.agent_pos.copy(),
            'inventory': self.inventory.copy()
        }
    
    def _get_info(self) -> Dict:
        """Get additional environment information."""
        return {
            'step_count': self.step_count,
            'task_difficulty': self.task.get_difficulty(),
            'task_type': self.task.goal_type,
            'is_goal_reached': self.is_goal_reached()
        }
    
    def get_state(self) -> Dict:
        """Return full state dict."""
        return {
            'grid': self.grid,
            'agent_pos': self.agent_pos,
            'inventory': self.inventory,
            'step_count': self.step_count,
            'task': self.task
        }
    
    def is_goal_reached(self) -> bool:
        """Check if the specific goal condition is met."""
        goal_type = self.task.goal_type
        agent_x, agent_y = self.agent_pos
        
        if goal_type == 'reach':
            # Goal is to reach a certain distance from start or specific location
            # For now, we'll consider goal reached if we're at a specified distance from start
            dist_from_start = abs(agent_x - 1) + abs(agent_y - 1)
            return dist_from_start >= self.task.goal_distance
        
        elif goal_type == 'pickup':
            # Goal is to pick up a specific object
            # For simplicity, we'll consider it reached if we have any object in inventory
            return np.sum(self.inventory) > 0
        
        elif goal_type == 'push':
            # Goal is to push an object to a location
            # Simplified: if we've moved at least 2 steps from start and have interacted
            return self.step_count >= 2 and np.sum(self.inventory) > 0
            
        elif goal_type == 'unlock':
            # Goal is to unlock a door (which would involve picking up key and opening door)
            key_idx = Config.VALID_OBJECT_TYPES.index('key')
            door_count = self.inventory[Config.VALID_OBJECT_TYPES.index('door')] if 'door' in Config.VALID_OBJECT_TYPES else 0
            # Check if we've picked up the key (inventory has key count)
            return self.inventory[key_idx] > 0
        
        elif goal_type == 'sequence':
            # Complex goal requiring multiple actions in sequence
            # For now, simplified to requiring multiple objects in inventory
            return np.sum(self.inventory) >= 2
        
        return False
    
    def render(self, mode='human'):
        """Render the environment."""
        if mode == 'human':
            # Create a visual representation
            fig, ax = plt.subplots(figsize=(8, 8))
            
            # Draw grid
            grid_img = self.grid.astype(float)
            ax.imshow(grid_img, cmap='tab10', vmin=0, vmax=len(Config.VALID_OBJECT_TYPES)+2)
            
            # Draw agent
            ax.plot(self.agent_pos[1], self.agent_pos[0], 'rs', markersize=15, label='Agent')
            
            # Add grid lines
            ax.set_xticks(np.arange(-.5, self.task.grid_size, 1), minor=True)
            ax.set_yticks(np.arange(-.5, self.task.grid_size, 1), minor=True)
            ax.grid(which="minor", color="w", linestyle='-', linewidth=2)
            
            # Add title
            ax.set_title(f"GridWorld - {self.task.goal_type} goal, Difficulty: {self.task.get_difficulty():.2f}")
            
            plt.show()
            return fig
        else:
            # Return string representation
            output = []
            for i in range(self.task.grid_size):
                row = []
                for j in range(self.task.grid_size):
                    if i == self.agent_pos[0] and j == self.agent_pos[1]:
                        row.append('A')  # Agent
                    elif self.grid[i, j] == self.WALL_ID:
                        row.append('#')  # Wall
                    elif self.grid[i, j] in self.obj_id_to_type:
                        obj_type = self.obj_id_to_type[self.grid[i, j]]
                        row.append(obj_type[0].upper())  # First letter of object type
                    else:
                        row.append('.')  # Empty space
                output.append(''.join(row))
            return '\n'.join(output)


def create_env(task: ParametricTask) -> GridWorldEnv:
    """Factory function to create environment from task."""
    return GridWorldEnv(task)


def validate_task(task: ParametricTask) -> bool:
    """Check if task is actually solvable."""
    try:
        # Basic validation checks
        if task.grid_size < 5:
            return False
        if task.num_objects > Config.MAX_OBJECTS:
            return False
        if task.goal_distance > task.grid_size * 2:  # Manhattan distance check
            return False
        
        # More sophisticated validation could involve pathfinding algorithms
        # to ensure there's actually a solution path, but for now:
        return True
    except Exception:
        return False