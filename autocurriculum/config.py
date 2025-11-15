"""Configuration management for AutoCurriculum system."""
from dataclasses import dataclass
import logging
import random
import numpy as np
import os


@dataclass
class _Config:
    """Internal configuration class for the AutoCurriculum system."""

    # Grid size parameters
    GRID_SIZE_RANGE: tuple = (5, 15)

    # Objects parameters
    MAX_OBJECTS: int = 5

    # Environment parameters
    MAX_EPISODE_STEPS: int = 100

    # Valid object and goal types
    VALID_OBJECT_TYPES: list = None
    VALID_GOAL_TYPES: list = None

    # Reward scheme
    DEFAULT_REWARD_SCHEME: dict = None

    # Random seed
    RANDOM_SEED: int = 42

    def __post_init__(self):
        """Set default values for mutable defaults."""
        if self.VALID_OBJECT_TYPES is None:
            self.VALID_OBJECT_TYPES = ['ball', 'key', 'box', 'door']
        if self.VALID_GOAL_TYPES is None:
            self.VALID_GOAL_TYPES = ['reach', 'pickup', 'push', 'unlock', 'sequence']
        if self.DEFAULT_REWARD_SCHEME is None:
            self.DEFAULT_REWARD_SCHEME = {'goal': 1.0, 'step': -0.01}


# Global instance of the configuration
Config = _Config()


def setup_logging() -> None:
    """Configure logging for the application."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('autocurriculum.log'),
            logging.StreamHandler()
        ]
    )


def set_seeds(seed: int = 42) -> None:
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    
    # Only try to set torch seed if it's available
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass  # Torch not available, just continue


def get_device() -> str:
    """Get the appropriate device (cuda or cpu)."""
    try:
        import torch
        if torch.cuda.is_available():
            return 'cuda'
        else:
            return 'cpu'
    except ImportError:
        # If torch is not available, just return 'cpu'
        return 'cpu'