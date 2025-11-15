"""AutoCurriculum system for RL curriculum learning."""
from .tasks import ParametricTask, TaskGenerator
from .environment import GridWorldEnv, create_env
from .utils import TaskLibrary, task_similarity, compute_novelty
from .config import Config
from .curriculum import FixedCurriculum
from .solver import Solver, SolverConfig
from .evaluation import Evaluator

__version__ = "0.1.0"
__all__ = [
    "ParametricTask",
    "TaskGenerator",
    "GridWorldEnv",
    "create_env",
    "TaskLibrary",
    "task_similarity",
    "compute_novelty",
    "Config",
    "FixedCurriculum",
    "Solver",
    "SolverConfig",
    "Evaluator"
]