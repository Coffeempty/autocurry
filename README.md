# AutoCurriculum System

An automated curriculum learning system for Reinforcement Learning where a Proposer generates tasks and a Solver learns to solve them through self-play.

## Overview

This system implements Phase 0 of an AutoCurriculum framework:
- **Task representation**: ParametricTask with configurable parameters
- **Environment wrapper**: GridWorldEnv that converts tasks to gym environments  
- **Basic utilities**: Task generation, mutation, crossover, and library management

## Components

### 1. Tasks (`tasks.py`)
- `ParametricTask`: Represents a configurable gridworld task
  - Parameters: grid_size, num_objects, object_types, goal_type, goal_distance
  - Methods: serialization, vectorization, difficulty estimation
- `TaskGenerator`: Creates and manipulates tasks
  - Methods: generate_random(), generate_batch(), mutate(), crossover()

### 2. Environment (`environment.py`) 
- `GridWorldEnv`: Gymnasium wrapper for ParametricTask
  - Standard gym interface: reset(), step(), render()
  - Action space: 7 discrete actions (movement + interaction)
  - Observation space: grid + agent position + inventory

### 3. Utilities (`utils.py`)
- `TaskLibrary`: Manages collections of tasks with scoring
  - Methods: add(), sample(), get_by_difficulty(), diversity metrics
- Helper functions: similarity, novelty, visualization

### 4. Configuration (`config.py`)
- `Config`: Centralized configuration management
- Utility functions: logging setup, seed management

## Usage Example

```python
from autocurriculum import TaskGenerator, GridWorldEnv, TaskLibrary

# Generate tasks
gen = TaskGenerator()
task = gen.generate_random()
print(f"Generated task with difficulty: {task.get_difficulty()}")

# Create environment
env = GridWorldEnv(task)
obs, info = env.reset()

# Random agent for demonstration
for _ in range(100):
    action = env.action_space.sample()
    obs, reward, done, truncated, info = env.step(action)
    if done:
        break

# Task library
library = TaskLibrary()
tasks = gen.generate_batch(50)
for task in tasks:
    library.add(task, score=task.get_difficulty())

library.save("tasks.pkl")
print(library.get_statistics())
```

## Requirements

- Python 3.8+
- gymnasium
- numpy
- matplotlib

## Tests

Run the test suite to verify all components:
```bash
python -m autocurriculum.test_foundation
```