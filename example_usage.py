"""Example usage of the AutoCurriculum system."""
from autocurriculum import TaskGenerator, GridWorldEnv, TaskLibrary
from autocurriculum.config import set_seeds

# Set seed for reproducibility
set_seeds(42)

# Generate tasks
gen = TaskGenerator()
task = gen.generate_random()
print(f"Generated task with difficulty: {task.get_difficulty()}")

# Create environment
env = GridWorldEnv(task)
obs, info = env.reset()
print(f"Environment observation space: {env.observation_space}")
print(f"Environment action space: {env.action_space}")

# Run a few random steps to demonstrate
print("\nRunning a few steps with random actions...")
for i in range(5):
    action = env.action_space.sample()
    obs, reward, done, truncated, info = env.step(action)
    print(f"Step {i+1}: Action={action}, Reward={reward}, Done={done}")
    if done:
        print("Task completed!")
        break

# Task library
library = TaskLibrary()
tasks = gen.generate_batch(50)
for task in tasks:
    library.add(task, score=task.get_difficulty())

library.save("tasks.pkl")
print(f"\nLibrary statistics: {library.get_statistics()}")

# Load and use the library
new_library = TaskLibrary()
new_library.load("tasks.pkl")
print(f"Loaded library size: {len(new_library.tasks)}")

print("Example usage completed!")