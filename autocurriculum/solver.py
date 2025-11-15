"""PPO wrapper and training utilities for the AutoCurriculum baseline solver."""
import os
import tempfile
from dataclasses import dataclass
from typing import Dict, List, Optional, Callable, Any
import gymnasium as gym
import numpy as np
import torch as th
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.evaluation import evaluate_policy
import torch.nn as nn
from torch.nn import functional as F
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from autocurriculum.environment import GridWorldEnv, create_env
from autocurriculum.tasks import ParametricTask
from autocurriculum.config import Config, get_device


@dataclass
class SolverConfig:
    """Configuration for the PPO-based solver."""
    learning_rate: float = 3e-4
    n_steps: int = 2048
    batch_size: int = 64
    n_epochs: int = 10
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    policy: str = "MultiInputPolicy"  # For dict observation spaces
    device: str = "auto"
    seed: int = 42


class EpisodeMetrics:
    """Track episode metrics during training."""
    def __init__(self):
        self.episode_rewards = []
        self.episode_lengths = []
        self.success_episodes = []
        self.current_reward = 0
        self.current_length = 0
        self.episode_count = 0
        
    def reset(self):
        """Reset current episode metrics."""
        self.current_reward = 0
        self.current_length = 0
        
    def update(self, reward: float, done: bool, success: bool = False):
        """Update metrics with new step."""
        self.current_reward += reward
        self.current_length += 1
        
        if done:
            self.episode_rewards.append(self.current_reward)
            self.episode_lengths.append(self.current_length)
            if success:
                self.success_episodes.append(self.episode_count)
            self.episode_count += 1
            self.current_reward = 0
            self.current_length = 0


class TrainingLogger:
    """Log training metrics and aggregate statistics."""
    def __init__(self):
        self.training_history = []
        self.metrics = EpisodeMetrics()
        
    def log_step(self, step: int, metrics: Dict[str, float]):
        """Log metrics for current training step."""
        log_entry = {
            'step': step,
            'timestamp': step,
            **metrics
        }
        self.training_history.append(log_entry)
        
    def get_recent_metrics(self, n: int = 100) -> Dict[str, float]:
        """Get metrics from recent training steps."""
        if len(self.training_history) < n:
            recent_history = self.training_history
        else:
            recent_history = self.training_history[-n:]
            
        if not recent_history:
            return {}
            
        metrics = {}
        for key in recent_history[0].keys():
            if key in ['step', 'timestamp']:
                continue
            values = [entry[key] for entry in recent_history if key in entry]
            if values:
                metrics[f'{key}_avg'] = np.mean(values)
                metrics[f'{key}_std'] = np.std(values)
        
        return metrics


class CustomCallback(BaseCallback):
    """Custom callback for logging and checkpointing."""
    def __init__(self, 
                 verbose: int = 0, 
                 log_dir: Optional[str] = None,
                 save_freq: int = 10000,
                 save_path: Optional[str] = None,
                 best_model_save_path: Optional[str] = None):
        super().__init__(verbose)
        self.log_dir = log_dir
        self.save_freq = save_freq
        self.save_path = save_path
        self.best_model_save_path = best_model_save_path
        self.best_mean_reward = -float('inf')
        
    def _on_step(self) -> bool:
        # Save model if needed
        if self.save_path and self.n_calls % self.save_freq == 0:
            save_path = f"{self.save_path}_step_{self.n_calls}"
            self.model.save(save_path)
            
            if self.verbose > 0:
                print(f"Saving model checkpoint to {save_path}")
        
        return True


class Solver:
    """PPO-based solver for the AutoCurriculum system."""
    
    def __init__(self, config: SolverConfig, base_env: Optional[gym.Env] = None):
        """Initialize the PPO solver."""
        self.config = config
        self.base_env = base_env
        self.model = None
        self.vec_env = None
        self.logger = TrainingLogger()
        self.device = get_device() if config.device == "auto" else config.device
        
    def _wrap_env(self, env: gym.Env) -> DummyVecEnv:
        """Wrap environment for vectorized training."""
        return DummyVecEnv([lambda: Monitor(env)])
    
    def _create_model(self, env: gym.Env):
        """Create PPO model with the specified configuration."""
        # Ensure we're using the right policy for dict observation spaces
        self.vec_env = self._wrap_env(env)
        
        self.model = PPO(
            policy=self.config.policy,
            env=self.vec_env,
            learning_rate=self.config.learning_rate,
            n_steps=self.config.n_steps,
            batch_size=self.config.batch_size,
            n_epochs=self.config.n_epochs,
            gamma=self.config.gamma,
            gae_lambda=self.config.gae_lambda,
            clip_range=self.config.clip_range,
            ent_coef=self.config.ent_coef,
            vf_coef=self.config.vf_coef,
            max_grad_norm=self.config.max_grad_norm,
            device=self.device,
            verbose=1
        )
    
    def train(self, total_timesteps: int, callback: Optional[BaseCallback] = None):
        """Train the agent."""
        if self.model is None:
            raise ValueError("Model not initialized. Call train_on_task or provide an environment first.")
        
        self.model.learn(
            total_timesteps=total_timesteps,
            callback=callback,
            progress_bar=True
        )
    
    def train_on_task(self, task: ParametricTask, timesteps: int):
        """Train on a specific task."""
        env = create_env(task)
        if self.model is None:
            self._create_model(env)
        else:
            # We need to recreate the model with the new environment
            self._create_model(env)
        
        callback = CustomCallback(verbose=1)
        self.train(timesteps, callback=callback)
    
    def train_on_curriculum(self,
                           tasks: List[ParametricTask],
                           timesteps_per_task: int,
                           sampling_strategy: str = 'uniform'):
        """Train on a set of tasks with specified sampling strategy."""
        if not tasks:
            raise ValueError("Tasks list cannot be empty")

        total_timesteps = len(tasks) * timesteps_per_task

        for epoch in range(len(tasks)):
            if sampling_strategy == 'uniform':
                # Cycle through tasks uniformly
                current_task = tasks[epoch % len(tasks)]
            elif sampling_strategy == 'difficulty_weighted':
                # Sample tasks with probability based on difficulty
                difficulties = [task.get_difficulty() for task in tasks]
                if sum(difficulties) > 0:
                    probs = np.array(difficulties) / sum(difficulties)
                else:
                    probs = np.ones(len(difficulties)) / len(difficulties)
                idx = np.random.choice(len(tasks), p=probs)
                current_task = tasks[idx]
            elif sampling_strategy == 'progressive':
                # Start with easier tasks and gradually increase difficulty
                sorted_tasks = sorted(tasks, key=lambda t: t.get_difficulty())
                current_task = sorted_tasks[epoch % len(tasks)]
            else:
                raise ValueError(f"Unknown sampling strategy: {sampling_strategy}")

            print(f"Training on task (difficulty: {current_task.get_difficulty():.2f}) for {timesteps_per_task} steps...")

            # Create environment for current task
            env = create_env(current_task)
            vec_env = self._wrap_env(env)

            # If this is the first task, create the model
            if self.model is None:
                self.vec_env = vec_env
                self._create_model(env)
            else:
                # Check if observation spaces match
                # If not, we need to create a new model with the new environment
                current_obs_space = self.model.observation_space
                new_obs_space = vec_env.observation_space

                # For Dict spaces, we need to check each component
                if hasattr(current_obs_space, 'spaces') and hasattr(new_obs_space, 'spaces'):
                    spaces_match = True
                    for key in current_obs_space.spaces:
                        if key in new_obs_space.spaces:
                            if current_obs_space.spaces[key] != new_obs_space.spaces[key]:
                                spaces_match = False
                                break
                        else:
                            spaces_match = False
                            break

                    if not spaces_match:
                        # Create new model with new environment
                        print("Environment space changed, creating new model...")
                        self._create_model(env)
                    else:
                        # Spaces match, just update the environment
                        self.model.set_env(vec_env)
                else:
                    # Fallback for non-dict spaces
                    if current_obs_space != new_obs_space:
                        print("Environment space changed, creating new model...")
                        self._create_model(env)
                    else:
                        self.model.set_env(vec_env)

            callback = CustomCallback(
                verbose=0,
                save_freq=timesteps_per_task // 4,  # Save every 25% of task timesteps
                save_path=f"temp_checkpoint_{epoch}"  # Temporary path, can be customized
            )

            # Train on this task
            self.model.learn(
                total_timesteps=timesteps_per_task,
                callback=callback,
                reset_num_timesteps=(epoch == 0)  # Reset timestep counter only for the first task
            )
    
    def evaluate_on_task(self,
                        task: ParametricTask,
                        n_episodes: int = 20) -> Dict[str, float]:
        """Evaluate on single task, return metrics."""
        if self.model is None:
            raise ValueError("Model not trained yet.")

        env = create_env(task)
        env = self._wrap_env(env)

        # Evaluate using SB3's built-in function
        episode_rewards, episode_lengths = evaluate_policy(
            self.model,
            env,
            n_eval_episodes=n_episodes,
            return_episode_rewards=True
        )

        # Calculate success rate by running episodes manually to check goal completion
        successes = 0
        manual_rewards = []
        manual_lengths = []

        for _ in range(n_episodes):
            reset_result = env.reset()
            if isinstance(reset_result, tuple) and len(reset_result) == 2:
                obs, info = reset_result
            else:
                obs = reset_result
                info = {}
            done = False
            truncated = False
            total_reward = 0
            step_count = 0

            while not (done or truncated):
                action, _ = self.model.predict(obs, deterministic=True)
                step_result = env.step(action)

                # Handle the different formats that DummyVecEnv can return
                if len(step_result) == 5:
                    # Standard gymnasium format: (obs, reward, terminated, truncated, info)
                    obs, reward, terminated, truncated, info = step_result
                elif len(step_result) == 4:
                    # Standard gym format: (obs, reward, done, info)
                    obs, reward, done_or_terminated, info_list = step_result
                    # When using vectorized environments, info might be a list
                    if isinstance(info_list, list) and len(info_list) > 0:
                        info = info_list[0] if isinstance(info_list[0], dict) else {}
                    else:
                        info = info_list
                    terminated = done_or_terminated
                    truncated = False
                else:
                    # Fallback case
                    obs, reward, done_or_terminated, info = step_result[:4] if len(step_result) >= 4 else (step_result[0], 0, False, {})
                    terminated = done_or_terminated
                    truncated = False

                total_reward += reward
                step_count += 1

                # For gymnasium, we need to check both terminated and truncated
                done = terminated or truncated

                # Check if info is a list (vectorized env case) and get the first element
                if isinstance(info, list) and len(info) > 0:
                    info = info[0] if isinstance(info[0], dict) else {}

                # Check if goal was reached based on environment's info
                if isinstance(info, dict) and info.get('is_goal_reached', False):
                    successes += 1
                    break  # Stop episode if goal reached

        success_rate = successes / n_episodes
        avg_reward = sum(episode_rewards) / len(episode_rewards)
        avg_length = sum(episode_lengths) / len(episode_lengths)

        return {
            'success_rate': success_rate,
            'avg_reward': avg_reward,
            'avg_episode_length': avg_length,
            'episode_rewards': episode_rewards,
            'episode_lengths': episode_lengths
        }
    
    def save(self, path: str):
        """Save model checkpoint."""
        if self.model is None:
            raise ValueError("No model to save. Train the model first.")
        
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)
        self.model.save(path)
        
        # Also save the training logger if we want to recover training state
        logger_path = path.replace('.zip', '_logger.npz')
        np.savez(logger_path, training_history=self.logger.training_history)
        
        print(f"Model saved to {path} and logger saved to {logger_path}")
    
    @classmethod
    def load(cls, path: str, base_env: gym.Env, config: Optional[SolverConfig] = None):
        """Load model from checkpoint."""
        if config is None:
            config = SolverConfig()
        
        solver = cls(config, base_env)
        
        # Load the PPO model
        solver.model = PPO.load(path, env=solver._wrap_env(base_env))
        
        # Load the training logger if it exists
        logger_path = path.replace('.zip', '_logger.npz')
        if os.path.exists(logger_path):
            try:
                data = np.load(logger_path, allow_pickle=True)
                if 'training_history' in data:
                    solver.logger.training_history = data['training_history'].item() if data['training_history'].size > 0 else []
            except Exception:
                print(f"Could not load logger from {logger_path}")
        
        print(f"Model loaded from {path}")
        return solver


# Add the solver to the __init__.py
def register_solver():
    """Function to ensure all solver components are available."""
    pass