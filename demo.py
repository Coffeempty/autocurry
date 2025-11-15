#!/usr/bin/env python3
"""
Demo script for the AutoCurriculum Baseline Solver system.
This demonstrates how to use the main components to train and evaluate a solver.
"""

from autocurriculum import FixedCurriculum, Solver, SolverConfig, Evaluator
from autocurriculum.config import set_seeds


def main():
    print("=" * 60)
    print("AUTO CURRICULUM BASELINE SOLVER DEMONSTRATION")
    print("=" * 60)
    
    # Set random seed for reproducibility
    set_seeds(42)
    
    print("\n1. LOADING FIXED CURRICULUM...")
    curriculum = FixedCurriculum()
    print(f"   - Total tasks: {len(curriculum.get_all_tasks())}")
    print(f"   - Easy tasks: {len(curriculum.get_by_difficulty('easy'))}")
    print(f"   - Medium tasks: {len(curriculum.get_by_difficulty('medium'))}")
    print(f"   - Hard tasks: {len(curriculum.get_by_difficulty('hard'))}")
    print(f"   - Very hard tasks: {len(curriculum.get_by_difficulty('very_hard'))}")
    
    print("\n2. INITIALIZING SOLVER...")
    config = SolverConfig(
        learning_rate=3e-4,
        n_steps=256,      # Small for demo
        batch_size=64,
        n_epochs=2,       # Small for demo
        device='cpu'
    )
    
    # Start with an easy task to initialize the solver
    from autocurriculum.environment import create_env
    first_task = curriculum.get_by_difficulty('easy')[0]
    env = create_env(first_task)
    solver = Solver(config, env)
    print(f"   - Initialized with task difficulty: {first_task.get_difficulty():.3f}")
    
    print("\n3. TRAINING ON CURRICULUM...")
    # Train on a small subset of the curriculum
    small_curriculum = curriculum.get_by_difficulty('easy')[:2] + curriculum.get_by_difficulty('medium')[:1]
    print(f"   - Training on {len(small_curriculum)} tasks: {[f'{t.get_difficulty():.2f}' for t in small_curriculum]}")
    
    solver.train_on_curriculum(
        small_curriculum,
        timesteps_per_task=500,  # Small for demo
        sampling_strategy='uniform'
    )
    print("   - Training completed!")
    
    print("\n4. EVALUATING SOLVER...")

    # Test on some tasks of varying difficulty
    # (Note: Each evaluation needs to be done with a model trained on that task's environment)
    test_tasks = curriculum.get_by_difficulty('easy')[:2] + curriculum.get_by_difficulty('medium')[:1]

    print(f"   - Test results:")

    # Evaluate each task individually with appropriate model
    total_success_rate = 0
    num_evaluated = 0
    for i, task in enumerate(test_tasks):
        # Create environment for this task
        env_for_eval = create_env(task)
        # Create a solver just for this evaluation
        eval_solver = Solver(config, env_for_eval)
        # Briefly train on this task to set up the model
        eval_solver.train_on_task(task, timesteps=100)

        # Create evaluator for this specific solver
        eval_evaluator = Evaluator(eval_solver)
        task_result = eval_evaluator.evaluate_single_task(task, n_episodes=5)

        print(f"     • Task {i+1} (difficulty: {task.get_difficulty():.2f}): "
              f"success_rate={task_result.success_rate:.3f}, "
              f"avg_reward={task_result.avg_reward:.3f}")
        total_success_rate += task_result.success_rate
        num_evaluated += 1

    if num_evaluated > 0:
        avg_success_rate = total_success_rate / num_evaluated
        print(f"   - Average success rate: {avg_success_rate:.3f}")
    
    print("\n5. SAVING MODEL...")
    model_path = "demo_baseline_solver.zip"
    solver.save(model_path)
    print(f"   - Model saved to: {model_path}")
    
    print("\n6. LOADING MODEL...")
    # To load the model properly, we need to use the same environment type it was trained on
    # The model was trained on the last task in the curriculum, so let's create the appropriate env
    last_task = small_curriculum[-1]  # Last task from training
    last_task_env = create_env(last_task)
    loaded_solver = Solver.load(model_path, last_task_env, config)
    print("   - Model loaded successfully!")

    # Verify loaded solver works (evaluate on the same type of task it was trained on)
    loaded_evaluator = Evaluator(loaded_solver)
    loaded_results = loaded_evaluator.evaluate_single_task(last_task, n_episodes=3)
    print(f"   - Loaded model performance on training task: {loaded_results.success_rate:.3f}")
    
    print("\n7. CURRICULUM STATISTICS...")
    stats = curriculum.get_curriculum_stats()
    print(f"   - Total tasks: {stats['total_tasks']}")
    print(f"   - Avg difficulty: {stats['avg_difficulty']:.3f}")
    print(f"   - Grid size range: {stats['avg_grid_size']:.1f} avg")
    print(f"   - Objects range: {stats['avg_num_objects']:.1f} avg")
    
    # Difficulty breakdown
    for diff_level in ['easy', 'medium', 'hard', 'very_hard']:
        if diff_level in stats['tasks_by_difficulty']:
            level_stats = stats['tasks_by_difficulty'][diff_level]
            print(f"   - {diff_level.upper()}: {level_stats['count']} tasks, "
                  f"avg difficulty {level_stats['avg_difficulty']:.3f}")
    
    print("\n" + "=" * 60)
    print("DEMONSTRATION COMPLETE!")
    print("The AutoCurriculum baseline solver is ready to use.")
    print("=" * 60)


if __name__ == "__main__":
    main()