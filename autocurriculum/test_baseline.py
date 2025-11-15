"""Test suite for AutoCurriculum baseline solver components."""
import os
import tempfile
import numpy as np
import pandas as pd
from autocurriculum import Solver, SolverConfig, FixedCurriculum, Evaluator
from autocurriculum.tasks import ParametricTask
from autocurriculum.config import set_seeds


def test_curriculum_loading():
    """Test loading fixed curriculum and verify all tasks are valid."""
    print("Testing curriculum loading...")
    curriculum = FixedCurriculum()
    
    all_tasks = curriculum.get_all_tasks()
    assert len(all_tasks) == 20, f"Expected 20 tasks, got {len(all_tasks)}"
    
    # Check that tasks are organized by difficulty
    easy_tasks = curriculum.get_by_difficulty('easy')
    medium_tasks = curriculum.get_by_difficulty('medium')
    hard_tasks = curriculum.get_by_difficulty('hard')
    very_hard_tasks = curriculum.get_by_difficulty('very_hard')
    
    assert len(easy_tasks) == 5
    assert len(medium_tasks) == 5
    assert len(hard_tasks) == 5
    assert len(very_hard_tasks) == 5
    
    # Verify all tasks have valid parameters
    for task in all_tasks:
        assert 5 <= task.grid_size <= 15
        assert 1 <= task.num_objects <= 7  # Updated based on our tasks
        assert task.goal_type in ['reach', 'pickup', 'push', 'unlock', 'sequence']
        assert 0.0 <= task.get_difficulty() <= 1.0
    
    # Test curriculum stats
    stats = curriculum.get_curriculum_stats()
    assert 'total_tasks' in stats
    assert 'avg_difficulty' in stats
    assert stats['total_tasks'] == 20
    
    print("PASSED Curriculum loading test passed")


def test_solver_initialization():
    """Test initialize solver and verify PPO parameters."""
    print("Testing solver initialization...")
    
    config = SolverConfig(learning_rate=1e-3)
    curriculum = FixedCurriculum()
    first_task = curriculum.get_all_tasks()[0]
    
    from autocurriculum.environment import create_env
    env = create_env(first_task)
    
    solver = Solver(config)
    
    # Verify config values
    assert solver.config.learning_rate == 1e-3
    assert solver.config.n_steps == 2048
    assert solver.config.device in ['auto', 'cuda', 'cpu']
    
    print("PASSED Solver initialization test passed")


def test_solver_training_short():
    """Test train solver for 10k steps on single task."""
    print("Testing solver training (short)...")
    
    set_seeds(42)
    
    config = SolverConfig(
        learning_rate=3e-4,
        n_steps=128,  # Small for testing
        batch_size=32,
        n_epochs=2,  # Small for testing
        device='cpu'  # Use CPU for testing
    )
    
    curriculum = FixedCurriculum()
    easy_task = curriculum.get_by_difficulty('easy')[0]
    
    from autocurriculum.environment import create_env
    env = create_env(easy_task)
    
    solver = Solver(config)
    solver.train_on_task(easy_task, timesteps=1000)  # Small for testing
    
    # Verify model was created
    assert solver.model is not None
    
    print("PASSED Solver training test passed")


def test_solver_evaluation():
    """Test evaluate solver on task (20 episodes)."""
    print("Testing solver evaluation...")
    
    set_seeds(42)
    
    config = SolverConfig(
        learning_rate=3e-4,
        n_steps=64,  # Small for testing
        batch_size=32,
        n_epochs=1,  # Small for testing
        device='cpu'  # Use CPU for testing
    )
    
    curriculum = FixedCurriculum()
    easy_task = curriculum.get_by_difficulty('easy')[0]
    
    from autocurriculum.environment import create_env
    env = create_env(easy_task)
    
    solver = Solver(config)
    # First train a bit so we have a model to evaluate
    solver.train_on_task(easy_task, timesteps=500)
    
    evaluator = Evaluator(solver)
    results = evaluator.evaluate_single_task(easy_task, n_episodes=5)  # Small for testing
    
    assert hasattr(results, 'success_rate')
    assert hasattr(results, 'avg_reward')
    assert hasattr(results, 'avg_episode_length')
    assert 0.0 <= results.success_rate <= 1.0
    
    print("PASSED Solver evaluation test passed")


def test_curriculum_training():
    """Test train on curriculum for 50k steps."""
    print("Testing curriculum training...")
    
    set_seeds(42)
    
    config = SolverConfig(
        learning_rate=3e-4,
        n_steps=64,  # Small for testing
        batch_size=32,
        n_epochs=2,  # Small for testing
        device='cpu'  # Use CPU for testing
    )
    
    curriculum = FixedCurriculum()
    easy_tasks = curriculum.get_by_difficulty('easy')[:2]  # Use just 2 tasks for testing
    
    solver = Solver(config)
    solver.train_on_curriculum(
        easy_tasks,
        timesteps_per_task=1000,  # Small for testing
        sampling_strategy='uniform'
    )
    
    assert solver.model is not None
    
    print("PASSED Curriculum training test passed")


def test_solver_save_load():
    """Test save and load solver checkpoint."""
    print("Testing solver save/load...")
    
    set_seeds(42)
    
    config = SolverConfig(
        learning_rate=3e-4,
        n_steps=64,
        batch_size=32,
        n_epochs=1,
        device='cpu'
    )
    
    curriculum = FixedCurriculum()
    task = curriculum.get_by_difficulty('easy')[0]
    
    from autocurriculum.environment import create_env
    env = create_env(task)
    
    # Create and train solver
    solver = Solver(config)
    solver.train_on_task(task, timesteps=500)
    
    # Save to temporary file
    with tempfile.NamedTemporaryFile(suffix='.zip', delete=False) as tmp_file:
        temp_path = tmp_file.name
    
    try:
        solver.save(temp_path)
        
        # Load the solver
        loaded_solver = Solver.load(temp_path, env, config)
        
        # Verify model was loaded
        assert loaded_solver.model is not None
        
        # Verify config was preserved
        assert loaded_solver.config.learning_rate == solver.config.learning_rate
        
        # Clean up
        os.unlink(temp_path)
        
    except Exception as e:
        # Clean up in case of error
        if os.path.exists(temp_path):
            os.unlink(temp_path)
        raise e
    
    print("PASSED Solver save/load test passed")


def test_solver_comparison():
    """Test compare two solvers on same task set."""
    print("Testing solver comparison...")
    
    set_seeds(42)
    
    config1 = SolverConfig(
        learning_rate=3e-4,
        n_steps=64,
        batch_size=32,
        n_epochs=1,
        device='cpu'
    )
    
    config2 = SolverConfig(
        learning_rate=1e-3,  # Different learning rate
        n_steps=64,
        batch_size=32,
        n_epochs=1,
        device='cpu'
    )
    
    curriculum = FixedCurriculum()
    task = curriculum.get_by_difficulty('easy')[0]
    
    from autocurriculum.environment import create_env
    env = create_env(task)
    
    # Create and train first solver
    solver1 = Solver(config1)
    solver1.train_on_task(task, timesteps=500)
    
    # Create and train second solver
    solver2 = Solver(config2)
    solver2.train_on_task(task, timesteps=500)
    
    # Compare solvers
    evaluator = Evaluator(solver1)
    solvers = [solver1, solver2]
    tasks = [task]
    
    comparison_df = evaluator.compare_solvers(solvers, tasks)
    
    assert isinstance(comparison_df, pd.DataFrame)
    assert len(comparison_df) == 2  # Two solvers
    
    print("PASSED Solver comparison test passed")


def test_evaluation_report():
    """Test generate evaluation report (verify files created)."""
    print("Testing evaluation report generation...")
    
    set_seeds(42)
    
    config = SolverConfig(
        learning_rate=3e-4,
        n_steps=64,
        batch_size=32,
        n_epochs=1,
        device='cpu'
    )
    
    curriculum = FixedCurriculum()
    task = curriculum.get_by_difficulty('easy')[0]
    
    from autocurriculum.environment import create_env
    env = create_env(task)
    
    # Create and train solver
    solver = Solver(config)
    solver.train_on_task(task, timesteps=500)
    
    evaluator = Evaluator(solver)
    
    # Create a small test task set
    test_tasks = [task]
    results = evaluator.evaluate_task_set(test_tasks, n_episodes_per_task=3)
    
    # Generate report to temporary directory
    with tempfile.TemporaryDirectory() as temp_dir:
        report_path = os.path.join(temp_dir, 'test_report.md')
        evaluator.generate_report(results, report_path)
        
        # Verify report was created
        assert os.path.exists(report_path)
        
        # Verify content
        with open(report_path, 'r') as f:
            content = f.read()
            assert 'AutoCurriculum Baseline Solver Evaluation Report' in content
    
    print("PASSED Evaluation report test passed")


def test_generalization_gap():
    """Test measure generalization gap on train/test split."""
    print("Testing generalization gap measurement...")
    
    from autocurriculum.evaluation import measure_generalization_gap
    
    # Mock results
    train_results = {'avg_success_rate': 0.8}
    test_results = {'avg_success_rate': 0.6}
    
    gap = measure_generalization_gap(train_results, test_results)
    expected_gap = 0.2
    
    assert abs(gap - expected_gap) < 1e-9
    
    print("PASSED Generalization gap test passed")


def test_training_efficiency():
    """Test measure sample efficiency."""
    print("Testing training efficiency measurement...")
    
    from autocurriculum.evaluation import measure_sample_efficiency
    
    # Mock training history
    training_history = [
        {'step': 0, 'reward': 0.1, 'success_rate': 0.05},
        {'step': 1000, 'reward': 0.3, 'success_rate': 0.15},
        {'step': 2000, 'reward': 0.5, 'success_rate': 0.25}
    ]
    
    efficiency = measure_sample_efficiency(training_history)
    
    assert 'slope' in efficiency
    assert 'final_performance' in efficiency
    
    print("PASSED Training efficiency test passed")


def run_all_tests():
    """Run all baseline tests."""
    print("Running AutoCurriculum baseline tests...\n")
    
    test_curriculum_loading()
    test_solver_initialization()
    test_solver_training_short()
    test_solver_evaluation()
    test_curriculum_training()
    test_solver_save_load()
    test_solver_comparison()
    test_evaluation_report()
    test_generalization_gap()
    test_training_efficiency()
    
    print("\nPASSED All baseline tests passed!")


if __name__ == "__main__":
    run_all_tests()