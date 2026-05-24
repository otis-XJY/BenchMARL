#!/usr/bin/env python3
"""
MAPPO Balance training using BenchMARL's standard result generation flow.

This script uses BenchMARL's Benchmark/Experiment API with JSON output (marl-eval format)
and BenchMARL's Plotting class for standardized evaluation.

Usage:
    # Single experiment
    python mappo_balance_benchmarl.py --profile improved --seeds 0

    # Multi-seed comparison (baseline vs improved)
    python mappo_balance_benchmarl.py --mode compare --seeds 0,1,2 --total_frames 200000

    # Plot only (from existing results)
    python mappo_balance_benchmarl.py --plot_only --results_dir ./outputs/benchmarl_balance
"""

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import torch

# Add BenchMARL to path
sys.path.insert(0, str(Path(__file__).parent / "BenchMARL"))

from benchmarl.algorithms import MappoConfig
from benchmarl.environments import VmasTask
from benchmarl.experiment import Experiment, ExperimentConfig
from benchmarl.models.mlp import MlpConfig

# Import reward shaping from existing script
from mappo_balance_improved import (
    BalanceTrainRewardTransform,
    TrainingRewardShapedTask,
    apply_task_overrides,
    parse_int_list,
    resolve_devices,
    safe_set,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="MAPPO Balance using BenchMARL standard flow."
    )

    parser.add_argument("--mode", choices=["baseline", "improved", "compare"], default="compare")
    parser.add_argument("--profile", choices=["baseline", "improved"], default=None,
                        help="Single profile mode (overrides --mode)")
    parser.add_argument("--seeds", type=str, default="0,1,2", help="Comma-separated seeds")
    parser.add_argument("--total_frames", type=int, default=200000)
    parser.add_argument("--save_folder", type=str, default=None,
                        help="Output folder (default: ./outputs/benchmarl_balance)")

    # Device options
    parser.add_argument("--train_device", type=str, default="cuda", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--sampling_device", type=str, default="cpu", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--buffer_device", type=str, default="cpu", choices=["auto", "cpu", "cuda", "disk"])

    # Baseline hyperparameters
    parser.add_argument("--frames_per_batch", type=int, default=2000)
    parser.add_argument("--n_envs", type=int, default=10)
    parser.add_argument("--minibatch_iters", type=int, default=10)
    parser.add_argument("--minibatch_size", type=int, default=500)
    parser.add_argument("--lr", type=float, default=None)

    # Improved hyperparameters
    parser.add_argument("--improved_frames_per_batch", type=int, default=4000)
    parser.add_argument("--improved_n_envs", type=int, default=40)
    parser.add_argument("--improved_lr", type=float, default=3e-4)
    parser.add_argument("--improved_clip_epsilon", type=float, default=0.15)
    parser.add_argument("--improved_entropy_coef", type=float, default=0.002)
    parser.add_argument("--improved_critic_coef", type=float, default=0.5)
    parser.add_argument("--improved_lambda", type=float, default=0.95)
    parser.add_argument("--improved_gamma", type=float, default=0.99)
    parser.add_argument("--improved_clip_grad_val", type=float, default=1.0)

    # Model architecture
    parser.add_argument("--actor_cells", type=str, default="256,256")
    parser.add_argument("--critic_cells", type=str, default="512,512")
    parser.add_argument("--activation_class", type=str, default="torch.nn.Tanh")

    # Reward shaping
    parser.add_argument("--no_reward_shaping", dest="reward_shaping", action="store_false")
    parser.set_defaults(reward_shaping=True)
    parser.add_argument("--shaping_coef", type=float, default=2.0)
    parser.add_argument("--action_penalty_coef", type=float, default=5e-4)

    # Task overrides
    parser.add_argument("--task_n_agents", type=int, default=None)
    parser.add_argument("--task_package_mass", type=float, default=None)

    # Plotting
    parser.add_argument("--plot_only", action="store_true", help="Only generate plots from existing results")
    parser.add_argument("--results_dir", type=str, default=None, help="Directory with JSON results for plotting")

    return parser


def create_experiment_config(args: argparse.Namespace, profile: str) -> ExperimentConfig:
    """Create experiment config for a given profile."""
    config = ExperimentConfig.get_from_yaml()

    # Devices
    train_device, sampling_device, buffer_device = resolve_devices(args, profile)
    config.sampling_device = sampling_device
    config.train_device = train_device
    config.buffer_device = buffer_device

    # Training duration
    config.max_n_iters = None
    config.max_n_frames = args.total_frames

    # Enable JSON output (marl-eval format)
    config.create_json = True
    config.loggers = []  # Disable wandb/csv logging for cleaner output

    # Evaluation
    config.evaluation = True
    config.evaluation_interval = max(args.frames_per_batch, 20000)
    config.evaluation_episodes = 5

    if profile == "baseline":
        config.on_policy_collected_frames_per_batch = args.frames_per_batch
        config.on_policy_n_envs_per_worker = args.n_envs
        config.on_policy_n_minibatch_iters = args.minibatch_iters
        config.on_policy_minibatch_size = args.minibatch_size

        if args.lr is not None:
            config.lr = args.lr

    elif profile == "improved":
        frames_per_batch = min(args.improved_frames_per_batch, args.total_frames)
        config.on_policy_collected_frames_per_batch = frames_per_batch
        config.on_policy_n_envs_per_worker = args.improved_n_envs
        config.on_policy_n_minibatch_iters = 15
        config.on_policy_minibatch_size = frames_per_batch  # Full-batch PPO

        config.lr = args.improved_lr
        config.gamma = args.improved_gamma
        config.clip_grad_norm = True
        config.clip_grad_val = args.improved_clip_grad_val
        config.share_policy_params = True
        config.prefer_continuous_actions = True

    return config


def create_algorithm_config(args: argparse.Namespace, profile: str) -> MappoConfig:
    """Create algorithm config for a given profile."""
    config = MappoConfig.get_from_yaml()

    if profile == "improved":
        safe_set(config, "share_param_critic", True)
        safe_set(config, "clip_epsilon", args.improved_clip_epsilon)
        safe_set(config, "entropy_coef", args.improved_entropy_coef)
        safe_set(config, "critic_coef", args.improved_critic_coef)
        safe_set(config, "loss_critic_type", "smooth_l1")
        safe_set(config, "lmbda", args.improved_lambda)
        safe_set(config, "use_tanh_normal", True)
        safe_set(config, "minibatch_advantage", True)

    return config


def create_model_configs(args: argparse.Namespace, profile: str):
    """Create actor and critic model configs."""
    actor_config = MlpConfig.get_from_yaml()
    critic_config = MlpConfig.get_from_yaml()

    if profile == "improved":
        actor_cells = parse_int_list(args.actor_cells)
        critic_cells = parse_int_list(args.critic_cells)

        safe_set(actor_config, "num_cells", actor_cells)
        safe_set(critic_config, "num_cells", critic_cells)

        # Set activation function
        import importlib
        parts = args.activation_class.rsplit('.', 1)
        if len(parts) == 1:
            module = torch.nn
            class_name = parts[0]
        else:
            module_name, class_name = parts
            module = importlib.import_module(module_name)
        activation_cls = getattr(module, class_name)

        safe_set(actor_config, "activation_class", activation_cls)
        safe_set(critic_config, "activation_class", activation_cls)

    return actor_config, critic_config


def create_task(args: argparse.Namespace, profile: str):
    """Create task with optional reward shaping."""
    task = VmasTask.BALANCE.get_from_yaml()
    apply_task_overrides(task, args)

    if profile == "improved" and args.reward_shaping:
        task = TrainingRewardShapedTask(
            base_task=task,
            gamma=args.improved_gamma,
            shaping_coef=args.shaping_coef,
            action_penalty_coef=args.action_penalty_coef,
        )

    return task


def run_single_experiment(
    args: argparse.Namespace,
    profile: str,
    seed: int,
    save_folder: Path,
) -> str:
    """Run a single experiment and return the JSON output path."""
    print(f"\n{'='*60}")
    print(f"Running: profile={profile}, seed={seed}")
    print(f"{'='*60}\n")

    # Create configs
    experiment_config = create_experiment_config(args, profile)
    experiment_config.save_folder = str(save_folder)

    algorithm_config = create_algorithm_config(args, profile)
    actor_config, critic_config = create_model_configs(args, profile)
    task = create_task(args, profile)

    # Create and run experiment
    experiment = Experiment(
        task=task,
        algorithm_config=algorithm_config,
        model_config=actor_config,
        critic_model_config=critic_config,
        seed=seed,
        config=experiment_config,
    )

    start_time = time.time()
    experiment.run()
    elapsed = time.time() - start_time

    # Get JSON output path
    json_path = str(Path(experiment.folder_name) / f"{experiment.name}.json")
    print(f"\nCompleted in {elapsed:.1f}s. Results: {json_path}")

    return json_path


def run_benchmark(args: argparse.Namespace) -> List[str]:
    """Run benchmark experiments and return JSON file paths."""
    seeds = [int(s) for s in args.seeds.split(",")]
    save_folder = Path(args.save_folder or "./outputs/benchmarl_balance")
    save_folder.mkdir(parents=True, exist_ok=True)

    # Determine profiles to run
    if args.profile:
        profiles = [args.profile]
    elif args.mode == "compare":
        profiles = ["baseline", "improved"]
    elif args.mode == "baseline":
        profiles = ["baseline"]
    else:
        profiles = ["improved"]

    json_files = []
    for profile in profiles:
        for seed in seeds:
            json_path = run_single_experiment(args, profile, seed, save_folder)
            json_files.append(json_path)

    return json_files


def generate_plots(json_files: List[str], output_dir: str):
    """Generate plots using BenchMARL's Plotting class."""
    try:
        from benchmarl.eval_results import load_and_merge_json_dicts, Plotting
        from matplotlib import pyplot as plt
    except ImportError as e:
        print(f"Warning: Could not import plotting utilities: {e}")
        print("Install marl-eval for standardized plots: pip install marl-eval")
        return

    print(f"\n{'='*60}")
    print("Generating plots...")
    print(f"{'='*60}\n")

    # Load and merge results
    raw_dict = load_and_merge_json_dicts(json_files)

    # Save merged dict for reference
    merged_path = os.path.join(output_dir, "merged_results.json")
    with open(merged_path, "w") as f:
        json.dump(raw_dict, f, indent=2)
    print(f"Merged results saved to: {merged_path}")

    # Process data
    processed_data = Plotting.process_data(raw_dict)

    # Create matrices
    env_name = "vmas"
    environment_comparison_matrix, sample_efficiency_matrix = Plotting.create_matrices(
        processed_data, env_name=env_name
    )

    # Generate plots
    plots_dir = os.path.join(output_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    # Performance profile
    fig1 = Plotting.performance_profile_figure(
        environment_comparison_matrix=environment_comparison_matrix
    )
    fig1.savefig(os.path.join(plots_dir, "performance_profile.png"), dpi=150, bbox_inches="tight")
    print(f"Saved: performance_profile.png")

    # Aggregate scores
    fig2 = Plotting.aggregate_scores(
        environment_comparison_matrix=environment_comparison_matrix
    )
    fig2.savefig(os.path.join(plots_dir, "aggregate_scores.png"), dpi=150, bbox_inches="tight")
    print(f"Saved: aggregate_scores.png")

    # Sample efficiency curves
    fig3 = Plotting.environemnt_sample_efficiency_curves(
        sample_effeciency_matrix=sample_efficiency_matrix
    )
    fig3.savefig(os.path.join(plots_dir, "sample_efficiency.png"), dpi=150, bbox_inches="tight")
    print(f"Saved: sample_efficiency.png")

    # Task-specific curves
    fig4 = Plotting.task_sample_efficiency_curves(
        processed_data=processed_data, env=env_name, task="balance"
    )
    fig4.savefig(os.path.join(plots_dir, "task_balance.png"), dpi=150, bbox_inches="tight")
    print(f"Saved: task_balance.png")

    # Probability of improvement (if comparing)
    if "baseline" in raw_dict.get("vmas", {}).get("balance", {}) and \
       "improved" in raw_dict.get("vmas", {}).get("balance", {}):
        fig5 = Plotting.probability_of_improvement(
            environment_comparison_matrix,
            algorithms_to_compare=[["improved", "baseline"]],
        )
        fig5.savefig(os.path.join(plots_dir, "probability_of_improvement.png"), dpi=150, bbox_inches="tight")
        print(f"Saved: probability_of_improvement.png")

    plt.close("all")
    print(f"\nAll plots saved to: {plots_dir}")


def main():
    args = build_parser().parse_args()

    if args.plot_only:
        # Plot only mode
        results_dir = args.results_dir or "./outputs/benchmarl_balance"
        json_files = []
        for root, _, files in os.walk(results_dir):
            for f in files:
                if f.endswith(".json") and "merged" not in f:
                    json_files.append(os.path.join(root, f))

        if not json_files:
            print(f"No JSON files found in {results_dir}")
            return

        generate_plots(json_files, results_dir)
    else:
        # Run experiments
        json_files = run_benchmark(args)

        # Generate plots
        output_dir = args.save_folder or "./outputs/benchmarl_balance"
        generate_plots(json_files, output_dir)


if __name__ == "__main__":
    main()
