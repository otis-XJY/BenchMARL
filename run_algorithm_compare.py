#!/usr/bin/env python3
"""
Multi-algorithm comparison on VMAS Balance task.

Usage:
    python run_algorithm_compare.py --config configs/07_algo_maddpg.yaml
    python run_algorithm_compare.py --config configs/07_algo_ippo.yaml
    python run_algorithm_compare.py --algo mappo --seeds 0,1,2 --total_frames 200000
"""

import argparse
import sys
import time
from pathlib import Path
from typing import List

import warnings

import torch
import yaml

from benchmarl.algorithms import (
    IppoConfig,
    MappoConfig,
    MaddpgConfig,
    MasacConfig,
    IsacConfig,
    QmixConfig,
    VdnConfig,
    IddpgConfig,
)
from benchmarl.environments import VmasTask
from benchmarl.experiment import Experiment, ExperimentConfig
from benchmarl.models.mlp import MlpConfig

ALGO_MAP = {
    "mappo": MappoConfig,
    "ippo": IppoConfig,
    "maddpg": MaddpgConfig,
    "masac": MasacConfig,
    "isac": IsacConfig,
    "qmix": QmixConfig,
    "vdn": VdnConfig,
    "iddpg": IddpgConfig,
}


def load_yaml(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def run_single(algo_name: str, seed: int, args, save_folder: Path) -> dict:
    """Run one algorithm + seed experiment."""
    algo_config_cls = ALGO_MAP[algo_name]
    algo_config = algo_config_cls.get_from_yaml()

    task = VmasTask.BALANCE.get_from_yaml()

    if args.task_n_agents is not None:
        task.config["n_agents"] = args.task_n_agents
    if args.task_package_mass is not None:
        task.config["package_mass"] = args.task_package_mass

    model_config = MlpConfig.get_from_yaml()
    critic_model_config = MlpConfig.get_from_yaml()

    experiment_config = ExperimentConfig.get_from_yaml()
    experiment_config.train_device = args.train_device
    experiment_config.sampling_device = args.sampling_device
    experiment_config.buffer_device = args.buffer_device
    experiment_config.max_n_iters = None
    experiment_config.max_n_frames = args.total_frames
    experiment_config.create_json = True
    experiment_config.loggers = ["csv"]
    experiment_config.evaluation = True
    experiment_config.evaluation_interval = args.eval_interval
    experiment_config.evaluation_episodes = args.eval_episodes
    experiment_config.evaluation_deterministic_actions = True
    experiment_config.evaluation_static = True
    experiment_config.render = True
    experiment_config.save_folder = str(save_folder)

    experiment_config.on_policy_collected_frames_per_batch = args.frames_per_batch
    experiment_config.on_policy_n_envs_per_worker = args.n_envs
    experiment_config.on_policy_n_minibatch_iters = args.minibatch_iters
    experiment_config.on_policy_minibatch_size = args.minibatch_size

    # Off-policy parameters (for MADDPG, MASAC, etc.)
    experiment_config.off_policy_collected_frames_per_batch = args.frames_per_batch
    experiment_config.off_policy_n_envs_per_worker = args.n_envs
    experiment_config.off_policy_n_optimizer_steps = args.minibatch_iters
    experiment_config.off_policy_train_batch_size = args.minibatch_size

    # Extra off-policy parameters from config
    if args.off_policy_init_random_frames is not None:
        experiment_config.off_policy_init_random_frames = args.off_policy_init_random_frames
    if args.off_policy_memory_size is not None:
        experiment_config.off_policy_memory_size = args.off_policy_memory_size

    # Exploration parameters
    if args.exploration_eps_init is not None:
        experiment_config.exploration_eps_init = args.exploration_eps_init
    if args.exploration_eps_end is not None:
        experiment_config.exploration_eps_end = args.exploration_eps_end

    if args.lr is not None:
        experiment_config.lr = args.lr

    run_dir = save_folder / f"{algo_name}_seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    experiment_config.save_folder = str(run_dir)

    # Check if render/video is actually supported
    if experiment_config.render:
        try:
            import torchvision.io
            if not hasattr(torchvision.io, "write_video"):
                warnings.warn("torchvision.io.write_video not available; disabling render.")
                experiment_config.render = False
        except ImportError:
            warnings.warn("torchvision not available; disabling render.")
            experiment_config.render = False

    experiment = Experiment(
        task=task,
        algorithm_config=algo_config,
        model_config=model_config,
        critic_model_config=critic_model_config,
        seed=seed,
        config=experiment_config,
    )

    print(f"\n{'='*60}")
    print(f">>> Algorithm  = {algo_name}")
    print(f">>> Seed       = {seed}")
    print(f">>> Device     = {args.train_device}")
    print(f">>> Frames     = {args.total_frames}")
    print(f">>> Folder     = {experiment.folder_name}")
    print(f"{'='*60}\n")

    start = time.perf_counter()
    experiment.run()
    elapsed = time.perf_counter() - start

    return {
        "algorithm": algo_name,
        "seed": seed,
        "wall_time_sec": elapsed,
        "run_dir": str(experiment.folder_name),
    }


def main():
    parser = argparse.ArgumentParser(description="Multi-algorithm comparison on VMAS Balance.")
    parser.add_argument("--config", type=str, default=None, help="YAML config file")
    parser.add_argument("--algo", type=str, default=None, choices=list(ALGO_MAP.keys()))
    parser.add_argument("--seeds", type=str, default="0,1,2")
    parser.add_argument("--total_frames", type=int, default=400000)
    parser.add_argument("--train_device", type=str, default="cuda:0")
    parser.add_argument("--sampling_device", type=str, default="cuda:0")
    parser.add_argument("--buffer_device", type=str, default="cuda:0")
    parser.add_argument("--frames_per_batch", type=int, default=2000)
    parser.add_argument("--n_envs", type=int, default=10)
    parser.add_argument("--minibatch_iters", type=int, default=10)
    parser.add_argument("--minibatch_size", type=int, default=500)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--eval_interval", type=int, default=20000)
    parser.add_argument("--eval_episodes", type=int, default=5)
    parser.add_argument("--task_n_agents", type=int, default=None)
    parser.add_argument("--task_package_mass", type=float, default=None)
    parser.add_argument("--save_folder", type=str, default=None)
    parser.add_argument("--output_root", type=str, default=None, help="Root output directory (overrides save_folder)")

    # Off-policy specific parameters
    parser.add_argument("--off_policy_init_random_frames", type=int, default=None)
    parser.add_argument("--off_policy_memory_size", type=int, default=None)

    # Exploration parameters
    parser.add_argument("--exploration_eps_init", type=float, default=None)
    parser.add_argument("--exploration_eps_end", type=float, default=None)

    # Pre-parse for --config
    known, _ = parser.parse_known_args()
    if known.config:
        cfg = load_yaml(known.config)
        defaults = {}
        for key in ("algo", "total_frames", "train_device", "sampling_device",
                     "buffer_device", "frames_per_batch", "n_envs", "minibatch_iters",
                     "minibatch_size", "lr", "eval_interval", "eval_episodes",
                     "task_n_agents", "task_package_mass", "save_folder",
                     "off_policy_init_random_frames", "off_policy_memory_size",
                     "exploration_eps_init", "exploration_eps_end"):
            if key in cfg:
                defaults[key] = cfg[key]
        if "seeds" in cfg:
            defaults["seeds"] = ",".join(str(s) for s in cfg["seeds"])
        parser.set_defaults(**defaults)

    args = parser.parse_args()

    if args.algo is None:
        print("Error: must specify --algo or provide it in YAML config")
        sys.exit(1)

    seeds = [int(s.strip()) for s in args.seeds.split(",")]

    base_dir = Path(__file__).resolve().parent

    # Determine save folder: output_root takes priority, then save_folder, then default
    if args.output_root:
        save_folder = Path(args.output_root) / f"algo_compare_{args.algo}"
    elif args.save_folder:
        save_folder = Path(args.save_folder)
    else:
        save_folder = base_dir / "outputs" / f"algo_compare_{args.algo}"
    save_folder.mkdir(parents=True, exist_ok=True)

    print(f">>> Output folder: {save_folder}")

    summaries = []
    for seed in seeds:
        summaries.append(run_single(args.algo, seed, args, save_folder))

    print(f"\n{'='*60}")
    print("RESULT SUMMARY")
    print(f"{'='*60}")
    for s in summaries:
        print(f"  {s['algorithm']:10s} seed={s['seed']}  time={s['wall_time_sec']:.1f}s")
    print(f"{'='*60}")
    print("Done.")


if __name__ == "__main__":
    main()
