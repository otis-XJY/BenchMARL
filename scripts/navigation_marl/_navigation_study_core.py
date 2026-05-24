# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Shared helpers for VMAS navigation ISAC/MADDPG study scripts."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Optional

import torch

from benchmarl.algorithms import IsacConfig, MaddpgConfig
from benchmarl.environments import VmasTask
from benchmarl.experiment import EpisodeCsvCallback, Experiment, ExperimentConfig
from benchmarl.models import MlpConfig
from benchmarl.utils import _read_yaml_config

REPO_ROOT = Path(__file__).resolve().parents[2]
CONF_MARL = REPO_ROOT / "benchmarl" / "conf_MARL"
CONF_MODEL_LAYERS = REPO_ROOT / "benchmarl" / "conf" / "model" / "layers"


def resolve_experiment_override_yaml(experiment_yaml: str) -> Path:
    """Resolve ``benchmarl/conf_MARL/experiment/<name>``; ``experiment_yaml`` must be a basename."""
    name = Path(experiment_yaml).name
    path = CONF_MARL / "experiment" / name
    if not path.is_file():
        raise FileNotFoundError(
            f"Experiment override yaml not found: {path} "
            f"(put your file under benchmarl/conf_MARL/experiment/)"
        )
    return path


def git_revision() -> Optional[str]:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT), text=True
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def load_navigation_experiment_config(
    max_n_frames_override: Optional[int] = None,
    train_device: Optional[str] = None,
    sampling_device: Optional[str] = None,
    buffer_device: str = "cpu",
    experiment_yaml: str = "navigation_marl.yaml",
) -> ExperimentConfig:
    base = _read_yaml_config(str(CONF_MARL / "experiment" / "base_experiment.yaml"))
    extra_path = resolve_experiment_override_yaml(experiment_yaml)
    extra = _read_yaml_config(str(extra_path))
    base.update(extra)
    if max_n_frames_override is not None:
        base["max_n_frames"] = max_n_frames_override

    if train_device is None or sampling_device is None:
        if torch.cuda.is_available():
            dev = "cuda:0"
        else:
            dev = "cpu"
        train_device = train_device or dev
        sampling_device = sampling_device or dev
    base["train_device"] = train_device
    base["sampling_device"] = sampling_device
    base["buffer_device"] = buffer_device
    return ExperimentConfig(**base)


def run_single_experiment(
    algo: str,
    seed: int,
    output_dir: Path,
    *,
    max_n_frames_override: Optional[int],
    n_agents: int,
    max_steps: int,
    train_device: Optional[str] = None,
    sampling_device: Optional[str] = None,
    parallel_meta: Optional[dict] = None,
    experiment_yaml: str = "navigation_marl.yaml",
) -> None:
    """Run one (algorithm, seed) experiment."""
    algo_l = algo.lower()
    if algo_l == "isac":
        algo_cfg = IsacConfig.get_from_yaml()
    elif algo_l == "maddpg":
        algo_cfg = MaddpgConfig.get_from_yaml()
    else:
        raise ValueError(f"Unknown algorithm {algo!r}, expected isac or maddpg")

    exp_conf = load_navigation_experiment_config(
        max_n_frames_override,
        train_device=train_device,
        sampling_device=sampling_device,
        experiment_yaml=experiment_yaml,
    )
    run_root = (output_dir / algo_l / f"seed_{seed}").resolve()
    run_root.mkdir(parents=True, exist_ok=True)
    exp_conf.save_folder = str(run_root)

    task = VmasTask.NAVIGATION.get_from_yaml()
    task.config["max_steps"] = max_steps
    task.config["n_agents"] = n_agents

    # Keep default behavior for existing studies, but allow a larger MLP for the
    # dedicated hi10m navigation sweep without changing global defaults.
    exp_name = Path(experiment_yaml).name
    if exp_name in (
        "navigation_marl_multi_isac_hi10m.yaml",
        "navigation_marl_multi_maddpg_hi10m.yaml",
        "navigation_marl_multi_maddpg_stable10m.yaml",
    ):
        mlp_path = str((CONF_MODEL_LAYERS / "mlp_navigation_large.yaml").resolve())
        model_cfg = MlpConfig.get_from_yaml(mlp_path)
        critic_cfg = MlpConfig.get_from_yaml(mlp_path)
    else:
        model_cfg = MlpConfig.get_from_yaml()
        critic_cfg = MlpConfig.get_from_yaml()

    manifest = {
        "algorithm": algo_l,
        "seed": seed,
        "experiment_yaml": Path(experiment_yaml).name,
        "max_steps": max_steps,
        "n_agents": n_agents,
        "max_n_frames": exp_conf.max_n_frames,
        "off_policy_collected_frames_per_batch": exp_conf.off_policy_collected_frames_per_batch,
        "off_policy_train_batch_size": exp_conf.off_policy_train_batch_size,
        "off_policy_memory_size": exp_conf.off_policy_memory_size,
        "off_policy_n_optimizer_steps": exp_conf.off_policy_n_optimizer_steps,
        "evaluation_interval": exp_conf.evaluation_interval,
        "loggers": exp_conf.loggers,
        "render": exp_conf.render,
        "train_device": exp_conf.train_device,
        "sampling_device": exp_conf.sampling_device,
        "git_rev": git_revision(),
    }
    if parallel_meta is not None:
        manifest["parallel"] = parallel_meta
    (run_root / "runs_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    exp = Experiment(
        task=task,
        algorithm_config=algo_cfg,
        model_config=model_cfg,
        critic_model_config=critic_cfg,
        seed=seed,
        config=exp_conf,
        callbacks=[EpisodeCsvCallback()],
    )
    exp.run()
