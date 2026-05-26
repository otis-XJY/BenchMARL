#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Improved MAPPO for BenchMARL + VMAS Balance.

Usage examples:
    python mappo_balance_improved.py --mode compare --total_frames 200000

    python mappo_balance_improved.py --mode compare --seeds 0,1,2 --total_frames 500000

    python mappo_balance_improved.py --mode improved --tensorboard --total_frames 300000

Notes:
    - baseline 尽量保持原 mappo_treain.docx 的主要超参数。
    - improved 默认使用：
        1) 更稳定的 PPO/MAPPO 损失超参数；
        2) 训练阶段 reward shaping，不改变 evaluation 的原始环境 reward；
        3) 更大的向量化采样 batch；
        4) full-batch PPO update，减少多智能体非平稳性和训练开销。
"""

import argparse
import copy
import csv
import gc
import json
import math
import os
import shutil
import time
import warnings
import yaml
from dataclasses import dataclass, MISSING
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Type

import torch
from tensordict import TensorDictBase
from torch import nn

try:
    from torchrl.envs.transforms import Compose, Transform
except Exception:  # pragma: no cover
    from torchrl.envs import Compose, Transform

from benchmarl.algorithms import MappoConfig
from benchmarl.environments import VmasTask

try:
    from benchmarl.environments.common import TaskClass
except Exception:  # pragma: no cover
    from benchmarl.environments import TaskClass

from benchmarl.experiment import Experiment, ExperimentConfig
from benchmarl.experiment.callback import Callback
from benchmarl.models.common import Model, ModelConfig
from benchmarl.models.mlp import MlpConfig


# ---------------------------------------------------------------------------
# Monkey-patch: provide torchvision.io.write_video via PyAV if the installed
# torchvision build was compiled without video support.
# ---------------------------------------------------------------------------
def _ensure_write_video():
    try:
        import torchvision.io
        if hasattr(torchvision.io, "write_video"):
            return  # already available
    except ImportError:
        pass

    try:
        import av
        import numpy as np

        def _write_video_av(filepath, vid_array, fps=25, **kwargs):
            """Write a [T, H, W, C] uint8 array to MP4 via PyAV."""
            if isinstance(vid_array, torch.Tensor):
                vid_array = vid_array.cpu().numpy()
            vid_array = np.asarray(vid_array)
            if vid_array.dtype != np.uint8:
                vid_array = vid_array.clip(0, 255).astype(np.uint8)
            t, h, w, c = vid_array.shape
            container = av.open(filepath, mode="w")
            stream = container.add_stream("h264", rate=int(fps))
            stream.width = w
            stream.height = h
            stream.pix_fmt = "yuv420p"
            for frame_idx in range(t):
                frame = av.VideoFrame.from_ndarray(vid_array[frame_idx], format="rgb24")
                for packet in stream.encode(frame):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
            container.close()

        import torchvision.io
        torchvision.io.write_video = _write_video_av
    except ImportError:
        pass


_ensure_write_video()


# ---------------------------------------------------------------------
# 1. Training-only reward shaping transform
# ---------------------------------------------------------------------


class BalanceTrainRewardTransform(Transform):
    """
    Training-only potential-based stability shaping for VMAS Balance.

    It modifies reward during training collection only when inserted through
    TaskClass.get_reward_sum_transform(). The test/evaluation env in BenchMARL
    does NOT use get_reward_sum_transform(), so eval reward remains original.

    VMAS Balance observation layout from scenario:
        0:2   agent position
        2:4   agent velocity
        4:6   agent_pos - package_pos
        6:8   agent_pos - line_pos
        8:10  package_pos - goal_pos
        10:12 package velocity
        12:14 line velocity
        14    line angular velocity
        15    line rotation mod pi
    """

    def __init__(
        self,
        group: str = "agents",
        gamma: float = 0.99,
        potential_coef: float = 2.0,
        tilt_weight: float = 1.0,
        angular_weight: float = 0.10,
        center_weight: float = 0.50,
        action_penalty_coef: float = 5e-4,
    ):
        super().__init__(in_keys=[], out_keys=[])
        self.group = group
        self.gamma = float(gamma)
        self.potential_coef = float(potential_coef)
        self.tilt_weight = float(tilt_weight)
        self.angular_weight = float(angular_weight)
        self.center_weight = float(center_weight)
        self.action_penalty_coef = float(action_penalty_coef)

    @property
    def reward_key(self) -> Tuple[str, str]:
        return self.group, "reward"

    @property
    def obs_key(self) -> Tuple[str, str]:
        return self.group, "observation"

    @property
    def action_key(self) -> Tuple[str, str]:
        return self.group, "action"

    def _potential(self, obs: torch.Tensor) -> torch.Tensor:
        if obs is None or obs.shape[-1] < 16 or obs.shape[-2] < 1:
            raise ValueError("Unexpected VMAS Balance observation shape.")

        first_agent_obs = obs[..., 0, :]

        line_ang_vel = first_agent_obs[..., 14].abs()

        line_rot = torch.remainder(first_agent_obs[..., 15], math.pi)
        line_tilt = torch.minimum(line_rot.abs(), (math.pi - line_rot).abs())

        # package_pos - line_pos = (agent_pos - line_pos) - (agent_pos - package_pos)
        package_minus_line = obs[..., :, 6:8] - obs[..., :, 4:6]
        package_line_x = package_minus_line[..., 0].mean(dim=-1).abs()

        # Higher potential means a more stable state.
        return -(
            self.tilt_weight * line_tilt
            + self.angular_weight * line_ang_vel
            + self.center_weight * package_line_x
        )

    def _action_penalty(self, tensordict: TensorDictBase) -> Optional[torch.Tensor]:
        if self.action_penalty_coef <= 0:
            return None

        action = tensordict.get(self.action_key, default=None)
        if action is None or not torch.is_floating_point(action):
            return None

        # For continuous VMAS actions: shape usually [..., n_agents, action_dim]
        if action.ndim >= 2:
            penalty = action.pow(2).mean(dim=(-2, -1))
        else:
            penalty = action.pow(2).mean(dim=-1)

        return -self.action_penalty_coef * penalty

    def _step(
        self,
        tensordict: TensorDictBase,
        next_tensordict: TensorDictBase,
    ) -> TensorDictBase:
        reward = next_tensordict.get(self.reward_key, default=None)
        obs = tensordict.get(self.obs_key, default=None)
        next_obs = next_tensordict.get(self.obs_key, default=None)

        if reward is None or obs is None or next_obs is None:
            return next_tensordict

        try:
            phi_now = self._potential(obs)
            phi_next = self._potential(next_obs)
        except Exception:
            return next_tensordict

        bonus = self.potential_coef * (self.gamma * phi_next - phi_now)

        action_penalty = self._action_penalty(tensordict)
        if action_penalty is not None:
            bonus = bonus + action_penalty

        while bonus.ndim < reward.ndim:
            bonus = bonus.unsqueeze(-1)

        next_tensordict.set(self.reward_key, reward + bonus)
        return next_tensordict


class TrainingRewardShapedTask(TaskClass):
    """
    Wrap a BenchMARL TaskClass.

    Only training reward is changed, because BenchMARL appends
    get_reward_sum_transform() only to the training env. Evaluation env uses
    get_env_transforms() only, so evaluation reward remains the original VMAS reward.
    """

    def __init__(
        self,
        base_task: TaskClass,
        gamma: float,
        shaping_coef: float,
        action_penalty_coef: float,
    ):
        super().__init__(name=base_task.name, config=copy.deepcopy(base_task.config))
        self.base_task = base_task
        self.gamma = float(gamma)
        self.shaping_coef = float(shaping_coef)
        self.action_penalty_coef = float(action_penalty_coef)

    def get_env_fun(self, num_envs, continuous_actions, seed, device):
        return self.base_task.get_env_fun(
            num_envs=num_envs,
            continuous_actions=continuous_actions,
            seed=seed,
            device=device,
        )

    def supports_continuous_actions(self) -> bool:
        return self.base_task.supports_continuous_actions()

    def supports_discrete_actions(self) -> bool:
        return self.base_task.supports_discrete_actions()

    def max_steps(self, env) -> int:
        return self.base_task.max_steps(env)

    def has_render(self, env) -> bool:
        return self.base_task.has_render(env)

    def group_map(self, env) -> Dict[str, List[str]]:
        return self.base_task.group_map(env)

    def observation_spec(self, env):
        return self.base_task.observation_spec(env)

    def info_spec(self, env):
        return self.base_task.info_spec(env)

    def state_spec(self, env):
        return self.base_task.state_spec(env)

    def action_spec(self, env):
        return self.base_task.action_spec(env)

    def action_mask_spec(self, env):
        return self.base_task.action_mask_spec(env)

    @staticmethod
    def env_name() -> str:
        return "vmas"

    def log_info(self, batch: TensorDictBase) -> Dict[str, float]:
        return self.base_task.log_info(batch)

    def get_env_transforms(self, env):
        return list(self.base_task.get_env_transforms(env))

    def get_reward_sum_transform(self, env):
        base_reward_sum = self.base_task.get_reward_sum_transform(env)
        shaping = BalanceTrainRewardTransform(
            group="agents",
            gamma=self.gamma,
            potential_coef=self.shaping_coef,
            action_penalty_coef=self.action_penalty_coef,
        )
        return Compose(shaping, base_reward_sum)

    def get_replay_buffer_transforms(self, env, group: Optional[str] = None):
        try:
            return self.base_task.get_replay_buffer_transforms(env, group)
        except TypeError:
            return self.base_task.get_replay_buffer_transforms(env)

    @staticmethod
    def render_callback(experiment, env, data):
        try:
            return env.render(mode="rgb_array")
        except TypeError:
            return env.render()


# ---------------------------------------------------------------------
# 2. Utilities
# ---------------------------------------------------------------------


def safe_set(obj: Any, name: str, value: Any) -> bool:
    if hasattr(obj, name):
        setattr(obj, name, value)
        return True
    return False


def parse_int_list(text: str) -> List[int]:
    text = text.strip().replace("[", "").replace("]", "")
    if not text:
        raise ValueError("Empty layer list.")
    return [int(x.strip()) for x in text.split(",") if x.strip()]


def parse_seeds(args: argparse.Namespace) -> List[int]:
    if args.seeds is None or not args.seeds.strip():
        return [args.seed]
    return [int(s.strip()) for s in args.seeds.split(",") if s.strip()]


def resolve_device_choice(choice: str, role: str) -> str:
    if choice == "disk":
        return "disk"
    if choice == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if choice == "cuda" and not torch.cuda.is_available():
        print(f"[WARN] {role}=cuda requested but CUDA is unavailable; fallback to cpu.")
        return "cpu"
    return choice


def resolve_devices(args: argparse.Namespace, profile: str) -> Tuple[str, str, str]:
    train_device = resolve_device_choice(args.train_device, "train_device")
    sampling_device = resolve_device_choice(args.sampling_device, "sampling_device")
    buffer_device = resolve_device_choice(args.buffer_device, "buffer_device")

    if (
        profile == "improved"
        and args.improved_auto_device
        and torch.cuda.is_available()
        and args.train_device in ("auto", "cuda")
    ):
        train_device = "cuda"
        sampling_device = "cuda"
        if args.buffer_device != "disk":
            buffer_device = "cuda"

    return train_device, sampling_device, buffer_device


def align_interval(interval: int, frames_per_batch: int, name: str, auto_fix: bool) -> int:
    if interval <= 0:
        return frames_per_batch
    if interval % frames_per_batch == 0:
        return interval
    if not auto_fix:
        raise ValueError(
            f"{name} ({interval}) must be a multiple of frames_per_batch "
            f"({frames_per_batch})."
        )
    new_interval = math.ceil(interval / frames_per_batch) * frames_per_batch
    print(
        f"[WARN] {name}={interval} is not divisible by frames_per_batch="
        f"{frames_per_batch}; auto changed to {new_interval}."
    )
    return new_interval


def apply_task_overrides(task: TaskClass, args: argparse.Namespace) -> None:
    if args.task_n_agents is not None:
        task.config["n_agents"] = args.task_n_agents
    if args.task_package_mass is not None:
        task.config["package_mass"] = args.task_package_mass
    if args.random_package_pos_on_line is not None:
        task.config["random_package_pos_on_line"] = args.random_package_pos_on_line


def maybe_float(x: Any) -> Optional[float]:
    try:
        if x is None or x == "":
            return None
        return float(x)
    except Exception:
        return None


def is_eval_return_metric(name: str) -> bool:
    s = name.lower().replace("/", "_").replace("-", "_")
    if "eval" not in s:
        return False
    good = (
        "episode_reward_mean" in s
        or ("episode" in s and "reward" in s and "mean" in s)
        or ("return" in s and "mean" in s)
    )
    return good


def collect_json_eval_returns(obj: Any, out: List[Tuple[Optional[float], float, str]], path=()):
    if isinstance(obj, dict):
        if path and path[-1] == "absolute_metrics":
            return
        if "return" in obj and isinstance(obj["return"], list):
            vals = [maybe_float(v) for v in obj["return"]]
            vals = [v for v in vals if v is not None]
            if vals:
                step = maybe_float(obj.get("step_count"))
                out.append((step, sum(vals) / len(vals), "json:return_mean"))
        for k, v in obj.items():
            collect_json_eval_returns(v, out, path + (str(k),))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            collect_json_eval_returns(v, out, path + (str(i),))


def summarize_run(run_dir: Path) -> Dict[str, Any]:
    records: List[Tuple[Optional[float], float, str]] = []

    for json_file in run_dir.rglob("*.json"):
        try:
            with open(json_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            collect_json_eval_returns(data, records)
        except Exception:
            pass

    for csv_file in run_dir.rglob("*.csv"):
        try:
            with open(csv_file, "r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                if reader.fieldnames is None:
                    continue
                lower_fields = {c.lower(): c for c in reader.fieldnames}

                # Long scalar format: step, key/tag/name, value
                metric_col = None
                for cand in ("key", "tag", "name", "metric"):
                    if cand in lower_fields:
                        metric_col = lower_fields[cand]
                        break

                value_col = None
                for cand in ("value", "scalar"):
                    if cand in lower_fields:
                        value_col = lower_fields[cand]
                        break

                step_col = None
                for cand in ("step", "global_step", "counter", "counters_total_frames"):
                    if cand in lower_fields:
                        step_col = lower_fields[cand]
                        break

                for row in reader:
                    if metric_col is not None and value_col is not None:
                        metric_name = row.get(metric_col, "")
                        if is_eval_return_metric(metric_name):
                            val = maybe_float(row.get(value_col))
                            step = maybe_float(row.get(step_col)) if step_col else None
                            if val is not None:
                                records.append((step, val, f"csv:{metric_name}"))
                    else:
                        for col, raw in row.items():
                            if is_eval_return_metric(col):
                                val = maybe_float(raw)
                                step = maybe_float(row.get(step_col)) if step_col else None
                                if val is not None:
                                    records.append((step, val, f"csv:{col}"))
        except Exception:
            pass

    if not records:
        return {
            "best_eval": None,
            "final_eval": None,
            "num_eval_points": 0,
            "metric_source": "not_found",
        }

    # Prefer chronological order when step exists.
    records_sorted = sorted(
        enumerate(records),
        key=lambda p: (
            float("inf") if p[1][0] is None else p[1][0],
            p[0],
        ),
    )
    ordered = [r for _, r in records_sorted]
    vals = [r[1] for r in ordered]
    best_idx = max(range(len(vals)), key=lambda i: vals[i])

    return {
        "best_eval": vals[best_idx],
        "final_eval": vals[-1],
        "num_eval_points": len(vals),
        "metric_source": ordered[best_idx][2],
    }


# ---------------------------------------------------------------------
# 3. Callbacks
# ---------------------------------------------------------------------


class AdvantageNormCallback(Callback):
    """Enable per-minibatch advantage normalization in the PPO loss.

    BenchMARL hardcodes normalize_advantage=False in Mappo._get_loss().
    This callback flips it to True after the loss module is created.
    """

    def on_setup(self):
        for group, loss in self.experiment.losses.items():
            if hasattr(loss, "normalize_advantage"):
                loss.normalize_advantage = True
            # In MARL, advantage has an agent dimension; exclude it from
            # normalization statistics so each agent is normalized independently.
            if hasattr(loss, "normalize_advantage_exclude_dims"):
                loss.normalize_advantage_exclude_dims = (-2,)


class AdaptiveEntropyCallback(Callback):
    """Dynamically adjust entropy coefficient based on observation ambiguity.

    Inspired by ERPPO (arXiv:2605.13131). When the system is in a highly
    uncertain state (large tilt, high angular velocity), apply stronger
    entropy regularization to encourage exploration. When near-balanced,
    apply weaker regularization to stabilize.
    """

    def __init__(
        self,
        base_entropy: float = 0.002,
        max_entropy: float = 0.01,
        min_entropy: float = 0.0005,
        tilt_weight: float = 1.0,
        angvel_weight: float = 0.5,
    ):
        super().__init__()
        self.base_entropy = base_entropy
        self.max_entropy = max_entropy
        self.min_entropy = min_entropy
        self.tilt_weight = tilt_weight
        self.angvel_weight = angvel_weight

    def _compute_ambiguity(self, batch: TensorDictBase) -> float:
        """Compute normalized ambiguity score from observations."""
        obs = batch.get(("agents", "observation"), None)
        if obs is None:
            return 0.5
        first_agent_obs = obs[..., 0, :]
        if first_agent_obs.shape[-1] < 16:
            return 0.5

        line_rot = torch.remainder(first_agent_obs[..., 15], math.pi)
        line_tilt = torch.minimum(line_rot.abs(), (math.pi - line_rot).abs())
        ang_vel = first_agent_obs[..., 14].abs()

        tilt_score = (line_tilt / (math.pi / 2)).clamp(0, 1).mean().item()
        angvel_score = (ang_vel / 2.0).clamp(0, 1).mean().item()

        ambiguity = self.tilt_weight * tilt_score + self.angvel_weight * angvel_score
        return min(ambiguity, 1.0)

    def on_batch_collected(self, batch: TensorDictBase):
        ambiguity = self._compute_ambiguity(batch)
        entropy_coef = self.min_entropy + ambiguity * (
            self.max_entropy - self.min_entropy
        )

        for group, loss in self.experiment.losses.items():
            if hasattr(loss, "entropy_coeff"):
                loss.entropy_coeff.fill_(entropy_coef)


class EarlyStoppingCallback(Callback):
    """Stop training when eval reward drops significantly from peak.

    Monitors evaluation rollouts and tracks the best mean reward.
    If the reward has not improved by `min_delta` for `patience`
    consecutive evaluations, training stops early by capping max_n_frames.
    """

    def __init__(
        self,
        patience: int = 5,
        min_delta: float = 1.0,
        restore_best: bool = True,
    ):
        super().__init__()
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best = restore_best
        self.best_reward = -float("inf")
        self.best_frames = 0
        self.wait = 0
        self.stopped = False

    def on_evaluation_end(self, rollouts):
        if self.stopped:
            return

        # Compute mean reward from evaluation rollouts
        rewards = []
        for r in rollouts:
            reward_key = None
            for key in r.keys(include_nested=True):
                if "reward" in str(key).lower() and "episode" not in str(key).lower():
                    reward_key = key
                    break
            if reward_key is not None:
                rewards.append(r.get(reward_key).mean().item())

        if not rewards:
            return

        mean_reward = sum(rewards) / len(rewards)

        if mean_reward > self.best_reward + self.min_delta:
            self.best_reward = mean_reward
            self.best_frames = self.experiment.total_frames
            self.wait = 0
        else:
            self.wait += 1

        if self.wait >= self.patience:
            self.stopped = True
            # Cap max_n_frames to current frames to stop training
            self.experiment.config.max_n_frames = self.experiment.total_frames
            print(
                f"\n[EarlyStopping] Stopping at {self.experiment.total_frames} frames. "
                f"Best reward: {self.best_reward:.2f} at {self.best_frames} frames. "
                f"No improvement for {self.patience} evaluations.\n"
            )


class CurriculumCallback(Callback):
    """Gradually increase task difficulty by modifying package mass.

    True curriculum learning: starts with lighter package (easier to balance)
    and linearly increases to the target mass over training.

    Accesses the VMAS scenario through BenchMARL's env wrapper layers
    to modify scenario.package.mass in-place.
    """

    def __init__(
        self,
        initial_mass: float = 2.0,
        final_mass: float = 5.0,
        curriculum_frames: int = 150000,
    ):
        super().__init__()
        self.initial_mass = initial_mass
        self.final_mass = final_mass
        self.curriculum_frames = curriculum_frames
        self._env_access_ok = None  # None = not tried yet

    def _get_current_mass(self) -> float:
        progress = min(
            1.0, self.experiment.total_frames / max(1, self.curriculum_frames)
        )
        return self.initial_mass + progress * (self.final_mass - self.initial_mass)

    def _set_mass_on_env(self, env, mass: float) -> bool:
        """Try to set package mass by traversing env wrappers."""
        try:
            # TransformedEnv → .base_env
            base = env
            while hasattr(base, "base_env"):
                base = base.base_env

            # ParallelEnv or SerialEnv → iterate sub-envs
            if hasattr(base, "_envs"):
                for sub_env in base._envs:
                    self._set_mass_on_single_env(sub_env, mass)
                return True
            else:
                return self._set_mass_on_single_env(base, mass)
        except Exception:
            return False

    def _set_mass_on_single_env(self, env, mass: float) -> bool:
        """Set mass on a single VmasEnv."""
        try:
            base = env
            while hasattr(base, "base_env"):
                base = base.base_env
            if hasattr(base, "_env") and hasattr(base._env, "scenario"):
                base._env.scenario.package.mass = mass
                return True
            if hasattr(base, "scenario"):
                base.scenario.package.mass = mass
                return True
        except Exception:
            pass
        return False

    def on_batch_collected(self, batch: TensorDictBase):
        if self._env_access_ok is False:
            return

        mass = self._get_current_mass()

        # Try collector env first, then rollout_env
        env = None
        if hasattr(self.experiment, "collector") and hasattr(
            self.experiment.collector, "env"
        ):
            env = self.experiment.collector.env
        elif hasattr(self.experiment, "rollout_env"):
            env = self.experiment.rollout_env

        if env is None:
            if self._env_access_ok is None:
                warnings.warn(
                    "CurriculumCallback: cannot access training env, skipping."
                )
                self._env_access_ok = False
            return

        ok = self._set_mass_on_env(env, mass)
        if self._env_access_ok is None and not ok:
            warnings.warn(
                "CurriculumCallback: could not find scenario.package.mass, skipping."
            )
        self._env_access_ok = ok


# ---------------------------------------------------------------------
# 4. Decomposed Critic Model
# ---------------------------------------------------------------------


def _build_mlp(
    in_features: int,
    out_features: int,
    num_cells: Sequence[int],
    activation_class: Type[nn.Module],
    device,
) -> nn.Sequential:
    """Build a simple MLP with the given hidden layers."""
    layers = []
    prev = in_features
    for h in num_cells:
        layers.append(nn.Linear(prev, h, device=device))
        layers.append(activation_class())
        prev = h
    layers.append(nn.Linear(prev, out_features, device=device))
    return nn.Sequential(*layers)


class DecomposedCritic(Model):
    """Agent-level + team-level decomposed critic with nonlinear combination.

    Inspired by MCEM-NCD (arXiv:2511.18671). Instead of a single monolithic
    MLP critic, this model:
      1. Encodes each agent's observation independently (shared agent_mlp)
      2. Mean-pools agent embeddings into a team feature
      3. Concatenates team feature with the flattened global input
      4. Produces the final state value via a team_mlp
    """

    def __init__(self, is_critic: bool = False, **kwargs):
        self.num_feature_dims = kwargs.pop("num_feature_dims", 1)
        self.agent_num_cells = kwargs.pop("agent_num_cells")
        self.team_num_cells = kwargs.pop("team_num_cells")
        activation_class = kwargs.pop("activation_class")
        # Pop remaining DecomposedCriticConfig fields not needed by Model.__init__
        for _k in ("layer_class", "activation_kwargs", "norm_class", "norm_kwargs"):
            kwargs.pop(_k, None)

        super().__init__(
            input_spec=kwargs.pop("input_spec"),
            output_spec=kwargs.pop("output_spec"),
            agent_group=kwargs.pop("agent_group"),
            input_has_agent_dim=kwargs.pop("input_has_agent_dim"),
            n_agents=kwargs.pop("n_agents"),
            centralised=kwargs.pop("centralised"),
            share_params=kwargs.pop("share_params"),
            device=kwargs.pop("device"),
            action_spec=kwargs.pop("action_spec"),
            model_index=kwargs.pop("model_index"),
            is_critic=is_critic,
        )

        self.input_features = sum(
            torch.prod(torch.tensor(spec.shape[-self.num_feature_dims :])).item()
            for spec in self.input_spec.values(True, True)
        )
        self.output_features = self.output_leaf_spec.shape[-1]

        # Agent-level MLP: encodes per-agent obs → agent embedding
        self.agent_mlp = _build_mlp(
            in_features=int(self.input_features),
            out_features=int(self.agent_num_cells[-1]),
            num_cells=list(self.agent_num_cells[:-1])
            if len(self.agent_num_cells) > 1
            else list(self.agent_num_cells),
            activation_class=activation_class,
            device=self.device,
        )

        # Team-level MLP: pooled embedding + global input → state value
        team_in_features = int(self.agent_num_cells[-1]) + int(
            self.input_features
        ) * int(self.n_agents)
        self.team_mlp = _build_mlp(
            in_features=team_in_features,
            out_features=int(self.output_features),
            num_cells=list(self.team_num_cells),
            activation_class=activation_class,
            device=self.device,
        )

    def _forward(self, tensordict: TensorDictBase) -> TensorDictBase:
        # Gather input: [..., n_agents, input_features]
        inp = torch.cat(
            [
                torch.flatten(tensordict.get(in_key), start_dim=-self.num_feature_dims)
                for in_key in self.in_keys
            ],
            dim=-1,
        )

        if self.input_has_agent_dim:
            # Agent-level encoding (shared MLP across agents)
            # inp: [..., n_agents, input_features]
            agent_embeds = self.agent_mlp(inp)  # [..., n_agents, embed_dim]
            # Mean pool across agents
            pooled = agent_embeds.mean(dim=-2)  # [..., embed_dim]
            # Flatten global input
            global_flat = inp.flatten(start_dim=-2)  # [..., n_agents * input_features]
            # Concatenate and produce value
            team_input = torch.cat([pooled, global_flat], dim=-1)
            res = self.team_mlp(team_input)  # [..., output_features]
        else:
            # No agent dim — fallback to single MLP
            res = self.team_mlp(inp)

        tensordict.set(self.out_key, res)
        return tensordict

    def _perform_checks(self):
        super()._perform_checks()


@dataclass
class DecomposedCriticConfig(ModelConfig):
    """Config for :class:`DecomposedCritic`."""

    agent_num_cells: Sequence[int] = MISSING
    team_num_cells: Sequence[int] = MISSING
    layer_class: Type[nn.Module] = MISSING
    activation_class: Type[nn.Module] = MISSING
    activation_kwargs: Optional[dict] = None
    norm_class: Type[nn.Module] = None
    norm_kwargs: Optional[dict] = None
    num_feature_dims: int = 1

    @staticmethod
    def associated_class():
        return DecomposedCritic


# ---------------------------------------------------------------------
# 5. Config builders
# ---------------------------------------------------------------------


def load_yaml_config(path: str) -> dict:
    """Load YAML config file and return as dict."""
    with open(path, "r") as f:
        return yaml.safe_load(f)


def apply_yaml_config(parser: argparse.ArgumentParser, yaml_cfg: dict) -> argparse.Namespace:
    """Apply YAML config as parser defaults, then parse remaining CLI args.

    YAML values become defaults; explicit CLI flags still override them.
    """
    # Flatten nested YAML into flat defaults matching CLI arg names
    defaults = {}

    # Top-level keys
    for key in ("mode", "total_frames", "eval_interval", "eval_episodes",
                "eval_static", "save_name", "tensorboard", "create_json",
                "clean", "train_device", "sampling_device", "buffer_device",
                "improved_auto_device", "render", "evaluation",
                "early_stopping", "early_stopping_patience", "early_stopping_delta"):
        if key in yaml_cfg:
            defaults[key] = yaml_cfg[key]

    # Seeds: list → comma-separated string
    if "seeds" in yaml_cfg and yaml_cfg["seeds"] is not None:
        defaults["seeds"] = ",".join(str(s) for s in yaml_cfg["seeds"])

    # Baseline section
    bl = yaml_cfg.get("baseline", {})
    for key in ("frames_per_batch", "n_envs", "minibatch_iters", "minibatch_size"):
        if key in bl:
            defaults[key] = bl[key]
    if "lr" in bl:
        defaults["lr"] = bl["lr"]

    # Improved section
    imp = yaml_cfg.get("improved", {})
    if "frames_per_batch" in imp:
        defaults["improved_frames_per_batch"] = imp["frames_per_batch"]
    if "n_envs" in imp:
        defaults["improved_n_envs"] = imp["n_envs"]
    if "minibatch_iters" in imp:
        defaults["improved_minibatch_iters"] = imp["minibatch_iters"]
    if "minibatch_size" in imp:
        defaults["improved_minibatch_size"] = imp["minibatch_size"]
    defaults["improved_full_batch"] = imp.get("full_batch", True)

    # Improved hyperparams
    for yaml_key, arg_key in [
        ("lr", "improved_lr"),
        ("clip_epsilon", "improved_clip_epsilon"),
        ("entropy_coef", "improved_entropy_coef"),
        ("critic_coef", "improved_critic_coef"),
        ("lambda", "improved_lambda"),
        ("gamma", "improved_gamma"),
        ("clip_grad_val", "improved_clip_grad_val"),
    ]:
        if yaml_key in imp:
            defaults[arg_key] = imp[yaml_key]

    # Model architecture
    if "actor_cells" in imp:
        defaults["actor_cells"] = ",".join(str(c) for c in imp["actor_cells"])
    if "critic_cells" in imp:
        defaults["critic_cells"] = ",".join(str(c) for c in imp["critic_cells"])
    if "activation" in imp:
        defaults["activation_class"] = imp["activation"]

    # Reward shaping
    defaults["reward_shaping"] = imp.get("reward_shaping", True)
    if "shaping_coef" in imp:
        defaults["shaping_coef"] = imp["shaping_coef"]
    if "action_penalty_coef" in imp:
        defaults["action_penalty_coef"] = imp["action_penalty_coef"]

    # New improvements
    defaults["advantage_norm"] = imp.get("advantage_norm", True)
    defaults["adaptive_entropy"] = imp.get("adaptive_entropy", True)
    if "entropy_min" in imp:
        defaults["entropy_min"] = imp["entropy_min"]
    if "entropy_max" in imp:
        defaults["entropy_max"] = imp["entropy_max"]

    defaults["curriculum"] = imp.get("curriculum", True)
    if "curriculum_initial_mass" in imp:
        defaults["curriculum_initial_mass"] = imp["curriculum_initial_mass"]
    if "curriculum_final_mass" in imp:
        defaults["curriculum_final_mass"] = imp["curriculum_final_mass"]
    if "curriculum_frames" in imp:
        defaults["curriculum_frames"] = imp["curriculum_frames"]

    defaults["decomposed_critic"] = imp.get("decomposed_critic", False)
    if "agent_embed_cells" in imp:
        defaults["agent_embed_cells"] = ",".join(str(c) for c in imp["agent_embed_cells"])
    if "team_cells" in imp:
        defaults["team_cells"] = ",".join(str(c) for c in imp["team_cells"])

    # Apply as parser defaults
    parser.set_defaults(**defaults)
    return parser.parse_args()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train and compare baseline/improved MAPPO on VMAS Balance with BenchMARL."
    )

    parser.add_argument("--config", type=str, default=None,
                        help="YAML config file (e.g. config_balance_mappo.yaml). CLI flags override YAML values.")
    parser.add_argument("--mode", choices=["baseline", "improved", "compare"], default="compare")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seeds", type=str, default=None, help="Comma-separated seeds, e.g. 0,1,2.")

    parser.add_argument("--train_device", type=str, default="cuda", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--sampling_device", type=str, default="cpu", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--buffer_device", type=str, default="cpu", choices=["auto", "cpu", "cuda", "disk"])

    parser.add_argument("--total_frames", type=int, default=200000)
    parser.add_argument("--frames_per_batch", type=int, default=2000)
    parser.add_argument("--n_envs", type=int, default=10)
    parser.add_argument("--minibatch_iters", type=int, default=10)
    parser.add_argument("--minibatch_size", type=int, default=500)

    parser.add_argument("--eval_interval", type=int, default=20000)
    parser.add_argument("--eval_episodes", type=int, default=5)
    parser.add_argument("--checkpoint_interval", type=int, default=None)
    parser.add_argument("--disable_checkpoint", action="store_true")

    parser.add_argument("--save_name", type=str, default="vmas_balance_mappo_compare")
    parser.add_argument("--output_root", type=str, default=None)
    parser.add_argument("--clean", action="store_true", help="Remove profile/seed output folder before running.")

    parser.add_argument("--tensorboard", action="store_true")
    parser.add_argument("--no_create_json", dest="create_json", action="store_false")
    parser.set_defaults(create_json=True)

    parser.add_argument("--no_evaluation", dest="evaluation", action="store_false")
    parser.set_defaults(evaluation=True)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--no_eval_static", dest="eval_static", action="store_false")
    parser.set_defaults(eval_static=True)

    parser.add_argument("--auto_fix_intervals", dest="auto_fix_intervals", action="store_true")
    parser.add_argument("--no_auto_fix_intervals", dest="auto_fix_intervals", action="store_false")
    parser.set_defaults(auto_fix_intervals=True)

    # Optional task overrides
    parser.add_argument("--task_n_agents", type=int, default=None)
    parser.add_argument("--task_package_mass", type=float, default=None)
    parser.add_argument("--random_package_pos_on_line", dest="random_package_pos_on_line", action="store_true")
    parser.add_argument("--fixed_package_pos_on_line", dest="random_package_pos_on_line", action="store_false")
    parser.set_defaults(random_package_pos_on_line=None)

    # Optional common optimizer override. If None, baseline keeps BenchMARL yaml lr.
    parser.add_argument("--lr", type=float, default=None)

    # Improved profile defaults
    parser.add_argument("--improved_frames_per_batch", type=int, default=4000)
    parser.add_argument("--improved_n_envs", type=int, default=40)
    parser.add_argument("--improved_minibatch_iters", type=int, default=10)
    parser.add_argument("--improved_minibatch_size", type=int, default=1000)
    parser.add_argument("--no_improved_full_batch", dest="improved_full_batch", action="store_false")
    parser.set_defaults(improved_full_batch=True)

    parser.add_argument("--no_improved_auto_device", dest="improved_auto_device", action="store_false")
    parser.set_defaults(improved_auto_device=True)

    parser.add_argument("--improved_lr", type=float, default=3e-4)
    parser.add_argument("--improved_clip_epsilon", type=float, default=0.2)
    parser.add_argument("--improved_entropy_coef", type=float, default=0.002)
    parser.add_argument("--improved_critic_coef", type=float, default=1.0)
    parser.add_argument("--improved_lambda", type=float, default=0.95)
    parser.add_argument("--improved_gamma", type=float, default=0.99)
    parser.add_argument("--improved_clip_grad_val", type=float, default=5.0)

    parser.add_argument("--actor_cells", type=str, default="256,256")
    parser.add_argument("--critic_cells", type=str, default="512,512")
    parser.add_argument("--activation_class", type=str, default="torch.nn.Tanh")

    parser.add_argument("--no_reward_shaping", dest="reward_shaping", action="store_false")
    parser.set_defaults(reward_shaping=True)
    parser.add_argument("--shaping_coef", type=float, default=2.0)
    parser.add_argument("--action_penalty_coef", type=float, default=5e-4)

    # --- New improvements ---

    # Advantage normalization
    parser.add_argument("--no_advantage_norm", dest="advantage_norm", action="store_false")
    parser.set_defaults(advantage_norm=True)

    # Adaptive entropy regularization
    parser.add_argument("--no_adaptive_entropy", dest="adaptive_entropy", action="store_false")
    parser.set_defaults(adaptive_entropy=True)
    parser.add_argument("--entropy_min", type=float, default=0.0005)
    parser.add_argument("--entropy_max", type=float, default=0.01)

    # Curriculum learning
    parser.add_argument("--no_curriculum", dest="curriculum", action="store_false")
    parser.set_defaults(curriculum=True)
    parser.add_argument("--curriculum_initial_mass", type=float, default=2.0)
    parser.add_argument("--curriculum_final_mass", type=float, default=5.0)
    parser.add_argument("--curriculum_frames", type=int, default=150000)

    # Decomposed critic
    parser.add_argument("--decomposed_critic", action="store_true")
    parser.set_defaults(decomposed_critic=False)
    parser.add_argument("--agent_embed_cells", type=str, default="128,128")
    parser.add_argument("--team_cells", type=str, default="256,256")

    # Early stopping
    parser.add_argument("--no_early_stopping", dest="early_stopping", action="store_false")
    parser.set_defaults(early_stopping=True)
    parser.add_argument("--early_stopping_patience", type=int, default=5, help="Stop after N evals without improvement")
    parser.add_argument("--early_stopping_delta", type=float, default=1.0, help="Minimum improvement to reset patience")

    return parser


def make_configs(
    args: argparse.Namespace,
    profile: str,
    seed: int,
    save_folder: Path,
):
    task = VmasTask.BALANCE.get_from_yaml()
    apply_task_overrides(task, args)

    algorithm_config = MappoConfig.get_from_yaml()
    model_config = MlpConfig.get_from_yaml()
    critic_model_config = MlpConfig.get_from_yaml()
    experiment_config = ExperimentConfig.get_from_yaml()

    train_device, sampling_device, buffer_device = resolve_devices(args, profile)

    experiment_config.sampling_device = sampling_device
    experiment_config.train_device = train_device
    experiment_config.buffer_device = buffer_device

    experiment_config.max_n_iters = None
    experiment_config.max_n_frames = args.total_frames

    if profile == "baseline":
        frames_per_batch = args.frames_per_batch
        n_envs = args.n_envs
        minibatch_iters = args.minibatch_iters
        minibatch_size = args.minibatch_size

        if args.lr is not None:
            experiment_config.lr = args.lr

    elif profile == "improved":
        frames_per_batch = min(args.improved_frames_per_batch, args.total_frames)
        n_envs = args.improved_n_envs
        minibatch_iters = args.improved_minibatch_iters
        minibatch_size = frames_per_batch if args.improved_full_batch else args.improved_minibatch_size

        experiment_config.lr = args.improved_lr
        experiment_config.gamma = args.improved_gamma
        experiment_config.clip_grad_norm = True
        experiment_config.clip_grad_val = args.improved_clip_grad_val
        experiment_config.share_policy_params = True
        experiment_config.prefer_continuous_actions = True

        safe_set(algorithm_config, "share_param_critic", True)
        safe_set(algorithm_config, "clip_epsilon", args.improved_clip_epsilon)
        safe_set(algorithm_config, "entropy_coef", args.improved_entropy_coef)
        safe_set(algorithm_config, "critic_coef", args.improved_critic_coef)
        safe_set(algorithm_config, "loss_critic_type", "smooth_l1")
        safe_set(algorithm_config, "lmbda", args.improved_lambda)
        safe_set(algorithm_config, "use_tanh_normal", True)
        safe_set(algorithm_config, "minibatch_advantage", True)

        actor_cells = parse_int_list(args.actor_cells)
        critic_cells = parse_int_list(args.critic_cells)

        
        
        import importlib

        def get_activation_class(name: str):
            if not name or name == "None":
                return torch.nn.Tanh
            parts = name.rsplit('.', 1)
            if len(parts) == 1:
                # 如果只写了 "Tanh"，默认从 torch.nn 导入
                module = torch.nn
                class_name = parts[0]
            else:
                module_name, class_name = parts
                module = importlib.import_module(module_name)
            return getattr(module, class_name)

        activation_cls = get_activation_class(args.activation_class)
        safe_set(model_config, "activation_class", activation_cls)
        safe_set(critic_model_config, "activation_class", activation_cls)
        
    
    
    
        safe_set(model_config, "num_cells", actor_cells)
        safe_set(critic_model_config, "num_cells", critic_cells)

        # Decomposed critic: replace monolithic critic with agent+team decomposition
        if args.decomposed_critic:
            agent_embed_cells = parse_int_list(args.agent_embed_cells)
            team_cells = parse_int_list(args.team_cells)
            critic_model_config = DecomposedCriticConfig(
                agent_num_cells=agent_embed_cells,
                team_num_cells=team_cells,
                layer_class=torch.nn.Linear,
                activation_class=activation_cls,
            )

        if args.reward_shaping:
            task = TrainingRewardShapedTask(
                base_task=task,
                gamma=experiment_config.gamma,
                shaping_coef=args.shaping_coef,
                action_penalty_coef=args.action_penalty_coef,
            )

    else:
        raise ValueError(f"Unknown profile: {profile}")

    minibatch_size = max(1, min(int(minibatch_size), int(frames_per_batch)))

    experiment_config.on_policy_collected_frames_per_batch = int(frames_per_batch)
    experiment_config.on_policy_n_envs_per_worker = int(n_envs)
    experiment_config.on_policy_n_minibatch_iters = int(minibatch_iters)
    experiment_config.on_policy_minibatch_size = int(minibatch_size)

    experiment_config.evaluation = bool(args.evaluation)
    experiment_config.render = bool(args.render)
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
    experiment_config.evaluation_interval = align_interval(
        args.eval_interval,
        frames_per_batch,
        "eval_interval",
        args.auto_fix_intervals,
    )
    experiment_config.evaluation_episodes = args.eval_episodes
    experiment_config.evaluation_deterministic_actions = True
    experiment_config.evaluation_static = bool(args.eval_static)

    loggers = ["csv"]
    if args.tensorboard:
        loggers.append("tensorboard")
    experiment_config.loggers = loggers
    experiment_config.create_json = bool(args.create_json)

    if args.disable_checkpoint:
        experiment_config.checkpoint_interval = 0
    else:
        checkpoint_interval = (
            experiment_config.evaluation_interval
            if args.checkpoint_interval is None
            else args.checkpoint_interval
        )
        experiment_config.checkpoint_interval = align_interval(
            checkpoint_interval,
            frames_per_batch,
            "checkpoint_interval",
            args.auto_fix_intervals,
        )

    experiment_config.checkpoint_at_end = True
    experiment_config.keep_checkpoints_num = 3
    experiment_config.save_folder = str(save_folder)

    return task, algorithm_config, model_config, critic_model_config, experiment_config


def run_one(args: argparse.Namespace, profile: str, seed: int, output_root: Path) -> Dict[str, Any]:
    run_save_root = output_root / f"{profile}_seed_{seed}"

    if args.clean and run_save_root.exists():
        shutil.rmtree(run_save_root)

    run_save_root.mkdir(parents=True, exist_ok=True)

    (
        task,
        algorithm_config,
        model_config,
        critic_model_config,
        experiment_config,
    ) = make_configs(args, profile, seed, run_save_root)

    # Build callbacks for improved profile
    callbacks = []
    if profile == "improved":
        if args.advantage_norm:
            callbacks.append(AdvantageNormCallback())
        if args.adaptive_entropy:
            callbacks.append(AdaptiveEntropyCallback(
                base_entropy=args.improved_entropy_coef,
                max_entropy=args.entropy_max,
                min_entropy=args.entropy_min,
            ))
        if args.curriculum:
            callbacks.append(CurriculumCallback(
                initial_mass=args.curriculum_initial_mass,
                final_mass=args.curriculum_final_mass,
                curriculum_frames=args.curriculum_frames,
            ))
    # Early stopping for all profiles
    if args.early_stopping:
        callbacks.append(EarlyStoppingCallback(
            patience=args.early_stopping_patience,
            min_delta=args.early_stopping_delta,
        ))

    experiment = Experiment(
        task=task,
        algorithm_config=algorithm_config,
        model_config=model_config,
        critic_model_config=critic_model_config,
        seed=seed,
        config=experiment_config,
        callbacks=callbacks if callbacks else None,
    )

    print("\n" + "=" * 80)
    print(f">>> Training profile      = {profile}")
    print(f">>> seed                  = {seed}")
    print(f">>> train_device          = {experiment_config.train_device}")
    print(f">>> sampling_device       = {experiment_config.sampling_device}")
    print(f">>> buffer_device         = {experiment_config.buffer_device}")
    print(f">>> total_frames          = {experiment_config.max_n_frames}")
    print(f">>> frames_per_batch      = {experiment_config.on_policy_collected_frames_per_batch}")
    print(f">>> n_envs                = {experiment_config.on_policy_n_envs_per_worker}")
    print(f">>> minibatch_iters       = {experiment_config.on_policy_n_minibatch_iters}")
    print(f">>> minibatch_size        = {experiment_config.on_policy_minibatch_size}")
    print(f">>> lr                    = {experiment_config.lr}")
    print(f">>> eval_interval         = {experiment_config.evaluation_interval}")
    print(f">>> evaluation            = {experiment_config.evaluation}")
    print(f">>> render (video)        = {experiment_config.render}")
    print(f">>> reward_shaping        = {profile == 'improved' and args.reward_shaping}")
    if profile == "improved":
        print(f">>> advantage_norm        = {args.advantage_norm}")
        print(f">>> adaptive_entropy      = {args.adaptive_entropy}")
        print(f">>> curriculum            = {args.curriculum}")
        print(f">>> decomposed_critic     = {getattr(args, 'decomposed_critic', False)}")
    print(f">>> experiment folder     = {experiment.folder_name}")
    print("=" * 80 + "\n")

    start = time.perf_counter()
    experiment.run()
    elapsed = time.perf_counter() - start

    run_dir = Path(experiment.folder_name)
    summary = summarize_run(run_dir)
    summary.update(
        {
            "profile": profile,
            "seed": seed,
            "wall_time_sec": elapsed,
            "run_dir": str(run_dir),
        }
    )

    del experiment
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return summary


def fmt(x: Any, digits: int = 4) -> str:
    if x is None:
        return "NA"
    if isinstance(x, float):
        return f"{x:.{digits}f}"
    return str(x)


def print_summary_table(summaries: List[Dict[str, Any]]) -> None:
    if not summaries:
        return

    headers = [
        "profile",
        "seed",
        "best_eval",
        "final_eval",
        "eval_points",
        "wall_time_s",
        "metric_source",
        "run_dir",
    ]

    rows = []
    for s in summaries:
        rows.append(
            [
                s.get("profile"),
                s.get("seed"),
                fmt(s.get("best_eval")),
                fmt(s.get("final_eval")),
                s.get("num_eval_points"),
                fmt(s.get("wall_time_sec"), 1),
                s.get("metric_source"),
                s.get("run_dir"),
            ]
        )

    widths = [
        max(len(str(h)), *(len(str(row[i])) for row in rows))
        for i, h in enumerate(headers)
    ]

    print("\n" + "#" * 80)
    print("RESULT SUMMARY")
    print("#" * 80)
    print(" | ".join(str(h).ljust(widths[i]) for i, h in enumerate(headers)))
    print("-+-".join("-" * w for w in widths))
    for row in rows:
        print(" | ".join(str(v).ljust(widths[i]) for i, v in enumerate(row)))


def print_pairwise_deltas(summaries: List[Dict[str, Any]]) -> None:
    by_seed: Dict[int, Dict[str, Dict[str, Any]]] = {}
    for s in summaries:
        by_seed.setdefault(int(s["seed"]), {})[str(s["profile"])] = s

    print("\n" + "#" * 80)
    print("BASELINE vs IMPROVED DELTA")
    print("#" * 80)

    deltas = []
    for seed, d in sorted(by_seed.items()):
        if "baseline" not in d or "improved" not in d:
            continue
        b = d["baseline"].get("best_eval")
        im = d["improved"].get("best_eval")
        if b is None or im is None:
            print(f"seed={seed}: metric not found.")
            continue
        delta = im - b
        deltas.append(delta)
        print(
            f"seed={seed}: baseline_best={b:.4f}, improved_best={im:.4f}, "
            f"delta={delta:+.4f}"
        )

    if deltas:
        print(f"mean_delta_best_eval={sum(deltas) / len(deltas):+.4f}")


def main() -> None:
    parser = build_parser()

    # Pre-parse to check for --config
    known, _ = parser.parse_known_args()

    if known.config is not None:
        # Load YAML config and apply as defaults; CLI flags override
        yaml_cfg = load_yaml_config(known.config)
        args = apply_yaml_config(parser, yaml_cfg)
    else:
        args = parser.parse_args()

    if args.total_frames <= 0:
        raise ValueError("total_frames must be positive.")

    base_dir = Path(__file__).resolve().parent

    # Determine output root:
    # 1. If --output_root is specified, use it directly
    # 2. Otherwise, create a timestamped folder
    if args.output_root:
        output_root = Path(args.output_root)
        if args.save_name:
            output_root = output_root / args.save_name
        output_root = output_root.expanduser().resolve()
    else:
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        save_name_with_time = f"{args.save_name}_{timestamp}"
        output_root = base_dir / "outputs" / save_name_with_time
    output_root.mkdir(parents=True, exist_ok=True)
    print(f">>> Output folder: {output_root}")

    seeds = parse_seeds(args)

    if args.mode == "baseline":
        profiles = ["baseline"]
    elif args.mode == "improved":
        profiles = ["improved"]
    else:
        profiles = ["baseline", "improved"]

    summaries: List[Dict[str, Any]] = []
    for seed in seeds:
        for profile in profiles:
            summaries.append(run_one(args, profile, seed, output_root))

    print_summary_table(summaries)
    if args.mode == "compare":
        print_pairwise_deltas(summaries)

    print("\n>>> All requested runs finished.")


if __name__ == "__main__":
    main()