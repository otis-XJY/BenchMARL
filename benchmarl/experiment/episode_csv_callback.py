#  Copyright (c) Meta Platforms, Inc. and affiliates.
#
#  This source code is licensed under the license found in the
#  LICENSE file in the root directory of this source tree.
#

from __future__ import annotations

import atexit
import csv
from pathlib import Path
from typing import Optional, TextIO, Tuple

import torch
from tensordict import TensorDictBase

from benchmarl.experiment.callback import Callback


def _get_episode_reward_for_group(
    batch: TensorDictBase, group: str, mean_over_agents: bool
) -> torch.Tensor:
    """Mirror ``Logger._get_episode_reward`` (mean over agents optional)."""
    episode_reward = batch.get(("next", group, "episode_reward"), None)
    if episode_reward is None:
        episode_reward = (
            batch.get(("next", "episode_reward"))
            .expand(batch.get(group).shape)
            .unsqueeze(-1)
        )
    if mean_over_agents:
        return episode_reward.mean(-2)
    return episode_reward


def _align_done_and_returns(
    done: torch.Tensor, returns: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (done_b, ret_b) boolean mask and same-shaped returns for indexing."""
    done_b = done.bool()
    if done_b.shape[-1] == 1:
        done_b = done_b.squeeze(-1)
    r = returns
    if r.shape[-1] == 1:
        r = r.squeeze(-1)
    if r.shape == done_b.shape:
        return done_b, r
    d_flat = done_b.reshape(-1)
    r_flat = r.reshape(-1)
    n = min(d_flat.numel(), r_flat.numel())
    return d_flat[:n], r_flat[:n]


class EpisodeCsvCallback(Callback):
    """Append one CSV row per completed episode (global done) during collection.

    Rows are written in :meth:`on_batch_collected` (after ``total_frames`` includes the
    current batch). ``total_env_steps`` matches cumulative env frames at iteration end.
    """

    def __init__(self, csv_path: Optional[Path] = None):
        """
        Args:
            csv_path: If None, resolved in :meth:`on_setup` as
                ``<save_folder>/{algorithm_name}_seed_{seed}_episodes.csv``.
        """
        super().__init__()
        self._csv_path_arg = Path(csv_path) if csv_path is not None else None
        self._csv_path: Optional[Path] = None
        self._file: Optional[TextIO] = None
        self._writer: Optional[csv.writer] = None
        self._episode_idx = 0

    def _close_file(self):
        if self._file is not None:
            self._file.close()
            self._file = None
            self._writer = None

    def on_setup(self):
        exp = self.experiment
        if self._csv_path_arg is not None:
            self._csv_path = self._csv_path_arg
        else:
            save = exp.config.save_folder
            if save is None:
                raise ValueError(
                    "EpisodeCsvCallback needs ExperimentConfig.save_folder set, "
                    "or pass csv_path= to the callback."
                )
            self._csv_path = (
                Path(save).resolve()
                / f"{exp.algorithm_name}_seed_{exp.seed}_episodes.csv"
            )
        self._csv_path.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(self._csv_path, "w", newline="")
        self._writer = csv.writer(self._file)
        self._writer.writerow(
            [
                "episode_index",
                "collection_iter",
                "total_env_steps",
                "episode_return_mean_agents",
            ]
        )
        atexit.register(self._close_file)

    def on_batch_collected(self, batch: TensorDictBase):
        if self._writer is None:
            return
        exp = self.experiment
        global_done = batch.get(("next", "done")).bool()

        ends: list[torch.Tensor] = []
        for group in exp.group_map:
            rew = _get_episode_reward_for_group(
                batch, group, mean_over_agents=True
            )
            d_tensor, r_tensor = _align_done_and_returns(global_done, rew)
            vals = r_tensor[d_tensor]
            if vals.numel():
                ends.append(vals.reshape(-1))

        if not ends:
            return
        if len(ends) == 1:
            combined = ends[0]
        else:
            min_ep = min(x.numel() for x in ends)
            combined = torch.stack([x[:min_ep] for x in ends], dim=0).mean(0)

        total_steps = int(exp.total_frames)
        it = int(exp.n_iters_performed)
        for v in combined.tolist():
            self._writer.writerow([self._episode_idx, it, total_steps, float(v)])
            self._episode_idx += 1
        self._file.flush()
