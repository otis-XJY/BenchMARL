#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Aggregate navigation MARL runs: episode CSV + TorchRL scalar CSVs.

Expects layout from ``run_navigation_study.py``::

    <root>/<algo>/seed_<k>/<algo>_seed_<k>_episodes.csv
    <root>/<algo>/seed_<k>/<exp_name>/scalars/*.csv
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import matplotlib.pyplot as plt
except ImportError:  # pragma: no cover
    plt = None


def _read_scalar_csv(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """TorchRL CSV logger: each file is ``step,value`` per line."""
    steps, vals = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            if len(parts) < 2:
                continue
            steps.append(float(parts[0]))
            vals.append(float(parts[1]))
    return np.asarray(steps), np.asarray(vals)


def _find_eval_mean_csv(seed_dir: Path) -> Optional[Path]:
    for p in seed_dir.rglob("scalars/eval_reward_episode_reward_mean.csv"):
        return p
    return None


def _find_total_frames_csv(seed_dir: Path) -> Optional[Path]:
    for p in seed_dir.rglob("scalars/counters_total_frames.csv"):
        return p
    return None


def _load_episodes_csv(path: Path) -> Dict[str, np.ndarray]:
    empty = {
        "episode_index": np.array([]),
        "collection_iter": np.array([]),
        "total_env_steps": np.array([]),
        "episode_return_mean_agents": np.array([]),
    }
    try:
        data = np.loadtxt(path, delimiter=",", skiprows=1)
    except (OSError, ValueError):
        return empty
    if data.size == 0:
        return empty
    if data.ndim == 1:
        data = data.reshape(1, -1)
    if data.shape[1] < 4:
        return empty
    return {
        "episode_index": data[:, 0],
        "collection_iter": data[:, 1],
        "total_env_steps": data[:, 2],
        "episode_return_mean_agents": data[:, 3],
    }


def discover_runs(root: Path) -> Dict[str, Dict[int, Path]]:
    """algo -> seed -> seed_dir path."""
    out: Dict[str, Dict[int, Path]] = {}
    if not root.is_dir():
        return out
    for algo_dir in sorted(root.iterdir()):
        if not algo_dir.is_dir():
            continue
        algo = algo_dir.name
        for seed_dir in sorted(algo_dir.glob("seed_*")):
            m = re.match(r"seed_(\d+)$", seed_dir.name)
            if not m:
                continue
            seed = int(m.group(1))
            out.setdefault(algo, {})[seed] = seed_dir.resolve()
    return out


def summarize_algorithm(
    seed_dirs: Dict[int, Path], last_n_episodes: int
) -> Dict[str, object]:
    per_seed: Dict[str, object] = {}
    finals_ep: List[float] = []
    finals_eval: List[float] = []

    for seed, sdir in sorted(seed_dirs.items()):
        ep_files = list(sdir.glob("*_episodes.csv"))
        ep_summary: Dict[str, object] = {"episodes_csv": None}
        if ep_files:
            ep = _load_episodes_csv(ep_files[0])
            ret = ep["episode_return_mean_agents"]
            if len(ret) >= last_n_episodes:
                ep_final = float(np.mean(ret[-last_n_episodes:]))
            else:
                ep_final = float(np.mean(ret)) if len(ret) else float("nan")
            finals_ep.append(ep_final)
            ep_summary = {
                "episodes_csv": str(ep_files[0]),
                "n_episodes_logged": int(len(ret)),
                "final_mean_last_episodes": ep_final,
            }

        eval_csv = _find_eval_mean_csv(sdir)
        eval_last = float("nan")
        if eval_csv is not None:
            _, vals = _read_scalar_csv(eval_csv)
            if len(vals):
                eval_last = float(vals[-1])
                finals_eval.append(eval_last)

        per_seed[str(seed)] = {
            **ep_summary,
            "eval_reward_episode_reward_mean_last": eval_last,
            "eval_scalar_csv": str(eval_csv) if eval_csv else None,
        }

    def mean_std(xs: List[float]) -> Dict[str, float]:
        if not xs:
            return {"mean": float("nan"), "std": float("nan")}
        a = np.asarray(xs, dtype=np.float64)
        return {"mean": float(a.mean()), "std": float(a.std(ddof=0))}

    return {
        "per_seed": per_seed,
        "aggregate_final_mean_last_episodes": mean_std(finals_ep),
        "aggregate_eval_reward_mean_last": mean_std(finals_eval),
    }


def plot_learning_curves(
    root: Path,
    runs: Dict[str, Dict[int, Path]],
    out_path: Path,
    max_points: int = 5000,
) -> None:
    if plt is None:
        print("matplotlib not installed; skip plot", file=sys.stderr)
        return

    fig, axes = plt.subplots(1, len(runs), figsize=(5 * max(1, len(runs)), 4), squeeze=False)
    for ax, (algo, seeds_map) in zip(axes[0], runs.items()):
        for seed, sdir in sorted(seeds_map.items()):
            ep_files = list(sdir.glob("*_episodes.csv"))
            if not ep_files:
                continue
            ep = _load_episodes_csv(ep_files[0])
            x = ep["total_env_steps"]
            y = ep["episode_return_mean_agents"]
            if len(x) > max_points:
                idx = np.linspace(0, len(x) - 1, max_points).astype(int)
                x, y = x[idx], y[idx]
            ax.plot(x, y, alpha=0.6, label=f"seed {seed}")
        ax.set_title(algo)
        ax.set_xlabel("total_env_steps")
        ax.set_ylabel("episode_return (mean agents)")
        ax.legend(fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--root",
        type=Path,
        default=Path("results/navigation_marl"),
        help="Same as run_navigation_study --output-dir",
    )
    p.add_argument(
        "--last-n-episodes",
        type=int,
        default=50,
        help="Mean return over last N logged episodes for 'final' summary",
    )
    p.add_argument(
        "--summary-out",
        type=Path,
        default=None,
        help="Write summary JSON (default: <root>/summary.json)",
    )
    p.add_argument(
        "--figure-out",
        type=Path,
        default=None,
        help="Write learning curve PNG (default: <root>/figures/learning_curves.png)",
    )
    args = p.parse_args(argv)

    root = args.root.resolve()
    runs = discover_runs(root)
    if not runs:
        print(f"No runs found under {root}", file=sys.stderr)
        sys.exit(1)

    summary: Dict[str, object] = {"root": str(root), "algorithms": {}}
    for algo, seeds_map in runs.items():
        summary["algorithms"][algo] = summarize_algorithm(
            seeds_map, last_n_episodes=args.last_n_episodes
        )

    summary_path = args.summary_out or (root / "summary.json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {summary_path}")

    fig_path = args.figure_out or (root / "figures" / "learning_curves.png")
    plot_learning_curves(root, runs, fig_path)
    if plt is not None:
        print(f"Wrote {fig_path}")


if __name__ == "__main__":
    main(sys.argv[1:])
