#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Aggregate navigation MARL runs: episode CSV + TorchRL scalar CSVs.

Expects layout from ``run_navigation_study.py``::

    <root>/<algo>/seed_<k>/<algo>_seed_<k>_episodes.csv
    <root>/<algo>/seed_<k>/<exp_name>/.../<exp_name>/scalars/*.csv

When multiple experiment folders exist under one seed, the **primary** run is chosen
by the largest final ``counters_total_frames.csv`` value (tie-break: newer eval CSV mtime).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
    return np.asarray(steps, dtype=np.float64), np.asarray(vals, dtype=np.float64)


def _discover_eval_csv_candidates(seed_dir: Path) -> List[Path]:
    return sorted(seed_dir.rglob("scalars/eval_reward_episode_reward_mean.csv"))


def _pick_primary_run(
    seed_dir: Path,
) -> Tuple[Optional[Path], Optional[Path], Dict[str, Any]]:
    """Return (run_root, scalars_dir, pick_meta) for the best TorchRL run under seed_dir."""
    candidates = _discover_eval_csv_candidates(seed_dir)
    if not candidates:
        return None, None, {"reason": "no_eval_csv", "candidates": 0}

    best: Optional[Tuple[float, float, Path, Path, Path]] = None
    # Tuple: (-last_total_frames, -mtime, eval_csv, scalars_dir, run_root) for min() tie-break
    details: List[Dict[str, Any]] = []
    for eval_csv in candidates:
        scalars_dir = eval_csv.parent
        run_root = scalars_dir.parent
        tf_path = scalars_dir / "counters_total_frames.csv"
        last_tf = -1.0
        if tf_path.is_file():
            _, tf_vals = _read_scalar_csv(tf_path)
            if len(tf_vals):
                last_tf = float(tf_vals[-1])
        mtime = eval_csv.stat().st_mtime
        details.append(
            {
                "run_root": str(run_root),
                "last_total_frames": last_tf,
                "eval_csv_mtime": mtime,
            }
        )
        key = (-last_tf, -mtime, eval_csv, scalars_dir, run_root)
        if best is None or key < best:
            best = key

    assert best is not None
    _, _, eval_csv, scalars_dir, run_root = best
    pick_meta = {
        "reason": "max_last_total_frames_then_mtime",
        "chosen_run_root": str(run_root),
        "candidates": len(candidates),
        "candidate_runs": details,
    }
    return run_root, scalars_dir, pick_meta


def _safe_scalar_path(scalars_dir: Path, name: str) -> Optional[Path]:
    p = scalars_dir / name
    return p if p.is_file() else None


def _series_summary(
    steps: np.ndarray, vals: np.ndarray, compute_auc: bool
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if len(vals) == 0:
        out.update(
            {
                "n_points": 0,
                "last": float("nan"),
                "min": float("nan"),
                "max": float("nan"),
                "mean": float("nan"),
                "best_step": None,
            }
        )
        if compute_auc:
            out["auc_trapz"] = float("nan")
        return out

    imax = int(np.argmax(vals))
    out.update(
        {
            "n_points": int(len(vals)),
            "last": float(vals[-1]),
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
            "mean": float(np.mean(vals)),
            "best_step": float(steps[imax]) if len(steps) else None,
            "best_value": float(vals[imax]),
        }
    )
    if compute_auc and len(steps) >= 2:
        _trapz = getattr(np, "trapezoid", np.trapz)
        out["auc_trapz"] = float(_trapz(vals, steps))
    elif compute_auc:
        out["auc_trapz"] = float("nan")
    return out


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


def _episode_extended_stats(
    ret: np.ndarray, steps: np.ndarray, last_n: int, rolling_window: int
) -> Dict[str, Any]:
    if len(ret) == 0:
        return {
            "full_mean": float("nan"),
            "full_std": float("nan"),
            "full_min": float("nan"),
            "full_max": float("nan"),
            "last_n_mean": float("nan"),
            "last_n_std": float("nan"),
            "last_n_p10": float("nan"),
            "last_n_p50": float("nan"),
            "last_n_p90": float("nan"),
            "rolling_mean_tail": float("nan"),
            "best_episode_return": float("nan"),
            "best_at_total_env_steps": None,
        }

    tail = ret[-last_n:] if len(ret) >= last_n else ret
    w = min(rolling_window, len(ret))
    rolling_tail = float(np.mean(ret[-w:])) if w > 0 else float("nan")
    ibest = int(np.argmax(ret))
    return {
        "full_mean": float(np.mean(ret)),
        "full_std": float(np.std(ret, ddof=0)),
        "full_min": float(np.min(ret)),
        "full_max": float(np.max(ret)),
        "last_n_mean": float(np.mean(tail)),
        "last_n_std": float(np.std(tail, ddof=0)),
        "last_n_p10": float(np.percentile(tail, 10)),
        "last_n_p50": float(np.percentile(tail, 50)),
        "last_n_p90": float(np.percentile(tail, 90)),
        "rolling_mean_tail": rolling_tail,
        "best_episode_return": float(ret[ibest]),
        "best_at_total_env_steps": float(steps[ibest]) if len(steps) > ibest else None,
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
    seed_dirs: Dict[int, Path],
    last_n_episodes: int,
    rolling_window: int,
    compute_eval_auc: bool,
    extra_scalar_names: List[str],
) -> Dict[str, object]:
    per_seed: Dict[str, object] = {}
    finals_ep: List[float] = []
    finals_eval: List[float] = []

    for seed, sdir in sorted(seed_dirs.items()):
        run_root, scalars_dir, pick_meta = _pick_primary_run(sdir)

        ep_files = sorted(sdir.glob("*_episodes.csv"), key=lambda p: p.stat().st_mtime)
        ep_summary: Dict[str, Any] = {"episodes_csv": None}
        ep_block: Dict[str, Any] = {}
        if ep_files:
            ep_path = ep_files[-1]
            ep = _load_episodes_csv(ep_path)
            ret = ep["episode_return_mean_agents"]
            st = ep["total_env_steps"]
            if len(ret) >= last_n_episodes:
                ep_final = float(np.mean(ret[-last_n_episodes:]))
            else:
                ep_final = float(np.mean(ret)) if len(ret) else float("nan")
            finals_ep.append(ep_final)
            ep_summary = {
                "episodes_csv": str(ep_path),
                "n_episodes_logged": int(len(ret)),
                "final_mean_last_episodes": ep_final,
            }
            ep_block["episode_stats"] = _episode_extended_stats(
                ret, st, last_n_episodes, rolling_window
            )

        eval_csv: Optional[Path] = None
        eval_last = float("nan")
        eval_block: Dict[str, Any] = {}
        collection_block: Dict[str, Any] = {}
        extra_scalars: Dict[str, Any] = {}

        if scalars_dir is not None:
            eval_csv = scalars_dir / "eval_reward_episode_reward_mean.csv"
            if eval_csv.is_file():
                ev_steps, ev_vals = _read_scalar_csv(eval_csv)
                eval_block["eval_reward_episode_reward_mean"] = _series_summary(
                    ev_steps, ev_vals, compute_auc=compute_eval_auc
                )
                if len(ev_vals):
                    eval_last = float(ev_vals[-1])
                    finals_eval.append(eval_last)

            coll_path = _safe_scalar_path(
                scalars_dir, "collection_reward_episode_reward_mean.csv"
            )
            if coll_path is not None:
                c_steps, c_vals = _read_scalar_csv(coll_path)
                collection_block["collection_reward_episode_reward_mean"] = (
                    _series_summary(c_steps, c_vals, compute_auc=False)
                )

            for name in extra_scalar_names:
                p = _safe_scalar_path(scalars_dir, name)
                if p is not None:
                    stp, va = _read_scalar_csv(p)
                    extra_scalars[name] = _series_summary(stp, va, compute_auc=False)

            for opt in (
                "eval_reward_episode_reward_min.csv",
                "eval_reward_episode_reward_max.csv",
                "eval_agents_reward_episode_reward_mean.csv",
            ):
                p = _safe_scalar_path(scalars_dir, opt)
                if p is not None:
                    stp, va = _read_scalar_csv(p)
                    extra_scalars[opt] = _series_summary(stp, va, compute_auc=False)

        per_seed[str(seed)] = {
            **ep_summary,
            "chosen_run_root": str(run_root) if run_root else None,
            "scalars_pick": pick_meta,
            "eval_reward_episode_reward_mean_last": eval_last,
            "eval_scalar_csv": str(eval_csv) if eval_csv and eval_csv.is_file() else None,
            **ep_block,
            **({"eval": eval_block} if eval_block else {}),
            **(
                {"collection": collection_block} if collection_block else {}
            ),
            **({"extra_scalars": extra_scalars} if extra_scalars else {}),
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
            ep_files = sorted(sdir.glob("*_episodes.csv"), key=lambda p: p.stat().st_mtime)
            if not ep_files:
                continue
            ep = _load_episodes_csv(ep_files[-1])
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


def plot_eval_curves(
    runs: Dict[str, Dict[int, Path]],
    out_path: Path,
    max_points: int = 2000,
) -> None:
    if plt is None:
        print("matplotlib not installed; skip eval plot", file=sys.stderr)
        return

    fig, axes = plt.subplots(1, len(runs), figsize=(5 * max(1, len(runs)), 4), squeeze=False)
    for ax, (algo, seeds_map) in zip(axes[0], runs.items()):
        for seed, sdir in sorted(seeds_map.items()):
            _, scalars_dir, _ = _pick_primary_run(sdir)
            if scalars_dir is None:
                continue
            ev = scalars_dir / "eval_reward_episode_reward_mean.csv"
            if not ev.is_file():
                continue
            steps, vals = _read_scalar_csv(ev)
            if len(steps) == 0:
                continue
            if len(steps) > max_points:
                idx = np.linspace(0, len(steps) - 1, max_points).astype(int)
                steps, vals = steps[idx], vals[idx]
            ax.plot(steps, vals, alpha=0.7, marker="o", markersize=2, label=f"seed {seed}")
        ax.set_title(f"{algo} eval")
        ax.set_xlabel("logger step")
        ax.set_ylabel("eval episode_reward_mean")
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
        "--rolling-window",
        type=int,
        default=500,
        help="Window size for rolling_mean_tail on episode returns",
    )
    p.add_argument(
        "--eval-auc",
        action="store_true",
        help="Include trapezoid AUC for eval (and collection) mean-reward series",
    )
    p.add_argument(
        "--extra-scalar",
        action="append",
        default=[],
        metavar="NAME.csv",
        help=(
            "Additional scalars/<NAME> under the chosen run (repeatable), "
            "e.g. train_agents_loss_actor.csv"
        ),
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
    p.add_argument(
        "--eval-figure-out",
        type=Path,
        default=None,
        help="Write eval reward curve PNG (default: <root>/figures/eval_curves.png)",
    )
    p.add_argument(
        "--no-eval-figure",
        action="store_true",
        help="Skip writing eval_curves.png",
    )
    args = p.parse_args(argv)

    root = args.root.resolve()
    runs = discover_runs(root)
    if not runs:
        print(f"No runs found under {root}", file=sys.stderr)
        sys.exit(1)

    summary: Dict[str, object] = {
        "root": str(root),
        "analysis_options": {
            "last_n_episodes": args.last_n_episodes,
            "rolling_window": args.rolling_window,
            "eval_auc": args.eval_auc,
            "extra_scalar_names": list(args.extra_scalar),
        },
        "algorithms": {},
    }
    for algo, seeds_map in runs.items():
        summary["algorithms"][algo] = summarize_algorithm(
            seeds_map,
            last_n_episodes=args.last_n_episodes,
            rolling_window=args.rolling_window,
            compute_eval_auc=args.eval_auc,
            extra_scalar_names=list(args.extra_scalar),
        )

    summary_path = args.summary_out or (root / "summary.json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {summary_path}")

    fig_path = args.figure_out or (root / "figures" / "learning_curves.png")
    plot_learning_curves(root, runs, fig_path)
    if plt is not None:
        print(f"Wrote {fig_path}")

    if not args.no_eval_figure:
        eval_fig = args.eval_figure_out or (root / "figures" / "eval_curves.png")
        plot_eval_curves(runs, eval_fig)
        if plt is not None:
            print(f"Wrote {eval_fig}")


if __name__ == "__main__":
    main(sys.argv[1:])
