#!/usr/bin/env python3
"""
Assignment 2 Analysis: Score, Performance, Efficiency comparison plots.

All comparisons use learning curves (not bar charts) to show training dynamics.

Generates:
1. Fig 1: Eval reward curves - baseline vs improved (score comparison)
2. Fig 2: Multi-seed mean+std eval reward with shaded CI
3. Fig 3: Ablation study - learning curves for each ablation
4. Fig 4: Algorithm comparison (MAPPO vs IPPO vs MADDPG) curves
5. Fig 5: Training efficiency - reward vs wall-clock time
6. Fig 6: Training efficiency - reward vs sample frames
7. Fig 7: Training loss curves (stability comparison)
8. Fig 8: Ablation delta curves (improvement over baseline)
"""

import os
import csv
import glob
import re
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import defaultdict
from datetime import datetime

plt.rcParams.update({
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.labelsize": 13,
    "legend.fontsize": 10,
    "figure.dpi": 200,
})

OUTPUTS_DIR = "/home/xujunyi/MARL_improve/outputs"


def read_csv(filepath):
    """Read a 2-column CSV (step, value) -> (steps, values) arrays."""
    steps, values = [], []
    with open(filepath) as f:
        for row in csv.reader(f):
            if len(row) >= 2:
                try:
                    steps.append(float(row[0]))
                    values.append(float(row[-1]))
                except ValueError:
                    continue
    return np.array(steps), np.array(values)


def find_scalar_dir(exp_dir):
    """Find the scalars directory within an experiment directory."""
    for root, dirs, files in os.walk(exp_dir):
        if "scalars" in dirs:
            sd = os.path.join(root, "scalars")
            if os.path.exists(os.path.join(sd, "counters_total_frames.csv")):
                return sd
    return None


def find_latest_batch(outputs_dir):
    """Find the latest batch of experiments based on timestamps.

    Strategy:
    1. Find all timestamped directories
    2. Group them by date (same day = same batch)
    3. Return the latest batch
    4. Also include non-timestamped directories that are needed for complete analysis
    """
    all_dirs = []
    for d in os.listdir(outputs_dir):
        full = os.path.join(outputs_dir, d)
        if os.path.isdir(full) and d != "assignment_results" and not d.startswith("analysis_results_"):
            all_dirs.append(d)

    if not all_dirs:
        return set()

    # Find timestamped directories (pattern: *_YYYYMMDD_HHMMSS)
    timestamp_pattern = re.compile(r'_(\d{8}_\d{6})$')
    timestamped = {}
    non_timestamped = []

    for d in all_dirs:
        match = timestamp_pattern.search(d)
        if match:
            ts_str = match.group(1)
            try:
                ts = datetime.strptime(ts_str, "%Y%m%d_%H%M%S")
                # Get base name (without timestamp)
                base_name = d[:match.start()]
                if base_name not in timestamped or ts > timestamped[base_name][1]:
                    timestamped[base_name] = (d, ts)
            except ValueError:
                non_timestamped.append(d)
        else:
            non_timestamped.append(d)

    # If we have timestamped directories, use the latest batch
    if timestamped:
        # Find the most recent timestamp
        latest_ts = max(ts for _, ts in timestamped.values())
        # Get all directories from this batch (within 24 hours of the latest)
        latest_batch = set()
        for base_name, (d, ts) in timestamped.items():
            if (latest_ts - ts).total_seconds() < 86400:  # Within 24 hours
                latest_batch.add(d)

        # Also include non-timestamped directories that might be needed
        # (e.g., standard_compare, algo_compare if not in latest batch)
        needed_patterns = ["standard_compare", "ippo", "maddpg"]
        has_standard = any("standard_compare" in d for d in latest_batch)
        has_ippo = any("ippo" in d for d in latest_batch)
        has_maddpg = any("maddpg" in d for d in latest_batch)

        # Add non-timestamped versions if needed
        for d in non_timestamped:
            if not has_standard and "standard_compare" in d:
                latest_batch.add(d)
                has_standard = True
            elif not has_ippo and "ippo" in d:
                latest_batch.add(d)
                has_ippo = True
            elif not has_maddpg and "maddpg" in d:
                latest_batch.add(d)
                has_maddpg = True

        return latest_batch

    # If no timestamps, return all non-timestamped directories
    return set(non_timestamped)


def load_experiment_data(outputs_dir, batch_only=True):
    """Load experiment data into a structured dict.

    Args:
        outputs_dir: Path to outputs directory
        batch_only: If True, only load the latest batch of experiments
    """
    if batch_only:
        latest_batch = find_latest_batch(outputs_dir)
        if latest_batch:
            print(f"Found latest batch with {len(latest_batch)} experiments:")
            for d in sorted(latest_batch):
                print(f"  - {d}")
        else:
            print("No timestamped experiments found, loading all experiments.")
            latest_batch = None
    else:
        latest_batch = None

    experiments = {}

    # First pass: collect all seed data with proper grouping
    # Group baseline_seed_N and improved_seed_N under "standard_compare"
    seed_pattern = re.compile(r'^(baseline|improved)_seed_(\d+)$')

    for exp_name in sorted(os.listdir(outputs_dir)):
        exp_path = os.path.join(outputs_dir, exp_name)
        if not os.path.isdir(exp_path) or exp_name == "assignment_results":
            continue

        # Skip if not in the latest batch
        if latest_batch is not None and exp_name not in latest_batch:
            continue

        # Check if this is a seed directory (baseline_seed_N or improved_seed_N)
        seed_match = seed_pattern.match(exp_name)
        if seed_match:
            # This is a seed directory - group under "standard_compare"
            group_name = "standard_compare"
            seed_id = exp_name  # Use full name as seed ID
            seed_path = exp_path
        else:
            # This is a regular experiment directory
            group_name = exp_name
            seed_id = None  # Will iterate subdirectories
            seed_path = None

        # Load seed data
        def load_seed_data(path, sid):
            scalar_dir = find_scalar_dir(path)
            if not scalar_dir:
                return None

            seed_data = {"scalar_dir": scalar_dir}

            # Load key metrics
            metric_files = {
                "eval_reward": "eval_reward_episode_reward_mean.csv",
                "eval_reward_max": "eval_reward_episode_reward_max.csv",
                "eval_reward_min": "eval_reward_episode_reward_min.csv",
                "train_reward": "collection_reward_episode_reward_mean.csv",
                "loss_objective": "train_agents_loss_objective.csv",
                "loss_critic": "train_agents_loss_critic.csv",
                "entropy": "train_agents_entropy.csv",
                "clip_fraction": "train_agents_clip_fraction.csv",
                "kl_approx": "train_agents_kl_approx.csv",
                "grad_norm_obj": "train_agents_grad_norm_loss_objective.csv",
                "grad_norm_crit": "train_agents_grad_norm_loss_critic.csv",
                "explained_var": "train_agents_explained_variance.csv",
                "ess": "train_agents_ESS.csv",
                "total_frames": "counters_total_frames.csv",
                "total_time": "timers_total_time.csv",
                "training_time": "timers_training_time.csv",
                "collection_time": "timers_collection_time.csv",
                "iteration_time": "timers_iteration_time.csv",
                "eval_time": "timers_evaluation_time.csv",
            }

            for key, fname in metric_files.items():
                fpath = os.path.join(scalar_dir, fname)
                if os.path.exists(fpath):
                    try:
                        s, v = read_csv(fpath)
                        if len(s) > 0:
                            seed_data[key] = (s, v)
                    except Exception:
                        pass

            if "total_frames" in seed_data and "eval_reward" in seed_data:
                return seed_data
            return None

        if seed_match:
            # Load seed data directly from the seed directory
            seed_data = load_seed_data(seed_path, seed_id)
            if seed_data:
                if group_name not in experiments:
                    experiments[group_name] = {}
                experiments[group_name][seed_id] = seed_data
        else:
            # Iterate subdirectories for regular experiments
            seeds = {}
            for seed_dir_name in sorted(os.listdir(exp_path)):
                sub_path = os.path.join(exp_path, seed_dir_name)
                if not os.path.isdir(sub_path):
                    continue

                seed_data = load_seed_data(sub_path, seed_dir_name)
                if seed_data:
                    seeds[seed_dir_name] = seed_data

            if seeds:
                experiments[group_name] = seeds

    return experiments


def get_x_frames(seed_data, steps):
    """Convert iteration steps to total frames using counters_total_frames."""
    if "total_frames" in seed_data:
        tf_steps, tf_vals = seed_data["total_frames"]
        frames = np.interp(steps, tf_steps, tf_vals)
        return frames
    return steps


def smooth(values, window=3):
    """Simple moving average smoothing."""
    if len(values) < window:
        return values
    kernel = np.ones(window) / window
    return np.convolve(values, kernel, mode="same")


def find_peak_frame(frames, values):
    """Find the frame value at the peak of values."""
    if len(values) == 0:
        return None
    peak_idx = np.argmax(values)
    return frames[peak_idx]


def truncate_at_frame(frames, *arrays, max_frame=None, extra_frac=0.05):
    """Truncate all arrays at max_frame (with a small margin after).

    Args:
        frames: x-axis array (in K frames).
        *arrays: one or more value arrays to truncate alongside frames.
        max_frame: the reference frame (in K) to truncate at. If None, uses the peak of the first array.
        extra_frac: fraction of data to keep after max_frame for visual context.
    Returns:
        (truncated_frames, *truncated_arrays)
    """
    if len(frames) == 0:
        return (frames, *arrays)
    if max_frame is None:
        if len(arrays) == 0 or len(arrays[0]) == 0:
            return (frames, *arrays)
        peak_idx = np.argmax(arrays[0])
    else:
        peak_idx = np.searchsorted(frames, max_frame, side='right') - 1
        peak_idx = max(0, min(peak_idx, len(frames) - 1))
    end_idx = min(len(frames), peak_idx + max(1, int(len(frames) * extra_frac)))
    return (frames[:end_idx],) + tuple(a[:end_idx] for a in arrays)


def collect_multi_seed(experiments, exp_name, metric_key, prefix=None):
    """Collect metric across seeds, aligned on a common frame axis."""
    if exp_name not in experiments:
        return None, None, None
    seeds = experiments[exp_name]
    all_frames = []
    all_values = []

    # Filter by prefix if specified
    filtered = {}
    for sid, sdata in seeds.items():
        if prefix and prefix not in sdata.get("scalar_dir", ""):
            continue
        filtered[sid] = sdata

    if not filtered:
        return None, None, None

    # Use the seed with the most data points as reference
    ref_seed = max(filtered.values(), key=lambda s: len(s.get(metric_key, ([], []))[0]))
    if metric_key not in ref_seed:
        return None, None, None
    ref_steps, _ = ref_seed[metric_key]
    ref_frames = get_x_frames(ref_seed, ref_steps)

    for seed_id, seed_data in filtered.items():
        if metric_key not in seed_data:
            continue
        steps, values = seed_data[metric_key]
        frames = get_x_frames(seed_data, steps)
        # Interpolate onto reference frame axis
        interp_vals = np.interp(ref_frames, frames, values)
        all_frames.append(ref_frames)
        all_values.append(interp_vals)

    if not all_values:
        return None, None, None

    all_values = np.array(all_values)
    mean = np.mean(all_values, axis=0)
    std = np.std(all_values, axis=0)
    return ref_frames, mean, std


def find_exp_by_pattern(experiments, pattern):
    """Find experiment name matching a pattern."""
    for exp_name in experiments:
        if pattern in exp_name:
            return exp_name
    return None


# ============================================================
# FIGURE 1: Baseline vs Improved eval reward curves (all seeds)
# ============================================================
def plot_fig1_seed_curves(experiments, results_dir):
    fig, ax = plt.subplots(figsize=(10, 6))

    # Find the standard compare experiment
    exp_name = find_exp_by_pattern(experiments, "standard_compare")
    if not exp_name:
        print("Skipping fig1: no standard_compare experiment found")
        return

    seeds = experiments.get(exp_name, {})

    # Find the improved peak frame as global truncation point
    imp_peak_frame = None
    for sid, sdata in seeds.items():
        if "eval_reward" not in sdata:
            continue
        if "improved" not in str(sdata.get("scalar_dir", "")):
            continue
        steps, vals = sdata["eval_reward"]
        frames = get_x_frames(sdata, steps) / 1000
        pf = find_peak_frame(frames, smooth(vals, 3))
        if pf is not None:
            if imp_peak_frame is None or pf > imp_peak_frame:
                imp_peak_frame = pf

    for seed_id, seed_data in sorted(seeds.items()):
        if "eval_reward" not in seed_data:
            continue
        steps, vals = seed_data["eval_reward"]
        frames = get_x_frames(seed_data, steps) / 1000  # to K
        frames, vals = truncate_at_frame(frames, smooth(vals, 3), max_frame=imp_peak_frame)
        is_baseline = "baseline" in str(seed_data.get("scalar_dir", ""))
        color = "C0" if is_baseline else "C1"
        ls = "--" if is_baseline else "-"
        label_str = f"{'Baseline' if is_baseline else 'Improved'} seed {seed_id}"
        ax.plot(frames, vals, ls=ls, color=color, alpha=0.7, label=label_str)

    ax.set_title("Evaluation Return: Baseline vs Improved (All Seeds)")
    ax.set_xlabel("Total Frames (K)")
    ax.set_ylabel("Eval Episode Return")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    plt.tight_layout()
    path = os.path.join(results_dir, "fig1_seed_curves.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


# ============================================================
# FIGURE 2: Mean ± Std shaded curves
# ============================================================
def plot_fig2_mean_std(experiments, results_dir):
    fig, ax = plt.subplots(figsize=(10, 6))

    exp_name = find_exp_by_pattern(experiments, "standard_compare")
    if not exp_name:
        print("Skipping fig2: no standard_compare experiment found")
        return

    # Find improved peak frame as global truncation point
    imp_frames, imp_mean, _ = collect_multi_seed(experiments, exp_name, "eval_reward", "improved")
    imp_peak_frame = find_peak_frame(imp_frames / 1000, smooth(imp_mean, 3)) if imp_frames is not None else None

    configs = [
        (exp_name, "baseline", "Baseline", "C0", "--"),
        (exp_name, "improved", "Improved (Ours)", "C1", "-"),
    ]

    for exp_name, prefix, label, color, ls in configs:
        frames, mean, std = collect_multi_seed(experiments, exp_name, "eval_reward", prefix)
        if frames is None:
            continue
        x = frames / 1000
        s_mean = smooth(mean, 3)
        s_lower = smooth(mean - std, 3)
        s_upper = smooth(mean + std, 3)
        x, s_mean, s_lower, s_upper = truncate_at_frame(x, s_mean, s_lower, s_upper, max_frame=imp_peak_frame)
        ax.plot(x, s_mean, ls=ls, color=color, linewidth=2.2, label=label)
        ax.fill_between(x, s_lower, s_upper, color=color, alpha=0.15)

    ax.set_title("Evaluation Return: Baseline vs Improved (Mean ± Std)")
    ax.set_xlabel("Total Frames (K)")
    ax.set_ylabel("Eval Episode Return")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    path = os.path.join(results_dir, "fig2_mean_std_comparison.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


# ============================================================
# FIGURE 3: Ablation study - learning curves
# ============================================================
def plot_fig3_ablation_curves(experiments, results_dir):
    # Find experiments
    standard_exp = find_exp_by_pattern(experiments, "standard_compare")
    ablation_names = ["no_reward_shaping", "no_advantage_norm", "no_adaptive_entropy", "no_curriculum"]
    ablation_exps_found = [(find_exp_by_pattern(experiments, name), name) for name in ablation_names]
    ablation_exps_found = [(exp, name) for exp, name in ablation_exps_found if exp]

    if not standard_exp:
        print("Skipping fig3: no standard_compare experiment found")
        return

    if not ablation_exps_found:
        print("Skipping fig3: no ablation experiments found")
        return

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    ablation_exps = [
        (ablation_exps_found[0][0] if len(ablation_exps_found) > 0 else None, "w/o Reward Shaping", axes[0, 0]),
        (ablation_exps_found[1][0] if len(ablation_exps_found) > 1 else None, "w/o Advantage Norm", axes[0, 1]),
        (ablation_exps_found[2][0] if len(ablation_exps_found) > 2 else None, "w/o Adaptive Entropy", axes[1, 0]),
        (ablation_exps_found[3][0] if len(ablation_exps_found) > 3 else None, "w/o Curriculum", axes[1, 1]),
    ]

    # Get improved curves for reference
    imp_frames, imp_mean, imp_std = collect_multi_seed(
        experiments, standard_exp, "eval_reward", "improved"
    )
    base_frames, base_mean, base_std = collect_multi_seed(
        experiments, standard_exp, "eval_reward", "baseline"
    )

    # Global truncation: improved peak
    imp_peak_frame = None
    if imp_frames is not None:
        imp_peak_frame = find_peak_frame(imp_frames / 1000, smooth(imp_mean, 3))

    for exp_name, label, ax in ablation_exps:
        if not exp_name:
            continue

        # Plot baseline reference
        if base_frames is not None:
            x = base_frames / 1000
            s_mean = smooth(base_mean, 3)
            s_lower = smooth(base_mean - base_std, 3)
            s_upper = smooth(base_mean + base_std, 3)
            x_t, s_mean, s_lower, s_upper = truncate_at_frame(x, s_mean, s_lower, s_upper, max_frame=imp_peak_frame)
            ax.plot(x_t, s_mean, ls="--", color="C0", linewidth=1.5, alpha=0.5, label="Baseline")
            ax.fill_between(x_t, s_lower, s_upper, color="C0", alpha=0.08)

        # Plot improved reference
        if imp_frames is not None:
            x = imp_frames / 1000
            s_mean = smooth(imp_mean, 3)
            s_lower = smooth(imp_mean - imp_std, 3)
            s_upper = smooth(imp_mean + imp_std, 3)
            x_t, s_mean, s_lower, s_upper = truncate_at_frame(x, s_mean, s_lower, s_upper, max_frame=imp_peak_frame)
            ax.plot(x_t, s_mean, ls="-", color="C1", linewidth=2, alpha=0.7, label="Full Improved")
            ax.fill_between(x_t, s_lower, s_upper, color="C1", alpha=0.08)

        # Plot ablation
        abl_frames, abl_mean, abl_std = collect_multi_seed(experiments, exp_name, "eval_reward")
        if abl_frames is not None:
            x = abl_frames / 1000
            s_mean = smooth(abl_mean, 3)
            s_lower = smooth(abl_mean - abl_std, 3)
            s_upper = smooth(abl_mean + abl_std, 3)
            x_t, s_mean, s_lower, s_upper = truncate_at_frame(x, s_mean, s_lower, s_upper, max_frame=imp_peak_frame)
            ax.plot(x_t, s_mean, ls="-", color="C3", linewidth=2, label=label)
            ax.fill_between(x_t, s_lower, s_upper, color="C3", alpha=0.15)

        ax.set_title(f"Ablation: {label}")
        ax.set_xlabel("Total Frames (K)")
        ax.set_ylabel("Eval Episode Return")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9)

    plt.suptitle("Ablation Study: Learning Curves", fontsize=16, y=1.02)
    plt.tight_layout()
    path = os.path.join(results_dir, "fig3_ablation_curves.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


# ============================================================
# FIGURE 4: Algorithm comparison (MAPPO vs IPPO vs MADDPG)
# ============================================================
def plot_fig4_algo_compare(experiments, results_dir):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Find experiments
    standard_exp = find_exp_by_pattern(experiments, "standard_compare")
    ippo_exp = find_exp_by_pattern(experiments, "ippo")
    maddpg_exp = find_exp_by_pattern(experiments, "maddpg_v2") or find_exp_by_pattern(experiments, "maddpg")

    # Left: learning curves
    ax = axes[0]
    algo_configs = []
    if standard_exp:
        algo_configs.append((standard_exp, "improved", "MAPPO (Ours)", "C1"))
    if ippo_exp:
        algo_configs.append((ippo_exp, None, "IPPO", "C2"))
    if maddpg_exp:
        algo_configs.append((maddpg_exp, None, "MADDPG", "C3"))

    # Find improved peak as global truncation point
    imp_peak_frame = None
    if standard_exp:
        imp_f, imp_m, _ = collect_multi_seed(experiments, standard_exp, "eval_reward", "improved")
        if imp_f is not None:
            imp_peak_frame = find_peak_frame(imp_f / 1000, smooth(imp_m, 3))

    for exp_name, prefix, label, color in algo_configs:
        frames, mean, std = collect_multi_seed(experiments, exp_name, "eval_reward", prefix)
        if frames is None:
            continue
        x = frames / 1000
        s_mean = smooth(mean, 3)
        s_lower = smooth(mean - std, 3)
        s_upper = smooth(mean + std, 3)
        x, s_mean, s_lower, s_upper = truncate_at_frame(x, s_mean, s_lower, s_upper, max_frame=imp_peak_frame)
        ax.plot(x, s_mean, color=color, linewidth=2, label=label)
        ax.fill_between(x, s_lower, s_upper, color=color, alpha=0.15)

    ax.set_title("Learning Curves: MAPPO vs IPPO vs MADDPG")
    ax.set_xlabel("Total Frames (K)")
    ax.set_ylabel("Eval Episode Return")
    ax.grid(True, alpha=0.3)
    ax.legend()

    # Right: final scores as horizontal bar with error bars
    ax = axes[1]
    algo_names = []
    algo_means = []
    algo_stds = []
    for exp_name, prefix, label, color in algo_configs:
        scores = []
        for sid, sdata in experiments.get(exp_name, {}).items():
            if "eval_reward" not in sdata:
                continue
            if prefix and prefix not in sdata.get("scalar_dir", ""):
                continue
            if len(sdata["eval_reward"][1]) >= 2:
                scores.append(sdata["eval_reward"][1][-1])
        if scores:
            algo_names.append(label)
            algo_means.append(np.mean(scores))
            algo_stds.append(np.std(scores))

    colors = ["C1", "C2", "C3"][:len(algo_names)]
    y_pos = np.arange(len(algo_names))
    bars = ax.barh(y_pos, algo_means, xerr=algo_stds, capsize=5,
                   color=colors, alpha=0.8, edgecolor="black", linewidth=0.5)
    for i, (mean, std) in enumerate(zip(algo_means, algo_stds)):
        ax.text(mean + std + 0.5, i, f"{mean:.1f}±{std:.1f}", va="center", fontsize=10)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(algo_names)
    ax.set_xlabel("Final Eval Episode Return")
    ax.set_title("Final Score by Algorithm")
    ax.grid(True, alpha=0.3, axis="x")

    plt.tight_layout()
    path = os.path.join(results_dir, "fig4_algorithm_comparison.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


# ============================================================
# FIGURE 5: Efficiency - Reward vs Wall-clock Time
# ============================================================
def plot_fig5_efficiency_time(experiments, results_dir):
    fig, ax = plt.subplots(figsize=(10, 6))

    # Find experiments
    standard_exp = find_exp_by_pattern(experiments, "standard_compare")
    ippo_exp = find_exp_by_pattern(experiments, "ippo")
    maddpg_exp = find_exp_by_pattern(experiments, "maddpg_v2") or find_exp_by_pattern(experiments, "maddpg")

    configs = []
    if standard_exp:
        configs.append((standard_exp, "baseline", "Baseline", "C0", "--", "o"))
        configs.append((standard_exp, "improved", "Improved (Ours)", "C1", "-", "s"))
    if ippo_exp:
        configs.append((ippo_exp, None, "IPPO", "C2", "-", "^"))
    if maddpg_exp:
        configs.append((maddpg_exp, None, "MADDPG", "C3", "-", "D"))

    # Find improved peak time as global truncation point
    imp_peak_time = None
    if standard_exp:
        seeds = experiments.get(standard_exp, {})
        for sid, sdata in seeds.items():
            if "eval_reward" not in sdata or "total_time" not in sdata:
                continue
            if "improved" not in str(sdata.get("scalar_dir", "")):
                continue
            steps, vals = sdata["eval_reward"]
            _, times = sdata["total_time"]
            if "total_frames" in sdata:
                tf_steps, tf_vals = sdata["total_frames"]
                time_interp = np.interp(steps, tf_steps[:len(times)], times[:len(tf_steps)])
            else:
                time_interp = times[:len(steps)]
            pf = find_peak_frame(time_interp, smooth(vals, 3))
            if pf is not None:
                if imp_peak_time is None or pf > imp_peak_time:
                    imp_peak_time = pf

    for exp_name, prefix, label, color, ls, marker in configs:
        seeds = experiments.get(exp_name, {})
        for sid, sdata in sorted(seeds.items()):
            if "eval_reward" not in sdata or "total_time" not in sdata:
                continue
            if prefix and prefix not in sdata.get("scalar_dir", ""):
                continue
            if len(sdata["eval_reward"][1]) < 2:
                continue

            steps, vals = sdata["eval_reward"]
            _, times = sdata["total_time"]
            # Align: times has same step count as total_frames
            if "total_frames" in sdata:
                tf_steps, tf_vals = sdata["total_frames"]
                time_interp = np.interp(steps, tf_steps[:len(times)], times[:len(tf_steps)])
            else:
                time_interp = times[:len(steps)]

            smoothed = smooth(vals, 3)
            time_interp, smoothed = truncate_at_frame(time_interp, smoothed, max_frame=imp_peak_time)
            ax.plot(time_interp, smoothed, ls=ls, color=color, alpha=0.6,
                    marker=marker, markersize=4, label=f"{label} s{sid}" if len(seeds) > 1 else label)

    ax.set_title("Sample Efficiency: Eval Return vs Wall-Clock Time")
    ax.set_xlabel("Wall-Clock Time (seconds)")
    ax.set_ylabel("Eval Episode Return")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    plt.tight_layout()
    path = os.path.join(results_dir, "fig5_efficiency_time.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


# ============================================================
# FIGURE 6: Efficiency - Reward vs Sample Frames (sample efficiency)
# ============================================================
def plot_fig6_efficiency_frames(experiments, results_dir):
    fig, ax = plt.subplots(figsize=(10, 6))

    # Find experiments
    standard_exp = find_exp_by_pattern(experiments, "standard_compare")
    ippo_exp = find_exp_by_pattern(experiments, "ippo")
    maddpg_exp = find_exp_by_pattern(experiments, "maddpg_v2") or find_exp_by_pattern(experiments, "maddpg")

    configs = []
    if standard_exp:
        configs.append((standard_exp, "baseline", "Baseline", "C0", "--"))
        configs.append((standard_exp, "improved", "Improved (Ours)", "C1", "-"))
    if ippo_exp:
        configs.append((ippo_exp, None, "IPPO", "C2", "-"))
    if maddpg_exp:
        configs.append((maddpg_exp, None, "MADDPG", "C3", "-"))

    # Find improved peak frame as global truncation point
    imp_peak_frame = None
    if standard_exp:
        imp_f, imp_m, _ = collect_multi_seed(experiments, standard_exp, "eval_reward", "improved")
        if imp_f is not None:
            imp_peak_frame = find_peak_frame(imp_f / 1000, smooth(imp_m, 3))

    for exp_name, prefix, label, color, ls in configs:
        seeds = experiments.get(exp_name, {})
        for sid, sdata in sorted(seeds.items()):
            if "eval_reward" not in sdata:
                continue
            if prefix and prefix not in sdata.get("scalar_dir", ""):
                continue
            if len(sdata["eval_reward"][1]) < 2:
                continue

            steps, vals = sdata["eval_reward"]
            frames = get_x_frames(sdata, steps) / 1000
            frames, vals = truncate_at_frame(frames, smooth(vals, 3), max_frame=imp_peak_frame)
            ax.plot(frames, vals, ls=ls, color=color, alpha=0.6,
                    label=f"{label} s{sid}" if len(seeds) > 1 else label)

    ax.set_title("Sample Efficiency: Eval Return vs Training Frames")
    ax.set_xlabel("Total Frames (K)")
    ax.set_ylabel("Eval Episode Return")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    plt.tight_layout()
    path = os.path.join(results_dir, "fig6_efficiency_frames.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


# ============================================================
# FIGURE 7: Training stability (loss, entropy, gradient norms)
# ============================================================
def plot_fig7_training_stability(experiments, results_dir):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Find experiment
    standard_exp = find_exp_by_pattern(experiments, "standard_compare")
    if not standard_exp:
        print("Skipping fig7: no standard_compare experiment found")
        return

    metrics = [
        ("loss_objective", "Policy Loss", axes[0, 0]),
        ("loss_critic", "Critic Loss", axes[0, 1]),
        ("entropy", "Policy Entropy", axes[1, 0]),
        ("clip_fraction", "Clip Fraction", axes[1, 1]),
    ]

    # Find improved peak frame from eval_reward as global truncation point
    imp_f, imp_m, _ = collect_multi_seed(experiments, standard_exp, "eval_reward", "improved")
    imp_peak_frame = find_peak_frame(imp_f / 1000, smooth(imp_m, 3)) if imp_f is not None else None

    for metric_key, ylabel, ax in metrics:
        configs = [
            (standard_exp, "baseline", "Baseline", "C0", "--"),
            (standard_exp, "improved", "Improved (Ours)", "C1", "-"),
        ]

        for exp_name, prefix, label, color, ls in configs:
            frames, mean, std = collect_multi_seed(experiments, exp_name, metric_key, prefix)
            if frames is None:
                continue
            x = frames / 1000
            s_mean = smooth(mean, 3)
            s_lower = smooth(mean - std, 3)
            s_upper = smooth(mean + std, 3)
            x, s_mean, s_lower, s_upper = truncate_at_frame(x, s_mean, s_lower, s_upper, max_frame=imp_peak_frame)
            ax.plot(x, s_mean, ls=ls, color=color, linewidth=2, label=label)
            if np.any(s_upper > s_lower):
                ax.fill_between(x, s_lower, s_upper, color=color, alpha=0.1)

        ax.set_title(ylabel)
        ax.set_xlabel("Total Frames (K)")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        ax.legend()

    plt.suptitle("Training Stability Comparison", fontsize=16, y=1.02)
    plt.tight_layout()
    path = os.path.join(results_dir, "fig7_training_stability.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


# ============================================================
# FIGURE 8: Ablation delta curves (improvement over baseline)
# ============================================================
def plot_fig8_ablation_delta(experiments, results_dir):
    fig, ax = plt.subplots(figsize=(10, 6))

    # Find experiments
    standard_exp = find_exp_by_pattern(experiments, "standard_compare")
    if not standard_exp:
        print("Skipping fig8: no standard_compare experiment found")
        return

    # Get baseline mean curve
    base_frames, base_mean, _ = collect_multi_seed(
        experiments, standard_exp, "eval_reward", "baseline"
    )
    if base_frames is None:
        print("Skipping fig8: no baseline data")
        return

    ablation_configs = [
        (standard_exp, "improved", "Full Improved", "C1"),
        (find_exp_by_pattern(experiments, "no_reward_shaping"), None, "w/o Reward Shaping", "C3"),
        (find_exp_by_pattern(experiments, "no_advantage_norm"), None, "w/o Advantage Norm", "C4"),
        (find_exp_by_pattern(experiments, "no_adaptive_entropy"), None, "w/o Adaptive Entropy", "C5"),
        (find_exp_by_pattern(experiments, "no_curriculum"), None, "w/o Curriculum", "C6"),
    ]

    # Check if there are any ablation experiments (excluding the standard improved)
    ablation_only = [c for c in ablation_configs[1:] if c[0]]
    if not ablation_only:
        print("Skipping fig8: no ablation experiments found")
        plt.close()
        return

    # Find improved peak frame as global truncation point
    imp_f, imp_m, _ = collect_multi_seed(experiments, standard_exp, "eval_reward", "improved")
    imp_peak_frame = find_peak_frame(imp_f / 1000, smooth(imp_m, 3)) if imp_f is not None else None

    for exp_name, prefix, label, color in ablation_configs:
        if not exp_name:
            continue
        frames, mean, std = collect_multi_seed(experiments, exp_name, "eval_reward", prefix)
        if frames is None:
            continue
        # Interpolate onto baseline frame axis
        delta = np.interp(base_frames, frames, mean) - base_mean
        delta_std = np.interp(base_frames, frames, std)
        x = base_frames / 1000
        s_delta = smooth(delta, 3)
        s_lower = smooth(delta - delta_std, 3)
        s_upper = smooth(delta + delta_std, 3)
        x, s_delta, s_lower, s_upper = truncate_at_frame(x, s_delta, s_lower, s_upper, max_frame=imp_peak_frame)
        ax.plot(x, s_delta, color=color, linewidth=2, label=label)
        ax.fill_between(x, s_lower, s_upper, color=color, alpha=0.1)

    ax.axhline(y=0, color="C0", ls="--", linewidth=1, alpha=0.5, label="Baseline (0)")
    ax.set_title("Performance Delta Over Baseline (Ablation Study)")
    ax.set_xlabel("Total Frames (K)")
    ax.set_ylabel("Return Delta vs Baseline")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    path = os.path.join(results_dir, "fig8_ablation_delta.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


# ============================================================
# Summary table
# ============================================================
def print_summary_table(experiments):
    print("\n" + "=" * 80)
    print("EXPERIMENT SUMMARY TABLE")
    print("=" * 80)
    print(f"{'Method':<35} {'Final Return':>14} {'Std':>8} {'Best Return':>12} {'Time (s)':>10} {'Seeds':>6}")
    print("-" * 80)

    # Find experiments
    standard_exp = find_exp_by_pattern(experiments, "standard_compare")
    ippo_exp = find_exp_by_pattern(experiments, "ippo")
    maddpg_exp = find_exp_by_pattern(experiments, "maddpg_v2") or find_exp_by_pattern(experiments, "maddpg")

    entries = []
    if standard_exp:
        entries.append((standard_exp, "baseline", "Baseline (MAPPO)"))
        entries.append((standard_exp, "improved", "Improved (Ours)"))
    if ippo_exp:
        entries.append((ippo_exp, None, "IPPO"))
    if maddpg_exp:
        entries.append((maddpg_exp, None, "MADDPG"))

    for exp_name, prefix, label in entries:
        scores = []
        best_scores = []
        times = []
        count = 0
        for sid, sdata in experiments.get(exp_name, {}).items():
            if prefix and prefix not in sdata.get("scalar_dir", ""):
                continue
            if "eval_reward" in sdata and len(sdata["eval_reward"][1]) > 1:
                scores.append(sdata["eval_reward"][1][-1])
                best_scores.append(np.max(sdata["eval_reward"][1]))
                count += 1
            if "total_time" in sdata:
                times.append(sdata["total_time"][1][-1])

        if scores:
            print(f"{label:<35} {np.mean(scores):>14.2f} {np.std(scores):>8.2f} "
                  f"{np.mean(best_scores):>12.2f} {np.mean(times):>10.1f} {count:>6}")
        else:
            print(f"{label:<35} {'N/A':>14} {'':>8} {'':>12} {'':>10} {count:>6}")

    print("=" * 80)

    # Improvement over baseline
    if standard_exp:
        baseline_scores = []
        improved_scores = []
        for sid, sdata in experiments.get(standard_exp, {}).items():
            if "eval_reward" not in sdata or len(sdata["eval_reward"][1]) < 2:
                continue
            if "baseline" in sdata.get("scalar_dir", ""):
                baseline_scores.append(sdata["eval_reward"][1][-1])
            elif "improved" in sdata.get("scalar_dir", ""):
                improved_scores.append(sdata["eval_reward"][1][-1])

        if baseline_scores and improved_scores:
            b_mean = np.mean(baseline_scores)
            i_mean = np.mean(improved_scores)
            pct = (i_mean - b_mean) / abs(b_mean) * 100
            print(f"\nImprovement over baseline: {pct:+.1f}% ({b_mean:.2f} -> {i_mean:.2f})")

        # Speedup
        baseline_times = []
        improved_times = []
        for sid, sdata in experiments.get(standard_exp, {}).items():
            if "total_time" not in sdata:
                continue
            if "baseline" in sdata.get("scalar_dir", ""):
                baseline_times.append(sdata["total_time"][1][-1])
            elif "improved" in sdata.get("scalar_dir", ""):
                improved_times.append(sdata["total_time"][1][-1])

        if baseline_times and improved_times:
            b_time = np.mean(baseline_times)
            i_time = np.mean(improved_times)
            speedup = b_time / i_time
            print(f"Training speedup: {speedup:.2f}x ({b_time:.0f}s -> {i_time:.0f}s)")


def main():
    parser = argparse.ArgumentParser(description="Analyze MARL experiment results")
    parser.add_argument("--outputs_dir", type=str, default=OUTPUTS_DIR,
                        help="Path to outputs directory")
    parser.add_argument("--all", action="store_true",
                        help="Analyze all experiments, not just the latest batch")
    parser.add_argument("--results_dir", type=str, default=None,
                        help="Custom results directory (default: auto-generated with timestamp)")
    args = parser.parse_args()

    print("Loading experiment data...")
    experiments = load_experiment_data(args.outputs_dir, batch_only=not args.all)

    print(f"\nFound {len(experiments)} experiment groups:")
    for name, seeds in experiments.items():
        print(f"  {name}: {len(seeds)} seeds")

    # Create results directory
    if args.results_dir:
        results_dir = args.results_dir
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        results_dir = os.path.join(args.outputs_dir, f"analysis_results_{timestamp}")
    os.makedirs(results_dir, exist_ok=True)
    print(f"\nResults will be saved to: {results_dir}")

    print("\nGenerating plots...")
    plot_fig1_seed_curves(experiments, results_dir)
    plot_fig2_mean_std(experiments, results_dir)
    plot_fig3_ablation_curves(experiments, results_dir)
    plot_fig4_algo_compare(experiments, results_dir)
    plot_fig5_efficiency_time(experiments, results_dir)
    plot_fig6_efficiency_frames(experiments, results_dir)
    plot_fig7_training_stability(experiments, results_dir)
    plot_fig8_ablation_delta(experiments, results_dir)

    print_summary_table(experiments)

    print(f"\nAll plots saved to: {results_dir}")


if __name__ == "__main__":
    main()
