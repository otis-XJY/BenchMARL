# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

MARL research project improving MAPPO on the VMAS Balance task. Implements six algorithmic improvements (reward shaping, larger critic, full-batch PPO, tuned hyperparams, increased parallelism, eval-interval alignment) over a baseline MAPPO configuration using BenchMARL v1.5.2 and TorchRL.

## Environment

Conda env `benchmarl_env` (Python 3.10). Spec in `balance_code_xxylyl/CODE/environment.yml`.

Key deps: `benchmarl==1.5.2`, `torch==2.11.0+cu128`, `torchrl==0.11.1`, `tensordict==0.11.0`, `vmas==1.5.2`, `hydra-core==1.3.2`

## Common Commands

```bash
# Run improved training (compare mode, default)
python mappo_balance_improved.py --mode compare --total_frames 200000

# Multi-seed comparison
python mappo_balance_improved.py --mode compare --seeds 0,1,2 --total_frames 500000

# Improved only with tensorboard
python mappo_balance_improved.py --mode improved --tensorboard --total_frames 300000

# Baseline only
python balance_code_xxylyl/CODE/train_vmas_balance_mappo.py --seed 42 --total_frames 200000

# Generate comparison plots (auto-detects latest experiment)
python plot.py
python plot.py --outputs_dir ./outputs/vmas_balance_mappo_compare
```

No tests, linting, or CI/CD are configured.

## Architecture

**VMAS Balance observation layout** (indices used by reward shaping):
```
0:2   agent position          8:10  package_pos - goal_pos
2:4   agent velocity          10:12 package velocity
4:6   agent_pos - package_pos 12:14 line velocity
6:8   agent_pos - line_pos    14    line angular velocity
                              15    line rotation mod pi
```

**`mappo_balance_improved.py`** (main script):
- `BalanceTrainRewardTransform` (line 60) — TorchRL `Transform` that adds potential-based reward shaping during training only (tilt, angular velocity, centering, action penalties). Extracts observation indices to compute a potential function.
- `TrainingRewardShapedTask` (line 180) — Wraps BenchMARL `TaskClass` to inject reward shaping into training envs while keeping eval envs untouched.
- `build_parser()` (line 483) — CLI args with `--profile baseline|improved` presets.
- `make_configs()` (line 566) — Builds BenchMARL task/algorithm/model/experiment configs from CLI args.
- `run_one()` (line 710) — Single training run for one profile+seed.
- `main()` (line 856) — Orchestrates multi-seed, multi-profile runs and prints summary tables.

**`plot.py`** — Reads BenchMARL CSV scalar logs, generates per-seed and comparison PNG plots. Uses `counters_total_frames.csv` as x-axis.

**`mappo_balance_benchmarl.py`** — BenchMARL standard flow version. Uses `Benchmark` API with JSON output (marl-eval format) and `Plotting` class for standardized evaluation.

**`balance_code_xxylyl/CODE/train_vmas_balance_mappo.py`** — Original baseline script (no reward shaping, no comparison mode).

## Data Flow

Training outputs (CSV scalars, TensorBoard logs, `.pt` checkpoints) go to `outputs/<experiment_name>/<profile>_seed_<n>/`. The plot script reads these CSVs and writes PNGs to `outputs/<experiment>/results/`.

Output structure:
```
outputs/<experiment>/
├── improved_seed_0/scalars/   # CSV logs per seed
├── baseline_seed_0/scalars/
└── results/                   # Generated plots
```

## BenchMARL Config Pattern

BenchMARL configs are built programmatically via `get_from_yaml()` methods on task, algorithm, model, and experiment classes, then modified via attribute assignment before passing to the `Experiment` constructor. The script does not use Hydra config files directly.
