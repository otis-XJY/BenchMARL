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

# Config-driven experiment (preferred for reproducible runs)
python mappo_balance_improved.py --config configs/01_standard_compare.yaml

# Run with specific output directory (timestamped by default if not specified)
python mappo_balance_improved.py --config configs/01_standard_compare.yaml --output_root outputs/my_experiment

# Multi-seed comparison
python mappo_balance_improved.py --mode compare --seeds 0,1,2 --total_frames 500000

# Improved only with tensorboard
python mappo_balance_improved.py --mode improved --tensorboard --total_frames 300000

# Baseline only
python balance_code_xxylyl/CODE/train_vmas_balance_mappo.py --seed 42 --total_frames 200000

# Multi-algorithm comparison (IPPO, MADDPG, MASAC, etc.)
python run_algorithm_compare.py --config configs/07_algo_ippo.yaml
python run_algorithm_compare.py --algo mappo --seeds 0,1,2 --total_frames 200000
python run_algorithm_compare.py --config configs/07_algo_maddpg.yaml --output_root outputs/my_experiment

# Run all experiments (standard + ablations + algo comparisons)
# Creates a timestamped folder outputs/YYYYMMDD_HHMMSS/ with all results
bash run_all_experiments.sh

# Generate analysis figures (auto-detects latest batch)
python analyze_results.py

# Analyze all experiments (including historical)
python analyze_results.py --all

# Analyze specific output directory
python analyze_results.py --outputs_dir outputs/20260525_094522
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

**`run_algorithm_compare.py`** — Multi-algorithm comparison runner. Supports 8 algorithms (MAPPO, IPPO, MADDPG, MASAC, ISAC, QMIX, VDN, IDDPG) via `ALGO_MAP` dict. Accepts `--config` YAML or `--algo` + `--seeds` CLI args. Outputs per-algorithm results for cross-algorithm analysis.

**`plot.py`** — Reads BenchMARL CSV scalar logs, generates per-seed and comparison PNG plots. Uses `counters_total_frames.csv` as x-axis.

**`analyze_results.py`** — Generates 8 publication-ready figures from experiment outputs: eval reward curves, multi-seed CI bands, ablation study curves, algorithm comparison curves, training efficiency (wall-clock + sample frames), loss curves, and ablation delta curves. Writes to `outputs/assignment_results/`.

**`mappo_balance_benchmarl.py`** — BenchMARL standard flow version. Uses `Benchmark` API with JSON output (marl-eval format) and `Plotting` class for standardized evaluation.

**`balance_code_xxylyl/CODE/train_vmas_balance_mappo.py`** — Original baseline script (no reward shaping, no comparison mode).

## Config-Driven Experiments

`configs/` contains 10 YAML experiment configs. Each config is self-documenting with a header comment explaining its purpose and run command. The `--config` flag on `mappo_balance_improved.py` and `run_algorithm_compare.py` loads these.

Config naming convention:
- `01_` — Standard comparison (baseline vs improved, all improvements)
- `02_`–`05_` — Ablation studies (remove one improvement at a time)
- `06_` — Variant with decomposed critic
- `07_` — Algorithm comparisons (MAPPO vs IPPO vs MADDPG vs MASAC)

## Data Flow

Training outputs (CSV scalars, TensorBoard logs, `.pt` checkpoints) go to `outputs/<timestamp>/<experiment_name>/<profile>_seed_<n>/`.

When using `run_all_experiments.sh`, all results are saved in a single timestamped folder:
```
outputs/<YYYYMMDD_HHMMSS>/
├── exp01_standard_compare/          # Standard comparison
│   ├── baseline_seed_0/scalars/     # CSV logs per seed
│   ├── baseline_seed_1/scalars/
│   ├── improved_seed_0/scalars/
│   └── ...
├── exp02_ablation_no_reward_shaping/
├── exp03_ablation_no_advantage_norm/
├── exp04_ablation_no_adaptive_entropy/
├── exp05_ablation_no_curriculum/
├── algo_compare_ippo/
├── algo_compare_maddpg/
└── analysis_results_*/              # Generated plots
    ├── fig1_seed_curves.png
    ├── fig2_mean_std_comparison.png
    └── ...
```

When running individual experiments without `--output_root`, results are saved to:
```
outputs/<save_name>_<timestamp>/
```

## BenchMARL Config Pattern

BenchMARL configs are built programmatically via `get_from_yaml()` methods on task, algorithm, model, and experiment classes, then modified via attribute assignment before passing to the `Experiment` constructor. The script does not use Hydra config files directly.
