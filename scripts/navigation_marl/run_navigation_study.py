#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Train ISAC vs MADDPG on VMAS ``navigation`` with BenchMARL APIs (sequential).

Writes:
  - TorchRL scalar CSVs + eval videos under ``<output-dir>/<algo>/seed_<k>/<exp_name>/``
  - One row per finished episode: ``<output-dir>/<algo>/seed_<k>/<algo>_seed_<k>_episodes.csv``
  - ``runs_manifest.json`` per seed directory

For parallel (joblib, same outputs), use ``run_navigation_study_joblib.py``; that path
does **not** use Hydra's ``override hydra/launcher: joblib``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional, Set

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import _navigation_study_core as _core  # noqa: E402


def main(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/navigation_marl"),
        help="Root directory for all runs",
    )
    p.add_argument(
        "--algos", nargs="+", default=["isac", "maddpg"], help="Algorithms to run"
    )
    p.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[0, 1, 2, 3, 4],
        help="Random seeds (e.g. 0 1 2 3 4)",
    )
    p.add_argument(
        "--max-n-frames",
        type=int,
        default=None,
        help="Override max_n_frames (default from experiment override yaml)",
    )
    p.add_argument(
        "--experiment-yaml",
        type=str,
        default=None,
        help=(
            "If set, use this yaml for every algorithm; otherwise use per-algorithm defaults."
        ),
    )
    p.add_argument(
        "--experiment-yaml-isac",
        type=str,
        default="navigation_marl.yaml",
        help="Experiment yaml basename for isac when --experiment-yaml is unset.",
    )
    p.add_argument(
        "--experiment-yaml-maddpg",
        type=str,
        default="navigation_marl.yaml",
        help="Experiment yaml basename for maddpg when --experiment-yaml is unset.",
    )
    p.add_argument("--n-agents", type=int, default=4)
    p.add_argument("--max-steps", type=int, default=200)
    p.add_argument(
        "--smoke",
        action="store_true",
        help="Very short run (24k frames, one collection iter) for sanity check",
    )
    args = p.parse_args(argv)

    def _yaml_for_algo(algo: str) -> str:
        if args.experiment_yaml is not None:
            return args.experiment_yaml
        return (
            args.experiment_yaml_isac
            if algo.lower() == "isac"
            else args.experiment_yaml_maddpg
        )

    yamls_to_check: Set[str] = {_yaml_for_algo(a) for a in args.algos}
    for y in sorted(yamls_to_check):
        _core.resolve_experiment_override_yaml(y)

    output_dir = args.output_dir.resolve()
    max_override: Optional[int] = args.max_n_frames
    if args.smoke:
        max_override = 24_000

    for algo in args.algos:
        exp_yaml = _yaml_for_algo(algo)
        for seed in args.seeds:
            print(f"=== {algo} seed={seed} yaml={exp_yaml} ===", flush=True)
            _core.run_single_experiment(
                algo,
                seed,
                output_dir,
                max_n_frames_override=max_override,
                n_agents=args.n_agents,
                max_steps=args.max_steps,
                experiment_yaml=exp_yaml,
            )


if __name__ == "__main__":
    main(sys.argv[1:])
