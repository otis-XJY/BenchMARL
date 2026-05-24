#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# python scripts/navigation_marl/analyze_navigation_runs.py \
#   --root results/navigation_maddpg_hi10m_0420 \
#   --extra-scalar train_agents_loss_actor.csv \
#   --extra-scalar train_agents_loss_value.csv

"""Parallel navigation study (layer 2): same outputs as ``run_navigation_study.py`` via joblib.

Uses the ``joblib`` package directly (scheduling pattern similar to Hydra's JoblibLauncher,
but **not** ``override hydra/launcher: joblib`` on ``benchmarl/run.py``).

Install: ``pip install joblib``

By default, ISAC uses ``navigation_marl_multi_isac.yaml`` and MADDPG uses
``navigation_marl_multi_maddpg.yaml``; pass ``--experiment-yaml <name>`` to use one file
for every algorithm.
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path
from typing import List, Optional, Set, Tuple

import torch

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import _navigation_study_core as _core  # noqa: E402


def _parse_cuda_devices(s: str) -> List[int]:
    out: List[int] = []
    for part in s.split(","):
        part = part.strip()
        if part:
            out.append(int(part))
    return out


def _devices_for_job(
    job_index: int,
    strategy: str,
    cuda_devices: List[int],
) -> Tuple[str, str]:
    if strategy == "round_robin" and torch.cuda.is_available() and cuda_devices:
        d = cuda_devices[job_index % len(cuda_devices)]
        dev = f"cuda:{d}"
        return dev, dev
    if torch.cuda.is_available():
        return "cuda:0", "cuda:0"
    return "cpu", "cpu"


def main(argv: Optional[List[str]] = None) -> None:
    try:
        from joblib import Parallel, delayed
    except ImportError as e:  # pragma: no cover
        raise SystemExit(
            "Install joblib: pip install joblib\n"
            "(This is separate from Hydra's hydra-joblib-launcher plugin.)"
        ) from e

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/navigation_marl_multi"),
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
            "If set, use this experiment yaml for every algorithm (overrides "
            "--experiment-yaml-isac / --experiment-yaml-maddpg)."
        ),
    )
    p.add_argument(
        "--experiment-yaml-isac",
        type=str,
        default="navigation_marl_multi_isac.yaml",
        help="Experiment yaml basename when algorithm is isac (default: split multi profile).",
    )
    p.add_argument(
        "--experiment-yaml-maddpg",
        type=str,
        default="navigation_marl_multi_maddpg.yaml",
        help="Experiment yaml basename when algorithm is maddpg (default: split multi profile).",
    )
    p.add_argument("--n-agents", type=int, default=4)
    p.add_argument("--max-steps", type=int, default=200)
    p.add_argument(
        "--smoke",
        action="store_true",
        help="Very short run (24k frames, one collection iter) for sanity check",
    )
    p.add_argument(
        "--n-jobs",
        type=int,
        default=-1,
        help="joblib.Parallel n_jobs (-1 = all cores)",
    )
    p.add_argument(
        "--backend",
        type=str,
        default="loky",
        help="joblib parallel backend (default: loky)",
    )
    p.add_argument(
        "--device-strategy",
        type=str,
        choices=["single", "round_robin"],
        default="single",
        help="single: share cuda:0; round_robin: cycle --cuda-devices",
    )
    p.add_argument(
        "--cuda-devices",
        type=str,
        default="0",
        help="Comma-separated GPU indices for round_robin (e.g. 0,1)",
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

    jobs: List[Tuple[int, str, int]] = []
    j = 0
    for algo in args.algos:
        for seed in args.seeds:
            jobs.append((j, algo, seed))
            j += 1

    cuda_list = _parse_cuda_devices(args.cuda_devices)
    if (
        args.device_strategy == "single"
        and torch.cuda.is_available()
        and args.n_jobs != 1
        and len(jobs) > 1
    ):
        warnings.warn(
            "device-strategy=single with multiple parallel jobs on cuda:0 may OOM. "
            "Use --n-jobs 1, or --device-strategy round_robin --cuda-devices 0,1,..., "
            "or the sequential run_navigation_study.py.",
            stacklevel=1,
        )

    def _run(job_index: int, algo: str, seed: int) -> None:
        train_d, samp_d = _devices_for_job(job_index, args.device_strategy, cuda_list)
        exp_yaml = _yaml_for_algo(algo)
        meta = {
            "backend": "joblib",
            "entry": "run_navigation_study_joblib.py",
            "n_jobs": args.n_jobs,
            "device_strategy": args.device_strategy,
            "cuda_devices": cuda_list,
            "job_index": job_index,
            "experiment_yaml": Path(exp_yaml).name,
            "experiment_yaml_shared_override": args.experiment_yaml,
            "experiment_yaml_isac": args.experiment_yaml_isac,
            "experiment_yaml_maddpg": args.experiment_yaml_maddpg,
        }
        print(
            f"=== {algo} seed={seed} yaml={exp_yaml} train={train_d} sampling={samp_d} ===",
            flush=True,
        )
        _core.run_single_experiment(
            algo,
            seed,
            output_dir,
            max_n_frames_override=max_override,
            n_agents=args.n_agents,
            max_steps=args.max_steps,
            train_device=train_d,
            sampling_device=samp_d,
            parallel_meta=meta,
            experiment_yaml=exp_yaml,
        )

    Parallel(n_jobs=args.n_jobs, backend=args.backend)(
        delayed(_run)(ji, algo, seed) for ji, algo, seed in jobs
    )


if __name__ == "__main__":
    main(sys.argv[1:])
