import os
import argparse

from benchmarl.algorithms import MappoConfig
from benchmarl.environments import VmasTask
from benchmarl.experiment import Experiment, ExperimentConfig
from benchmarl.models.mlp import MlpConfig


def build_parser():
    parser = argparse.ArgumentParser(
        description="Train MAPPO on VMAS BALANCE with BenchMARL"
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--train_device",
        type=str,
        default="cuda",
        choices=["cpu", "cuda"],
        help="Device used for training",
    )
    parser.add_argument(
        "--sampling_device",
        type=str,
        default="cpu",
        choices=["cpu", "cuda"],
        help="Device used for environment sampling",
    )
    parser.add_argument(
        "--buffer_device",
        type=str,
        default="cpu",
        choices=["cpu", "cuda", "disk"],
        help="Device used for buffer",
    )
    parser.add_argument(
        "--total_frames",
        type=int,
        default=200000,
        help="Total training frames",
    )
    parser.add_argument(
        "--frames_per_batch",
        type=int,
        default=2000,
        help="Collected frames per training iteration",
    )
    parser.add_argument(
        "--n_envs",
        type=int,
        default=10,
        help="Number of vectorized environments per worker",
    )
    parser.add_argument(
        "--minibatch_iters",
        type=int,
        default=10,
        help="Number of minibatch passes for each collected batch",
    )
    parser.add_argument(
        "--minibatch_size",
        type=int,
        default=500,
        help="Minibatch size for on-policy updates",
    )
    parser.add_argument(
        "--eval_interval",
        type=int,
        default=20000,
        help="Evaluation interval in collected frames; must be a multiple of frames_per_batch",
    )
    parser.add_argument(
        "--eval_episodes",
        type=int,
        default=5,
        help="Number of evaluation episodes",
    )
    parser.add_argument(
        "--save_name",
        type=str,
        default="vmas_balance_mappo",
        help="Name of output subfolder",
    )
    return parser


def main():
    args = build_parser().parse_args()

    # ---- Basic validation ----
    if args.eval_interval % args.frames_per_batch != 0:
        raise ValueError(
            f"eval_interval ({args.eval_interval}) must be a multiple of "
            f"frames_per_batch ({args.frames_per_batch})"
        )

    # checkpoint interval这里沿用eval_interval，也必须满足整倍数关系
    checkpoint_interval = args.eval_interval

    # ---- Load task / algorithm / model configs from BenchMARL yaml ----
    task = VmasTask.BALANCE.get_from_yaml()
    algorithm_config = MappoConfig.get_from_yaml()
    model_config = MlpConfig.get_from_yaml()
    critic_model_config = MlpConfig.get_from_yaml()

    # ---- Load and override experiment config ----
    experiment_config = ExperimentConfig.get_from_yaml()

    # Devices
    experiment_config.sampling_device = args.sampling_device
    experiment_config.train_device = args.train_device
    experiment_config.buffer_device = args.buffer_device

    # Training budget: use max_n_frames only
    experiment_config.max_n_iters = None
    experiment_config.max_n_frames = args.total_frames

    # On-policy collection / optimization
    experiment_config.on_policy_collected_frames_per_batch = args.frames_per_batch
    experiment_config.on_policy_n_envs_per_worker = args.n_envs
    experiment_config.on_policy_n_minibatch_iters = args.minibatch_iters
    experiment_config.on_policy_minibatch_size = args.minibatch_size

    # Evaluation
    experiment_config.evaluation = True
    experiment_config.render = False
    experiment_config.evaluation_interval = args.eval_interval
    experiment_config.evaluation_episodes = args.eval_episodes
    experiment_config.evaluation_deterministic_actions = True
    experiment_config.evaluation_static = True

    # Logging
    # 若你环境里tensorboard logger有依赖问题，可临时改成 ["csv"]
    experiment_config.loggers = ["csv", "tensorboard"]
    experiment_config.create_json = False

    # Checkpoint
    experiment_config.checkpoint_interval = checkpoint_interval
    experiment_config.checkpoint_at_end = True
    experiment_config.keep_checkpoints_num = 3

    # Save folder: absolute path based on this script location
    base_dir = os.path.dirname(os.path.abspath(__file__))
    save_dir = os.path.join(base_dir, "outputs", args.save_name)
    os.makedirs(save_dir, exist_ok=True)
    experiment_config.save_folder = save_dir

    # ---- Build experiment ----
    experiment = Experiment(
        task=task,
        algorithm_config=algorithm_config,
        model_config=model_config,
        critic_model_config=critic_model_config,
        seed=args.seed,
        config=experiment_config,
    )

    # ---- Run ----
    print(">>> Training started")
    print(f">>> seed               = {args.seed}")
    print(f">>> train_device       = {args.train_device}")
    print(f">>> sampling_device    = {args.sampling_device}")
    print(f">>> buffer_device      = {args.buffer_device}")
    print(f">>> total_frames       = {args.total_frames}")
    print(f">>> frames_per_batch   = {args.frames_per_batch}")
    print(f">>> eval_interval      = {args.eval_interval}")
    print(f">>> save_dir           = {save_dir}")

    experiment.run()

    print(">>> Training finished successfully.")


if __name__ == "__main__":
    main()