import os
import glob
import re
import argparse
from typing import Dict, Optional, List

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def sanitize_filename(name: str) -> str:
    name = name.strip().lower().replace(" ", "_")
    name = re.sub(r"[^a-zA-Z0-9_]", "", name)
    return name


def read_scalar_csv(filepath: str) -> pd.DataFrame:
    df = pd.read_csv(filepath, header=None)
    if df.shape[1] == 2:
        df.columns = ["step", "value"]
    elif df.shape[1] >= 3:
        df = df.iloc[:, :3].copy()
        df.columns = ["wall_time", "step", "value"]
    else:
        raise ValueError(f"无法解析文件 {filepath}, 列数为 {df.shape[1]}")
    df["step"] = pd.to_numeric(df["step"], errors="coerce")
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df = df.dropna(subset=["step", "value"]).reset_index(drop=True)
    return df


def build_x_axis_from_total_frames(scalar_dir: str) -> pd.DataFrame:
    frames_path = os.path.join(scalar_dir, "counters_total_frames.csv")
    if not os.path.exists(frames_path):
        raise FileNotFoundError(f"未找到 {frames_path}")
    df_frames = read_scalar_csv(frames_path)[["step", "value"]].copy()
    df_frames = df_frames.rename(columns={"value": "total_frames"})
    return df_frames


def get_plot_dataframe(metric_path: str, df_frames: pd.DataFrame) -> pd.DataFrame:
    df_metric = read_scalar_csv(metric_path)[["step", "value"]].copy()
    df_plot = pd.merge(df_metric, df_frames, on="step", how="left")
    df_plot["x"] = df_plot["total_frames"].fillna(df_plot["step"])
    df_plot = df_plot.sort_values("x").reset_index(drop=True)
    return df_plot


def find_scalar_dirs(experiment_dir: str) -> List[str]:
    candidates = []
    direct = os.path.join(experiment_dir, "scalars")
    if os.path.isdir(direct):
        candidates.append(direct)
    recursive = glob.glob(os.path.join(experiment_dir, "**", "scalars"), recursive=True)
    for p in recursive:
        if os.path.isdir(p):
            candidates.append(p)
    candidates = list(dict.fromkeys(os.path.normpath(p) for p in candidates))
    for d in candidates:
        if os.path.exists(os.path.join(d, "counters_total_frames.csv")):
            return [d]
    return candidates[:1]


def find_experiment_dirs(outputs_dir: str, algo_version: str) -> List[str]:
    if not os.path.exists(outputs_dir):
        return []
    candidates = []
    pattern = f"{algo_version}_seed_*"
    for path in glob.glob(os.path.join(outputs_dir, pattern)):
        if os.path.isdir(path):
            candidates.append(path)
    candidates = sorted(candidates, key=os.path.getmtime, reverse=True)
    return candidates


def load_run_infos(outputs_dir: str, algo_version: str) -> List[Dict]:
    infos = []
    exp_dirs = find_experiment_dirs(outputs_dir, algo_version)
    for exp_dir in exp_dirs:
        scalar_dirs = find_scalar_dirs(exp_dir)
        if not scalar_dirs:
            continue
        scalar_dir = scalar_dirs[0]
        try:
            df_frames = build_x_axis_from_total_frames(scalar_dir)
        except FileNotFoundError:
            continue
        infos.append({
            "algo_version": algo_version,
            "experiment_dir": exp_dir,
            "experiment_name": os.path.basename(exp_dir),
            "scalar_dir": scalar_dir,
            "df_frames": df_frames,
        })
    return infos


def plot_compare_curves_seed(
    seed_df_baseline: pd.DataFrame,
    seed_df_improved: pd.DataFrame,
    title: str,
    xlabel: str,
    ylabel: str,
    output_path: str,
    smooth_window: int = 5,
):
    """绘制单种子对比图：仅显示 baseline 和 improved 的曲线（无聚合）"""
    color_map = {"baseline": "tab:blue", "improved": "tab:orange"}
    plt.figure(figsize=(9, 6))

    # ---- baseline ----
    if not seed_df_baseline.empty:
        # 原始曲线（淡）
        plt.plot(
            seed_df_baseline["x"].values,
            seed_df_baseline["value"].values,
            linewidth=1.0,
            alpha=0.3,
            color=color_map["baseline"],
            label="_nolegend_",
        )
        # 平滑曲线（主线）
        smooth_b = seed_df_baseline["value"].rolling(window=smooth_window, min_periods=1).mean()
        plt.plot(
            seed_df_baseline["x"].values,
            smooth_b.values,
            linewidth=2.4,
            label="baseline",
            color=color_map["baseline"],
        )

    # ---- improved ----
    if not seed_df_improved.empty:
        plt.plot(
            seed_df_improved["x"].values,
            seed_df_improved["value"].values,
            linewidth=1.0,
            alpha=0.3,
            color=color_map["improved"],
            label="_nolegend_",
        )
        smooth_i = seed_df_improved["value"].rolling(window=smooth_window, min_periods=1).mean()
        plt.plot(
            seed_df_improved["x"].values,
            smooth_i.values,
            linewidth=2.4,
            label="improved",
            color=color_map["improved"],
        )

    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close()


def plot_single_curve(
    df_plot: pd.DataFrame,
    title: str,
    xlabel: str,
    ylabel: str,
    output_path: str,
    smooth_window: int = 5,
):
    if df_plot.empty:
        return
    df_plot = df_plot.copy()
    df_plot["smooth"] = df_plot["value"].rolling(window=smooth_window, min_periods=1).mean()
    plt.figure(figsize=(9, 6))
    plt.plot(
        df_plot["x"].values,
        df_plot["value"].values,
        marker="o",
        markersize=3,
        linewidth=1.0,
        alpha=0.35,
        label="Raw",
    )
    plt.plot(
        df_plot["x"].values,
        df_plot["smooth"].values,
        linewidth=2.2,
        label="Smoothed",
    )
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close()


def find_latest_experiment_root(base_dir: str = "./outputs") -> str:
    if not os.path.exists(base_dir):
        raise FileNotFoundError(f"未找到 {base_dir}")
    candidates = []
    for d in os.listdir(base_dir):
        full = os.path.join(base_dir, d)
        if os.path.isdir(full) and d.startswith("vmas_balance"):
            candidates.append(full)
    if not candidates:
        raise FileNotFoundError(f"在 {base_dir} 下未找到 vmas_balance 开头的实验目录")
    return sorted(candidates, key=os.path.getmtime, reverse=True)[0]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs_dir", type=str, default=None,
                        help="实验输出根目录（若未指定，自动检测 ./outputs 下最新的实验目录）")
    parser.add_argument("--results_dir", type=str, default=None,
                        help="结果图片保存根目录（默认为 outputs_dir/results）")
    parser.add_argument("--smooth_window", type=int, default=5, help="平滑窗口大小")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.outputs_dir is None:
        args.outputs_dir = find_latest_experiment_root("./outputs")
        print(f"自动检测到实验目录: {args.outputs_dir}")
    else:
        if not os.path.exists(args.outputs_dir):
            print(f"错误: 目录不存在 {args.outputs_dir}")
            return

    results_dir = args.results_dir or os.path.join(args.outputs_dir, "results")
    single_dir = os.path.join(results_dir, "single")
    compare_dir = os.path.join(results_dir, "compare")
    os.makedirs(single_dir, exist_ok=True)
    os.makedirs(compare_dir, exist_ok=True)

    print(f"实验根目录: {args.outputs_dir}")
    print(f"图像保存目录: {results_dir}")

    # 加载实验信息
    run_infos: Dict[str, List[Dict]] = {}
    for algo in ["baseline", "improved"]:
        infos = load_run_infos(args.outputs_dir, algo)
        if infos:
            run_infos[algo] = infos
            print(f"[已加载] {algo} ({len(infos)} 个种子)")

    if not run_infos:
        raise RuntimeError("未找到任何实验数据，无法绘图。")

    metrics_to_plot = {
        "eval_episode_return_mean": {
            "title": "Eval Episode Return (Mean)",
            "filename": "eval_agents_reward_episode_reward_mean.csv",
            "ylabel": "Return",
        },
        "train_episode_return_mean": {
            "title": "Train Episode Return (Mean)",
            "filename": "collection_agents_reward_episode_reward_mean.csv",
            "ylabel": "Return",
        },
        "train_reward_mean": {
            "title": "Train Reward (Mean)",
            "filename": "collection_reward_reward_mean.csv",
            "ylabel": "Reward",
        },
    }

    # ---- 1. 单种子单图（保留） ----
    for algo_version, infos in run_infos.items():
        for info in infos:
            scalar_dir = info["scalar_dir"]
            df_frames = info["df_frames"]
            experiment_name = info["experiment_name"]
            for metric_key, metric_info in metrics_to_plot.items():
                metric_file = os.path.join(scalar_dir, metric_info["filename"])
                if not os.path.exists(metric_file):
                    continue
                try:
                    df_plot = get_plot_dataframe(metric_file, df_frames)
                    if df_plot.empty:
                        continue
                    save_name = f"{experiment_name}_{sanitize_filename(metric_key)}.png"
                    save_path = os.path.join(single_dir, save_name)
                    plot_single_curve(
                        df_plot=df_plot,
                        title=f"{metric_info['title']} {experiment_name}",
                        xlabel="Total Frames",
                        ylabel=metric_info["ylabel"],
                        output_path=save_path,
                        smooth_window=args.smooth_window,
                    )
                    print(f"[单图] {save_path}")
                except Exception as e:
                    print(f"[失败] {algo_version} {metric_file}: {e}")

    # ---- 2. 每个种子生成对比图（仅 baseline vs improved，无聚合） ----
    # 对每个种子，找到对应的 baseline 和 improved 实验
    for info_baseline in run_infos.get("baseline", []):
        # 提取种子号
        import re
        seed_match = re.search(r"seed_?(\d+)", info_baseline["experiment_name"])
        if not seed_match:
            print(f"[警告] 无法从 {info_baseline['experiment_name']} 提取种子号，跳过")
            continue
        seed_num = int(seed_match.group(1))

        # 找到对应的 improved 实验
        info_improved = None
        for imp in run_infos.get("improved", []):
            imp_match = re.search(r"seed_?(\d+)", imp["experiment_name"])
            if imp_match and int(imp_match.group(1)) == seed_num:
                info_improved = imp
                break

        if info_improved is None:
            print(f"[警告] 未找到 baseline seed {seed_num} 对应的 improved 实验，跳过")
            continue

        # 对三个指标分别绘制对比图
        for metric_key, metric_info in metrics_to_plot.items():
            # 读取 baseline 数据
            b_file = os.path.join(info_baseline["scalar_dir"], metric_info["filename"])
            b_df = None
            if os.path.exists(b_file):
                try:
                    b_df = get_plot_dataframe(b_file, info_baseline["df_frames"])
                except Exception:
                    pass

            # 读取 improved 数据
            i_file = os.path.join(info_improved["scalar_dir"], metric_info["filename"])
            i_df = None
            if os.path.exists(i_file):
                try:
                    i_df = get_plot_dataframe(i_file, info_improved["df_frames"])
                except Exception:
                    pass

            # 如果两者都缺失，跳过
            if (b_df is None or b_df.empty) and (i_df is None or i_df.empty):
                continue

            title = f"{metric_info['title']} | Seed {seed_num} (baseline vs improved)"
            compare_filename = f"compare_seed{seed_num}_{sanitize_filename(metric_key)}.png"
            compare_path = os.path.join(compare_dir, compare_filename)

            try:
                plot_compare_curves_seed(
                    seed_df_baseline=b_df if b_df is not None else pd.DataFrame(),
                    seed_df_improved=i_df if i_df is not None else pd.DataFrame(),
                    title=title,
                    xlabel="Total Frames",
                    ylabel=metric_info["ylabel"],
                    output_path=compare_path,
                    smooth_window=args.smooth_window,
                )
                print(f"[对比图-种子{seed_num}] {compare_path}")
            except Exception as e:
                print(f"[失败] 种子{seed_num} {metric_key}: {e}")

    print("\n>>> 所有绘图完成！")


if __name__ == "__main__":
    main()