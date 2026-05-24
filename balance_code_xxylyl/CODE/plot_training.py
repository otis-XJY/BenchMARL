import os
import glob
import re
import pandas as pd
import matplotlib.pyplot as plt


def sanitize_filename(name: str) -> str:
    """将标题转为适合文件名的形式"""
    name = name.strip().lower().replace(" ", "_")
    name = re.sub(r"[^a-zA-Z0-9_\-]", "", name)
    return name


def find_latest_run_dir(base_dir: str) -> str:
    """
    找到最近一次实验的内层运行目录
    目录结构类似：
    base_dir/
        mappo_xxx/
            mappo_xxx/
                scalars/
    """
    outer_dirs = sorted(
        glob.glob(os.path.join(base_dir, "mappo_*")),
        key=os.path.getmtime,
        reverse=True
    )
    if not outer_dirs:
        raise FileNotFoundError(f"在 {base_dir} 下未找到以 'mappo_' 开头的实验目录")

    outer_dir = outer_dirs[0]

    inner_dirs = glob.glob(os.path.join(outer_dir, "mappo_*"))
    if not inner_dirs:
        raise FileNotFoundError(f"在 {outer_dir} 下未找到内层运行目录")

    return inner_dirs[0]


def read_scalar_csv(filepath: str) -> pd.DataFrame:
    """
    兼容无表头 CSV：
    常见为两列 [step, value]
    兼容三列 [wall_time, step, value]
    """
    df = pd.read_csv(filepath, header=None)

    if df.shape[1] == 2:
        df.columns = ["step", "value"]
    elif df.shape[1] >= 3:
        df = df.iloc[:, :3].copy()
        df.columns = ["wall_time", "step", "value"]
    else:
        raise ValueError(f"无法解析文件 {filepath}，列数为 {df.shape[1]}")

    df["step"] = pd.to_numeric(df["step"], errors="coerce")
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df = df.dropna(subset=["step", "value"]).reset_index(drop=True)

    return df


def build_x_axis_from_total_frames(scalar_dir: str) -> pd.DataFrame:
    """
    构造 step -> total_frames 映射
    """
    frames_path = os.path.join(scalar_dir, "counters_total_frames.csv")
    if not os.path.exists(frames_path):
        raise FileNotFoundError(f"未找到 {frames_path}")

    df_frames = read_scalar_csv(frames_path)[["step", "value"]].copy()
    df_frames = df_frames.rename(columns={"value": "total_frames"})
    return df_frames


def get_plot_dataframe(metric_path: str, df_frames: pd.DataFrame) -> pd.DataFrame:
    """
    将指标文件与 total_frames 按 step 对齐
    """
    df_metric = read_scalar_csv(metric_path)[["step", "value"]].copy()
    df_plot = pd.merge(df_metric, df_frames, on="step", how="left")

    # 如果某些点未能映射到 total_frames，则退化用 step 作横轴
    df_plot["x"] = df_plot["total_frames"].fillna(df_plot["step"])

    return df_plot


def plot_single_curve(
    df_plot: pd.DataFrame,
    title: str,
    xlabel: str,
    ylabel: str,
    output_path: str,
    smooth_window: int = 5,
):
    """
    单张图绘制：原始曲线 + 平滑曲线
    """
    plt.figure(figsize=(9, 6))

    # 原始曲线
    plt.plot(
        df_plot["x"].values,
        df_plot["value"].values,
        marker="o",
        markersize=3,
        linewidth=1.0,
        alpha=0.45,
        label="Raw"
    )

    # 平滑曲线
    df_plot = df_plot.copy()
    df_plot["smooth"] = df_plot["value"].rolling(
        window=smooth_window, min_periods=1
    ).mean()

    plt.plot(
        df_plot["x"].values,
        df_plot["smooth"].values,
        linewidth=2.2,
        label=f"Smoothed (window={smooth_window})"
    )

    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close()


def main():
    # ===== 1. 实验目录 =====
    base_dir = "/home/xiaoxy25/Ucas_class/RL/outputs/vmas_balance_mappo"
    run_dir = find_latest_run_dir(base_dir)
    scalar_dir = os.path.join(run_dir, "scalars")

    if not os.path.exists(scalar_dir):
        raise FileNotFoundError(f"未找到 scalars 目录: {scalar_dir}")

    print(f"正在读取目录: {scalar_dir}")

    # ===== 2. 结果保存目录 =====
    results_dir = "/home/xiaoxy25/Ucas_class/RL/outputs/results"
    os.makedirs(results_dir, exist_ok=True)
    print(f"图像保存目录: {results_dir}")

    # ===== 3. 当前实验名，用于区分不同实验 =====
    experiment_name = os.path.basename(run_dir)
    print(f"当前实验名: {experiment_name}")

    # ===== 4. 构造横轴：Total Frames =====
    df_frames = build_x_axis_from_total_frames(scalar_dir)

    # ===== 5. 需要绘制的指标 =====
    # 你可以后续继续往这里加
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
        "train_episode_return_min": {
            "title": "Train Episode Return (Min)",
            "filename": "collection_agents_reward_episode_reward_min.csv",
            "ylabel": "Return",
        },
    }

    # ===== 6. 逐个指标画单图 =====
    for metric_key, info in metrics_to_plot.items():
        metric_file = os.path.join(scalar_dir, info["filename"])

        if not os.path.exists(metric_file):
            print(f"[跳过] 文件不存在: {metric_file}")
            continue

        try:
            df_plot = get_plot_dataframe(metric_file, df_frames)

            if df_plot.empty:
                print(f"[跳过] 数据为空: {metric_file}")
                continue

            save_name = f"{experiment_name}__{sanitize_filename(metric_key)}.png"
            save_path = os.path.join(results_dir, save_name)

            plot_single_curve(
                df_plot=df_plot,
                title=f"{info['title']} | {experiment_name}",
                xlabel="Total Frames",
                ylabel=info["ylabel"],
                output_path=save_path,
                smooth_window=5,
            )

            print(f"[完成] 图像已保存: {save_path}")

        except Exception as e:
            print(f"[失败] 处理文件 {metric_file} 时出错: {e}")


if __name__ == "__main__":
    main()