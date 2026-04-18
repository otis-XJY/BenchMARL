---
name: Hydra joblib 并行与 navigation 脚本
overview: 阐明 Hydra launcher 与现 study 脚本关系；补充「参考 override hydra/launcher:joblib」的两种实现层次（真 Hydra multirun vs 脚本内复现 joblib 调度模式）；并保留方案 B 的 joblib 并行脚本规格与 GPU 策略。
todos:
  - id: lib-extract
    content: 抽取 scripts/navigation_marl/_navigation_study_core.py（或 study_lib.py）：load_navigation_experiment_config、run_single_experiment(algo, seed, output_dir, ...)；供顺序脚本与并行脚本共用
    status: completed
  - id: joblib-script
    content: 新增 scripts/navigation_marl/run_navigation_study_joblib.py：joblib.Parallel 对 (algo,seed) 任务并行调用 run_single_experiment；CLI 含 --n-jobs、--cuda-devices、--device-strategy
    status: completed
  - id: doc-clarify
    content: 更新 run_navigation_study.py 与 joblib 脚本 docstring：说明与 Hydra hydra/launcher:joblib 无关；并行用本 joblib 脚本或 Hydra multirun
    status: completed
  - id: optional-hydra-wrapper
    content: （可选）在 conf_MARL/config.yaml 增加 defaults：override hydra/launcher:joblib + hydra.launcher.n_jobs；文档化 python benchmarl/run.py -m seed=... algorithm=... 与 experiment.save_folder 插值；load_experiment_from_hydra 传入 EpisodeCsvCallback
    status: pending
  - id: hydra-joblib-doc
    content: 在 navigation 脚本 README 或 docstring 中对照说明：Hydra 路径=官方 joblib_launcher 插件；run_navigation_study_joblib.py=同构的 joblib.Parallel 调度（非插件）
    status: completed
isProject: false
---

# Hydra `joblib` 与 `run_navigation_study.py` 的关系

## 结论（直接回答）

**不能**指望仅执行 `python scripts/navigation_marl/run_navigation_study.py --output-dir results/navigation_marl` 就自动用上 **`override hydra/launcher: joblib`**。

原因：

- [`scripts/navigation_marl/run_navigation_study.py`](scripts/navigation_marl/run_navigation_study.py) 使用 `argparse` + 手写 YAML 合并（[`_read_yaml_config`](benchmarl/utils.py)）+ 直接构造 [`Experiment`](benchmarl/experiment/experiment.py)，**没有** `@hydra.main`，也**没有** `hydra.compose` / `multirun`。
- Hydra 的 **launcher（含 joblib）** 只在通过 **`@hydra.main` 的入口**（例如 [`benchmarl/run.py`](benchmarl/run.py)）且使用 **`python ... -m` 多运行** 时才会调度并行任务；[`benchmarl/conf_MARL/config.yaml`](benchmarl/conf_MARL/config.yaml) 里的 defaults 也只在该入口下生效。

因此：**当前顺序脚本与 `hydra/launcher: joblib` 是正交的**。

---

## 参考 `override hydra/launcher: joblib` 的两种实现层次

用户希望「参考」Hydra 的 joblib 并行：可以拆成 **语义对齐** 与 **实现复用** 两层。

### 层次 1：与 Hydra 完全一致（真正使用官方 JoblibLauncher）

Hydra 在配置里写 `defaults` 中的 `- override hydra/launcher: joblib` 时，实际加载的是 **`hydra_joblib_launcher`** 插件：在 **`multirun`（`-m`）** 下，由 **Hydra Sweeper + JoblibLauncher** 为每个组合启动 **独立子进程**，各自再跑一遍带 `@hydra.main` 的入口，并注入该 job 的 overrides（与 BenchMARL 官方 [`benchmarl/run.py`](benchmarl/run.py) 流程一致）。

**若要「参考」到逐行等价**：应走 **Hydra 入口**，而不是改 `run_navigation_study.py` 的 argparse 循环。落地要点：

- 在 [`benchmarl/conf_MARL/config.yaml`](benchmarl/conf_MARL/config.yaml)（或独立 study 配置包）中恢复/增加与官方一致的 defaults，例如：
  - `- override hydra/launcher: joblib`
  - 并在 `hydra/launcher/joblib.yaml` 或等价配置里设置 `n_jobs`（Hydra 1.2+ 结构以本机 `hydra-core` 为准）。
- 命令形态：`python benchmarl/run.py -m seed=0,1,2,3,4 algorithm=isac,maddpg task=vmas/navigation experiment=navigation_marl ...`。
- **与 navigation study 对齐的额外工作**（Hydra 默认不会替你做的）：
  - 用 **`experiment.save_folder` 插值**（或 `hydra.run.dir` 模板）把每次 run 落到 `results/navigation_marl/${algorithm}/seed_${seed}/` 一类路径，便于现有 [`analyze_navigation_runs.py`](scripts/navigation_marl/analyze_navigation_runs.py) 扫描。
  - 在薄封装里调用 [`load_experiment_from_hydra(cfg, task_name, callbacks=[EpisodeCsvCallback()])`](benchmarl/hydra_config.py)（当前 `run.py` 未传 callbacks，需新入口或改 `run.py` 的可选参数）。
  - **多卡**：Hydra joblib 多进程同样默认可能都抢 `cuda:0`；仍需用 **per-job override**（例如自定义 resolver 根据 `hydra.job.num` 写 `experiment.train_device`）或环境变量策略，与方案 B 的 `round_robin` 同构。

此层次下，**并行语义 = Hydra 文档中的 JoblibLauncher**，与「手写 joblib」只是调度外壳相同，**配置与可重复 sweep 生态**与 BenchMARL 一致。

### 层次 2：不引入 Hydra multirun，仅「参考」JoblibLauncher 的调度模式

[`hydra_joblib_launcher`](https://github.com/facebookresearch/hydra/tree/main/plugins/hydra_joblib_launcher) 的核心模式可概括为：**把每个 sweep 元素映射为一个可在子进程执行的函数调用，并用 `joblib.Parallel` 批量提交**。

[`run_navigation_study_joblib.py`](scripts/navigation_marl/run_navigation_study_joblib.py)（方案 B）即 **对齐这一模式**：每个 `(algo, seed, device…)` 对应一次独立的 `run_single_experiment`（等价于 Hydra 下每个 job 跑一次 `hydra_experiment`），父进程用 `Parallel(...)(delayed(...))` 提交。区别仅在于 **Hydra 负责序列化 DictConfig 与子进程 CLI**，我们改为 **显式传 Python 参数**。

**文档/注释建议写法**：「本脚本在调度层面与 `hydra/launcher: joblib` **同构**（均为 joblib 进程并行），**不等价于**在 `run_navigation_study.py` 上添加 Hydra defaults；若要使用官方插件与 multirun，请用层次 1。」

---

## 方案 B 落地规格：与 `run_navigation_study.py` 等价的 joblib 并行脚本

目标：新增独立入口 **`scripts/navigation_marl/run_navigation_study_joblib.py`**，在**不经过 Hydra** 的前提下，用 **`joblib.Parallel`** 并行执行多个 `(algorithm, seed)` 组合，行为与顺序执行 [`run_navigation_study.py`](scripts/navigation_marl/run_navigation_study.py) 一致（同一 YAML 合并逻辑、同一 `VmasTask.NAVIGATION` 覆盖、同一 `EpisodeCsvCallback`、`runs_manifest.json`、同一 `save_folder` 布局）。

### 代码组织（避免重复）

1. 抽取共享模块（建议路径）：[`scripts/navigation_marl/_navigation_study_core.py`](scripts/navigation_marl/_navigation_study_core.py)（名称可微调，以下称 **core**）。
2. **core** 导出：
   - `load_navigation_experiment_config(max_n_frames_override, train_device, sampling_device)`：在并行场景下 **禁止**在 core 内写死 `cuda:0`；由调用方传入 `train_device` / `sampling_device`（字符串）。
   - `run_single_experiment(algo: str, seed: int, output_dir: Path, *, max_n_frames_override, n_agents, max_steps, train_device, sampling_device) -> None`：内部设置 `exp_conf.save_folder`、`task.config`、`Experiment(..., callbacks=[EpisodeCsvCallback()])`、`exp.run()`，与现脚本逻辑逐行对齐。
3. **顺序脚本** [`run_navigation_study.py`](scripts/navigation_marl/run_navigation_study.py) 改为仅 **argparse + 双重 for 循环** 调用 `run_single_experiment`（默认设备：有 GPU 则 `cuda:0`，否则 `cpu`），行为不变。

### 并行脚本 CLI 与语义

新文件：[`scripts/navigation_marl/run_navigation_study_joblib.py`](scripts/navigation_marl/run_navigation_study_joblib.py)

- 复用与顺序脚本相同的参数：`--output-dir`、`--algos`、`--seeds`、`--max-n-frames`、`--n-agents`、`--max-steps`、`--smoke`。
- **并行专用**：
  - `--n-jobs`：传给 `joblib.Parallel(n_jobs=...)`；`-1` 表示使用可用 CPU 核心数（joblib 约定）。
  - `--backend`：默认 `loky`（跨平台子进程）；可选 `threading` 仅用于调试（**不推荐**训练，因 GIL 与 CUDA 上下文问题）。
  - `--device-strategy`：
    - `single`（默认）：所有任务同一 `train_device`/`sampling_device`（如全 `cuda:0`），适合**一次只跑一个 GPU 任务**或显存足够小的多任务排队由用户自行限制 `--n-jobs=1`。
    - `round_robin`：需配合 `--cuda-devices`，例如 `0,1,2,3`；第 `k` 个任务使用设备 `cuda:devices[k % len(devices)]`，实现**多卡数据并行**。
  - `--cuda-devices`：逗号分隔的 GPU 编号，仅在 `round_robin` 且 `torch.cuda.is_available()` 时启用；若不可用则回退 `cpu` 并 `warnings.warn`。

### 并行实现要点

```text
jobs = [(algo, seed) for algo in algos for seed in seeds]
Parallel(n_jobs=..., backend=...)(delayed(run_single_experiment)(algo, seed, ...) for ...)
```

- **每个 delayed 任务必须是独立进程可序列化的入口**：`run_single_experiment` 顶层 import torch，避免在父进程先占 CUDA 再 fork（`loky` 为 spawn 风格，一般安全）。
- **随机种子**：保持现有 `Experiment(..., seed=seed)`；不在并行层额外扰动。
- **失败行为**：`batch_size=''` 或默认，使任一子任务失败时 **Parallel 抛出异常**（与顺序脚本「遇错即停」一致）；不在计划中默认实现「部分成功汇总」。
- **依赖**：`joblib` 作为脚本依赖；若未安装，在 `README`/docstring 中写明 `pip install joblib`（不强制写入 `setup.py` extras 除非团队希望）。

### GPU 与 `render=True` 提示（写入脚本 docstring）

- 多进程共享单卡 `cuda:0` 且 `--n-jobs>1` 易导致 **显存 OOM**；默认策略下应用文档与运行时 `warnings` 提示用户改用 `round_robin` 或减少 `n_jobs`。
- `navigation_marl.yaml` 中 `render=True` 时，并行会放大 **视频写盘 I/O**；可在实验 yaml 或命令行覆盖 `evaluation_interval` / `evaluation_episodes`（并行脚本可通过 `max_n_frames_override` 之外的 future 扩展传入 experiment overrides，首版可不加，仅文档说明）。

### 与 Hydra `hydra/launcher:joblib` 的关系（小结）

- **方案 B 脚本**：与 JoblibLauncher **调度同构**（`joblib.Parallel` + 子进程跑单次实验），**不读取** Hydra 的 `override hydra/launcher: joblib` 配置项。
- **层次 1**：**就是** Hydra 的 `joblib` launcher + `multirun`，与 BenchMARL 官方入口一致；需单独处理 `save_folder` 与 Callback。

---

## 方案 A / C（摘要）

- **方案 A**：`python benchmarl/run.py -m ...` + `defaults` 中 `override hydra/launcher: joblib`（见上文「层次 1」）；处理 `save_folder` 与 [`EpisodeCsvCallback`](benchmarl/experiment/episode_csv_callback.py)。
- **方案 C**：Shell `xargs -P` 多次调用顺序脚本。

---

## 风险摘要

- 多 GPU / 单卡多进程与显存、设备字符串一致性。
- 并行 + 评估视频磁盘压力。
- `OMP_NUM_THREADS`：多进程时建议每个 worker `torch.set_num_threads(1)` 或在文档中建议设置环境变量，避免 CPU 过订。
