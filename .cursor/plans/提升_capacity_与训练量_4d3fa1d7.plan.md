---
name: 提升 capacity 与训练量
overview: 通过延长环境交互步数、适度增大 MLP 容量，并可选调整学习率与 replay 相关超参，提升 ISAC/MADDPG 在 navigation 上的表达与收敛潜力；所有改动需保持 evaluation_interval 与每批采集帧数整除关系及两算法公平对比字段一致。
todos:
  - id: yaml-duration
    content: 在 navigation_marl.yaml 提高 max_n_frames；按需调整 evaluation_interval（保持为 24000 的倍数）
    status: pending
  - id: mlp-capacity
    content: 增大 MLP：优先新增 conf_MARL/model/layers 专用 yaml + _navigation_study_core 指定路径；或临时改全局 mlp.yaml
    status: pending
  - id: optional-lr-buffer
    content: 视显存与曲线在 navigation_marl.yaml 覆盖 lr / off_policy_memory_size
    status: pending
isProject: false
---

# 提升模型能力与训练时长：拟修改项及关系

## 目标与约束

- **提高模型能力**：主要指策略/价值网络的**表达能力**（更宽或更深的 MLP），必要时配合优化与样本效率相关超参。
- **允许更长训练**：提高 **`max_n_frames`**（总环境步数上限）。
- **约束**（BenchMARL 已有校验，见 [`ExperimentConfig.validate`](benchmarl/experiment/experiment.py)）：`evaluation_interval` 必须是 **`off_policy_collected_frames_per_batch`（默认 24_000）的整数倍**；[`navigation_marl.yaml`](benchmarl/conf_MARL/experiment/navigation_marl.yaml) 当前已满足。

---

## 1. 训练时长（首要）

| 参数 | 位置 | 建议方向 | 与其它量的关系 |
|------|------|----------|----------------|
| **`max_n_frames`** | [`benchmarl/conf_MARL/experiment/navigation_marl.yaml`](benchmarl/conf_MARL/experiment/navigation_marl.yaml) | 例如 `1_500_000` → **`5_000_000`** 或 **`10_000_000`** | 决定总采集步数上限；越大训练越久。与 `off_policy_collected_frames_per_batch` 共同决定 **迭代次数** ≈ `ceil(max_n_frames / 24000)`。 |

可选同步（非必须，但常见做法）：

| 参数 | 关系 |
|------|------|
| **`evaluation_interval`** | 仍须为 **24_000 的倍数**；可随总步数略增大（如 120_000 → **240_000**）以减少评估与视频开销，否则会过于频繁。 |

---

## 2. 网络容量（“模型能力”）

| 参数 | 位置 | 建议方向 | 关系 |
|------|------|----------|------|
| **`num_cells`** | 默认 [`benchmarl/conf/model/layers/mlp.yaml`](benchmarl/conf/model/layers/mlp.yaml) 当前 `[256, 256]` | 改为例如 **`[512, 512]`** 或 **`[512, 512, 512]`** | actor 与 critic 均通过 `MlpConfig.get_from_yaml()` 读同一文件，**ISAC/MADDPG 仍公平对齐**。层数/宽度 ↑ → **参数量与显存** ↑，单步反传更慢。 |

**注意**：当前 study 脚本读的是 **`benchmarl/conf/model/layers/mlp.yaml`**，改它会**影响所有**使用该默认路径的实验。更干净的做法是：在 [`benchmarl/conf_MARL/model/layers/`](benchmarl/conf_MARL/model/layers/) 新增一份如 `mlp_navigation_large.yaml`，并在 [`_navigation_study_core.py`](scripts/navigation_marl/_navigation_study_core.py) 里对 `MlpConfig.get_from_yaml(绝对路径)` 指向该文件——**仅 navigation study 用大网**，不污染全局默认（需一次小改代码）。

---

## 3. 优化与 replay（容量变大时常配套）

均在 [`benchmarl/conf_MARL/experiment/base_experiment.yaml`](benchmarl/conf_MARL/experiment/base_experiment.yaml) 中可被 `navigation_marl.yaml` **再次覆盖**（merge 后后者优先）。

| 参数 | 建议方向 | 关系 |
|------|----------|------|
| **`lr`**（默认 `5e-5`） | 网络变大后可略 **降低**（如 **`3e-5`**） | 容量 ↑ 往往梯度噪声与曲面更复杂，略降 lr 有利于稳定；过小则收敛慢。 |
| **`off_policy_memory_size`**（默认 `2e6`） | 可 **保持或略增** | 更长训练 + 更大 batch 多样性需求时，buffer 过小会过早覆盖旧转移。 |
| **`off_policy_train_batch_size`**（256） | 一般 **先不动**；显存紧张时可略减 | 与 Q/价值估计方差、每步更新噪声相关。 |
| **`off_policy_n_optimizer_steps`**（1000） | 一般 **先不动** | 每采集一批后的梯度步数；与 wall-clock 强相关。 |

---

## 4. 不建议为“提能力”首改动的项

- **`off_policy_collected_frames_per_batch`**（24_000）：改动会牵动 **`evaluation_interval` 整除约束`** 与现有脚本/文档中的 smoke 步数约定；除非有明确吞吐需求，首版可不动。
- **任务 `max_steps` / `n_agents`**：改的是 **环境难度与 horizon**，不是网络容量；可与“更难任务”实验分开做，避免与“同一 navigation 对比”混淆。

---

## 5. 参数关系小结（因果链）

```mermaid
flowchart LR
  maxFrames[max_n_frames]
  mlp[num_cells MLP]
  lr[lr]
  buf[off_policy_memory_size]
  evalInt[evaluation_interval]

  maxFrames -->|"更长轨迹更多更新"| trainQuality[训练充分度]
  mlp -->|"表达力上限"| trainQuality
  mlp -->|"显存压力"| gpu[GPU内存]
  lr -->|"步长与稳定性"| trainQuality
  buf -->|"旧数据保留"| trainQuality
  evalInt -->|"日志与视频频率"| wallTime[墙钟与磁盘]
  batchFrames[off_policy_collected_frames_per_batch] --> evalInt
```

- **时长**：主要由 **`max_n_frames`** 控制。
- **能力上限**：主要由 **`num_cells`**（及层数）控制。
- **稳定与速度**：**`lr`** 与 **`off_policy_train_batch_size` / `off_policy_n_optimizer_steps`**  trade-off；**`off_policy_memory_size`** 与探索覆盖有关。
- **评估**：**`evaluation_interval`** 必须服从 **`off_policy_collected_frames_per_batch`**。

---

## 6. 实施时建议的落地顺序（供你确认后执行）

1. 只改 [`navigation_marl.yaml`](benchmarl/conf_MARL/experiment/navigation_marl.yaml)：`max_n_frames`（及可选 `evaluation_interval`、`lr`）。
2. 网络：要么谨慎改全局 [`mlp.yaml`](benchmarl/conf/model/layers/mlp.yaml)，要么新增 `conf_MARL` 大 MLP + 改 [`_navigation_study_core.py`](scripts/navigation_marl/_navigation_study_core.py) 指向该文件（推荐后者）。
3. 跑短 smoke 确认显存与速度可接受，再开长训。

本次为 **计划说明**；你确认目标数值（例如 `max_n_frames` 与 `num_cells` 具体取值）后，再在 Agent 模式下改文件即可。
