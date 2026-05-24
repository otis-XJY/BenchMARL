# 实验配置文件说明

## 文件列表

| 配置文件 | 实验内容 | 算法脚本 | GPU |
|---------|---------|---------|-----|
| `01_standard_compare.yaml` | 标准对比 (Baseline vs Improved 全部改进) | `mappo_balance_improved.py` | cuda:0 |
| `02_ablation_no_reward_shaping.yaml` | 消融: 去掉 Reward Shaping | `mappo_balance_improved.py` | cuda:1 |
| `03_ablation_no_advantage_norm.yaml` | 消融: 去掉 Advantage Normalization | `mappo_balance_improved.py` | cuda:2 |
| `04_ablation_no_adaptive_entropy.yaml` | 消融: 去掉 Adaptive Entropy | `mappo_balance_improved.py` | cuda:3 |
| `05_ablation_no_curriculum.yaml` | 消融: 去掉 Curriculum Learning | `mappo_balance_improved.py` | cuda:4 |
| `06_with_decomposed_critic.yaml` | 启用 Decomposed Critic | `mappo_balance_improved.py` | cuda:5 |
| `07_algo_mappo_baseline.yaml` | 基线算法: MAPPO (原始参数) | `run_algorithm_compare.py` | cuda:0 |
| `07_algo_ippo.yaml` | 基线算法: IPPO | `run_algorithm_compare.py` | cuda:1 |
| `07_algo_maddpg.yaml` | 基线算法: MADDPG | `run_algorithm_compare.py` | cuda:2 |
| `07_algo_masac.yaml` | 基线算法: MASAC | `run_algorithm_compare.py` | cuda:3 |

## 使用方式

### 单个实验
```bash
python mappo_balance_improved.py --config configs/01_standard_compare.yaml
```

### 并行运行多个实验 (利用多 GPU)
```bash
# 终端 1
python mappo_balance_improved.py --config configs/02_ablation_no_reward_shaping.yaml &

# 终端 2
python mappo_balance_improved.py --config configs/03_ablation_no_advantage_norm.yaml &

# 终端 3
python mappo_balance_improved.py --config configs/04_ablation_no_adaptive_entropy.yaml &
```

### 算法对比
```bash
python run_algorithm_compare.py --config configs/07_algo_ippo.yaml
```

### CLI 覆盖 YAML
```bash
python mappo_balance_improved.py --config configs/01_standard_compare.yaml --total_frames 500000
```

## 实验设计说明

### 消融实验 (02-06)
每个消融实验只关闭一个改进，其余改进保持开启。通过与 01 对比，可以量化每个改进的单独贡献。

### 算法对比 (07)
使用 BenchMARL 默认超参数运行各算法，公平对比不同算法在 VMAS Balance 上的表现。

## 输出结构
```
outputs/
├── exp01_standard_compare/
│   ├── baseline_seed_0/  ...
│   └── improved_seed_0/  ...
├── exp02_ablation_no_reward_shaping/
│   └── improved_seed_0/  ...
├── algo_compare_mappo_baseline/
│   └── mappo_seed_0/  ...
└── algo_compare_ippo/
    └── ippo_seed_0/  ...
```
