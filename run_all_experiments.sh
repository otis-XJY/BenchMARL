#!/bin/bash
# =============================================================================
# 运行所有实验的脚本
# 所有结果保存在 outputs/<timestamp>/ 下
# =============================================================================

set -e  # 遇到错误停止

# 创建统一的时间戳输出目录
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTPUT_ROOT="outputs/${TIMESTAMP}"
mkdir -p "$OUTPUT_ROOT"

echo "=========================================="
echo "开始运行所有实验"
echo "时间戳: $TIMESTAMP"
echo "输出目录: $OUTPUT_ROOT"
echo "=========================================="

# 1. 标准对比实验 (Baseline vs Improved)
echo ""
echo "[1/4] 运行标准对比实验..."
python mappo_balance_improved.py \
    --config configs/01_standard_compare.yaml \
    --output_root "$OUTPUT_ROOT"
echo "[1/4] 完成"

# 2. 消融实验
echo ""
echo "[2/4] 运行消融实验..."
for config in configs/02_ablation_no_reward_shaping.yaml \
              configs/03_ablation_no_advantage_norm.yaml \
              configs/04_ablation_no_adaptive_entropy.yaml \
              configs/05_ablation_no_curriculum.yaml; do
    echo "  运行: $config"
    python mappo_balance_improved.py \
        --config "$config" \
        --output_root "$OUTPUT_ROOT"
done
echo "[2/4] 完成"

# 3. 算法对比实验 - IPPO
echo ""
echo "[3/4] 运行 IPPO 对比实验..."
python run_algorithm_compare.py \
    --config configs/07_algo_ippo.yaml \
    --output_root "$OUTPUT_ROOT"
echo "[3/4] 完成"

# 4. 算法对比实验 - MADDPG (改进版)
echo ""
echo "[4/4] 运行 MADDPG 对比实验 (改进版)..."
python run_algorithm_compare.py \
    --config configs/07_algo_maddpg.yaml \
    --output_root "$OUTPUT_ROOT"
echo "[4/4] 完成"

echo ""
echo "=========================================="
echo "所有实验完成!"
echo "=========================================="

# 5. 生成分析图表
echo ""
echo "生成分析图表..."
python analyze_results.py --outputs_dir "$OUTPUT_ROOT"

echo ""
echo "=========================================="
echo "实验结果已保存到: $OUTPUT_ROOT"
echo "分析图表已保存到: ${OUTPUT_ROOT}/analysis_results_*/"
echo "=========================================="
