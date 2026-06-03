#!/bin/bash
# =============================================================================
# Qwen3-30B-A3B MoE Finetune Script
#
# 所有训练参数从 YAML 配置文件读取。
#
# 用法:
#   bash scripts/qwen3/run_qwen3_30b_a3b_finetune.sh
#   bash scripts/qwen3/run_qwen3_30b_a3b_finetune.sh --peft none
#   bash scripts/qwen3/run_qwen3_30b_a3b_finetune.sh --config my_config.yaml
#   bash scripts/qwen3/run_qwen3_30b_a3b_finetune.sh train.train_iters=200
#
# 环境变量 (分布式训练):
#   NPROC_PER_NODE, WORLD_SIZE, RANK, MASTER_ADDR, MASTER_PORT
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="/home/work"
cd "$PROJECT_DIR"

usage() {
    cat <<'EOF'
Usage: bash scripts/qwen3/run_qwen3_30b_a3b_finetune.sh [OPTIONS] [OVERRIDES...]

Qwen3-30B-A3B MoE 模型微调。所有参数从 YAML 配置文件读取。

Options:
  --config FILE    YAML 配置文件路径 (默认根据 --peft 自动选择)
  --peft MODE      训练模式: lora / dora / none (默认: lora)
  -h, --help       显示帮助信息

Overrides:
  key=value 形式覆盖 YAML 配置项，例如 train.train_iters=200

Examples:
  # LoRA 微调 (默认)
  bash scripts/qwen3/run_qwen3_30b_a3b_finetune.sh

  # Full SFT
  bash scripts/qwen3/run_qwen3_30b_a3b_finetune.sh --peft none

  # 自定义配置
  bash scripts/qwen3/run_qwen3_30b_a3b_finetune.sh --config my_config.yaml
EOF
    exit 0
}

CONFIG_FILE=""
PEFT=""
OVERRIDES=()

while [[ $# -gt 0 ]]; do
    case $1 in
        --config) CONFIG_FILE="$2"; shift 2 ;;
        --peft) PEFT="$2"; shift 2 ;;
        -h|--help) usage ;;
        *) OVERRIDES+=("$1"); shift ;;
    esac
done

PEFT="${PEFT:-lora}"
if [ -z "${CONFIG_FILE}" ]; then
    if [ "${PEFT}" = "none" ]; then
        CONFIG_FILE="/home/work/qwen3_30b_a3b_finetune_full_sft.yaml"
    else
        CONFIG_FILE="/home/work/qwen3_30b_a3b_finetune_lora.yaml"
    fi
fi

if [ ! -f "${CONFIG_FILE}" ]; then
    echo "ERROR: Config file not found: ${CONFIG_FILE}"
    exit 1
fi

NPROC_PER_NODE=${AIS_GPU_NUMBER:-1}
NNODES=${AIS_INSTANCE_NUMBER:-1}
NODE_RANK=${RANK:-0}
MASTER_ADDR=${MASTER_ADDR:-localhost}
MASTER_PORT=${MASTER_PORT:-29500}

echo "============================================"
echo " Qwen3-30B-A3B MoE Finetune"
echo " Config:     ${CONFIG_FILE}"
echo " Nodes:      ${NNODES}, GPUs/node: ${NPROC_PER_NODE}"
echo "============================================"

export COMPASS_DATA_OPT=1

torchrun \
    --nproc_per_node=${NPROC_PER_NODE} \
    --nnodes=${NNODES} \
    --node_rank=${NODE_RANK} \
    --master_addr=${MASTER_ADDR} \
    --master_port=${MASTER_PORT} \
    /home/work/finetune/run_qwen3_30b_a3b_train_yaml.py \
    --config-file "${CONFIG_FILE}" \
    "${OVERRIDES[@]+"${OVERRIDES[@]}"}"
