#!/bin/bash
# =============================================================================
# Unified SFT launcher
#
# 用法:
#   bash finetuning/run_sft.sh --model qwen3_8b
#   bash finetuning/run_sft.sh --model compass_v4_1p5b --peft none
#   bash finetuning/run_sft.sh --config finetuning/config/qwen3_30b_a3b/lora.yaml

# 环境变量 (分布式训练, 通常由集群调度器设置):
#   NPROC_PER_NODE  每节点 GPU 数 (默认: 8)
#   WORLD_SIZE      节点数 (默认: 1)
#   RANK            当前节点编号 (默认: 0)
#   MASTER_ADDR     主节点地址 (默认: localhost)
#   MASTER_PORT     主节点端口 (默认: 29500)
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
#PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
PROJECT_DIR=/home/work
cd "$PROJECT_DIR"

usage() {
    cat <<'EOF'
Usage: bash finetuning/run_sft.sh [OPTIONS] [OVERRIDES...]

统一 SFT 启动入口。

Options:
  --config FILE    YAML 配置文件路径。未指定时按 --model/--peft 选择默认配置
  --model TYPE     模型类型
                   可选: qwen3_600m, qwen3_1p7b, qwen3_4b, qwen3_8b, qwen3_14b, qwen3_32b,
                         qwen3_30b_a3b, qwen3_235b_a22b,
                         compass_v4_1p5b, compass_v4_6b_a1b, compass_max
  --peft MODE      训练模式: lora / dora / none (默认: lora)
  --hf-path PATH   覆盖 YAML 中 paths.hf_model
  --pretrained-checkpoint PATH
                   覆盖 YAML 中 paths.pretrained_checkpoint
  -h, --help       显示帮助信息

Overrides:
  key=value 形式覆盖 YAML 配置项，例如 train.train_iters=200

Examples:
  bash finetuning/run_sft.sh --model qwen3_600m
  bash finetuning/run_sft.sh --model qwen3_8b
  bash finetuning/run_sft.sh --model qwen3_32b --peft none
  bash finetuning/run_sft.sh --model qwen3_30b_a3b --peft none
  bash finetuning/run_sft.sh --model compass_v4_1p5b --peft lora
  bash finetuning/run_sft.sh --model compass_v4_6b_a1b --peft none
  bash finetuning/run_sft.sh --model compass_max --peft lora
EOF
    exit 0
}

CONFIG_FILE=""
MODEL=""
PEFT="lora"
HF_PATH=""
PRETRAINED_CHECKPOINT=""
OVERRIDES=()

while [[ $# -gt 0 ]]; do
    case $1 in
        --config) CONFIG_FILE="$2"; shift 2 ;;
        --model) MODEL="$2"; shift 2 ;;
        --peft) PEFT="$2"; shift 2 ;;
        --hf-path) HF_PATH="$2"; shift 2 ;;
        --pretrained-checkpoint) PRETRAINED_CHECKPOINT="$2"; shift 2 ;;
        -h|--help) usage ;;
        *) OVERRIDES+=("$1"); shift ;;
    esac
done

if [[ -z "${CONFIG_FILE}" ]]; then
    if [[ -z "${MODEL}" ]]; then
        echo "ERROR: --model is required when --config is not specified"
        usage
    fi

    if [[ "${PEFT}" == "none" ]]; then
        CONFIG_VARIANT="full"
    else
        CONFIG_VARIANT="lora"
    fi
    CONFIG_FILE="finetuning/config/${MODEL}/${CONFIG_VARIANT}.yaml"
fi

if [[ ! -f "${CONFIG_FILE}" ]]; then
    echo "ERROR: Config file not found: ${CONFIG_FILE}"
    exit 1
fi

NPROC_PER_NODE=${NPROC_PER_NODE:-${AIS_GPU_NUMBER:-8}}
NNODES=${AIS_INSTANCE_NUMBER:-${WORLD_SIZE:-1}}
NODE_RANK=${RANK:-0}
MASTER_ADDR=${MASTER_ADDR:-localhost}
MASTER_PORT=${MASTER_PORT:-29500}

PY_ARGS=(
    finetuning/run_sft.py
    --config-file "${CONFIG_FILE}"
)

if [[ -n "${MODEL}" ]]; then
    PY_ARGS+=(--model "${MODEL}")
fi

if [[ -n "${HF_PATH}" ]]; then
    PY_ARGS+=(--hf-path "${HF_PATH}")
fi

if [[ -n "${PRETRAINED_CHECKPOINT}" ]]; then
    PY_ARGS+=(--pretrained-checkpoint "${PRETRAINED_CHECKPOINT}")
fi

if [[ -n "${PEFT}" ]]; then
    PY_ARGS+=(--peft "${PEFT}")
fi

echo "============================================"
echo " Unified SFT"
echo " Config:     ${CONFIG_FILE}"
echo " Model:      ${MODEL:-<from YAML>}"
echo " PEFT:       ${PEFT}"
echo " Nodes:      ${NNODES}, GPUs/node: ${NPROC_PER_NODE}"
echo "============================================"

export COMPASS_DATA_OPT=1

torchrun \
    --nproc_per_node=${NPROC_PER_NODE} \
    --nnodes=${NNODES} \
    --node_rank=${NODE_RANK} \
    --master_addr=${MASTER_ADDR} \
    --master_port=${MASTER_PORT} \
    "${PY_ARGS[@]}" \
    "${OVERRIDES[@]+"${OVERRIDES[@]}"}"
