#!/bin/bash
# =============================================================================
# HuggingFace -> Megatron 格式转换
# 将 HF 格式的 Qwen3 模型转换为 Megatron checkpoint 格式
# 支持 Qwen3 Dense (8B/14B/32B) 和 MoE (30B-A3B/235B-A22B)
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="/home/work"
cd "$PROJECT_DIR"

HF_MODEL_PATH="Qwen/Qwen3-30B-A3B"
MEGATRON_PATH="/home/work/checkpoints/qwen3_megatron"
TP=1
PP=1
EP=1
ETP=1
NNODES=${AIS_INSTANCE_NUMBER:-1}
NODE_RANK=${RANK:-0}
MASTER_ADDR=${MASTER_ADDR:-localhost}
MASTER_PORT=${MASTER_PORT:-29500}
NPROC_PER_NODE=${AIS_GPU_NUMBER:-1}

usage() {
    cat <<EOF
Usage: bash conversions/convert_hf_to_megatron.sh [OPTIONS]

将 HF 格式的 Qwen3 模型转换为 Megatron checkpoint 格式

Options:
  --hf-model PATH       HF 模型路径或名称 (默认: Qwen/Qwen3-30B-A3B)
  --megatron-path PATH  输出 Megatron checkpoint 路径 (默认: ./checkpoints/qwen3_megatron)
  --tp N                Tensor Parallelism (默认: 1)
  --pp N                Pipeline Parallelism (默认: 1)
  --ep N                Expert Parallelism (默认: 1)
  --etp N               Expert Tensor Parallelism (默认: 1)
  -h, --help            显示帮助信息

Examples:
  # 单 GPU 转换 (Dense 模型如 Qwen3-8B)
  bash conversions/convert_hf_to_megatron.sh \\
      --hf-model Qwen/Qwen3-8B \\
      --megatron-path ./checkpoints/qwen3_8b_megatron

  # MoE 模型多 GPU 转换 (Qwen3-30B-A3B, TP=4, EP=4)
  bash conversions/convert_hf_to_megatron.sh \\
      --hf-model Qwen/Qwen3-30B-A3B \\
      --megatron-path ./checkpoints/qwen3_30b_a3b_megatron \\
      --tp 4 --ep 4
EOF
    exit 0
}

while [[ $# -gt 0 ]]; do
    case $1 in
        --hf-model) HF_MODEL_PATH="$2"; shift 2 ;;
        --megatron-path) MEGATRON_PATH="$2"; shift 2 ;;
        --tp) TP="$2"; shift 2 ;;
        --pp) PP="$2"; shift 2 ;;
        --ep) EP="$2"; shift 2 ;;
        --etp) ETP="$2"; shift 2 ;;
        -h|--help) usage ;;
        *) echo "Unknown option: $1"; usage ;;
    esac
done

WORLD_SIZE=$((TP * PP * EP * ETP))

echo "============================================"
echo " HF -> Megatron Conversion (Qwen3)"
echo " HF Model:     ${HF_MODEL_PATH}"
echo " Megatron Out: ${MEGATRON_PATH}"
echo " TP=${TP}, PP=${PP}, EP=${EP}, ETP=${ETP}"
echo " World Size:   ${WORLD_SIZE}"
echo " NNODES=${NNODES}, NODE_RANK=${NODE_RANK}"
echo " MASTER_ADDR=${MASTER_ADDR}, MASTER_PORT=${MASTER_PORT}"
echo " NPROC_PER_NODE=${NPROC_PER_NODE}"
echo "============================================"

if [ "${WORLD_SIZE}" -gt 1 ]; then
    uv run torchrun \
        --nproc_per_node=${NPROC_PER_NODE} \
        --nnodes=${NNODES} \
        --node_rank=${NODE_RANK} \
        --master_addr=${MASTER_ADDR} \
        --master_port=${MASTER_PORT} \
        /home/work/conversions/convert_checkpoints_multi_gpu.py import \
        --hf-model "${HF_MODEL_PATH}" \
        --megatron-path "${MEGATRON_PATH}" \
        --trust-remote-code \
        --tp ${TP} --pp ${PP} --ep ${EP} --etp ${ETP}
else
    uv run python /home/work/conversions/convert_checkpoints.py import \
        --hf-model "${HF_MODEL_PATH}" \
        --megatron-path "${MEGATRON_PATH}" \
        --trust-remote-code
fi

echo "Conversion complete: ${MEGATRON_PATH}"
