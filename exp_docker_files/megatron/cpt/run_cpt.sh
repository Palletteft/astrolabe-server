#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="/home/work"
cd "$PROJECT_DIR"

# ---- 解析命令行参数 ----
CONFIG_FILE=""
MODEL=""
OVERRIDES=()

while [[ $# -gt 0 ]]; do
    case $1 in
        --config) CONFIG_FILE="$2"; shift 2 ;;
        --model) MODEL="$2"; shift 2 ;;
        *) OVERRIDES+=("$1"); shift ;;
    esac
done

if [ -z "${CONFIG_FILE}" ]; then
    echo "ERROR: --config is required"
    exit 1
fi

if [ ! -f "${CONFIG_FILE}" ]; then
    echo "ERROR: Config file not found: ${CONFIG_FILE}"
    exit 1
fi

# ---- 分布式参数 ----
NPROC_PER_NODE=${AIS_GPU_NUMBER:-1}
NNODES=${AIS_INSTANCE_NUMBER:-1}
NODE_RANK=${RANK:-0}
MASTER_ADDR=${MASTER_ADDR:-localhost}
MASTER_PORT=${MASTER_PORT:-29500}

# ---- 构建 Python 参数 ----
PY_ARGS=(
    /home/work/cpt/run_cpt.py
    --config-file "${CONFIG_FILE}"
)

if [ -n "${MODEL}" ]; then
    PY_ARGS+=(--model "${MODEL}")
fi

echo "============================================"
echo " CPT (Continued Pre-Training)"
echo " Config:     ${CONFIG_FILE}"
echo " Model:      ${MODEL:-<from YAML>}"
echo " Nodes:      ${NNODES}, GPUs/node: ${NPROC_PER_NODE}"
echo "============================================"

uv run torchrun \
    --nproc_per_node=${NPROC_PER_NODE} \
    --nnodes=${NNODES} \
    --node_rank=${NODE_RANK} \
    --master_addr=${MASTER_ADDR} \
    --master_port=${MASTER_PORT} \
    "${PY_ARGS[@]}" \
    "${OVERRIDES[@]+"${OVERRIDES[@]}"}"
