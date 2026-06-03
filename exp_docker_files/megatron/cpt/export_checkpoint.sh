#!/bin/bash
# =============================================================================
# CPT 模型导出脚本
# 将 CPT 训练后的 Megatron checkpoint 导出为 HF safetensors 格式
#
# 支持:
#   - 从 YAML 配置自动读取 HF 模型路径和 checkpoint 目录
#   - 从 latest_checkpointed_iteration.txt 自动选择最新 checkpoint
#   - 单 GPU / 多 GPU 导出 (根据 TP/PP/EP 自动选择)
#
# 用法:
#   bash cpt/export_checkpoint.sh --config /home/work/cpt_example.yaml
#   bash cpt/export_checkpoint.sh --hf-model Qwen/Qwen3-8B --megatron-path ./checkpoints
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="/home/work"
cd "$PROJECT_DIR"

# ---- 默认值 ----
CONFIG_FILE=""
HF_MODEL_PATH=""
MEGATRON_PATH=""
HF_OUTPUT_PATH=""
TP=1
PP=1
EP=1
ETP=1
NNODES=${AIS_INSTANCE_NUMBER:-1}
NODE_RANK=${RANK:-0}
MASTER_ADDR=${MASTER_ADDR:-localhost}
MASTER_PORT=${MASTER_PORT:-29500}
NPROC_PER_NODE=${AIS_GPU_NUMBER:-1}

while [[ $# -gt 0 ]]; do
    case $1 in
        --config)        CONFIG_FILE="$2"; shift 2 ;;
        --hf-model)      HF_MODEL_PATH="$2"; shift 2 ;;
        --megatron-path) MEGATRON_PATH="$2"; shift 2 ;;
        --hf-output)     HF_OUTPUT_PATH="$2"; shift 2 ;;
        --tp)            TP="$2"; shift 2 ;;
        --pp)            PP="$2"; shift 2 ;;
        --ep)            EP="$2"; shift 2 ;;
        --etp)           ETP="$2"; shift 2 ;;
        *)  echo "Unknown option: $1"; exit 1 ;;
    esac
done

# ---- 从 YAML 配置读取路径 ----
_yaml_val() {
    python3 -c "
import yaml
with open('${1}') as f: cfg = yaml.safe_load(f)
v = cfg
for k in '${2}'.split('.'):
    v = v.get(k, '') if isinstance(v, dict) else ''
print(v if v and str(v) != 'None' else '')
"
}

if [ -n "${CONFIG_FILE}" ] && [ -f "${CONFIG_FILE}" ]; then
    if [ -z "${HF_MODEL_PATH}" ]; then
        HF_MODEL_PATH=$(_yaml_val "${CONFIG_FILE}" "paths.hf_model")
    fi
    if [ -z "${MEGATRON_PATH}" ]; then
        CKPT_SAVE=$(_yaml_val "${CONFIG_FILE}" "checkpoint.save")
        if [ -n "${CKPT_SAVE}" ]; then
            # 从 latest_checkpointed_iteration.txt 读取最新 checkpoint
            LATEST_FILE="${CKPT_SAVE}/latest_checkpointed_iteration.txt"
            if [ -f "${LATEST_FILE}" ]; then
                LATEST_ITER=$(cat "${LATEST_FILE}")
                ITER_DIR=$(printf "${CKPT_SAVE}/iter_%07d" "${LATEST_ITER}")
                if [ -d "${ITER_DIR}" ]; then
                    MEGATRON_PATH="${ITER_DIR}"
                    echo "Auto-detected latest checkpoint (iter ${LATEST_ITER}): ${MEGATRON_PATH}"
                fi
            fi
            # 如果没找到 iter 目录，使用 checkpoint save 目录本身
            if [ -z "${MEGATRON_PATH}" ]; then
                MEGATRON_PATH="${CKPT_SAVE}"
            fi
        fi
    fi
fi

# ---- 参数校验 ----
if [ -z "${HF_MODEL_PATH}" ]; then
    echo "ERROR: HF model path not specified."
    echo "       Use --hf-model or --config with paths.hf_model in YAML."
    exit 1
fi

if [ -z "${MEGATRON_PATH}" ]; then
    echo "ERROR: Megatron checkpoint path not specified."
    echo "       Use --megatron-path or --config with checkpoint.save in YAML."
    exit 1
fi

HF_OUTPUT_PATH="${HF_OUTPUT_PATH:-${MEGATRON_PATH}/hf_export}"

WORLD_SIZE=$((TP * PP * EP * ETP))

echo "============================================"
echo " CPT Checkpoint Export (Megatron -> HF)"
echo "============================================"
echo " HF Reference: ${HF_MODEL_PATH}"
echo " Megatron In:  ${MEGATRON_PATH}"
echo " HF Output:    ${HF_OUTPUT_PATH}"
echo " TP=${TP}, PP=${PP}, EP=${EP}, ETP=${ETP}"
echo " World Size:   ${WORLD_SIZE}"
echo "============================================"

if [ "${WORLD_SIZE}" -gt 1 ]; then
    uv run torchrun \
        --nproc_per_node=${NPROC_PER_NODE} \
        --nnodes=${NNODES} \
        --node_rank=${NODE_RANK} \
        --master_addr=${MASTER_ADDR} \
        --master_port=${MASTER_PORT} \
        /home/work/conversions/convert_checkpoints_multi_gpu.py export \
        --hf-model "${HF_MODEL_PATH}" \
        --megatron-path "${MEGATRON_PATH}" \
        --hf-path "${HF_OUTPUT_PATH}" \
        --trust-remote-code \
        --tp ${TP} --ep ${EP} --pp ${PP} --etp ${ETP} \
        --distributed-save
else
    uv run python /home/work/conversions/convert_checkpoints.py export \
        --hf-model "${HF_MODEL_PATH}" \
        --megatron-path "${MEGATRON_PATH}" \
        --hf-path "${HF_OUTPUT_PATH}"
fi

echo ""
echo "============================================"
echo " Export complete!"
echo " HF model saved to: ${HF_OUTPUT_PATH}"
echo ""
echo " Load with:"
echo "   from transformers import AutoModelForCausalLM"
echo "   model = AutoModelForCausalLM.from_pretrained('${HF_OUTPUT_PATH}', trust_remote_code=True)"
echo "============================================"
