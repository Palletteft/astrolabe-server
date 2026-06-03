#!/bin/bash
# =============================================================================
# Qwen3 LoRA 权重导出 & 合并 & 验证脚本
# 支持 Dense (Qwen3-8B/14B/32B) 和 MoE (Qwen3-30B-A3B/235B-A22B)
#
# 完整流程:
#   Step 1: 从 Megatron-Bridge LoRA checkpoint 导出 HF PEFT adapter
#   Step 2: 将 adapter 合并到 HF 基座模型，输出完整的 safetensors 模型
#   Step 3: 验证合并正确性 (权重级 + 前向推理)
#
# 用法:
#   bash finetune/export_and_verify_lora.sh --config qwen3_8b_finetune_lora.yaml
#   bash finetune/export_and_verify_lora.sh --config qwen3_30b_a3b_finetune_lora.yaml
#   bash finetune/export_and_verify_lora.sh --config qwen3_30b_a3b_finetune_lora.yaml --skip-verify
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="/home/work"
cd "$PROJECT_DIR"

# =============================================================================
# 默认配置 (可通过命令行参数覆盖)
# =============================================================================

CONFIG_FILE="${CONFIG_FILE:-/home/work/qwen3_8b_finetune_lora.yaml}"
HF_MODEL_PATH=""
LORA_CHECKPOINT=""
ADAPTER_DIR=""
OUTPUT_DIR=""
SKIP_EXPORT=0
SKIP_MERGE=0
SKIP_VERIFY=0

# =============================================================================
# 命令行参数解析
# =============================================================================

usage() {
    cat <<EOF
Usage: bash finetune/export_and_verify_lora.sh [OPTIONS]

LoRA 权重导出、合并、验证一体化脚本。

Options:
  --config FILE            YAML 配置文件 (默认: qwen3_8b_finetune_lora.yaml)
  --hf-model-path PATH     HF 基座模型路径 (默认: 从 YAML 读取 paths.hf_model)
  --lora-checkpoint PATH   Megatron LoRA checkpoint 路径 (默认: 自动选择最新的 checkpoint)
  --adapter-dir PATH       HF PEFT adapter 中间输出目录 (默认: <output>/adapter)
  --output PATH            合并后模型输出目录 (默认: <lora-checkpoint>/merged_hf)
  --skip-export            跳过 Step 1 (adapter 导出), 直接使用已有 adapter
  --skip-merge             跳过 Step 2 (合并), 直接验证
  --skip-verify            跳过 Step 3 (验证)
  -h, --help               显示帮助信息

Examples:
  # Qwen3-8B Dense LoRA
  bash finetune/export_and_verify_lora.sh \\
      --config qwen3_8b_finetune_lora.yaml

  # Qwen3-30B-A3B MoE LoRA
  bash finetune/export_and_verify_lora.sh \\
      --config qwen3_30b_a3b_finetune_lora.yaml

  # 指定 checkpoint
  bash finetune/export_and_verify_lora.sh \\
      --config qwen3_30b_a3b_finetune_lora.yaml \\
      --lora-checkpoint nemo_experiments/qwen3_30b_a3b_lora/checkpoints/iter_0000050

  # 只导出 adapter, 不合并不验证
  bash finetune/export_and_verify_lora.sh --skip-merge --skip-verify

  # 已有 adapter, 只做合并和验证
  bash finetune/export_and_verify_lora.sh \\
      --skip-export --adapter-dir ./my_adapter
EOF
    exit 0
}

while [[ $# -gt 0 ]]; do
    case $1 in
        --config)           CONFIG_FILE="$2"; shift 2 ;;
        --hf-model-path)    HF_MODEL_PATH="$2"; shift 2 ;;
        --lora-checkpoint)  LORA_CHECKPOINT="$2"; shift 2 ;;
        --adapter-dir)      ADAPTER_DIR="$2"; shift 2 ;;
        --output)           OUTPUT_DIR="$2"; shift 2 ;;
        --skip-export)      SKIP_EXPORT=1; shift ;;
        --skip-merge)       SKIP_MERGE=1; shift ;;
        --skip-verify)      SKIP_VERIFY=1; shift ;;
        -h|--help)          usage ;;
        *)  echo "Unknown option: $1"; usage ;;
    esac
done

# =============================================================================
# 从 YAML 配置读取默认路径 (参数解析之后, 确保 --config 已生效)
# =============================================================================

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

HF_MODEL_PATH="${HF_MODEL_PATH:-$(_yaml_val "${CONFIG_FILE}" "paths.hf_model")}"
DEFAULT_SAVE_DIR=$(_yaml_val "${CONFIG_FILE}" "checkpoint.save")

# =============================================================================
# 自动选择最新 checkpoint (如果未指定)
# =============================================================================

if [ -z "${LORA_CHECKPOINT}" ]; then
    CKPT_BASE="${DEFAULT_SAVE_DIR}"
    LATEST_FILE="${CKPT_BASE}/latest_checkpointed_iteration.txt"
    if [ -f "${LATEST_FILE}" ]; then
        LATEST_ITER=$(cat "${LATEST_FILE}")
        ITER_DIR=$(printf "${CKPT_BASE}/iter_%07d" "${LATEST_ITER}")
        if [ -d "${ITER_DIR}" ]; then
            LORA_CHECKPOINT="${ITER_DIR}"
        fi
    fi
    if [ -z "${LORA_CHECKPOINT}" ]; then
        echo "ERROR: No LoRA checkpoint found in ${CKPT_BASE}."
        echo "       Please specify --lora-checkpoint or check latest_checkpointed_iteration.txt."
        exit 1
    fi
    echo "Auto-detected latest checkpoint (iter ${LATEST_ITER}): ${LORA_CHECKPOINT}"
fi

# 设置默认输出路径
ADAPTER_DIR="${ADAPTER_DIR:-${LORA_CHECKPOINT}/adapter}"
OUTPUT_DIR="${OUTPUT_DIR:-${LORA_CHECKPOINT}/merged_hf}"

# 从配置文件提取模型名用于显示
MODEL_NAME=$(basename "${HF_MODEL_PATH}")

echo "============================================"
echo " Qwen3 (${MODEL_NAME}) LoRA Export & Verify"
echo "============================================"
echo " HF Base Model:    ${HF_MODEL_PATH}"
echo " LoRA Checkpoint:  ${LORA_CHECKPOINT}"
echo " Adapter Dir:      ${ADAPTER_DIR}"
echo " Merged Output:    ${OUTPUT_DIR}"
echo " Skip Export:      ${SKIP_EXPORT}"
echo " Skip Merge:       ${SKIP_MERGE}"
echo " Skip Verify:      ${SKIP_VERIFY}"
echo "============================================"
echo ""

# =============================================================================
# Step 1: 导出 Megatron LoRA adapter -> HF PEFT 格式
# =============================================================================

if [ "${SKIP_EXPORT}" = "0" ]; then
    if [ -f "${ADAPTER_DIR}/adapter_config.json" ] && [ -f "${ADAPTER_DIR}/adapter_model.safetensors" ]; then
        echo "[Step 1] Adapter already exists at ${ADAPTER_DIR}, skipping export."
    else
        echo "[Step 1] Exporting adapter from Megatron checkpoint ..."
        uv run python /home/work/conversions/adapter/export_adapter.py \
            --hf-model-path "${HF_MODEL_PATH}" \
            --lora-checkpoint "${LORA_CHECKPOINT}" \
            --output "${ADAPTER_DIR}" \
            --trust-remote-code
        echo "[Step 1] Adapter exported to ${ADAPTER_DIR}"
    fi
else
    echo "[Step 1] Skipped (--skip-export)"
fi

echo ""

# =============================================================================
# Step 2: 合并 adapter 到基座模型
# =============================================================================

if [ "${SKIP_MERGE}" = "0" ]; then
    echo "[Step 2] Merging adapter into base model ..."
    uv run python /home/work/conversions/adapter/merge_adapter.py \
        --base-model "${HF_MODEL_PATH}" \
        --adapter "${ADAPTER_DIR}" \
        --output "${OUTPUT_DIR}" \
        --trust-remote-code
    echo "[Step 2] Merged model saved to ${OUTPUT_DIR}"
else
    echo "[Step 2] Skipped (--skip-merge)"
fi

echo ""

# =============================================================================
# Step 3: 验证合并正确性
# =============================================================================

if [ "${SKIP_VERIFY}" = "0" ]; then
    echo "[Step 3] Verifying merge correctness ..."
    uv run python /home/work/conversions/adapter/verify_merge.py \
        --base-model "${HF_MODEL_PATH}" \
        --adapter "${ADAPTER_DIR}" \
        --merged-model "${OUTPUT_DIR}" \
        --trust-remote-code
    echo ""
    echo "[Step 3] Verification complete."
else
    echo "[Step 3] Skipped (--skip-verify)"
fi

echo ""
echo "============================================"
echo " All steps completed!"
echo " Adapter:  ${ADAPTER_DIR}"
echo " Merged:   ${OUTPUT_DIR}"
echo "============================================"
