#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="/home/work"
cd "$PROJECT_DIR"

# ---- 默认值 ----
INPUT=""
OUTPUT_PREFIX=""
TOKENIZER_MODEL=""
WORKERS=16
APPEND_EOD=1
LOG_INTERVAL=10000

# Config 模式 (从 YAML 读取参数)
CONFIG_FILE=""

# Shuffle 相关
DO_SHUFFLE=0
SHUFFLE_OUTPUT=""
SHUFFLE_WORKERS=16

while [[ $# -gt 0 ]]; do
    case $1 in
        --config)           CONFIG_FILE="$2"; shift 2 ;;
        --input)            INPUT="$2"; shift 2 ;;
        --output-prefix)    OUTPUT_PREFIX="$2"; shift 2 ;;
        --tokenizer-model)  TOKENIZER_MODEL="$2"; shift 2 ;;
        --workers)          WORKERS="$2"; shift 2 ;;
        --log-interval)     LOG_INTERVAL="$2"; shift 2 ;;
        --no-append-eod)    APPEND_EOD=0; shift ;;
        --shuffle)          DO_SHUFFLE=1; shift ;;
        --shuffle-output)   SHUFFLE_OUTPUT="$2"; shift 2 ;;
        --shuffle-workers)  SHUFFLE_WORKERS="$2"; shift 2 ;;
        *)  echo "Unknown option: $1"; exit 1 ;;
    esac
done

# ---- 从 YAML 配置读取默认值 ----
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
    # 从 YAML 读取缺省参数
    if [ -z "${TOKENIZER_MODEL}" ]; then
        TOKENIZER_MODEL=$(_yaml_val "${CONFIG_FILE}" "paths.hf_model")
    fi
    if [ -z "${OUTPUT_PREFIX}" ]; then
        DATA_PATH=$(_yaml_val "${CONFIG_FILE}" "dataset.data_path")
        # data_path 是训练用的完整前缀 (如 xxx_text_document)
        # output-prefix 需要去掉 _text_document 后缀 (preprocess_data.py 会自动追加)
        OUTPUT_PREFIX="${DATA_PATH%_text_document}"
    fi
fi

# ---- 参数校验 ----
if [ -z "${OUTPUT_PREFIX}" ]; then
    echo "ERROR: --output-prefix is required (or set dataset.data_path in YAML)"
    exit 1
fi
if [ -z "${TOKENIZER_MODEL}" ]; then
    echo "ERROR: --tokenizer-model is required (or set paths.hf_model in YAML)"
    exit 1
fi

# 确保输出目录存在
OUTPUT_DIR="$(dirname "${OUTPUT_PREFIX}")"
mkdir -p "${OUTPUT_DIR}"

# =============================================================================
# Step 0: 从 Compass Datasets 下载数据集
# =============================================================================

if [ -n "${CONFIG_FILE}" ] && [ -z "${INPUT}" ]; then
    DOWNLOAD_REPO=$(_yaml_val "${CONFIG_FILE}" "dataset.download.repo_name")
    DOWNLOAD_VERSION=$(_yaml_val "${CONFIG_FILE}" "dataset.download.version")
    DOWNLOAD_CONFIG=$(_yaml_val "${CONFIG_FILE}" "dataset.download.config")
    DOWNLOAD_SAVE_PATH=$(_yaml_val "${CONFIG_FILE}" "dataset.download.save_path")

    if [ -n "${DOWNLOAD_REPO}" ]; then
        DOWNLOAD_CONFIG="${DOWNLOAD_CONFIG:-default}"
        DOWNLOAD_SAVE_PATH="${DOWNLOAD_SAVE_PATH:-/home/work/data/downloaded.jsonl}"

        echo "============================================"
        echo " Step 0: Download Dataset from Compass"
        echo "============================================"
        echo " Repo:     ${DOWNLOAD_REPO}"
        echo " Version:  ${DOWNLOAD_VERSION:-latest}"
        echo " Config:   ${DOWNLOAD_CONFIG}"
        echo " Save to:  ${DOWNLOAD_SAVE_PATH}"
        echo "============================================"
        echo ""

        mkdir -p "$(dirname "${DOWNLOAD_SAVE_PATH}")"

        uv run python -c "
import sys
sys.path.insert(0, '/home/work')
from compass_admin_cli import prepare_datasets
import json, os

repo_name = '${DOWNLOAD_REPO}'
version = '${DOWNLOAD_VERSION}'
config = '${DOWNLOAD_CONFIG}'
save_path = '${DOWNLOAD_SAVE_PATH}'
token = os.environ.get('COMPASS_ADMIN_TOKEN', '95493055-35ee-4ae0-bc34-8d73cdfcf25f')

# 构造 prepare_datasets 需要的 exp_config 结构
exp_config = {
    'data': {
        'dataset_list': json.dumps([{
            'repo_name': repo_name,
            'version': version,
            'configs': [config],
            'schema_format': 'text',
        }]),
    }
}

result_path = prepare_datasets(exp_config, token)
print(f'Downloaded dataset to: {result_path}')

# 如果合并后的路径与目标路径不同，移动过去
if result_path and result_path != save_path:
    import shutil
    shutil.move(result_path, save_path)
    print(f'Moved to: {save_path}')
"

        if [ ! -f "${DOWNLOAD_SAVE_PATH}" ]; then
            echo "ERROR: Download failed, file not found: ${DOWNLOAD_SAVE_PATH}"
            exit 1
        fi

        INPUT="${DOWNLOAD_SAVE_PATH}"
        echo "[Step 0] Download complete: ${INPUT}"
        echo ""
    else
        echo "ERROR: --input is required when dataset.download.repo_name is not set in YAML"
        exit 1
    fi
fi

if [ -z "${INPUT}" ]; then
    echo "ERROR: --input is required (or set dataset.download in YAML config)"
    exit 1
fi
if [ ! -f "${INPUT}" ]; then
    echo "ERROR: Input file not found: ${INPUT}"
    exit 1
fi

echo "============================================"
echo " Pretraining Data Preprocessing"
echo "============================================"
echo " Input:          ${INPUT}"
echo " Output Prefix:  ${OUTPUT_PREFIX}"
echo " Tokenizer:      ${TOKENIZER_MODEL}"
echo " Workers:        ${WORKERS}"
echo " Append EOD:     ${APPEND_EOD}"
echo " Shuffle:        ${DO_SHUFFLE}"
echo "============================================"
echo ""

# =============================================================================
# Step 1 (可选): Shuffle JSONL
# =============================================================================

PREPROCESS_INPUT="${INPUT}"

if [ "${DO_SHUFFLE}" = "1" ]; then
    if [ -z "${SHUFFLE_OUTPUT}" ]; then
        SHUFFLE_OUTPUT="$(dirname "${INPUT}")/shuffled.jsonl"
    fi
    echo "[Step 1] Shuffling data ..."
    echo "  Source:  ${INPUT}"
    echo "  Output:  ${SHUFFLE_OUTPUT}"
    echo "  Workers: ${SHUFFLE_WORKERS}"
    echo ""

    uv run python /opt/Megatron-Bridge/tutorials/data/dclm/shuffle.py \
        --path_to_save "${SHUFFLE_OUTPUT}" \
        --source_file "${INPUT}" \
        --num_workers "${SHUFFLE_WORKERS}"

    echo "[Step 1] Shuffle complete: ${SHUFFLE_OUTPUT}"
    echo ""
    PREPROCESS_INPUT="${SHUFFLE_OUTPUT}"
else
    echo "[Step 1] Skipped (no --shuffle flag)"
    echo ""
fi

# =============================================================================
# Step 2: 转换为 Megatron 二进制格式 (.bin + .idx)
# =============================================================================

echo "[Step 2] Converting to Megatron binary format ..."

CMD=(
    uv run python /opt/Megatron-Bridge/3rdparty/Megatron-LM/tools/preprocess_data.py
    --input "${PREPROCESS_INPUT}"
    --output-prefix "${OUTPUT_PREFIX}"
    --tokenizer-type HuggingFaceTokenizer
    --tokenizer-model "${TOKENIZER_MODEL}"
    --log-interval "${LOG_INTERVAL}"
    --workers "${WORKERS}"
)

if [ "${APPEND_EOD}" = "1" ]; then
    CMD+=(--append-eod)
fi

"${CMD[@]}"

echo ""
echo "============================================"
echo " Preprocessing complete!"
echo " Output files:"
ls -lh "${OUTPUT_PREFIX}"_* 2>/dev/null || echo "  (check ${OUTPUT_DIR} for output files)"
echo ""
echo " 在训练 YAML 中配置:"
echo "   dataset:"
echo "     data_path: ${OUTPUT_PREFIX}_text_document"
echo "============================================"
