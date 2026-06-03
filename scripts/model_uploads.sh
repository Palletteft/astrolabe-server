#!/bin/bash

# 获取子命令 (upload 或 download)
SUBCOMMAND=$1
shift # 移除第一个参数，方便后续解析 flags

# 设置默认值（可选）
EMAIL="ray.yang@shopee.com"
TOKEN="soyawikfsdDfrbrEpgneBdoEyzkahwaF"
HOST="https://ais.mlp.shopee.io"
MODEL_ID=""
VERSION_NAME=""
VERSION_DESC=""
FILE_PATH=""
PROJECT=""

# 解析命令行参数
while [[ "$#" -gt 0 ]]; do
    case $1 in
        --model_id=*)      MODEL_ID="${1#*=}"; shift ;;
        --model_id)        MODEL_ID="$2"; shift 2 ;;

        --version_id=*)    VERSION_ID="${1#*=}"; shift ;;
        --version_id)      VERSION_ID="$2"; shift 2 ;;

        --version_name=*)  VERSION_NAME="${1#*=}"; shift ;;
        --version_name)    VERSION_NAME="$2"; shift 2 ;;

        --version_desc=*)  VERSION_DESC="${1#*=}"; shift ;;
        --version_desc)    VERSION_DESC="$2"; shift 2 ;;

        --file=*)          FILE_PATH="${1#*=}"; shift ;;
        --file)            FILE_PATH="$2"; shift 2 ;;

        --output_path=*)   OUTPUT_PATH="${1#*=}"; shift ;;
        --output_path)     OUTPUT_PATH="$2"; shift 2 ;;

        --project=*)       PROJECT="${1#*=}"; shift ;;
        --project)         PROJECT="$2"; shift 2 ;;

        --token=*)         TOKEN="${1#*=}"; shift ;;
        --token)           TOKEN="$2"; shift 2 ;;

        *) echo "Unknown parameter: $1"; exit 1 ;;
    esac
done

# 自动登录逻辑
login_ais() {
    echo "--- [STEP 1: LOGIN] ---"
    COMMAND="ais login --email '$EMAIL' --token '$TOKEN' --host '$HOST'"
    echo "$COMMAND"
    eval $COMMAND
}

case $SUBCOMMAND in
    upload)
        login_ais
        echo -e "\n--- [STEP 2: UPLOAD] ---"
        COMMAND="ais model upload \
          --model_id=${MODEL_ID} \
          --version_name='${VERSION_NAME}' \
          --version_desc='${VERSION_DESC}' \
          --file='${FILE_PATH}' \
          --project=${PROJECT}"
        echo "$COMMAND"
        eval $COMMAND
        ;;

    download)
        login_ais
        echo -e "\n--- [STEP 2: DOWNLOAD] ---"
        echo -e "\n[DEBUG] 准备执行 Download 命令:"
        CMD="ais model download \
            --model_id=${MODEL_ID} \
            --version_id=${VERSION_ID} \
            --output_path='${OUTPUT_PATH}' \
            --project=${PROJECT}"
        echo "$CMD"
        eval $COMMAND
        ;;

    *)
        echo "Usage: $0 {upload|download} [options]"
        exit 1
        ;;
esac
