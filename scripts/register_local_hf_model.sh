#!/usr/bin/env bash
set -euo pipefail

SERVER_URL="${ASTROLABE_SERVER_URL:-https://compass.llm.shopee.io/astrolabe}"
API_TOKEN="${ASTROLABE_API_TOKEN:-95493055-35ee-4ae0-bc34-8d73cdfcf25f}"
AIS_PROJECT="${AIS_MODEL_UPLOAD_PROJECT_ID:-${AIS_PROJECT_ID:-100476}}"
MODEL_TYPE=""
MODEL_DIR=""
VERSION_NAME=""
VERSION_DESC=""
MODEL_REPO_ID=""
AIS_VERSION_ID=""
CREATOR=""
DRY_RUN=0
TIMEOUT=30
PYTHON_BIN="${PYTHON_BIN:-python3}"

usage() {
  cat <<'EOF'
Usage:
  bash register_local_hf_model.sh --model-type Qwen3-8B --model-dir /path/to/hf_model [options]

Required:
  --model-type VALUE       Model type, e.g. Qwen3-8B, Qwen3-30B-A3B, qwen3_8b.
  --model-dir PATH         Local HuggingFace model directory.

Optional:
  --creator VALUE          Creator recorded in Astrolabe. Defaults to API key's requestor.
  --version-name VALUE     AIS/Astrolabe version name. Defaults to model type + timestamp.
  --version-desc VALUE     AIS version description. Defaults to a local upload description.
  --server-url URL         Astrolabe server URL. Default: ASTROLABE_SERVER_URL or http://localhost:8080.
  --api-token TOKEN        Optional Astrolabe bearer token. Default: ASTROLABE_API_TOKEN.
  --dry-run                Resolve and print planned actions without upload/register side effects.
  -h, --help               Show this help.

Environment overrides:
  ASTROLABE_SERVER_URL, ASTROLABE_API_TOKEN, AIS_MODEL_UPLOAD_PROJECT_ID, AIS_PROJECT_ID
  AIS_EMAIL, AIS_TOKEN, AIS_MODEL_UPLOAD_TOKEN, AIS_HOST, PYTHON_BIN
EOF
}

die() {
  echo "ERROR: $*" >&2
  exit 1
}

need_cmd() {
  command -v "$1" >/dev/null 2>&1 || die "required command not found: $1"
}

server_base() {
  local base="${1%/}"
  base="${base%/api/v1}"
  base="${base%/api}"
  printf '%s' "$base"
}

resolve_path() {
  "$PYTHON_BIN" -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).expanduser().resolve())' "$1"
}

sanitize_version_name() {
  local raw="$1"
  local sanitized
  sanitized="$(
    printf '%s' "$raw" \
      | tr '[:upper:]' '[:lower:]' \
      | sed -E 's/\./d/g; s/_/-/g; s/[^a-z0-9-]/-/g; s/-+/-/g; s/^-+//; s/-+$//'
  )"
  if [[ -z "$sanitized" ]]; then
    sanitized="model-version"
  elif [[ ! "$sanitized" =~ ^[a-z] ]]; then
    sanitized="v-${sanitized}"
  fi
  printf '%s' "$sanitized"
}

parse_resolve_response() {
  "$PYTHON_BIN" - "$1" <<'PY'
import json
import sys

obj = json.loads(sys.argv[1])
data = obj.get("data") or {}
fields = [
    obj.get("code", 0),
    obj.get("message", ""),
    data.get("model_repo_id", ""),
    data.get("model_repo_name", ""),
    data.get("ais_project_id", ""),
    data.get("ais_model_id", ""),
    data.get("ais_email", ""),
    data.get("ais_token", ""),
    data.get("ais_host", ""),
]
print("\t".join("" if value is None else str(value) for value in fields))
PY
}

parse_register_response() {
  "$PYTHON_BIN" - "$1" <<'PY'
import json
import sys

obj = json.loads(sys.argv[1])
data = obj.get("data") or {}
fields = [
    obj.get("code", 0),
    obj.get("message", ""),
    data.get("model_repo_id", ""),
    data.get("registered_model_id", ""),
    data.get("model_version_id", ""),
    data.get("ais_model_id", ""),
    data.get("ais_model_version_id", ""),
    data.get("created", ""),
]
print("\t".join("" if value is None else str(value) for value in fields))
PY
}

parse_ais_version_id() {
  "$PYTHON_BIN" -c '
import re
import sys

output = sys.stdin.read()
output = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", output)
output = output.replace("\r", "\n")
patterns = [
    r"successfully\s+create\s+version\s+info\.?\s+id:\s*(\d+)",
    r"successfully\s+create\s+version\s+info.*?\bid[=:]\s*(\d+)",
    r"\bversion[_ -]?id\s*[:=]\s*(\d+)",
]
for pattern in patterns:
    match = re.search(pattern, output, flags=re.IGNORECASE | re.DOTALL)
    if match:
        print(match.group(1))
        break
'
}

build_prepare_payload() {
  "$PYTHON_BIN" - "$MODEL_TYPE" "$AIS_PROJECT" <<'PY'
import json
import sys

model_type, ais_project_id = sys.argv[1:3]
payload = {
    "model_type": model_type,
    "ais_project_id": ais_project_id,
}
print(json.dumps(payload, ensure_ascii=False))
PY
}

build_registration_payload() {
  "$PYTHON_BIN" - "$MODEL_REPO_ID" "$AIS_MODEL_ID" "$AIS_VERSION_ID" "$VERSION_NAME" "$VERSION_DESC" "$MODEL_DIR" "$CREATOR" <<'PY'
import json
import sys
from pathlib import Path

model_repo_id, ais_model_id, ais_version_id, version_name, version_desc, model_dir, creator = sys.argv[1:8]
payload = {
    "model_repo_id": int(model_repo_id),
    "ais_model_id": str(ais_model_id),
    "ais_model_version_id": str(ais_version_id),
    "version_name": version_name,
    "version_desc": version_desc,
    "model_path": model_dir,
    "model_format": "huggingface",
}
if creator:
    payload["creator"] = creator

config_path = Path(model_dir) / "config.json"
if config_path.is_file():
    with config_path.open("r", encoding="utf-8") as f:
        model_config = json.load(f)
    if isinstance(model_config, dict):
        payload["model_config"] = model_config

print(json.dumps(payload, ensure_ascii=False))
PY
}

curl_json() {
  local method="$1"
  local url="$2"
  local payload="${3:-}"
  local args=(-sS --connect-timeout "$TIMEOUT" --max-time "$TIMEOUT" -H "Content-Type: application/json")

  if [[ -n "$API_TOKEN" ]]; then
    args+=(-H "Authorization: Bearer ${API_TOKEN}")
  fi
  if [[ "$method" == "GET" ]]; then
    curl "${args[@]}" "$url"
  else
    curl "${args[@]}" -X "$method" -d "$payload" "$url"
  fi
}

print_command() {
  printf '%q ' "$@"
  printf '\n'
}

login_ais() {
  echo "--- [STEP 1: LOGIN] ---"
  ais login --email "$AIS_EMAIL" --token "$AIS_TOKEN" --host "$AIS_HOST"
}

upload_ais_model() {
  local cmd=(
    ais model upload
    "--model_id=${AIS_MODEL_ID}"
    "--version_name=${VERSION_NAME}"
    "--version_desc=${VERSION_DESC}"
    "--file=${MODEL_DIR}"
    "--project=${AIS_PROJECT_ID}"
  )

  login_ais || return $?
  echo
  echo "--- [STEP 2: UPLOAD] ---"
  print_command "${cmd[@]}"
  "${cmd[@]}"
}

while [[ "$#" -gt 0 ]]; do
  case "$1" in
    --model-type=*) MODEL_TYPE="${1#*=}"; shift ;;
    --model-type) MODEL_TYPE="$2"; shift 2 ;;
    --model-dir=*) MODEL_DIR="${1#*=}"; shift ;;
    --model-dir) MODEL_DIR="$2"; shift 2 ;;
    --version-name=*) VERSION_NAME="${1#*=}"; shift ;;
    --version-name) VERSION_NAME="$2"; shift 2 ;;
    --version-desc=*) VERSION_DESC="${1#*=}"; shift ;;
    --version-desc) VERSION_DESC="$2"; shift 2 ;;
    --server-url=*) SERVER_URL="${1#*=}"; shift ;;
    --server-url) SERVER_URL="$2"; shift 2 ;;
    --api-token=*) API_TOKEN="${1#*=}"; shift ;;
    --api-token) API_TOKEN="$2"; shift 2 ;;
    --creator=*) CREATOR="${1#*=}"; shift ;;
    --creator) CREATOR="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) die "unknown parameter: $1" ;;
  esac
done

need_cmd curl
need_cmd "$PYTHON_BIN"
if [[ "$DRY_RUN" -eq 0 ]]; then
  need_cmd ais
fi

[[ -n "$MODEL_TYPE" ]] || die "--model-type is required"
[[ -n "$MODEL_DIR" ]] || die "--model-dir is required"

MODEL_DIR="$(resolve_path "$MODEL_DIR")"
[[ -d "$MODEL_DIR" ]] || die "--model-dir is not a directory: $MODEL_DIR"
if [[ ! -f "${MODEL_DIR}/config.json" ]]; then
  echo "WARN: ${MODEL_DIR}/config.json not found; registering without model_config" >&2
fi

if [[ -z "$VERSION_NAME" ]]; then
  VERSION_NAME="$(sanitize_version_name "${MODEL_TYPE}-$(date '+%Y%m%d-%H%M%S')")"
else
  RAW_VERSION_NAME="$VERSION_NAME"
  VERSION_NAME="$(sanitize_version_name "$VERSION_NAME")"
  if [[ "$VERSION_NAME" != "$RAW_VERSION_NAME" ]]; then
    echo "WARN: version name sanitized to ${VERSION_NAME}" >&2
  fi
fi

if [[ -z "$VERSION_DESC" ]]; then
  VERSION_DESC="Local HF upload for ${MODEL_TYPE} from ${MODEL_DIR} at $(date '+%Y-%m-%d %H:%M:%S')"
fi

BASE_URL="$(server_base "$SERVER_URL")"
PREPARE_PAYLOAD="$(build_prepare_payload)"

echo "Preparing model upload from Astrolabe..."
RESOLVE_RESPONSE="$(curl_json POST "${BASE_URL}/api/v1/model_versions/registration/prepare_upload" "$PREPARE_PAYLOAD")"
IFS=$'\t' read -r RESP_CODE RESP_MSG RESOLVED_MODEL_REPO_ID RESOLVED_MODEL_REPO_NAME RESOLVED_AIS_PROJECT_ID RESOLVED_AIS_MODEL_ID RESOLVED_AIS_EMAIL RESOLVED_AIS_TOKEN RESOLVED_AIS_HOST < <(parse_resolve_response "$RESOLVE_RESPONSE")

[[ "$RESP_CODE" == "0" ]] || die "model repo resolve failed: ${RESP_MSG:-$RESOLVE_RESPONSE}"
MODEL_REPO_ID="$RESOLVED_MODEL_REPO_ID"
AIS_MODEL_ID="$RESOLVED_AIS_MODEL_ID"
AIS_PROJECT_ID="${RESOLVED_AIS_PROJECT_ID:-$AIS_PROJECT}"
AIS_EMAIL="${AIS_EMAIL:-$RESOLVED_AIS_EMAIL}"
AIS_TOKEN="${AIS_TOKEN:-${AIS_MODEL_UPLOAD_TOKEN:-$RESOLVED_AIS_TOKEN}}"
AIS_HOST="${AIS_HOST:-$RESOLVED_AIS_HOST}"

[[ -n "$MODEL_REPO_ID" ]] || die "resolved model_repo_id is empty"
[[ -n "$AIS_MODEL_ID" ]] || die "resolved ais_model_id is empty"
[[ -n "$AIS_PROJECT_ID" ]] || die "resolved ais_project_id is empty"
[[ -n "$AIS_EMAIL" ]] || die "resolved ais_email is empty"
[[ -n "$AIS_TOKEN" ]] || die "resolved ais_token is empty"
[[ -n "$AIS_HOST" ]] || die "resolved ais_host is empty"

echo "Resolved model repo: model_repo_id=${MODEL_REPO_ID}, model_repo_name=${RESOLVED_MODEL_REPO_NAME}, ais_model_id=${AIS_MODEL_ID}, ais_project_id=${AIS_PROJECT_ID}"

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "Dry run AIS commands:"
  echo "ais login --email '${AIS_EMAIL}' --token '***' --host '${AIS_HOST}'"
  echo "ais model upload --model_id=${AIS_MODEL_ID} --version_name='${VERSION_NAME}' --version_desc='${VERSION_DESC}' --file='${MODEL_DIR}' --project=${AIS_PROJECT_ID}"
  AIS_VERSION_ID="<ais-version-id-from-upload>"
else
  TMP_OUTPUT="$(mktemp)"

  if upload_ais_model 2>&1 | tee "$TMP_OUTPUT"; then
    UPLOAD_STATUS=0
  else
    PIPE_STATUS=("${PIPESTATUS[@]}")
    UPLOAD_STATUS="${PIPE_STATUS[0]}"
    TEE_STATUS="${PIPE_STATUS[1]:-0}"
  fi
  UPLOAD_OUTPUT="$(cat "$TMP_OUTPUT")"
  rm -f "$TMP_OUTPUT"

  if [[ "${TEE_STATUS:-0}" -ne 0 ]]; then
    die "failed to capture AIS upload output (tee exit code ${TEE_STATUS})"
  fi

  if [[ "$UPLOAD_STATUS" -ne 0 ]]; then
    die "AIS upload failed with exit code ${UPLOAD_STATUS}"
  fi

  AIS_VERSION_ID="$(printf '%s' "$UPLOAD_OUTPUT" | parse_ais_version_id)"
  if [[ -z "$AIS_VERSION_ID" ]]; then
    echo "ERROR: AIS upload succeeded but version id could not be parsed from output. Output tail:" >&2
    printf '%s\n' "$UPLOAD_OUTPUT" | tail -n 80 >&2
    exit 1
  fi
  echo "Parsed AIS model version id: ${AIS_VERSION_ID}"
fi

PAYLOAD="$(build_registration_payload)"

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "Dry run registration payload:"
  printf '%s\n' "$PAYLOAD" | "$PYTHON_BIN" -m json.tool
  exit 0
fi

echo "Registering uploaded model in Astrolabe..."
REGISTER_RESPONSE="$(curl_json POST "${BASE_URL}/api/v1/model_versions/registration/complete_upload" "$PAYLOAD")"
IFS=$'\t' read -r REG_CODE REG_MSG REG_MODEL_REPO_ID REG_REGISTERED_MODEL_ID REG_MODEL_VERSION_ID REG_AIS_MODEL_ID REG_AIS_VERSION_ID REG_CREATED < <(parse_register_response "$REGISTER_RESPONSE")

[[ "$REG_CODE" == "0" ]] || die "registration failed: ${REG_MSG:-$REGISTER_RESPONSE}"
echo "Registered in Astrolabe: model_repo_id=${REG_MODEL_REPO_ID}, registered_model_id=${REG_REGISTERED_MODEL_ID}, model_version_id=${REG_MODEL_VERSION_ID}, ais_model_id=${REG_AIS_MODEL_ID}, ais_model_version_id=${REG_AIS_VERSION_ID}, created=${REG_CREATED}"
