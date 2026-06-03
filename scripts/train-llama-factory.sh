export FORCE_TORCHRUN=1
export NODE_RANK="${NODE_RANK:-${OMPI_COMM_WORLD_RANK:-${RANK:-0}}}"
export NNODES="${AIS_INSTANCE_NUMBER}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

python train-llama-factory.py