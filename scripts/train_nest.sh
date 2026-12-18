#!/usr/bin/env bash
# One NeST-KD run (POOL_CAP=512, or scripts/train_nest_lite.sh: one NeST-Lite run).
#
#   bash scripts/train_nest.sh [PAIR] [extra main.py flags]
#
# PAIR (default qwen3_0_6b_to_minilmv2_h384):
#   qwen3_0_6b_to_minilmv2_h384   Qwen3-Embedding-0.6B -> MiniLMv2-L6-H384   (Table 1)
#   bge_m3_to_minilmv2_h768       BGE-M3               -> MiniLMv2-L6-H768   (Table 3)
#   qwen3_4b_to_bert_base         Qwen3-Embedding-4B   -> BERT-base-uncased  (Table 4)
#
# Environment overrides: SEED, GPU, POOL_CAP (0 = full pool), BATCH_SIZE, EPOCHS,
# LR, MAX_LENGTH, TRAIN_DATA, CACHE_ROOT, SAVE_DIR, WEIGHTS_DIR, OMP_NUM_THREADS,
# PYTHON_BIN (default: the .venv made by `uv sync`, else python3).
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

PAIR_KEY="qwen3_0_6b_to_minilmv2_h384"
if [[ $# -gt 0 && "$1" != -* ]]; then
    PAIR_KEY="$1"
    shift
fi

# The pair key sets the models *and* every per-pair cache path, so two pairs can
# never share a teacher cache or graph.
case "$PAIR_KEY" in
    qwen3_0_6b_to_minilmv2_h384)
        TEACHER_MODEL="Qwen/Qwen3-Embedding-0.6B"
        STUDENT_MODEL="nreimers/MiniLMv2-L6-H384-distilled-from-BERT-Base"
        POOLING_METHOD="last_token"
        ;;
    bge_m3_to_minilmv2_h768)
        TEACHER_MODEL="BAAI/bge-m3"
        STUDENT_MODEL="nreimers/MiniLMv2-L6-H768-distilled-from-BERT-Base"
        POOLING_METHOD="cls"
        ;;
    qwen3_4b_to_bert_base)
        TEACHER_MODEL="Qwen/Qwen3-Embedding-4B"
        STUDENT_MODEL="google-bert/bert-base-uncased"
        POOLING_METHOD="last_token"
        ;;
    *)
        echo "Unknown pair: $PAIR_KEY" >&2
        echo "Expected qwen3_0_6b_to_minilmv2_h384, bge_m3_to_minilmv2_h768 or qwen3_4b_to_bert_base" >&2
        exit 2
        ;;
esac

if [[ -z "${PYTHON_BIN:-}" ]]; then
    PYTHON_BIN=python3
    if [[ -x "$REPO_ROOT/.venv/bin/python" ]]; then
        PYTHON_BIN="$REPO_ROOT/.venv/bin/python"
    fi
fi
SEED="${SEED:-42}"
if [[ ! "$SEED" =~ ^[0-9]+$ ]]; then
    echo "SEED must be a non-negative integer, got: $SEED" >&2
    exit 2
fi
if [[ -n "${GPU:-}" ]]; then
    export CUDA_VISIBLE_DEVICES="$GPU"
fi
# Fixed CPU thread count: the Banking77 probe can stop at its iteration limit, and
# its score then moves slightly with the number of BLAS threads.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-3}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-$OMP_NUM_THREADS}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export PYTORCH_ENABLE_MPS_FALLBACK="${PYTORCH_ENABLE_MPS_FALLBACK:-1}"

TRAIN_DATA="${TRAIN_DATA:-data/training_set/15k_train.csv}"
BATCH_SIZE="${BATCH_SIZE:-64}"
POOL_CAP="${POOL_CAP:-0}"
if [[ ! "$POOL_CAP" =~ ^[0-9]+$ ]]; then
    echo "POOL_CAP must be a non-negative integer, got: $POOL_CAP" >&2
    exit 2
fi
METHOD_NAME="nest"
if (( POOL_CAP > 0 )); then
    METHOD_NAME="nest_lite"
fi
EPOCHS="${EPOCHS:-5}"
LR="${LR:-3e-5}"
MAX_LENGTH="${MAX_LENGTH:-256}"
CACHE_ROOT="${CACHE_ROOT:-cache/nest}"
CACHE_PATH="${CACHE_PATH:-$CACHE_ROOT/$PAIR_KEY/teacher_train.pt}"
NEST_CACHE_PATH="${NEST_CACHE_PATH:-$CACHE_ROOT/$PAIR_KEY/graph.pt}"
SAVE_DIR="${SAVE_DIR:-outputs/$METHOD_NAME/$PAIR_KEY/seed$SEED}"

echo "======================================"
echo "$METHOD_NAME: pair=$PAIR_KEY seed=$SEED batch=$BATCH_SIZE pool_cap=$POOL_CAP"
echo "======================================"

COMMAND=(
    "$PYTHON_BIN" main.py
    --train_data "$TRAIN_DATA"
    --student_model "$STUDENT_MODEL"
    --teacher_model "$TEACHER_MODEL"
    --pooling_method "$POOLING_METHOD"
    --cache_path "$CACHE_PATH"
    --nest_cache_path "$NEST_CACHE_PATH"
    --batch_size "$BATCH_SIZE"
    --pool_cap "$POOL_CAP"
    --epochs "$EPOCHS"
    --lr "$LR"
    --max_length "$MAX_LENGTH"
    --save_dir "$SAVE_DIR"
    --seed "$SEED"
)
if [[ -n "${WEIGHTS_DIR:-}" ]]; then
    COMMAND+=(--weights_dir "$WEIGHTS_DIR")
fi
COMMAND+=("$@")
exec "${COMMAND[@]}"
