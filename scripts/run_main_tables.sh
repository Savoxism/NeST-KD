#!/usr/bin/env bash
# NeST-KD and NeST-Lite on the three pairs of Tables 1, 3 and 4, seeds 42/43/44,
# one run at a time.
#
#   bash scripts/run_main_tables.sh
#   METHODS="nest_lite" PAIRS="qwen3_0_6b_to_minilmv2_h384" SEEDS="42" bash scripts/run_main_tables.sh
#
# Each run writes outputs/<method>/<pair>/seed<seed>/ (metrics.jsonl, train.log, ...).
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."  # outputs/ is relative to the repo root
METHODS="${METHODS:-nest nest_lite}"
PAIRS="${PAIRS:-qwen3_0_6b_to_minilmv2_h384 bge_m3_to_minilmv2_h768 qwen3_4b_to_bert_base}"
SEEDS="${SEEDS:-42 43 44}"

for method in $METHODS; do
    case "$method" in
        nest) cap=0 ;;
        nest_lite) cap=512 ;;
        *) echo "Unknown method: $method (expected nest or nest_lite)" >&2; exit 2 ;;
    esac
    for pair in $PAIRS; do
        for seed in $SEEDS; do
            out="outputs/$method/$pair/seed$seed"
            mkdir -p "$out"
            POOL_CAP="$cap" SEED="$seed" SAVE_DIR="$out" \
                bash "$SCRIPT_DIR/train_nest.sh" "$pair" 2>&1 | tee "$out/train.log"
        done
    done
done
