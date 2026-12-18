#!/usr/bin/env bash
# One NeST-Lite run: NeST-KD with the pool capped at 512 texts per update.
#
#   bash scripts/train_nest_lite.sh [PAIR] [extra main.py flags]
#
# Same pairs and environment overrides as scripts/train_nest.sh.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
POOL_CAP="${POOL_CAP:-512}" exec bash "$SCRIPT_DIR/train_nest.sh" "$@"
