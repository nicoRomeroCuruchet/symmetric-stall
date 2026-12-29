#!/usr/bin/env bash
# Solve the five policies of the paper under CM_MODEL=newsom, one after another.
# Restartable: finished policies are skipped, an interrupted one resumes from
# its checkpoint. Usage: scripts/train_cm_newsom.sh <expected-hostname>
set -euo pipefail
test "$(hostname)" = "$1" || { echo "wrong machine: $(hostname)"; exit 9; }
cd "$(dirname "$0")/.."
export PYTHONPATH=src XDG_CACHE_HOME="$PWD/cache" TMPDIR="$PWD/tmp" MPLBACKEND=Agg
export CUPY_CACHE_DIR="$PWD/cache/cupy" MPLCONFIGDIR="$PWD/cache/mpl"
PY=.venv/bin/python
STEM=data/policies/SymmetricStall_riley_56x81x80x41_thrust-riley_cm-newsom
mkdir -p logs

solve() {  # <filename suffix> <cli args...>
    local out="$STEM$1.npz"; shift
    echo "$(date '+%F %T') start $out"
    $PY -m symmetric_stall.cli --grid riley --thrust riley --cm-model newsom "$@" \
        >> "logs/$(basename "$out" .npz).log" 2>&1
    test -f "$out"
    # The paper flies the policy with its terminal cells filled.
    test -f "$out.raw" || $PY scripts/figures/fill_terminal_policy.py "$out"
    echo "$(date '+%F %T') done  $out"
}

solve ""
solve _mass090 --mass-factor 0.90
solve _mass110 --mass-factor 1.10
solve _cg--0.12192_0_0 --cg-aft -0.12192
solve _cg--0.12192_0_0_mass115 --cg-aft -0.12192 --mass-factor 1.15
echo "$(date '+%F %T') all done"
