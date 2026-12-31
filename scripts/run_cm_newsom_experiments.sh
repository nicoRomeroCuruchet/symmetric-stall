#!/usr/bin/env bash
# Re-fly every Case II experiment of the paper under CM_MODEL=newsom.
# Usage: scripts/run_cm_newsom_experiments.sh nominal | retrain
#   nominal  everything that needs only the nominal policy (about 1 h 45 on
#            16 threads; the entry-plane maps are most of it)
#   retrain  the retraining study; needs the five policies
# Then: python scripts/paper1/paper_numbers.py results/7_cm_newsom
#       scripts/sync_cm_newsom_to_paper.sh
# Runs from an empty directory on purpose: several scripts copy their output
# into ./stall-paper when it exists, and this must not touch the manuscript.
set -uo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$REPO/results/7_cm_newsom"
STEM="$REPO/data/policies/SymmetricStall_riley_56x81x80x41_thrust-riley_cm-newsom"
LOG="$OUT/logs"
mkdir -p "$LOG"
cd "$(mktemp -d)"
export PYTHONPATH="$REPO/src" MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export THRUST_MODEL=riley ENGINE_TAU_S=0.85 CM_MODEL=newsom
export STALL_POLICY="$STEM.npz" STALL_OUT="$OUT"
PY="$REPO/.venv/bin/python"
P1="$REPO/scripts/paper1"

step() {  # <log name> <command...>
    local name="$1"; shift
    echo "$(date '+%T') start $name"
    if "$@" > "$LOG/$name.log" 2>&1; then echo "$(date '+%T') done  $name"
    else echo "$(date '+%T') FAILED $name (see $LOG/$name.log)"; fi
}
suite() { "$PY" "$P1/run.py" --engine-tau 0.85 --policy "$STALL_POLICY" --out "$OUT" "$@"; }

case "${1:-}" in
nominal)
    (   # process pools, one after another
        step robustness suite robustness
        step montecarlo_scripted "$PY" "$P1/paper_montecarlo_scripted.py"
        step ic_maps suite ic_heatmap caa_ramp ic_figs switch_heatmap
    ) &
    (   # single process
        step procedures suite procedures held_pull procedure_figs caa_vs_faa
        step pilot_axes "$PY" "$P1/paper_fig_pilot_axes.py"
    ) &
    (
        step trajectories suite maneuvers trajectories
        step time_domain_audit "$PY" "$P1/audit_time_domain.py"
        step closed_loop_alpha "$PY" "$P1/paper_closed_loop_alpha_stats.py"
        step rob_steady suite rob_steady rob_feasible
        step cg_reach suite cg_reach
        # The same policy on an instantaneous engine.
        step ideal_engine "$PY" "$P1/run.py" --engine-tau 0 \
            --policy "$STALL_POLICY" --out "$OUT/ideal_engine" maneuvers
        # Figures read from the model and from the policy array, no rollouts.
        step riley_coeff_row "$PY" "$P1/paper_fig_riley_coeff_row.py"
        step policy_heatmaps "$PY" "$P1/paper_fig_policy_heatmaps.py"
        step policy_q_slices "$PY" "$P1/paper_fig_policy_q_slices.py"
        step elevator_lag "$PY" "$REPO/scripts/figures/barrido_elevator_lag.py"
    ) &
    (   # about half an hour: the greedy argmax runs the plant 451 times a step
        step text_checks "$PY" "$P1/paper_text_checks.py"
    ) &
    wait ;;
retrain)
    for s in "" _mass090 _mass110 _cg--0.12192_0_0 _cg--0.12192_0_0_mass115; do
        test -f "$STEM$s.npz" || { echo "missing $STEM$s.npz"; exit 1; }
    done
    step retrain_mass "$PY" "$P1/retrain_mass_study.py" ;;
*) echo "usage: $0 nominal|retrain"; exit 2 ;;
esac
echo "$(date '+%T') all finished"
