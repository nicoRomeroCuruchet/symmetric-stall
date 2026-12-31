#!/usr/bin/env bash
# Copy the CM_MODEL=newsom artefacts into the manuscript under the names
# main.tex reads. Everything it overwrites is tracked in git; the Riley-only
# versions stay reachable through the tag pre-cm-ct.
# Usage: scripts/sync_cm_newsom_to_paper.sh [--check]   (--check copies nothing)
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
SRC="$REPO/results/7_cm_newsom"
DST="$REPO/stall-paper"
CHECK="${1:-}"

# <source under results/7_cm_newsom> <destination under stall-paper>
MAP=(
  "fig_riley_coeff_row.pdf                    img/riley_coeff_row.pdf"
  "fig_riley_coeff_row.png                    img/riley_coeff_row.png"
  "riley_symmetric_stall_heatmaps.png         img/riley_symmetric_stall_heatmaps.png"
  "fig_policy_q_slices.pdf                    img/policy_q_slices.pdf"
  "fig_policy_q_slices.png                    img/policy_q_slices.png"
  "fig_trajectories_procedures_tau085.pdf     img/fig_trajectories_procedures_tau085.pdf"
  "fig_robustness_matrix.png                  img/fig_robustness_matrix.png"
  "fig_pilot_axes.pdf                         img/fig_pilot_axes.pdf"
  "fig_pilot_axes.png                         img/fig_pilot_axes.png"
  "retrain-mass/fig_retrain_mass.pdf          img/fig_retrain_mass.pdf"
  "table_closed_loop_alpha.tex                tables/table_closed_loop_alpha.tex"
  "table_montecarlo_scripted.tex              tables/table_montecarlo_scripted.tex"
)

for line in "${MAP[@]}"; do
    read -r src dst <<< "$line"
    if [ ! -f "$SRC/$src" ]; then
        echo "MISSING  $src (not produced yet)"; continue
    fi
    # The retraining figure exists as soon as ONE case has been flown; the
    # manuscript wants the four-panel one.
    if [ "$src" = "retrain-mass/fig_retrain_mass.pdf" ]; then
        n=$(grep -c '"canonical": true' "$SRC/retrain-mass/retrain_mass_study.json" || true)
        if [ "$n" != "4" ]; then
            echo "PARTIAL  $src ($n of 4 cases flown, not copied)"; continue
        fi
    fi
    if cmp -s "$SRC/$src" "$DST/$dst"; then
        echo "same     $dst"; continue
    fi
    if [ "$CHECK" = "--check" ]; then
        echo "DIFFERS  $dst"
    else
        cp "$SRC/$src" "$DST/$dst"; echo "copied   $dst"
    fi
done
