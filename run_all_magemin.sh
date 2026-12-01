#!/bin/bash
# =====================================================================================================
# run_all_magemin.sh — all MAGEMin runs of the paper (MAGEMin_C 2.4.5, Julia 1.13.1)
#
# Start from the VS Code terminal:
#     conda activate <environment with juliacall>
#     cd <this folder>
#     bash run_all_magemin.sh
#
# Phase 1 (one after the other, < 1 h): activity grid + N-LMg runs, activity table (pure Python)
# Phase 2 (4 runs in parallel, ~2 h):   isothermal paths (+ melt and crystal checks), cooling lavas (all, sis,
#                                       hotC, hotT), enthalpy grid, pressure check
# Phase 3 (6 runs in parallel, ~1 day): graphite supply, regolith inert / solid / assim at 400 and 1273 K
#                                       (all, then allT0, then allT0fill for inert)
# Logs: logs/<step>.log; progress summary: logs/progress.log. The run scripts save after every path/event and
# resume where they stopped: if the Mac sleeps or a run is stopped, start this script again.
# =====================================================================================================
cd "$(dirname "$0")"
mkdir -p logs
P=logs/progress.log

# the Python environment with juliacall must be active (juliacall chooses its Julia project from it)
if ! python -c "import importlib.util, sys; sys.exit(importlib.util.find_spec('juliacall') is None)"; then
    echo "Activate a Python environment with juliacall first (pip install juliacall)"
    exit 1
fi

log() { echo "$(date '+%d %b %H:%M')  $*" | tee -a $P; }

run() {                     # run <log name> <script> [arguments]: one step, its own log, stops the lane if it fails
    local name=$1; shift
    log "start  $name"
    if python "$@" > logs/$name.log 2>&1; then
        log "done   $name"
    else
        log "FAILED $name (see logs/$name.log)"
        return 1
    fi
}

if [[ -f "$CONDA_PREFIX/julia_env/Manifest.toml" ]]; then
    log "===== MAGEMin $(grep -A6 'deps.MAGEMin_C' $CONDA_PREFIX/julia_env/Manifest.toml | grep version)"
fi

# ---------- phase 1 ----------
run activity_grid run_activity_grid.py all && run activity_table build_activity_table.py || { log "phase 1 failed: stop"; exit 1; }

# ---------- phase 2 ----------
( run isothermal run_isothermal_open.py all && run melt_SiO2 check_melt_SiO2.py && run spinel check_spinel.py ) &
sleep 30
( run cooling_all run_cooling_lava_open.py all && run cooling_hotC run_cooling_lava_open.py hotC ) &
sleep 30
( run cooling_sis run_cooling_lava_open.py sis && run cooling_hotT run_cooling_lava_open.py hotT ) &
sleep 30
( run enthalpy check_enthalpy.py ; run pressure run_pressure_check.py all ) &
wait
log "===== phase 2 finished"

# ---------- phase 3 ----------
for TC in 400 1273; do
    ( run carbon_inert_$TC run_carbon_supply_open.py all $TC inert && \
      run carbon_inert_${TC}_T0s run_carbon_supply_open.py allT0 $TC inert && \
      run carbon_inert_${TC}_fill run_carbon_supply_open.py allT0fill $TC inert ) &
    sleep 30
    for MODE in solid assim; do
        ( run carbon_${MODE}_$TC run_carbon_supply_open.py all $TC $MODE && \
          run carbon_${MODE}_${TC}_T0s run_carbon_supply_open.py allT0 $TC $MODE ) &
        sleep 30
    done
done
# lava carrying its own graphite (Fig. 10): 1, 4 and 12 wt%, cases A and B
( for L in 1 4 12; do for C in A B; do for T in 1573 1623 1673 1723 1773 1823; do
    run mantle_${C}_${T}_${L} run_mantle_graphite.py $C $T $L
  done; done; done ) &
wait
log "===== all MAGEMin runs finished (check logs/progress.log for FAILED lines)"
