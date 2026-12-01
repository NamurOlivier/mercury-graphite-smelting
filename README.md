# On the limited extent of graphite-driven smelting at Mercury's surface: code and data

Code and input data to reproduce the calculations and figures of

> Namur, O., Charlier, B., & Zhang, Y. On the limited extent of graphite-driven smelting at Mercury's surface.
> Submitted to *Journal of Geophysical Research: Planets*.

The model calculates the reduction of Mercury's lavas by graphite (smelting, SiO2 + 3C = SiC + 2CO), the gas it
releases, the heat it consumes and the resulting O/Si of the surface, using MAGEMin for the melt and JANAF data for
the reactions.

## Installation
- Python 3 with numpy, pandas, scipy and matplotlib (`pip install -r requirements.txt`).
- The scripts marked [M] below also need Julia and MAGEMin_C, called through juliacall (`pip install juliacall`).
  The paper used MAGEMin_C 2.4.5 with Julia 1.13.1; `activities.py` installs MAGEMin_C 2.4.5 on first use and
  warns if another version is already installed. All other scripts are pure Python and run in seconds.
- If juliacall fails to start Julia (for example `could not load library .../sys.dylib` with juliaup), point it to
  the Julia installation and the Julia project of the environment: `export PYTHON_JULIACALL_BINDIR=<julia>/bin`
  and `export PYTHON_JULIACALL_PROJECT=<environment>/julia_env`.

This folder holds only the scripts and input data. Running the steps below (in this order) writes all outputs to
`results/` and the figures to `figures/`; with a copy of the stored `results/` folder, every figure can be redrawn
without MAGEMin. `run_all_magemin.sh` runs all MAGEMin steps (activate the Python environment with juliacall first).
Scripts can be run from the terminal (`python script.py [mode]`) or cell by cell in VS Code or Jupyter (`# %%`
cells). Each script finds the project folder by itself.

## Shared modules
| File | Content |
|---|---|
| `thermo.py` | JANAF thermodynamic data (`data/janaf.csv`), reactions, equilibrium constants, buffers, smelting thresholds |
| `equations.py` | the equations of the Methods, one function each, cited by their label in the manuscript; used by all calculation scripts |
| `activities.py` | [M] starts MAGEMin; oxide activities on JANAF standard states from a MAGEMin output |
| `sulfide_smelting.py` | sulfide smelting (SiS gas) along the open-system paths; S content and sulfide saturation |
| `reduction_paths.py` | composition of the melt after removing SiO2 as SiC (no MAGEMin) |
| `isothermal_open_limits.py` | end points of the isothermal paths (50 wt% melt, SiC counted as solid) |
| `iw_hirschmann.py` | iron-wüstite buffer, Hirschmann-type model (Fig. S2) |
| `thermal_flow_1d.py` | one-dimensional cooling of a lava flow (Figs. 11, S14) |
| `heat_fix.py` | enthalpy of beta-SiC (JANAF C-101), for the heat released by the SiC as it cools in the cooling-lava and graphite-supply runs |

## Run order
Each step needs only the outputs of the steps above it.

| Step | Script | Writes (in `results/` unless stated) |
|---|---|---|
| 1 | `data/build_compositions.py` | `data/compositions.csv`, `data/terranes_FeO_free.csv` (Table 1) |
| 2 | [M] `run_activity_grid.py grid`, `run_activity_grid.py nlmg` | `activities/magemin_grid_IW-6.0.csv`, `magemin_nlmg_runs.csv`, `nlmg_extrapolated.csv` |
| 3 | `build_activity_table.py` | `activities/activities_table.csv` |
| 4 | `smelting_thresholds.py` | `thresholds/thresholds.csv` |
| 5 | `s_gases.py`, `vapour_only_gas.py` | `thresholds/s_gases_*.csv`, `thresholds/vapour_only_gas.csv` |
| 6 | `reduction_paths.py` | `isothermal/reduction_paths.csv` |
| 7 | [M] `run_isothermal_open.py all`; `isothermal_open_limits.py`; `al_ca_check.py` | `isothermal/open_runs.csv`, `open_limits.csv`; `thresholds/al_ca_check.csv`, `.md` and `carbide_fO2_gap.csv` (Al and Ca vapours and carbides) |
| 8 | [M] `check_melt_SiO2.py`, `check_spinel.py` | `isothermal/melt_composition.csv`, `crystal_composition.csv` |
| 9 | [M] `check_enthalpy.py` | `cooling_lava/enthalpy_grid.csv`, `enthalpy_check.csv` |
| 10 | [M] `run_cooling_lava_open.py all`, `sis`, `hotC`, `hotT` | `cooling_lava/open_events.csv`, `_SiS`, `_TC1273`, `_TClava` |
| 11 | `sis_estimate.py`; `depth_cooling_open.py` | `cooling_lava/sis_estimate.csv`; `depth/open_window.csv`, `open_profiles.csv` |
| 12 | [M] `run_carbon_supply_open.py all 400`, `all 1273`, `allT0 400`, `allT0 1273`, `allT0fill 400`, `allT0fill 1273` (third argument `inert` (default), `solid` or `assim`; 1, 4 and 12 wt% graphite, 12 wt% with a shorter f_R grid for `solid` and `assim`) | `carbon_supply/open_TR{400,1273}[_regsolid,_assim][_T0s].csv` |
| 12b | [M] `run_mantle_graphite.py <A or B> <T0> <load>` for case A and B, T0 = 1573-1823 K, load = 1, 4, 12 wt% (lava carrying its own graphite; reuses `run_carbon_supply_open.run_event` with pure graphite at the lava temperature) | `mantle_graphite/magemin_<case>_<T0>_<load>.csv` |
| 12c | `mantle_graphite_scenario.py` | `mantle_graphite/*.csv` (graphite load at which each lava becomes heat-limited, O/Si decrease per wt% of graphite, depth profiles) |
| 13 | [M] `run_pressure_check.py all` | `pressure/pressure_check.csv` |
| 14 | `thermal_flow_1d.py` | `thermal/flow_cooling.csv` |

The `run_` scripts have a `test` mode (a few minutes) and save after every path or event; rerunning resumes where
an interrupted run stopped. To redo a run from the start, delete its output file first. Full MAGEMin runs take
from minutes (activity grid) to several hours (cooling lavas, graphite supply).

## Figures
| Figure | Script |
|---|---|
| 1 | `figures/fig1_redox_buffers.py` |
| 2 | `figures/fig2_thresholds.py` |
| 3 | `figures/fig3_gas_vapours.py` |
| 4 | `figures/fig4_reduction_limits.py` |
| 5 | `figures/fig5_depth_reduction.py` (also writes `depth/open_depths_vs_T.csv`) |
| 6 | `figures/fig6_heat.py` |
| 7 | `figures/fig7_sulfur.py` |
| 8 | `figures/fig8_window.py` |
| 9 | `figures/fig9_carbon.py inert w12` (1, 4 and 12 wt% graphite; also writes `carbon_supply/fig9_*_inert_w12.csv`; without `w12`: 1 and 4 wt% only) |
| 10 | `figures/fig10_mantle_graphite.py` (lava carrying its own graphite) |
| 11 | `figures/fig11_thermal.py` |
| S1 | `figures/figS_pressure.py` |
| S2 | `figures/figS_iw_buffers.py` |
| S3 | `figures/figS_s_gases.py` |
| S4 | `figures/figS_enthalpy.py` |
| S5 | `figures/figS_activities.py` |
| S6 | `figures/fig3_gas_vapours.py molfrac` |
| S7 | `figures/figS_vapour_only.py` |
| S8 | `figures/figS_gas_paths.py` |
| S9 | `figures/fig4_reduction_limits.py S_corrected` |
| S10 | `figures/fig4_reduction_limits.py S_corrected SiS` |
| S11 | `figures/fig6_heat.py S_corrected` |
| S12 | `figures/fig9_carbon.py solid w12` |
| S13 | `figures/fig9_carbon.py assim w12` |
| S14 | `figures/figS_thermal_sens.py` |

## Data
- `data/terranes.csv`: compositions of Mercury's geochemical terranes (Peplowski & Stockstill-Cahill 2019).
- `data/janaf.csv`: NIST-JANAF thermochemical tables (Chase 1998), ΔfH° and ΔfG° at 1000-3000 K. The enthalpy
  of beta-SiC (table C-101), used for the heat released by SiC as it cools, is in `heat_fix.py`.
- `data/scenarios.json`: physical constants and model settings.

## Reproducibility
All pure-Python steps and figures are reproduced exactly from the files in `results/`. The MAGEMin steps give
identical results with MAGEMin_C 2.4.5 and Julia 1.13.1; with other versions, small differences are possible.
Since Python 3.12, the built-in `sum()` adds floating-point numbers more precisely than a loop; results can differ
in the last digits (≤ 1e-12, relative) between Python versions.

## License
MIT (see `LICENSE`).
