# %%
# Effect of pressure on the melt (Supplementary Fig. S1): MAGEMin at 1-100 bar
# Usage:
#   python run_pressure_check.py test
#   python run_pressure_check.py all
# Output: results/pressure/pressure_check.csv (one row per minimisation)

import os
import sys
import time

import pandas as pd

if "__file__" in globals():
    folder = os.path.dirname(os.path.abspath(__file__))
else:
    folder = os.getcwd()
while not os.path.exists(os.path.join(folder, "thermo.py")) and folder != "/":
    folder = os.path.dirname(folder)
folder = folder + "/"
sys.path.append(folder)
import activities
import reduction_paths

T = 1773.0
P_BAR = [1.0, 3.0, 10.0, 30.0, 100.0]
N_GRID = [0.0, 1.0, 2.0, 3.0]
EXCLUDE = ["fper"]                  # ferropericlase excluded, as in the reduction paths
removed_phases = None


def minimise(wt, T_K, P_bar):
    """MAGEMin at P_bar and T_K for an oxide composition (wt%), ferropericlase excluded."""
    global removed_phases
    from juliacall import convert
    jl, data = activities.start_magemin()
    if removed_phases is None:
        removed_phases = jl.remove_phases(convert(jl.Vector[jl.String], EXCLUDE), "ig")
    comp = {}
    for ox in reduction_paths.OXIDES:
        if float(wt[ox]) > 1e-6:
            comp[ox] = float(wt[ox])
    total = sum(comp.values())
    X = [v / total * 100 for v in comp.values()]
    return jl.single_point_minimization(
        P_bar / 1e3, T_K - 273.15, data,
        X=convert(jl.Vector[jl.Float64], X),
        Xoxides=convert(jl.Vector[jl.String], list(comp)), sys_in="wt", rm_list=removed_phases)


def point(wt, T_K, P_bar):
    """Activities at (wt, T, P) ({"converged": False} if MAGEMin fails)."""
    try:
        return activities.activities_point(wt, T_K, P_bar, minimise(wt, T_K, P_bar))
    except Exception as e:
        return {"converged": False, "error": str(e)[:200]}


def main(mode="test"):
    paths = reduction_paths.build_paths(n_grid=N_GRID)
    paths = paths[paths["S_treatment"] == "S_free"]
    if mode == "test":
        paths = paths[(paths["Sample"] == "HAl") & (paths["n_SiO2_removed"] == 0)]
    rows = []
    t0 = time.time()
    for i in range(len(paths)):
        q = paths.iloc[i]
        for P in P_BAR:
            wt = q[reduction_paths.OXIDES].copy()
            r = point(wt, T, P)
            source = "MAGEMin"
            if not r.get("converged", False) and q["Sample"] == "N-LMg":
                w2 = wt.copy()
                w2["Na2O"] *= 0.65
                r = point(w2, T, P)
                source = "Na-scaled"
            row = {"Sample": q["Sample"], "n_SiO2_removed": q["n_SiO2_removed"], "T(K)": T, "P(bar)": P,
                   "melt_source": source}
            for k in r:
                if k not in ["T(K)", "P(bar)"]:
                    row[k] = r[k]
            rows.append(row)
        print(f"{q['Sample']:8s} n = {q['n_SiO2_removed']:.0f}: done ({time.time() - t0:.0f} s)")
    df = pd.DataFrame(rows)
    if mode == "test":
        file_name = folder + "results/pressure/pressure_test.csv"
    else:
        file_name = folder + "results/pressure/pressure_check.csv"
    df.to_csv(file_name, index=False)
    print(f"wrote {file_name} ({len(df)} runs, {int(df['converged'].sum())} converged)")


if __name__ == "__main__":
    mode = "test"
    if len(sys.argv) > 1:
        mode = sys.argv[1]
    main(mode)
