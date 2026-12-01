# %%
# Melt activities of the unreduced terrane compositions (MAGEMin_C)
# Usage:
#   python run_activity_grid.py grid
#   python run_activity_grid.py nlmg
#   python run_activity_grid.py all

import os
import sys
import time

import numpy as np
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

OXIDES = ["SiO2", "Al2O3", "CaO", "MgO", "FeO", "K2O", "Na2O"]
T_GRID = np.arange(1573.0, 1924.0, 50.0)
P_BAR = 1.0
out_folder = folder + "results/activities/"


def minimise(wt, T_K):
    """One MAGEMin point ("ig" database) for an oxide composition (wt%) at P_BAR and T_K."""
    from juliacall import convert
    jl, data = activities.start_magemin()
    comp = {}
    for ox in OXIDES:
        if float(wt[ox]) > 0:
            comp[ox] = float(wt[ox])
    total = sum(comp.values())
    X = [v / total * 100 for v in comp.values()]
    return jl.single_point_minimization(
        P_BAR / 1e3, T_K - 273.15, data,
        X=convert(jl.Vector[jl.Float64], X),
        Xoxides=convert(jl.Vector[jl.String], list(comp)),
        sys_in="wt",
    )


def run_one(meta, wt, T_K):
    """One minimisation: the activities with the labels in meta (or the error message if MAGEMin fails)."""
    try:
        out = minimise(wt, T_K)
        row = dict(meta)
        row.update(activities.activities_point(wt, T_K, P_BAR, out))
        return row
    except Exception as e:
        row = dict(meta)
        row["T(K)"] = T_K
        row["error"] = str(e)[:200]
        return row


def converged_runs(df, label):
    """Print the errors and return the converged runs (empty table if none converged)."""
    if "error" in df:
        errors = df[df["error"].notna()]
        if len(errors):
            print(f"[{label}] {len(errors)} of {len(df)} runs raised an error. First messages:")
            for message in errors["error"].drop_duplicates().head(3):
                print("   ", message)
    if "converged" not in df:
        print(f"[{label}] no run converged.")
        return df.iloc[0:0]
    return df[df["converged"].fillna(False).astype(bool)]


# %%
# All terranes at IW-6.0
def grid(fO2_case="IW-6.0"):
    comps = pd.read_csv(folder + "data/compositions.csv")
    comps = comps[comps["fO2_case"] == fO2_case]
    rows = []
    t0 = time.time()
    for i in range(len(comps)):
        comp = comps.iloc[i]
        for T in T_GRID:
            meta = {"Sample": comp["Sample"], "S_treatment": comp["S_treatment"], "fO2_case": fO2_case,
                    "variant": "base"}
            rows.append(run_one(meta, comp, T))
    df = pd.DataFrame(rows)
    df.to_csv(out_folder + f"magemin_grid_{fO2_case}.csv", index=False)
    g = converged_runs(df, "grid")
    print(f"{len(df)} runs in {time.time() - t0:.0f} s; converged {len(g)}; failed {len(df) - len(g)}")
    if len(g):
        print("dlog_aSiO2_check range:", g["dlog_aSiO2_check"].min().round(3), "to", g["dlog_aSiO2_check"].max().round(3))
        print("dlog_aMgO_check  range:", g["dlog_aMgO_check"].min().round(3), "to", g["dlog_aMgO_check"].max().round(3))
    return df


# %%
# N-LMg: Na2O scaled down until MAGEMin converges
def nlmg(sample="N-LMg", fractions=np.round(np.arange(0.50, 0.96, 0.05), 2), fO2_case="IW-6.0"):
    """Activities for a composition MAGEMin cannot handle, by extrapolation in Na2O: Na2O is scaled by each
    fraction f (other oxides unchanged, renormalised), every converged run is kept, and log10 a is fitted
    linearly against log10 f for each S treatment and temperature, then extrapolated to f = 1."""
    comps = pd.read_csv(folder + "data/compositions.csv")
    comps = comps[(comps["Sample"] == sample) & (comps["fO2_case"] == fO2_case)]
    rows = []
    for i in range(len(comps)):
        comp = comps.iloc[i]
        for f in fractions:
            wt = comp.copy()
            wt["Na2O"] = float(comp["Na2O"]) * f
            for T in T_GRID:
                meta = {"Sample": sample, "S_treatment": comp["S_treatment"], "Na2O_fraction": f}
                rows.append(run_one(meta, wt, T))
    runs = pd.DataFrame(rows)
    runs.to_csv(out_folder + "magemin_nlmg_runs.csv", index=False)
    ok = converged_runs(runs, "nlmg")

    columns = ["a(SiO2)_SiO2_l", "a(Na2O)_Na2O_l", "a(MgO)_MgO_cr", "a(K2O)_K2O_cr"]
    extrapolated = []
    for (S_treatment, T), g in ok.groupby(["S_treatment", "T(K)"]):
        r = {"Sample": sample, "S_treatment": S_treatment, "T(K)": T, "n_converged": len(g),
             "f_max_converged": g["Na2O_fraction"].max()}
        if len(g) >= 3:
            x = np.log10(g["Na2O_fraction"].values)
            for column in columns:
                y = np.log10(g[column].values)
                if np.all(np.isfinite(y)):
                    p = np.polyfit(x, y, 1)
                    r[column] = 10 ** p[1]
                    r[column.replace("a(", "slope(")] = p[0]
                    r[column.replace("a(", "rms_log(")] = float(np.sqrt(np.mean((y - np.polyval(p, x)) ** 2)))
        extrapolated.append(r)
    extrapolated = pd.DataFrame(extrapolated)
    if len(extrapolated):
        extrapolated["T(K)"] = extrapolated["T(K)"].astype(int)
    extrapolated.to_csv(out_folder + "nlmg_extrapolated.csv", index=False)
    show = []
    for k in ["S_treatment", "T(K)", "n_converged", "f_max_converged", "a(Na2O)_Na2O_l", "slope(Na2O)_Na2O_l",
              "rms_log(Na2O)_Na2O_l", "a(SiO2)_SiO2_l"]:
        if k in extrapolated:
            show.append(k)
    with pd.option_context("display.float_format", "{:.3g}".format, "display.width", 200):
        print(extrapolated[show].to_string(index=False))
    return extrapolated


if __name__ == "__main__":
    mode = "all"
    if len(sys.argv) > 1:
        mode = sys.argv[1]
    if mode in ["grid", "all"]:
        grid()
    if mode in ["nlmg", "all"]:
        nlmg()
