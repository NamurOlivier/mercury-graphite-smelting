# %%
# End points of the open-system isothermal paths, with SiC counted as solid
# Input: results/isothermal/open_runs.csv (run_isothermal_open.py)
# Output: results/isothermal/open_limits.csv

import os
import sys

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
import sulfide_smelting

M = {"SiO2": 60.0843, "Na2O": 61.9789, "K2O": 94.196, "MgO": 40.3044, "SiC": 40.0962}   # g/mol
MELT_MIN = 0.5            # the reduction stops at 50 wt% melt


def load_paths():
    """Open-system isothermal paths with SiS added, and the masses and melt fraction counting SiC as solid."""
    d = pd.read_csv(folder + "results/isothermal/open_runs.csv")
    d = d.sort_values(["Sample", "S_treatment", "T(K)", "step"])
    d = sulfide_smelting.add_sis(d, "iso")
    d["m_sil"] = 1 - ((d["n_SiC"] + d["SiO_lost"] + d["SiS_lost"]) * M["SiO2"] + d["Na2O_lost"] * M["Na2O"]
                      + d["K2O_lost"] * M["K2O"] + (d["MgO_lost"] - d["SiS_lost"]) * M["MgO"]) / 1000
    d["m_SiC"] = d["n_SiC"] * M["SiC"] / 1000
    d["phi_tot"] = d["melt_frac"] * d["m_sil"] / (d["m_sil"] + d["m_SiC"])
    d["SiC_wt_pct"] = 100 * d["m_SiC"] / (d["m_sil"] + d["m_SiC"])
    return d


def cut(p, col="phi_tot", lim=MELT_MIN):
    """Rows of one path up to where `col` first falls below `lim`, plus an interpolated end row."""
    p = p.reset_index(drop=True)
    v = p[col].values

    i = None
    for k in range(len(v)):
        stays_below = True
        for x in v[k + 1:k + 4]:
            if not x < lim:
                stays_below = False
        if v[k] < lim and stays_below:
            i = k
            break
    if i is None:
        return p, False
    if i == 0:
        return p.iloc[:1], True

    # end row interpolated between steps i-1 and i
    a = p.iloc[i - 1]
    b = p.iloc[i]
    f = (a[col] - lim) / (a[col] - b[col])
    end = a.copy()
    for c in p.columns:
        if pd.api.types.is_numeric_dtype(p[c]):
            end[c] = a[c] + f * (b[c] - a[c])
    out = pd.concat([p.iloc[:i], end.to_frame().T], ignore_index=True)
    for c in p.columns:
        if pd.api.types.is_numeric_dtype(p[c]):
            out[c] = pd.to_numeric(out[c])
    return out, True


def limits(d=None):
    """End point of every path (one row per terrane, S treatment and T)."""
    if d is None:
        d = load_paths()
    rows = []
    for (sample, S_treatment, T), p in d.groupby(["Sample", "S_treatment", "T(K)"]):
        q, reached = cut(p)
        e = q.iloc[-1]
        if reached:
            stopped_by = "melt < 50 % (SiC solid)"
        else:
            stopped_by = p["stopped_by"].iloc[0]
        rows.append({"Sample": sample, "S_treatment": S_treatment, "T(K)": T, "stopped_by": stopped_by,
                     "n_SiC": e["n_SiC"], "O_Si_start": p["O_Si_bulk"].iloc[0],
                     "O_Si_end": e["O_Si_bulk"], "O_Si_end_noSiS": e["O_Si_bulk_noSiS"],
                     "S_left_frac": e["S_left_frac"], "Na_lost_frac": e["Na_lost_frac"],
                     "SiC_wt_pct": e["SiC_wt_pct"], "phi_silicate": e["melt_frac"], "phi_tot": e["phi_tot"],
                     "SiO2_silicate_wt": e["bulk_SiO2"],
                     "O_Si_end_silicate_only_criterion": p["O_Si_bulk"].iloc[-1]})
    return pd.DataFrame(rows)


# %%
if __name__ == "__main__":
    r = limits()
    r.to_csv(folder + "results/isothermal/open_limits.csv", index=False)
    print("wrote results/isothermal/open_limits.csv")
    for S_treatment in ["S_free", "S_corrected"]:
        x = r[r["S_treatment"] == S_treatment]
        print("\n" + S_treatment + ": O/Si at the end of the paths, and fraction of Na lost (T = 1573-1923 K)")
        for sample in sorted(x["Sample"].unique()):
            q = x[x["Sample"] == sample].sort_values("T(K)")
            print(f"{sample:8s} O/Si", " ".join(f"{v:.2f}" for v in q["O_Si_end"]),
                  "  Na lost", " ".join(f"{v:.2f}" for v in q["Na_lost_frac"]))
    print("\nwhy the paths stopped:")
    print(r["stopped_by"].value_counts())
    dif = r["O_Si_end"] - r["O_Si_end_silicate_only_criterion"]
    print(f"\nO/Si end (SiC solid) - O/Si end (silicate only): {dif.min():.3f} to {dif.max():.3f}")
