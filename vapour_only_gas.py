# %%
# The gas formed if SiC does not form: all vapour-producing reactions together (Fig. S7)
# Input: results/activities/activities_table.csv, results/thresholds/thresholds.csv (depth of SiC formation)
# Output: results/thresholds/vapour_only_gas.csv (per terrane, S-free, and temperature: CO pressure, total
#   pressure, depth, mole fractions of CO, Na, K, Mg, SiO, Ca, Al, Al2O and AlO (no K and Al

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
import equations as eq

# activity column of the oxide of each vapour-producing reaction
ACTIVITY = {"Na": "a(Na2O)_Na2O_l", "K": "a(K2O)_K2O_cr", "Mg": "a(MgO)_MgO_cr", "Ca": "a(CaO)_CaO_cr",
            "Al": "a(Al2O3)_Al2O3_cr", "Al2O": "a(Al2O3)_Al2O3_cr",
            "AlO": "a(Al2O3)_Al2O3_cr", "SiO": "a(SiO2)_SiO2_l"}

# %%
if __name__ == "__main__":
    act = pd.read_csv(folder + "results/activities/activities_table.csv")
    act = act[act["S_treatment"] == "S_free"]
    thr = pd.read_csv(folder + "results/thresholds/thresholds.csv")
    sic = thr[(thr["S_treatment"] == "S_free") & (thr["product"] == "SiC")]

    rows = []
    for sample in sorted(act["Sample"].unique()):
        for T in sorted(act[act["Sample"] == sample]["T(K)"].unique()):
            r = act[(act["Sample"] == sample) & (act["T(K)"] == T)].iloc[0]
            a = {}
            for vapour in ACTIVITY:
                a[vapour] = float(r[ACTIVITY[vapour]])

            pCO, p = eq.pCO_vapour_only(T, a)                  # Eq. vaponly
            P = pCO + sum(p.values())                          # Eq. Pgas
            x = {}
            for vapour in ACTIVITY:
                x[vapour] = p.get(vapour, 0.0) / P
            depth_SiC = sic[(sic["Sample"] == sample) & (sic["T(K)"] == T)]["depth_m"]
            rows.append({"Sample": sample, "T(K)": T, "pCO_bar": pCO, "P_total_bar": P, "depth_m": eq.depth(P),
                         "x_CO": pCO / P, "x_Na": x["Na"], "x_K": x["K"], "x_Mg": x["Mg"], "x_SiO": x["SiO"],
                         "x_Ca": x["Ca"], "x_Al": x["Al"], "x_Al2O": x["Al2O"], "x_AlO": x["AlO"],
                         "depth_SiC_m": depth_SiC.iloc[0] if len(depth_SiC) else np.nan})
    out = pd.DataFrame(rows)
    out.to_csv(folder + "results/thresholds/vapour_only_gas.csv", index=False)

    for T in [1573.0, 1773.0, 1823.0]:
        print(f"\n{T:.0f} K:")
        e = out[out["T(K)"] == T]
        print(e[["Sample", "pCO_bar", "P_total_bar", "depth_m", "depth_SiC_m", "x_CO", "x_Na", "x_SiO", "x_Mg",
                 "x_K"]].round(3).to_string(index=False))
    print("\nwrote results/thresholds/vapour_only_gas.csv")
