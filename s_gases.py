# %%
# S-bearing gases in equilibrium with graphite, CO, the silicate melt and (Mg,Ca)S sulfide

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
import thermo

A_MGS = 1.0                                             # activity of MgS
GASES = ["S2", "S", "COS", "CS", "CS2", "SiS", "SO"]


def K_eq(reaction, T):
    """Equilibrium constant K (not log) of a reaction of thermo.py."""
    return 10 ** float(thermo.logK(reaction, T))


def s_gases(T, pCO, aMgO, aSiO2, aMgS=A_MGS):
    """Partial pressures (bar) of the S-bearing gases at T (K) and pCO (bar), and log fO2 and ΔIW."""
    logfO2 = float(thermo.logfO2_CCO(T, fCO=pCO))
    logfS2 = 2 * (np.log10(K_eq("MgS_O2", T)) + np.log10(aMgS) - np.log10(aMgO)) + logfO2
    fS2 = 10 ** logfS2
    h = 10 ** (logfS2 / 2)
    return {"log_fO2": logfO2, "dIW": float(thermo.dIW(logfO2, T)),
            "S2": fS2,
            "S": K_eq("S_f", T) * h,
            "COS": K_eq("COS_f", T) * pCO * h,
            "CS": K_eq("CS_f", T) * h,
            "CS2": K_eq("CS2_f", T) * fS2,
            "SiS": K_eq("SiS_f", T) * aSiO2 * h / pCO ** 2,
            "SO": K_eq("SO_f", T) * h * 10 ** (logfO2 / 2)}


def make_row(sample, T, pCO, a):
    """One output row: partial pressures, total S gas, and S gas relative to CO."""
    g = s_gases(T, pCO, a["a(MgO)_MgO_cr"], a["a(SiO2)_SiO2_l"])
    total = sum([g[k] for k in GASES])
    n_S = g["S2"] * 2 + g["CS2"] * 2 + sum([g[k] for k in ["S", "COS", "CS", "SiS", "SO"]])
    row = {"Sample": sample, "T(K)": T, "pCO_bar": pCO, "aMgO": a["a(MgO)_MgO_cr"], "aSiO2": a["a(SiO2)_SiO2_l"]}
    for k in GASES:
        row["p_" + k] = g[k]
    row["log_fO2"] = g["log_fO2"]
    row["dIW"] = g["dIW"]
    row["p_Sgas_total"] = total
    row["Sgas_over_CO"] = total / pCO
    row["S_atoms_over_CO"] = n_S / pCO
    return row


# %%
if __name__ == "__main__":
    act = pd.read_csv(folder + "results/activities/activities_table.csv")
    act = act[act["S_treatment"] == "S_free"]
    thr = pd.read_csv(folder + "results/thresholds/thresholds.csv")
    thr = thr[(thr["product"] == "SiC") & (thr["S_treatment"] == "S_free") & (thr["variant"] == "central")]

    # (1) at the SiC threshold
    rows = []
    for i in range(len(thr)):
        r = thr.iloc[i]
        a = act[(act["Sample"] == r["Sample"]) & (act["T(K)"] == r["T(K)"])]
        if a.empty or r["T(K)"] > 1823:
            continue
        rows.append(make_row(r["Sample"], float(r["T(K)"]), float(r["pCO_bar"]), a.iloc[0]))
    th = pd.DataFrame(rows)
    th.to_csv(folder + "results/thresholds/s_gases_threshold.csv", index=False)

    # (2) at 1773 K, pCO from 1e-4 to 10 bar
    rows = []
    a1773 = act[act["T(K)"] == 1773]
    for sample in sorted(a1773["Sample"].unique()):
        a = a1773[a1773["Sample"] == sample].iloc[0]
        for p in np.logspace(-4, 1, 51):
            rows.append(make_row(sample, 1773.0, float(p), a))
    pc = pd.DataFrame(rows)
    pc.to_csv(folder + "results/thresholds/s_gases_pCO.csv", index=False)

    print("At the SiC threshold (S-free), range over the terranes:")
    for T in sorted(th["T(K)"].unique()):
        q = th[th["T(K)"] == T]
        print(f"{T:.0f} K: pCO {q['pCO_bar'].min():.2e}-{q['pCO_bar'].max():.2e}  "
              f"pSiS {q['p_SiS'].min():.2e}-{q['p_SiS'].max():.2e}  "
              f"S gas/CO {q['Sgas_over_CO'].min():.2e}-{q['Sgas_over_CO'].max():.2e}")
    print("\n1773 K, largest S gas/CO over the terranes against pCO:")
    for p in sorted(pc["pCO_bar"].unique())[::10]:
        q = pc[pc["pCO_bar"] == p]
        print(f"pCO {p:.2e}: S gas/CO {q['Sgas_over_CO'].max():.2e}, pSiS {q['p_SiS'].max():.2e}, "
              f"pS {q['p_S'].max():.2e}, pCOS {q['p_COS'].max():.2e}")
    print("wrote results/thresholds/s_gases_threshold.csv and s_gases_pCO.csv")
