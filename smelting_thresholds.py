# %%
# Gas pressure thresholds of the smelting reactions and their depths (Fig. 2)
# Input: results/activities/activities_table.csv (melt activities), data/scenarios.json
# Output: results/thresholds/thresholds.csv

import os
import sys
import json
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
import sulfide_smelting   # S content, SCSS (for a_MgS, Eq. aMgS)

# %%
# Input data
scenarios = json.load(open(folder + "data/scenarios.json"))
rho = scenarios["physical"]["rho_crust_kg_m3"]   # density of the lava (kg/m3)
g = scenarios["physical"]["g_m_s2"]              # gravity on Mercury (m/s2)

# the three fO2 cases (ΔIW) of Mercury's interior, for FeO
fO2_cases = {}
for case in scenarios["fO2_cases"]:
    fO2_cases[case] = scenarios["fO2_cases"][case]["dIW"]

act = pd.read_csv(folder + "results/activities/activities_table.csv")

# activity column of each oxide (standard states as in Table 2)
ACTIVITY = {"SiO2": "a(SiO2)_SiO2_l", "Na2O": "a(Na2O)_Na2O_l", "K2O": "a(K2O)_K2O_cr", "MgO": "a(MgO)_MgO_cr",
            "CaO": "a(CaO)_CaO_cr", "Al2O3": "a(Al2O3)_Al2O3_cr"}


def activities_of(r):
    """Activity a_j of the oxide of each vapour-producing reaction, for one row of the activity table."""
    a = {}
    for vapour in eq.VAPOUR:
        oxide = eq.VAPOUR[vapour][1]
        a[vapour] = float(r[ACTIVITY[oxide]])
    return a


def a_MgS(sample, S_treatment, T, pCO, r):
    """Eq. aMgS: a_MgS = X_MgS min(1, [S]/[S]_SCSS) for the S-corrected compositions (None for the S-free ones)."""
    if S_treatment != "S_corrected" or sample not in sulfide_smelting.S_wt.index:
        return None
    comp = sulfide_smelting.composition_S_corrected(sample)
    n_MgS = comp["MgS_removed"] / sulfide_smelting.M_MGS
    n_CaS = comp["CaS_removed"] / sulfide_smelting.M_CAS
    X_MgS = n_MgS / (n_MgS + n_CaS)
    melt_fraction = float(r["melt_frac"])
    if not (np.isfinite(melt_fraction) and melt_fraction > 0):
        melt_fraction = 1.0
    S_melt = sulfide_smelting.S_wt[sample] / melt_fraction
    SCSS = sulfide_smelting.scss(comp, T, float(eq.logfO2_CCO(T, pCO)))
    return X_MgS * min(1.0, S_melt / SCSS)


def vapours_at(pCO, T, a, r):
    """Partial pressures of the vapours in equilibrium with the melt at pCO (Eq. Kj; Eq. pNa for pCO^SiC) and SiS."""
    p = {}
    for vapour in eq.VAPOUR:
        if np.isfinite(a[vapour]):
            p[vapour] = eq.p_vapour(vapour, T, a[vapour], pCO)
    aMgS = a_MgS(r["Sample"], r["S_treatment"], T, pCO, r)
    if aMgS is not None:
        p["SiS"] = pCO * eq.ratio_SiS(T, aMgS, a["SiO"], a["Mg"], pCO)
    return p


# %%
# 1-3.
rows = []
for i in range(len(act)):
    r = act.iloc[i]
    T = float(r["T(K)"])
    a = activities_of(r)
    base = {"Sample": r["Sample"], "S_treatment": r["S_treatment"], "T(K)": T, "NaK_Al": r["NaK_Al"]}

    # SiO2 -> SiC (Eq. thrSiC): only CO; the gas also holds the vapours at this pCO (Eq. XCO)
    pCO = eq.pCO_SiC(T, a["SiO"])
    X_CO = eq.X_CO_with_vapours(pCO, vapours_at(pCO, T, a, r))
    rows.append({**base, "product": "SiC", "variant": "central", "fO2_case": "all", "activity": a["SiO"],
                 "pCO_bar": pCO, "P_total_bar": eq.P_gas(pCO, X_CO)})

    # SiO2 -> Si (Eq. sSi, pure Si): only CO
    pCO = eq.pCO_Si(T, a["SiO"])
    rows.append({**base, "product": "Si", "variant": "central", "fO2_case": "all", "activity": a["SiO"],
                 "pCO_bar": pCO, "P_total_bar": eq.P_gas(pCO, 1.0)})

    # vapour-producing reactions (Eq. thrvap); gas of the reaction alone, X_CO = n/(m+n)
    for vapour in ["SiO", "Na", "K", "Mg", "Ca"]:
        variants = [["central", a[vapour]]]
        if vapour == "Na" and r["Sample"] == "N-LMg":      # range of Na2O activities of N-LMg (Eq. aNa)
            variants.append(["low", float(r["aNa2O_low"])])
            variants.append(["high", float(r["aNa2O_high"])])
        for variant, a_j in variants:
            if not np.isfinite(a_j):
                continue
            pCO = eq.pCO_vapour(vapour, T, a_j)
            rows.append({**base, "product": vapour, "variant": variant, "fO2_case": "all", "activity": a_j,
                         "pCO_bar": pCO, "P_total_bar": eq.P_gas(pCO, eq.X_CO_reaction(vapour))})

    # Al2O3: Al, Al2O and AlO together (product "Al"); each Al reaction alone for reference ("Al_only", ...)
    if np.isfinite(a["Al"]):
        pCO, p_Al = eq.pCO_Al(T, a["Al"])
        rows.append({**base, "product": "Al", "variant": "central", "fO2_case": "all", "activity": a["Al"],
                     "pCO_bar": pCO, "P_total_bar": pCO + sum(p_Al.values())})
        for vapour in eq.AL_GASES:
            pCO = eq.pCO_vapour(vapour, T, a["Al"])
            rows.append({**base, "product": vapour + "_only", "variant": "central", "fO2_case": "all",
                         "activity": a["Al"], "pCO_bar": pCO, "P_total_bar": eq.P_gas(pCO, eq.X_CO_reaction(vapour))})

    # FeO (Eq. thrFe), for each fO2 case: only CO; the gas also holds the vapours at this pCO (Eq. XCO)
    for case in fO2_cases:
        dIW = fO2_cases[case]
        pCO = eq.pCO_Fe(T, dIW)
        X_CO = eq.X_CO_with_vapours(pCO, vapours_at(pCO, T, a, r))
        rows.append({**base, "product": "Fe", "variant": "central", "fO2_case": case, "activity": 10 ** (dIW / 2),
                     "pCO_bar": pCO, "P_total_bar": eq.P_gas(pCO, X_CO)})

res = pd.DataFrame(rows)
res["log_pCO"] = np.log10(res["pCO_bar"])
# ΔIW of the graphite-CO buffer at each threshold (Eq. CCO2)
res["dIW_CCO"] = eq.logfO2_CCO(res["T(K)"], res["pCO_bar"]) - eq.logfO2_IW(res["T(K)"])
# depth (Eq. bubble, large bubbles): pure CO, and the total gas (Fig. 2b)
res["depth_pCO_m"] = eq.depth(res["pCO_bar"], rho, g)
res["depth_m"] = eq.depth(res["P_total_bar"], rho, g)

columns = ["Sample", "S_treatment", "T(K)", "NaK_Al", "product", "variant", "fO2_case", "activity", "pCO_bar",
           "log_pCO", "dIW_CCO", "P_total_bar", "depth_pCO_m", "depth_m"]
res = res[columns]
res.to_csv(folder + "results/thresholds/thresholds.csv", index=False)
print("wrote results/thresholds/thresholds.csv,", len(res), "rows")

# %%
# Summaries (numbers quoted in the text)
pd.set_option("display.width", 250)
order = ["Fe", "SiC", "Si", "Na", "SiO", "K", "Mg", "Ca", "Al", "Al_only", "Al2O_only", "AlO_only"]

# S-free, central activities; Fe at IW-6.0
c = res[(res["variant"] == "central") & (res["S_treatment"] == "S_free")]
c = c[(c["fO2_case"] == "all") | (c["fO2_case"] == "IW-6.0")]

print("\npCO thresholds (bar), S-free, range over the 7 terranes (Fe at IW-6.0):")
for T in sorted(c["T(K)"].unique()):
    line = f"T = {T:.0f} K:"
    for product in order:
        p = c[(c["T(K)"] == T) & (c["product"] == product)]["pCO_bar"]
        line = line + f"  {product} {p.min():.2g}-{p.max():.2g}"
    print(line)

print("\nAt 1773 K, S-free: pCO (bar), depth (m) and ΔIW of C-CO, range over the terranes")
k = c[c["T(K)"] == 1773]
for product in order:
    q = k[k["product"] == product]
    print(f"{product:4s} pCO {q['pCO_bar'].min():.3g}-{q['pCO_bar'].max():.3g}   "
          f"depth {q['depth_m'].min():.3g}-{q['depth_m'].max():.3g} m   "
          f"ΔIW {q['dIW_CCO'].min():.3g} to {q['dIW_CCO'].max():.3g}")

print("\nP_gas / pCO at the SiC threshold (1/X_CO), S-free:")
q = res[(res["product"] == "SiC") & (res["S_treatment"] == "S_free")]
for sample in sorted(q["Sample"].unique()):
    qs = q[q["Sample"] == sample]
    print(f"{sample:8s}", " ".join(f"{x:.3f}" for x in qs["P_total_bar"] / qs["pCO_bar"]))
