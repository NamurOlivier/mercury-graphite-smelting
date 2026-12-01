# %%
# Model compositions from the raw terrane table
# Input: data/terranes.csv (Peplowski & Stockstill-Cahill 2019, Table 2: element ratios and oxides; S with -O=S)
# Output: data/terranes_FeO_free.csv  FeO-free, S-free reference compositions (wt%, sum 100) + S and Fe on that
#   basis (Table 1) data/compositions.csv       one row per terrane x S treatment x fO2 case (wt%, sum 100)

import os
import numpy as np
import pandas as pd
from scipy.optimize import brentq

if "__file__" in globals():
    folder = os.path.dirname(os.path.abspath(__file__))
else:
    folder = os.getcwd()
while not os.path.exists(os.path.join(folder, "thermo.py")) and folder != "/":
    folder = os.path.dirname(folder)
folder = folder + "/"

M = {"SiO2": 60.0843, "Al2O3": 101.9613, "FeO": 71.844, "MgO": 40.3044, "CaO": 56.0774,
     "Na2O": 61.9789, "K2O": 94.196}                                   # molar masses of the oxides (g/mol)
M_S, M_Fe, M_Mg, M_Ca, M_O, M_Si = 32.065, 55.845, 24.305, 40.078, 15.999, 28.0855
OXIDES = list(M)
N_O = {"SiO2": 2, "Al2O3": 3, "FeO": 1, "MgO": 1, "CaO": 1, "Na2O": 1, "K2O": 1}   # O atoms per oxide
SIL = [o for o in OXIDES if o != "FeO"]                                # oxides without FeO

K_MGCA = 1.97         # (Mg/Ca)_sulfide / (Mg/Ca)_silicate
GAMMA_FEO = 1.5       # O'Neill & Eggins 2002; Namur et al. 2026
A_FE = 0.65           # Fe-Si metal (~10 wt% Si) of reduced experiments (Namur et al. 2016a, b)
FO2_CASES = {"IW-5.4": -5.4, "IW-6.0": -6.0, "IW-6.5": -6.5}


# %%
# Functions
def sulfide_split(wt, S_wt, K=K_MGCA):
    """Moles of MgS and CaS (per 100 g) that take up all the S, with the Mg-Ca exchange coefficient K:
    (Mg/Ca)_sulfide = K (Mg/Ca)_silicate"""
    nS = S_wt / M_S
    n_Mg = wt["MgO"] / M["MgO"]
    n_Ca = wt["CaO"] / M["CaO"]
    if nS > n_Mg + n_Ca:
        raise ValueError("not enough Mg + Ca to bind all S")

    def f(n_CaS):
        n_MgS = nS - n_CaS
        return n_MgS / n_CaS - K * (n_Mg - n_MgS) / (n_Ca - n_CaS)

    lo = 1e-12
    hi = min(nS, n_Ca) * (1 - 1e-9)
    if f(lo) * f(hi) < 0:
        n_CaS = brentq(f, lo, hi)
    else:
        n_CaS = hi
    return nS - n_CaS, n_CaS


def renorm(w):
    """Renormalise a composition to 100 wt%."""
    w = pd.Series(w, dtype=float)
    return w / w.sum() * 100


def set_FeO(wt, dIW, gamma=GAMMA_FEO, aFe=A_FE):
    """Composition with FeO set by ΔIW (Eq. 11), renormalised."""
    x_target = 10 ** (dIW / 2) * aFe / gamma
    other = wt.drop("FeO")
    n_other = sum([other[o] / M[o] for o in other.index])
    n_FeO = x_target * n_other / (1 - x_target)
    FeO_wt = n_FeO * M["FeO"]
    return renorm(pd.concat([other, pd.Series({"FeO": FeO_wt})]))[OXIDES]


def O_over_Si(wt):
    """Stoichiometric O/Si (by weight) of an oxide composition."""
    nO = sum([wt[o] / M[o] * N_O[o] for o in OXIDES])
    nSi = wt["SiO2"] / M["SiO2"]
    return nO * M_O / (nSi * M_Si)


def FeO_free(r):
    """FeO-free, S-free oxides (sum 100) and S and Fe (g per 100 g of that silicate)."""
    sil = r[SIL].astype(float)
    k = 100.0 / sil.sum()
    base = sil * k
    base["FeO"] = 0.0
    return base[OXIDES], float(r["S"]) * k, float(r["FeO"]) / M["FeO"] * M_Fe * k


def check_ratios(raw):
    """Recompute the FeO-free oxides from the element ratios of Table 2 (K absolute, ppm): largest difference."""
    A = {"SiO2": 28.0855, "Al2O3": 26.9815, "MgO": 24.305, "CaO": 40.078, "Na2O": 22.9898, "K2O": 39.0983}
    n_cat = {"SiO2": 1, "Al2O3": 2, "MgO": 1, "CaO": 1, "Na2O": 2, "K2O": 2}
    worst = 0.0
    for name in raw.index:
        r = raw.loc[name]
        Si = r["SiO2"] / M["SiO2"] * M_Si                      # only to turn K (ppm) into K/Si
        ratio = {"SiO2": 1, "Al2O3": r["AlSi"], "MgO": r["MgSi"], "CaO": r["CaSi"], "Na2O": r["NaSi"],
                 "K2O": r["K_ppm"] / 1e4 / Si}
        w = {}
        for o in SIL:
            w[o] = ratio[o] * M[o] / (n_cat[o] * A[o])
        w = renorm(w)
        worst = max(worst, float((w - FeO_free(r)[0][SIL]).abs().max()))
    return worst


def check_mccubbin_split():
    """McCubbin et al."""
    wt = pd.Series({"MgO": 34.94, "CaO": 10.13})
    n_MgS, n_CaS = sulfide_split(wt, 3.86)
    ref = (4.97 / (M_Mg + M_S)) / (0.71 / (M_Ca + M_S))
    return n_MgS / n_CaS, ref


# %%
# Build the compositions
if __name__ == "__main__":
    raw = pd.read_csv(folder + "data/terranes.csv").set_index("Sample")

    mine, ref = check_mccubbin_split()
    print(f"MgS/CaS molar ratio, HMR: this code {mine:.2f}, McCubbin Table 6 {ref:.2f}")
    print(f"FeO-free oxides from element ratios vs from Table 2 oxides: max |diff| = {check_ratios(raw):.3f} wt%")

    rows = []
    reference = []
    for name in raw.index:
        r = raw.loc[name]
        base, S_wt, Fe_total = FeO_free(r)
        row = {"Sample": name}
        for o in SIL:
            row[o] = base[o]
        row["S"] = S_wt
        row["Fe_total"] = Fe_total
        row["O_Si_stoich"] = O_over_Si(base)
        reference.append(row)

        # S-free: [composition, MgS removed, CaS removed]
        variants = {"S_free": [renorm(base), 0.0, 0.0]}
        # S-corrected: MgS and CaS removed
        n_MgS, n_CaS = sulfide_split(base, S_wt)
        sc = base.copy()
        sc["MgO"] -= n_MgS * M["MgO"]
        sc["CaO"] -= n_CaS * M["CaO"]
        variants["S_corrected"] = [renorm(sc), n_MgS * (M_Mg + M_S), n_CaS * (M_Ca + M_S)]

        for S_treatment in variants:
            comp, MgS_wt, CaS_wt = variants[S_treatment]
            for case in FO2_CASES:
                dIW = FO2_CASES[case]
                c = set_FeO(comp, dIW)
                row = {"Sample": name, "S_treatment": S_treatment, "fO2_case": case, "dIW": dIW}
                for o in OXIDES:
                    row[o] = c[o]
                row["O_Si_stoich"] = O_over_Si(c)
                row["MgS_removed"] = MgS_wt
                row["CaS_removed"] = CaS_wt
                row["Fe_total_bulk"] = Fe_total
                rows.append(row)

    pd.DataFrame(reference).to_csv(folder + "data/terranes_FeO_free.csv", index=False, float_format="%.4f")
    out = pd.DataFrame(rows)
    out.to_csv(folder + "data/compositions.csv", index=False, float_format="%.4f")
    print("wrote data/terranes_FeO_free.csv and data/compositions.csv")
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print(out[out["fO2_case"] == "IW-6.0"][["Sample", "S_treatment"] + OXIDES +
                                               ["O_Si_stoich", "MgS_removed", "CaS_removed"]].to_string(index=False))
