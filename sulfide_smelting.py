# %%
# Sulfide smelting to SiS gas, added to the open-system paths as post-processing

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

# sulfide smelting on (True) or off (False) in all the results of the S-corrected compositions
SIS = True

# molar masses (g/mol) and O/Si conversion factor (mol -> wt)
WT = 15.999 / 28.0855
M_OX = {"SiO2": 60.0843, "Al2O3": 101.9613, "FeO": 71.844, "MgO": 40.3044, "CaO": 56.0774, "Na2O": 61.9789,
        "K2O": 94.196}
M_MGS, M_CAS, M_S = 56.37, 72.14, 32.065

# %%
# Input data
terranes = pd.read_csv(folder + "data/terranes.csv")
S_wt = terranes.set_index("Sample")["S"]                              # S content of each terrane (wt%)
compositions = pd.read_csv(folder + "data/compositions.csv")
activity_table = pd.read_csv(folder + "results/activities/activities_table.csv")
isothermal_runs = None


def composition_S_corrected(sample):
    """S-corrected composition of a terrane (IW-6.0), with the MgS and CaS removed by the S correction."""
    q = compositions[(compositions["Sample"] == sample) & (compositions["S_treatment"] == "S_corrected")
                     & (compositions["fO2_case"] == "IW-6.0")]
    return q.iloc[0]


def scss(comp, T, logfO2, P=1.0):
    """S content at sulfide saturation (wt%), Namur et al."""
    n = {}
    for oxide in M_OX:
        n[oxide] = comp[oxide] / M_OX[oxide]
    total = sum(n.values())
    X = {}
    for oxide in n:
        X[oxide] = n[oxide] / total
    return np.exp(7.25 - 2.54e4 / T + 0.04 * P / T - 0.551 * logfO2
                  + 0.426 * X["MgO"] / X["SiO2"] + 1.56 * X["Na2O"] / X["SiO2"])


def aMgO_cooling(sample, S_treatment, T, n_SiC):
    """MgO activity along a cooling path (not stored in open_events.csv): activity of the unreduced lava at T
    (activity table, log aMgO interpolated in T, extrapolated linearly below the first T), times its change with
    n_SiC along the isothermal open path at the nearest temperature."""
    global isothermal_runs
    if isothermal_runs is None:
        isothermal_runs = pd.read_csv(folder + "results/isothermal/open_runs.csv")

    # log aMgO of the unreduced lava at T
    tab = activity_table[(activity_table["Sample"] == sample) & (activity_table["S_treatment"] == S_treatment)]
    tab = tab.sort_values("T(K)")
    T_tab = tab["T(K)"].to_numpy(float)
    log_a = np.log10(tab["a(MgO)_MgO_cr"].to_numpy(float))
    if T >= T_tab[0]:
        log_a0 = np.interp(T, T_tab, log_a)
    else:
        log_a0 = log_a[0] + (log_a[1] - log_a[0]) * (T - T_tab[0]) / (T_tab[1] - T_tab[0])

    # change with n_SiC along the isothermal path at the nearest temperature
    T_iso = isothermal_runs["T(K)"].unique()
    T_near = T_iso[np.argmin(abs(T_iso - T))]
    q = isothermal_runs[(isothermal_runs["Sample"] == sample) & (isothermal_runs["S_treatment"] == S_treatment)
                        & (isothermal_runs["T(K)"] == T_near)]
    q = q.sort_values("n_SiC")
    if len(q):
        factor = np.interp(n_SiC, q["n_SiC"], q["aMgO"]) / q["aMgO"].iloc[0]
    else:
        factor = 1.0
    return 10 ** log_a0 * factor


# %%
# SiS along one path
def sis_path(p, kind, a_case="scss"):
    """SiS along one path (rows sorted by step)."""
    sample = p["Sample"].iloc[0]
    S_treatment = p["S_treatment"].iloc[0]
    n = len(p)
    r_out = np.zeros(n)
    X_out = np.zeros(n)
    left_out = np.ones(n)
    if S_treatment != "S_corrected" or sample not in S_wt.index:
        return r_out, X_out, left_out

    comp = composition_S_corrected(sample)
    n_MgS = comp["MgS_removed"] / M_MGS
    n_CaS = comp["CaS_removed"] / M_CAS
    X_MgS = n_MgS / (n_MgS + n_CaS)
    nS0 = S_wt[sample] * 10 / M_S          # mol S per kg of lava at the start
    left = nS0
    X = 0.0

    for k in range(1, n):
        a = p.iloc[k - 1]
        b = p.iloc[k]
        if kind == "iso":
            # state k-1 -> k with the gas of state k-1
            T, pCO, aMgO = a["T(K)"], a["pCO_SiC"], a["aMgO"]
        else:
            # cooling lava: row k holds the pCO of state k-1
            T, pCO = a["T(K)"], b["pCO_SiC"]
            aMgO = aMgO_cooling(sample, S_treatment, T, a["n_SiC"])

        # CO released by the other reactions during this step
        losses = []
        for oxide in ["Na2O_lost", "K2O_lost", "MgO_lost", "SiO_lost"]:
            losses.append(b[oxide] - a[oxide])
        CO_other = 2 * (b["n_SiC"] - a["n_SiC"]) + sum(losses)

        if not (np.isfinite(pCO) and pCO > 0 and np.isfinite(aMgO) and CO_other > 0):
            X_out[k] = X
            left_out[k] = left / nS0
            continue

        if a_case == "sat":
            a_MgS = X_MgS * left / nS0
        else:
            # S is incompatible: all S left is in the melt, of mass φ m_sil per kg of starting melt
            m_sil = 1 - ((a["n_SiC"] + a["SiO_lost"] + X) * M_OX["SiO2"] + a["Na2O_lost"] * M_OX["Na2O"]
                         + a["K2O_lost"] * M_OX["K2O"] + (a["MgO_lost"] - X) * M_OX["MgO"]) / 1000
            if np.isfinite(a["melt_frac"]):
                m_melt = max(float(a["melt_frac"]) * m_sil, 1e-6)
            else:
                m_melt = 1.0
            S_melt = left * M_S / 10 / m_melt                              # wt% S in the melt
            SCSS = scss(comp, T, float(thermo.logfO2_CCO(T, fCO=pCO)))
            a_MgS = X_MgS * min(1.0, S_melt / SCSS)

        r = 10 ** float(thermo.logK("smelt_SiS", T)) * a_MgS / (10 ** float(thermo.logK("smelt_SiC", T)) * aMgO)
        if r >= 1:
            x = left
        else:
            x = min(left, r * CO_other / (1 - r))
        X = X + x
        left = left - x
        if kind == "iso":
            r_out[k - 1] = r
        else:
            r_out[k] = r
        X_out[k] = X
        left_out[k] = left / nS0

    if kind == "iso" and n > 1:
        r_out[-1] = r_out[-2]
    return r_out, X_out, left_out


# %%
# SiS added to a table of paths
def add_sis(d, kind="iso", a_case="scss"):
    """Add r_SiS, SiS_lost, S_left_frac, O_Si_bulk_noSiS to a table of open paths; correct O_Si_bulk if SIS."""
    if kind == "iso":
        keys = ["Sample", "S_treatment", "T(K)"]
    else:
        keys = ["Sample", "S_treatment", "T0(K)"]
    d = d.sort_values(keys + ["step"]).reset_index(drop=True).copy()
    d["O_Si_bulk_noSiS"] = d["O_Si_bulk"]

    r_all = np.zeros(len(d))
    X_all = np.zeros(len(d))
    left_all = np.ones(len(d))
    paths = d[keys].drop_duplicates()
    for i in range(len(paths)):
        key = paths.iloc[i]
        rows = (d[keys[0]] == key[keys[0]]) & (d[keys[1]] == key[keys[1]]) & (d[keys[2]] == key[keys[2]])
        idx = d.index[rows]
        r, X, left = sis_path(d.loc[idx], kind, a_case)
        r_all[idx] = r
        X_all[idx] = X
        left_all[idx] = left
    d["r_SiS"] = r_all
    d["SiS_lost"] = X_all
    d["S_left_frac"] = left_all

    if not SIS:
        d["r_SiS"], d["SiS_lost"], d["S_left_frac"] = 0.0, 0.0, 1.0
        return d

    # O/Si of the lava (silicate + SiC) with SiS, S-corrected rows only
    if (d["S_treatment"] == "S_corrected").any():
        Si0 = []
        for sample in d["Sample"]:
            Si0.append(10 * composition_S_corrected(sample)["SiO2"] / M_OX["SiO2"])
        Si0 = pd.Series(Si0, index=d.index)
    else:
        Si0 = 0
    Si = Si0 - d["SiO_lost"]
    O = d["O_Si_bulk_noSiS"] * Si / WT
    corrected = (O - d["SiS_lost"]) / (Si - d["SiS_lost"]) * WT
    d["O_Si_bulk"] = np.where(d["S_treatment"] == "S_corrected", corrected, d["O_Si_bulk_noSiS"])
    return d


def load_events(a_case="scss"):
    """open_events.csv (run_cooling_lava_open.py) with the SiS columns."""
    ev = add_sis(pd.read_csv(folder + "results/cooling_lava/open_events.csv"), kind="cool", a_case=a_case)
    try:
        sis = pd.read_csv(folder + "results/cooling_lava/open_events_SiS.csv")
    except FileNotFoundError:
        sis = None
    if SIS and a_case == "scss" and sis is not None:
        sis["O_Si_bulk_noSiS"] = np.nan
        ev = pd.concat([ev[ev["S_treatment"] != "S_corrected"], sis], ignore_index=True)
        ev = ev.sort_values(["Sample", "S_treatment", "T0(K)", "step"]).reset_index(drop=True)
    return ev


# %%
# Summary (when run on its own)
if __name__ == "__main__":
    ev = load_events()
    last = ev.groupby(["Sample", "S_treatment", "T0(K)"]).last().reset_index()
    last = last[last["S_treatment"] == "S_corrected"]
    print("cooling lava, end of path (S-corrected): increase of O/Si by SiS, and fraction of S left")
    for sample in sorted(last["Sample"].unique()):
        q = last[last["Sample"] == sample].sort_values("T0(K)")
        dO = q["O_Si_bulk"] - q["O_Si_bulk_noSiS"]
        print(f"{sample:8s} dO/Si", " ".join(f"{x:.3f}" for x in dO), "  S left",
              " ".join(f"{x:.2f}" for x in q["S_left_frac"]))
