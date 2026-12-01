# %%
# Open-system isothermal reduction paths, with MAGEMin at every step
# Usage:
#   python run_isothermal_open.py test
#   python run_isothermal_open.py all
# Output: results/isothermal/open_runs.csv, one row per step; saved after every path; re-running skips the paths
#   already in the file.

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
import thermo
import equations as eq

M = {"SiO2": 60.0843, "Al2O3": 101.9613, "CaO": 56.0774, "MgO": 40.3044, "FeO": 71.844, "K2O": 94.196,
     "Na2O": 61.9789}                                       # molar masses (g/mol)
N_O = {"SiO2": 2, "Al2O3": 3, "CaO": 1, "MgO": 1, "FeO": 1, "K2O": 1, "Na2O": 1}       # O per oxide
CAT = {"SiO2": 1, "Al2O3": 2, "CaO": 1, "MgO": 1, "FeO": 1, "K2O": 2, "Na2O": 2}       # cations per oxide
OXIDES = list(M)
WT = 15.9994 / 28.0855                                      # molar O/Si -> weight O/Si
T_GRID = np.arange(1573.0, 1824.0, 50.0)
STEP = 0.05               # mol oxide reduced per kg starting melt per step
N_MAX = 10.0              # largest SiC (mol/kg)
MELT_MIN = 0.50           # stop at 50 % melt
MAX_STEPS = 800
GAMMA_NA_1673 = 1.0e-3    # activity coefficient of NaO0.5 at 1673 K (Sossi et al. 2019)
EXCLUDE = ["fper"]        # ferropericlase excluded from the MAGEMin calculations
removed_phases = None


def logK(reaction, T):
    """log K of a reaction of thermo.py, as a plain number."""
    return float(thermo.logK(reaction, T))


# %%
# MAGEMin
def minimise(wt, T):
    """MAGEMin at 1 bar and T (K) for an oxide composition (wt%), ferropericlase excluded."""
    global removed_phases
    from juliacall import convert
    jl, data = activities.start_magemin()
    if removed_phases is None:
        removed_phases = jl.remove_phases(convert(jl.Vector[jl.String], EXCLUDE), "ig")
    comp = {}
    for ox in OXIDES:
        if float(wt[ox]) > 1e-6:
            comp[ox] = float(wt[ox])
    total = sum(comp.values())
    X = [v / total * 100 for v in comp.values()]
    return jl.single_point_minimization(
        1.0 / 1e3, T - 273.15, data,
        X=convert(jl.Vector[jl.Float64], X),
        Xoxides=convert(jl.Vector[jl.String], list(comp)), sys_in="wt", rm_list=removed_phases)


def enthalpy_J_kg(out):
    """System enthalpy from MAGEMin (kJ per mol of bulk oxides) in J per kg (M_sys: g per mol of bulk oxides)."""
    try:
        h = out.enthalpy
        if hasattr(h, "__len__"):
            h = float(list(h)[0])
        else:
            h = float(h)
        return h * 1e6 / float(out.M_sys)
    except Exception:
        return np.nan


def point(wt, T):
    """MAGEMin at (wt, T): activities, melt fraction, phases and enthalpy ({"converged": False} if it fails)."""
    try:
        out = minimise(wt, T)
        r = activities.activities_point(wt, T, 1.0, out)
        r["H_J_kg"] = enthalpy_J_kg(out)
        return r
    except Exception as e:
        return {"converged": False, "error": str(e)[:200]}


# %%
# Compositions
def wt_from_mol(mol):
    """wt% oxides from mol of oxides."""
    g = {}
    for ox in OXIDES:
        g[ox] = max(mol[ox], 0.0) * M[ox]
    total = sum(g.values())
    wt = {}
    for ox in OXIDES:
        wt[ox] = g[ox] / total * 100
    return pd.Series(wt)


def x_naO05(mol):
    """Cation fraction of Na (single-cation basis)."""
    cations = {}
    for ox in OXIDES:
        cations[ox] = max(mol[ox], 0.0) * CAT[ox]
    return cations["Na2O"] / sum(cations.values())


def nak_al(mol):
    """Molar (Na2O + K2O) / Al2O3."""
    return (mol["Na2O"] + mol["K2O"]) / mol["Al2O3"]


# %%
# One reduction path
def run_path(sample, S_treatment, T, comp):
    """Isothermal open-system path of one composition at T; one row per step."""
    mol = {}
    for ox in OXIDES:
        mol[ox] = float(comp[ox]) * 10 / M[ox]               # mol per kg starting melt
    Si0 = mol["SiO2"]
    O0 = sum([mol[ox] * N_O[ox] for ox in OXIDES])
    Na0 = mol["Na2O"]
    lost = {"SiC": 0.0, "Na": 0.0, "K": 0.0, "Mg": 0.0, "SiO": 0.0}   # SiC formed and oxides lost (mol/kg)
    rows = []
    why = "n_max"
    stall = 0
    gamma_Na = np.exp(np.log(GAMMA_NA_1673) * 1673.0 / T)

    for step in range(MAX_STEPS):
        wt = wt_from_mol(mol)
        r = point(wt, T)
        source = "MAGEMin"
        if not r.get("converged", False):
            if sample == "N-LMg":
                # N-LMg: retry with 65 % of its Na2O
                w2 = wt.copy()
                w2["Na2O"] *= 0.65
                r = point(w2, T)
                source = "Na-scaled"
            if not r.get("converged", False):
                why = "MAGEMin failed"
                print(f"    MAGEMin failed at step {step}: "
                      f"{r.get('error', 'not converged (status ' + str(r.get('status')) + ')')}")
                break

        phi = float(r["melt_frac"])
        aSiO2 = float(r["a(SiO2)_SiO2_l"])
        aMgO = float(r["a(MgO)_MgO_cr"])
        if sample == "N-LMg":
            aK2O = np.nan
        else:
            aK2O = float(r.get("a(K2O)_K2O_cr", np.nan))
        if sample == "N-LMg" or nak_al(mol) >= 0.9 or source != "MAGEMin":
            aNa2O = (gamma_Na * x_naO05(mol)) ** 2
            Na_source = "constant gamma"
        else:
            aNa2O = float(r["a(Na2O)_Na2O_l"])
            Na_source = "MAGEMin"

        # gas in equilibrium with melt, graphite and SiC: pCO (Eq. thrSiC) and vapour/CO ratios (Eq. pNa)
        if mol["K2O"] > 1e-9:
            aK = aK2O
        else:
            aK = np.nan                                       # no K left: no K vapour
        pCO, ratio = eq.gas_with_SiC(T, aSiO2, aNa2O, aMgO, aK)
        frac = eq.CO_from_SiC(ratio)

        O = O0 - 2 * lost["SiC"] - lost["Na"] - lost["K"] - lost["Mg"] - 2 * lost["SiO"]
        row = {"Sample": sample, "S_treatment": S_treatment, "T(K)": T, "step": step, "n_SiC": lost["SiC"],
               "Na2O_lost": lost["Na"], "K2O_lost": lost["K"], "MgO_lost": lost["Mg"], "SiO_lost": lost["SiO"],
               "Na_lost_frac": lost["Na"] / Na0, "melt_frac": phi, "phases": r.get("phases", ""),
               "aSiO2": aSiO2, "aNa2O": aNa2O, "aMgO": aMgO, "aK2O": aK2O, "aNa2O_source": Na_source,
               "melt_source": source, "NaK_Al": nak_al(mol), "pCO_SiC": pCO}
        for k in ratio:
            row["r_" + k] = ratio[k]
        row["O_Si_bulk"] = O / (Si0 - lost["SiO"]) * WT
        for ox in OXIDES:
            row["bulk_" + ox] = wt[ox]
        rows.append(row)

        if phi < MELT_MIN:
            why = "melt < 50 %"
            break
        if lost["SiC"] >= N_MAX:
            break
        if frac <= 0:
            stall = stall + 1
        else:
            stall = 0
        if stall >= 20:
            why = "vapour-dominated (no SiC for 20 steps)"
            break
        frac = max(frac, 0.0)

        # STEP mol of oxides reduced, in the proportions of the gas
        dCO, frac = eq.split_step(ratio, STEP, frac)
        d = eq.amounts(dCO, frac, ratio, mol)
        mol["SiO2"] -= d["SiC"] + d["SiO"]
        mol["Na2O"] -= d["Na"]
        mol["K2O"] -= d["K"]
        mol["MgO"] -= d["Mg"]
        for k in d:
            lost[k] += d[k]
        if mol["SiO2"] <= 0:
            why = "SiO2 exhausted"
            break

    for row in rows:
        row["stopped_by"] = why
    return rows


# %%
# All paths
def main(mode):
    comps = pd.read_csv(folder + "data/compositions.csv")
    comps = comps[comps["fO2_case"] == "IW-6.0"].set_index(["Sample", "S_treatment"])
    if mode == "test":
        file_name = folder + "results/isothermal/open_test.csv"
        jobs = [["HAl", "S_free", 1773.0], ["N-LMg", "S_free", 1773.0]]
        done = pd.DataFrame()
    else:
        file_name = folder + "results/isothermal/open_runs.csv"
        jobs = []
        for sample, S_treatment in comps.index:
            for T in T_GRID:
                jobs.append([sample, S_treatment, T])
        try:
            done = pd.read_csv(file_name)
        except FileNotFoundError:
            done = pd.DataFrame()
    rows = done.to_dict("records")
    have = set()
    if len(done):
        for key in done[["Sample", "S_treatment", "T(K)"]].drop_duplicates().values:
            have.add(tuple(key))

    t0 = time.time()
    for sample, S_treatment, T in jobs:
        if (sample, S_treatment, T) in have:
            continue
        path = run_path(sample, S_treatment, T, comps.loc[(sample, S_treatment)])
        rows += path
        pd.DataFrame(rows).to_csv(file_name, index=False)
        last = path[-1] if path else {}
        print(f"{sample:8s} {S_treatment:12s} {T:.0f} K: {len(path):3d} steps, SiC {last.get('n_SiC', np.nan):.2f}, "
              f"Na lost {last.get('Na_lost_frac', np.nan):.2f}, O/Si {last.get('O_Si_bulk', np.nan):.3f}, "
              f"{last.get('stopped_by', '')}  ({time.time() - t0:.0f} s)")
    print("wrote", file_name)


if __name__ == "__main__":
    mode = "test"
    if len(sys.argv) > 1:
        mode = sys.argv[1]
    main(mode)
