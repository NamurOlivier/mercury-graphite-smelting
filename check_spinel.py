# %%
# Composition and amount of the crystals (spinel, olivine) along the isothermal open paths
# Output: results/isothermal/crystal_composition.csv (olivine and spinel quoted in the Results)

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
import run_isothermal_open as iso
import run_cooling_lava_open as cooling
import isothermal_open_limits

# oxide: [molar mass, cations per formula, oxygens per formula, cation name]
OX = {"SiO2": [60.084, 1, 2, "Si"], "TiO2": [79.866, 1, 2, "Ti"], "Al2O3": [101.961, 2, 3, "Al"],
      "Cr2O3": [151.990, 2, 3, "Cr"], "FeO": [71.844, 1, 1, "Fe"], "MgO": [40.304, 1, 1, "Mg"],
      "CaO": [56.077, 1, 1, "Ca"], "Na2O": [61.979, 2, 1, "Na"], "K2O": [94.196, 2, 1, "K"]}
CHARGE = {"Si": 4, "Ti": 4, "Al": 3, "Cr": 3, "Fe": 2, "Mg": 2, "Ca": 2, "Na": 1, "K": 1}


def phase_wt(out, i, names):
    """Composition (wt% oxides) of phase i of a MAGEMin output (solution phases only)."""
    k = 0
    for j in range(i):
        if int(out.ph_type[j]) == 1:
            k = k + 1
    solution = out.SS_vec[k]
    try:
        comp = np.array([float(c) for c in solution.Comp_wt])
    except Exception:
        # mole fractions -> wt
        x = np.array([float(c) for c in solution.Comp])
        comp = x * np.array([cooling.MOLAR_MASSES.get(n, 0.0) for n in names])
    comp = 100 * comp / comp.sum()
    return dict(zip(names, comp))


def spinel_formula(w):
    """Cations per 4 O (3 cations), Fe3+ from charge balance (8 positive charges)."""
    cations = {}
    for o in OX:
        cations[OX[o][3]] = w.get(o, 0.0) / OX[o][0] * OX[o][1]
    n = sum(cations.values())
    for k in cations:
        cations[k] = 3 * cations[k] / n
    charges = []
    for k in cations:
        charges.append(cations[k] * CHARGE[k])
    excess = 8 - sum(charges)
    Fe3 = min(max(excess, 0.0), cations["Fe"])
    cations["Fe3"] = Fe3
    cations["Fe"] = cations["Fe"] - Fe3
    return cations


# %%
paths = isothermal_open_limits.load_paths()
paths = paths[paths["S_treatment"] == "S_free"]
rows = []
for (sample, T), p in paths.groupby(["Sample", "T(K)"]):
    q, reached = isothermal_open_limits.cut(p.sort_values("step"))
    points = {"end": q.iloc[-1]}
    hit = q[q["O_Si_bulk"] <= 1.2]
    if len(hit):
        points["1.2"] = hit.iloc[0]
    for label in points:
        r = points[label]
        wt = {}
        for ox in iso.OXIDES:
            wt[ox] = r["bulk_" + ox]
        wt = pd.Series(wt)
        if sample == "N-LMg" and r.get("melt_source", "") == "Na-scaled":
            wt["Na2O"] *= 0.65
        try:
            out = iso.minimise(wt, float(T))
        except Exception as e:
            print(sample, T, label, str(e)[:80])
            continue
        names = [str(x) for x in out.oxides]
        phases = [str(x) for x in out.ph]
        fractions = [float(x) for x in out.ph_frac_wt]
        row = {"Sample": sample, "T(K)": T, "point": label, "n_SiC": r["n_SiC"], "O_Si_bulk": r["O_Si_bulk"]}
        for i in range(len(phases)):
            name = phases[i]
            # mass fraction of the lava excluding SiC
            row["wt_" + name] = row.get("wt_" + name, 0.0) + fractions[i]
            if int(out.ph_type[i]) != 1:
                continue
            w = phase_wt(out, i, names)
            for o in ["SiO2", "Al2O3", "Cr2O3", "FeO", "MgO", "CaO", "TiO2"]:
                if o in w:
                    row[name + "_" + o] = w[o]
            if name == "spn":
                formula = spinel_formula(w)
                for k in formula:
                    row["spn_" + k] = formula[k]
            if name == "ol":
                mg = w.get("MgO", 0) / 40.304
                fe = w.get("FeO", 0) / 71.844
                if mg + fe > 0:
                    row["ol_Fo"] = 100 * mg / (mg + fe)
                else:
                    row["ol_Fo"] = np.nan
        rows.append(row)
    print(f"{sample} {T:.0f} K done")

d = pd.DataFrame(rows)
d.to_csv(folder + "results/isothermal/crystal_composition.csv", index=False)

# %%
pd.set_option("display.width", 220)
e = d[(d["point"] == "end") & (d["T(K)"] == 1773)].set_index("Sample")
columns = []
for c in ["wt_liq", "wt_ol", "wt_spn", "ol_Fo"] + ["spn_" + k for k in ["Mg", "Fe", "Fe3", "Al", "Cr", "Ti", "Si", "Ca"]]:
    if c in e:
        columns.append(c)
print("\nend of the 1773 K paths (mass fractions of the lava excluding SiC; spinel cations per 4 O):")
print(e[columns].round(3).to_string())
oxide_columns = ["spn_SiO2", "spn_Al2O3", "spn_Cr2O3", "spn_FeO", "spn_MgO", "spn_CaO", "spn_TiO2"]
formula_columns = []
for c in d:
    if c.startswith("spn_") and c not in oxide_columns:
        formula_columns.append(c)
print("\nmean spinel formula over all terranes and temperatures (end of paths):")
print(d[d["point"] == "end"][formula_columns].mean().round(3).to_string())
print("\nwrote results/isothermal/crystal_composition.csv")
