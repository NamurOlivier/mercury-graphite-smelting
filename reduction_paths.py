# %%
# Isothermal reduction paths (SiO2 removed as SiC), without MAGEMin
# Output: results/isothermal/reduction_paths.csv The function build_paths() is also used by
#   run_pressure_check.py (and by Figs. 4-6 with the Na-retentive model).

import os
import numpy as np
import pandas as pd

if "__file__" in globals():
    folder = os.path.dirname(os.path.abspath(__file__))
else:
    folder = os.getcwd()
while not os.path.exists(os.path.join(folder, "thermo.py")) and folder != "/":
    folder = os.path.dirname(folder)
folder = folder + "/"

M = {"SiO2": 60.0843, "Al2O3": 101.9613, "CaO": 56.0774, "MgO": 40.3044, "FeO": 71.844,
     "K2O": 94.196, "Na2O": 61.9789}                         # molar masses (g/mol)
N_O = {"SiO2": 2, "Al2O3": 3, "CaO": 1, "MgO": 1, "FeO": 1, "K2O": 1, "Na2O": 1}   # O atoms per oxide
OXIDES = list(M)
M_SIC = 40.0962
WT = 15.9994 / 28.0855                                       # molar O/Si -> weight O/Si
N_GRID = np.round(np.arange(0.0, 6.0001, 0.25), 2)           # mol SiO2 removed per kg starting melt


def build_paths(n_grid=N_GRID, fO2_case="IW-6.0"):
    """Composition, mass and O/Si of the melt after removing n mol SiO2 (as SiC) per kg, for each composition."""
    comp = pd.read_csv(folder + "data/compositions.csv")
    comp = comp[comp["fO2_case"] == fO2_case]
    rows = []
    for i in range(len(comp)):
        c = comp.iloc[i]

        # starting melt: g of each oxide per kg, mol Si and mol O
        g0 = {}
        for ox in OXIDES:
            g0[ox] = float(c[ox]) * 10.0
        Si0 = g0["SiO2"] / M["SiO2"]
        O_each = []
        for ox in OXIDES:
            O_each.append(g0[ox] / M[ox] * N_O[ox])
        O0 = sum(O_each)          # Python's sum() (more precise than adding one by one)

        for n in n_grid:
            g = dict(g0)
            g["SiO2"] = g0["SiO2"] - n * M["SiO2"]
            if g["SiO2"] <= 0:
                break
            mass = sum(g.values())
            O = O0 - 2 * n

            row = {"Sample": c["Sample"], "S_treatment": c["S_treatment"], "n_SiO2_removed": n}
            for ox in OXIDES:
                row[ox] = g[ox] / mass * 100
            row["melt_mass_kg"] = mass / 1000
            row["SiC_mol_per_kg"] = n
            row["SiC_g_per_kg"] = n * M_SIC
            row["O_Si_melt"] = O / (g["SiO2"] / M["SiO2"]) * WT
            row["O_Si_bulk"] = O / Si0 * WT
            row["frac_SiO2_removed"] = n / Si0
            rows.append(row)
    return pd.DataFrame(rows)


# %%
if __name__ == "__main__":
    p = build_paths()
    p.to_csv(folder + "results/isothermal/reduction_paths.csv", index=False)
    print("wrote results/isothermal/reduction_paths.csv,", len(p), "compositions")

    # check: O/Si at n = 0 against the stoichiometric O/Si of compositions.csv
    comp = pd.read_csv(folder + "data/compositions.csv")
    comp = comp[comp["fO2_case"] == "IW-6.0"]
    largest = 0.0
    for i in range(len(comp)):
        c = comp.iloc[i]
        q = p[(p["Sample"] == c["Sample"]) & (p["S_treatment"] == c["S_treatment"]) & (p["n_SiO2_removed"] == 0)]
        largest = max(largest, abs(q["O_Si_bulk"].iloc[0] - c["O_Si_stoich"]))
    print("check n = 0 against compositions.csv O_Si_stoich: max |difference| =", largest)

    print("\nbulk O/Si after removing n mol SiO2/kg (S-free):")
    s = p[p["S_treatment"] == "S_free"]
    for n in [0, 1, 2, 3, 4, 5, 6]:
        line = f"n = {n}:"
        for sample in sorted(s["Sample"].unique()):
            q = s[(s["Sample"] == sample) & (s["n_SiO2_removed"] == n)]
            if len(q):
                line = line + f"  {sample} {q['O_Si_bulk'].iloc[0]:.2f}"
        print(line)
