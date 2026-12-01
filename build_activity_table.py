# %%
# One table of melt activities for all terranes (used by smelting_thresholds.py)
# Input: results/activities/magemin_grid_IW-6.0.csv  (MAGEMin, all terranes; activities do not depend on fO2 to
#   < 0.005 log units, so one set serves all fO2 cases) results/activities/magemin_nlmg_runs.csv    (N-LMg with
#   Na2O scaled by 0.50-0.95)
# Output: results/activities/activities_table.csv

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
import activities

MM = {"Na2O": 61.9789, "K2O": 94.196, "Al2O3": 101.9613}                 # molar masses (g/mol)
ACT = ["a(SiO2)_SiO2_l", "a(MgO)_MgO_cr", "a(Na2O)_Na2O_l", "a(K2O)_K2O_cr"]
# CaO and Al2O3: column name -> (chemical potential column, JANAF standard state)
MU = {"a(CaO)_CaO_cr": ["mu(CaO)", "CaO_cr"], "a(Al2O3)_Al2O3_cr": ["mu(Al2O3)", "Al2O3_cr"]}

grid = pd.read_csv(folder + "results/activities/magemin_grid_IW-6.0.csv")
nlmg = pd.read_csv(folder + "results/activities/magemin_nlmg_runs.csv")
comp = pd.read_csv(folder + "data/compositions.csv")
comp = comp[comp["fO2_case"] == "IW-6.0"].set_index(["Sample", "S_treatment"])


def NaK_Al(c):
    """Molar (Na2O + K2O) / Al2O3 of a composition (wt%)."""
    return (c["Na2O"] / MM["Na2O"] + c["K2O"] / MM["K2O"]) / (c["Al2O3"] / MM["Al2O3"])


# %%
# 1.
rows = []
converged = grid[grid["converged"]]
for i in range(len(converged)):
    g = converged.iloc[i]
    r = {}
    for k in ["Sample", "S_treatment", "T(K)", "melt_frac", "phases"] + ACT:
        r[k] = g[k]
    for a in MU:
        mu, standard_state = MU[a]
        r[a] = float(activities.activity_from_mu(g[mu], standard_state, g["T(K)"]))
    r["NaK_Al"] = NaK_Al(comp.loc[(g["Sample"], g["S_treatment"])])
    r["aNa2O_lower_bound"] = np.nan
    r["aK2O_lower_bound"] = np.nan
    r["aNa2O_low"] = np.nan
    r["aNa2O_high"] = np.nan
    r["source"] = "MAGEMin grid"
    if g["status"] == 0:
        r["flag"] = "ok"
    else:
        r["flag"] = f"status {g['status']}"
    rows.append(r)

# %%
# 2.
ok = nlmg[nlmg["converged"]]
for (S_treatment, T), d in ok.groupby(["S_treatment", "T(K)"]):
    d = d.sort_values("Na2O_fraction")
    r = {"Sample": "N-LMg", "S_treatment": S_treatment, "T(K)": T, "melt_frac": np.nan,
         "phases": "extrapolated", "NaK_Al": NaK_Al(comp.loc[("N-LMg", S_treatment)])}
    for a in ACT:
        if a in ["a(Na2O)_Na2O_l", "a(K2O)_K2O_cr"]:
            r[a] = np.nan                      # alkalis diverge near (Na+K)/Al = 1
            continue
        y = np.log10(d[a].to_numpy(float))
        x = d["Na2O_fraction"].to_numpy(float)
        good = np.isfinite(y)
        if good.sum() >= 2:
            r[a] = 10 ** np.polyval(np.polyfit(x[good], y[good], 1), 1.0)
        else:
            r[a] = np.nan
    # aCaO: same straight line; aAl2O3 not given
    x = d["Na2O_fraction"].to_numpy(float)
    y = np.log10(activities.activity_from_mu(d["mu(CaO)"].to_numpy(float), "CaO_cr", T))
    if len(x) >= 2:
        r["a(CaO)_CaO_cr"] = 10 ** np.polyval(np.polyfit(x, y, 1), 1.0)
    else:
        r["a(CaO)_CaO_cr"] = np.nan
    r["a(Al2O3)_Al2O3_cr"] = np.nan
    top = d.iloc[-1]
    r["aNa2O_lower_bound"] = top["a(Na2O)_Na2O_l"]
    r["aK2O_lower_bound"] = top["a(K2O)_K2O_cr"]
    r["source"] = f"nlmg runs, f ≤ {top['Na2O_fraction']:.2f}"
    r["flag"] = "peralkaline_aNa2O_lower_bound"
    rows.append(r)

# %%
# 3. N-LMg: aNa2O from a constant activity coefficient
CAT = {"SiO2": [60.0843, 1], "Al2O3": [101.9613, 2], "FeO": [71.844, 1], "MgO": [40.3044, 1],
       "CaO": [56.0774, 1], "Na2O": [61.9789, 2], "K2O": [94.196, 2]}


def X_NaO05(c):
    """Cation fraction of Na (single-cation basis) of a composition (wt%)."""
    n = {}
    for oxide in CAT:
        n[oxide] = c[oxide] / CAT[oxide][0] * CAT[oxide][1]
    return n["Na2O"] / sum(n.values())


for r in rows:
    if r["Sample"] != "N-LMg":
        continue
    T = r["T(K)"]
    x = X_NaO05(comp.loc[("N-LMg", r["S_treatment"])])
    gamma_central = np.exp(np.log(1.0e-3) * 1673 / T)
    gamma_high = np.exp(np.log(2.2e-3) * 1673 / T)
    gamma_low = np.exp(np.log(8e-4) * 1673 / T)
    r["a(Na2O)_Na2O_l"] = (gamma_central * x) ** 2
    r["aNa2O_low"] = (gamma_low * x) ** 2
    r["aNa2O_high"] = (gamma_high * x) ** 2
    r["flag"] = "peralkaline_constant_gamma"

# %%
# Save
tab = pd.DataFrame(rows).sort_values(["Sample", "S_treatment", "T(K)"])
columns = ["Sample", "S_treatment", "T(K)", "NaK_Al", "melt_frac", "phases"] + ACT + list(MU) + \
          ["aNa2O_low", "aNa2O_high", "aNa2O_lower_bound", "aK2O_lower_bound", "source", "flag"]
tab = tab[columns]
tab.to_csv(folder + "results/activities/activities_table.csv", index=False)
print("wrote results/activities/activities_table.csv,", len(tab), "rows")
with pd.option_context("display.width", 220, "display.float_format", "{:.3g}".format):
    print(tab[tab["T(K)"] == 1773].drop(columns=["phases", "source"]).to_string(index=False))
