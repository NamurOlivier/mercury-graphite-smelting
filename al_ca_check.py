# %%
# Can the reduction of Al2O3 and CaO by graphite be neglected in the smelting model?
# Input: results/activities/ (magemin_grid_IW-6.0.csv, magemin_nlmg_runs.csv, activities_table.csv),
#   results/isothermal/open_runs.csv (p_Mg of the model, for comparison)
# Output: results/thresholds/al_ca_check.csv and al_ca_check.md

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
import equations as eq
import activities

TEMPERATURES = [1573.0, 1773.0, 1823.0]
RHO_G = 0.111                        # bar per m (3000 kg/m3 x 3.7 m/s2)
R = 8.314462618                      # gas constant (J/mol/K)
SAMPLES = ["HAl", "HMg", "IHK", "LMg-HAl", "N-HMg", "N-LMg", "RB"]


def K(reaction, T):
    """Equilibrium constant of a reaction of thermo.py."""
    return 10 ** float(thermo.logK(reaction, T))


# CaC2: not in JANAF.
def dfG_CaC2(T):
    """Estimated ΔfG° of CaC2 (J/mol)."""
    dfS = (70.0 - 41.6 - 2 * 5.74) / 1e3                     # kJ/mol/K
    g = -59.8 - T * dfS
    if T > 1115.0:
        g = g - 8.54 * (1 - T / 1115.0)
    if T > 1757.0:
        g = g - 154.7 * (1 - T / 1757.0)
    return g * 1e3


def logK_CaC2(T):
    """log K of CaO + 3C = CaC2 + CO (CaC2 estimated, CaO and CO from JANAF)."""
    dG = dfG_CaC2(T) + float(thermo.dfG("CO_g", T)) - float(thermo.dfG("CaO_cr", T))
    return -dG / (R * T * np.log(10))


# %%
# 1.
grid = pd.read_csv(folder + "results/activities/magemin_grid_IW-6.0.csv")
grid = grid[grid["converged"] & (grid["S_treatment"] == "S_free")]
nlmg = pd.read_csv(folder + "results/activities/magemin_nlmg_runs.csv")
nlmg = nlmg[nlmg["converged"] & (nlmg["S_treatment"] == "S_free")]
table = pd.read_csv(folder + "results/activities/activities_table.csv")
table = table[table["S_treatment"] == "S_free"]


def a_from_mu(sample, T, oxide, standard_state):
    """Activity of an oxide from its chemical potential: grid for the metaluminous terranes; N-LMg extrapolated."""
    if sample != "N-LMg":
        q = grid[(grid["Sample"] == sample) & (grid["T(K)"] == T)]
        return float(activities.activity_from_mu(q[f"mu({oxide})"].iloc[0], standard_state, T))
    if oxide == "Al2O3":
        # aAl2O3 of the Na-scaled runs falls steeply as (Na+K)/Al approaches 1 (x 1/700 between 60 and 65 % of
        # the Na2O), like the alkali activities: not extrapolated.
        q = grid[grid["T(K)"] == T]
        return float(np.max(activities.activity_from_mu(q["mu(Al2O3)"].to_numpy(float), standard_state, T)))
    q = nlmg[nlmg["T(K)"] == T].sort_values("Na2O_fraction")
    x = q["Na2O_fraction"].to_numpy(float)
    y = np.log10(activities.activity_from_mu(q[f"mu({oxide})"].to_numpy(float), standard_state, T))
    return float(10 ** np.polyval(np.polyfit(x, y, 1), 1.0))


# check of the method on MgO: aMgO from mu(MgO) against the activity table
check = []
for i in range(len(grid)):
    g = grid.iloc[i]
    a_mu = float(activities.activity_from_mu(g["mu(MgO)"], "MgO_cr", g["T(K)"]))
    t = table[(table["Sample"] == g["Sample"]) & (table["T(K)"] == g["T(K)"])]
    a_table = float(t["a(MgO)_MgO_cr"].iloc[0])
    check.append(abs(np.log10(a_mu / a_table)))
print(f"check of the method: aMgO from mu(MgO) vs activity table, max |Δlog a| = {max(check):.1e}")

# p_Mg of the model: first step of the isothermal open paths (r_Mg x pCO_SiC)
runs = pd.read_csv(folder + "results/isothermal/open_runs.csv")
runs = runs[(runs["S_treatment"] == "S_free") & (runs["step"] == 0)]

# %%
# 2.
rows = []
for sample in SAMPLES:
    for T in TEMPERATURES:
        a = table[(table["Sample"] == sample) & (table["T(K)"] == T)].iloc[0]
        aSiO2 = float(a["a(SiO2)_SiO2_l"])
        aMgO = float(a["a(MgO)_MgO_cr"])
        aCaO = a_from_mu(sample, T, "CaO", "CaO_cr")
        aAl2O3 = a_from_mu(sample, T, "Al2O3", "Al2O3_cr")

        pCO = eq.pCO_SiC(T, aSiO2)                              # Eq. thrSiC
        logfO2 = float(eq.logfO2_CCO(T, pCO))                   # Eq. CCO2
        p_Mg = eq.p_vapour("Mg", T, aMgO, pCO)                  # Eq. pNa
        p_Ca = eq.p_vapour("Ca", T, aCaO, pCO)
        p_Al = eq.p_vapour("Al", T, aAl2O3, pCO)
        p_Al2O = eq.p_vapour("Al2O", T, aAl2O3, pCO)
        p_AlO = eq.p_vapour("AlO", T, aAl2O3, pCO)

        m = runs[(runs["Sample"] == sample) & (runs["T(K)"] == T)]
        if len(m) > 0:
            p_Mg_model = float(m["r_Mg"].iloc[0] * m["pCO_SiC"].iloc[0])
        else:
            p_Mg_model = np.nan

        pCO_Al4C3 = (K("carb_Al4C3", T) * aAl2O3 ** 2) ** (1 / 6)
        pCO_CaC2 = 10 ** logK_CaC2(T) * aCaO

        rows.append({"Sample": sample, "T(K)": T, "aSiO2": aSiO2, "aMgO": aMgO, "aCaO": aCaO, "aAl2O3": aAl2O3,
                     "pCO_SiC_bar": pCO, "logfO2": logfO2, "dIW": logfO2 - eq.logfO2_IW(T),
                     "z_SiC_m": pCO / RHO_G, "p_Mg_bar": p_Mg, "p_Mg_model_bar": p_Mg_model, "p_Ca_bar": p_Ca,
                     "p_Al_bar": p_Al, "p_Al2O_bar": p_Al2O, "p_AlO_bar": p_AlO, "pCO_Al4C3_bar": pCO_Al4C3,
                     "z_Al4C3_m": pCO_Al4C3 / RHO_G, "pCO_CaC2_bar": pCO_CaC2, "z_CaC2_m": pCO_CaC2 / RHO_G,
                     "Al4C3_over_SiC": pCO_Al4C3 / pCO, "CaC2_over_SiC": pCO_CaC2 / pCO})
d = pd.DataFrame(rows)
d.to_csv(folder + "results/thresholds/al_ca_check.csv", index=False)

# %%
# 3.
def e(x):
    """Number in the format 1.2e-05."""
    return f"{x:.1e}"


lines = ["# Can the reduction of Al2O3 and CaO by graphite be neglected?", "",
         "Script: `al_ca_check.py` (no MAGEMin run; stored MAGEMin results). Table: `results/thresholds/al_ca_check.csv`.",
         "", "## 1. Fig. 1 with Al–Al2O3 and Ca–CaO",
         "`figures/fig1_redox_buffers.pdf` / `.png` (script `figures/fig1_redox_buffers.py`). y-axis extended to −44 so "
         "that Ca–CaO is visible from 1273 K; the legend is below the axes because the two curves cross the lower "
         "right of the plot.", "",
         "| Buffer (pure phases, 1 bar) | 1273 K | 1773 K |", "|---|---|---|"]
for reaction, name in [["Al_Al2O3", "Al–Al2O3"], ["Ca_CaO", "Ca–CaO"]]:
    lines.append(f"| {name} | {float(thermo.logfO2_metal_oxide(reaction, 1273.0)):.2f} | "
                 f"{float(thermo.logfO2_metal_oxide(reaction, 1773.0)):.2f} |")
lines += ["", "JANAF species in `data/janaf.csv` (janaf.nist.gov, 2026-11-17): Al2O3 alpha (Al-096), Al(g) (Al-005), "
          "Al2O(g) (Al-092), AlO(g) (Al-074), Ca(g) (Ca-006), Al4C3 (C-139); Al and Ca in their reference states (ΔfG° = 0). "
          "Reactions in `thermo.py`: Al_Al2O3, Ca_CaO, smelt_Ca, smelt_Al, smelt_Al2O, smelt_AlO, carb_Al4C3. CaC2 is not in the "
          "JANAF tables (estimated, see section 4).", "",
          "## 2. Activities",
          f"aCaO and aAl2O3 are calculated from the MAGEMin chemical potentials of `magemin_grid_IW-6.0.csv` (JANAF "
          f"crystal standard states, as `activities.py` does for MgO; the same calculation reproduces the table aMgO "
          f"to {max(check):.0e} log units). N-LMg: aCaO extrapolated to its full Na2O from the Na-scaled runs; aAl2O3 "
          f"of these runs falls by x700 between 60 and 65 % of its Na2O (as (Na+K)/Al approaches 1), so it is not "
          f"extrapolated: the highest metaluminous value at the same T is used as an upper bound.", "",
          "## 3. Vapour pressures with the gas buffered by SiC (S-free, central activities)", "",
          "| Terrane | T (K) | aCaO | aAl2O3 | pCO(SiC) (bar) | ΔIW | p_Mg | p_Mg model | p_Ca | p_Al | p_Al2O | p_AlO |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
for i in range(len(d)):
    r = d.iloc[i]
    lines.append(f"| {r['Sample']} | {r['T(K)']:.0f} | {e(r['aCaO'])} | {e(r['aAl2O3'])} | {r['pCO_SiC_bar']:.3f} | "
                 f"{r['dIW']:.2f} | {e(r['p_Mg_bar'])} | {e(r['p_Mg_model_bar'])} | {e(r['p_Ca_bar'])} | "
                 f"{e(r['p_Al_bar'])} | {e(r['p_Al2O_bar'])} | {e(r['p_AlO_bar'])} |")
deviation = (d["p_Mg_bar"] / d["p_Mg_model_bar"] - 1).abs()
lines += ["", f"p_Mg agrees with the model (first step of the isothermal open paths) to "
          f"{deviation[d['Sample'] != 'N-LMg'].max():.0e} (relative) for the metaluminous terranes; N-LMg differs by "
          f"up to {deviation[d['Sample'] == 'N-LMg'].max() * 100:.0f} % because the paths use the Na-scaled MAGEMin "
          "minimisation and the table the extrapolated activities.", ""]
for T in TEMPERATURES:
    q = d[d["T(K)"] == T]
    ratio_T = ((q["p_Ca_bar"] + q["p_Al_bar"] + 2 * q["p_Al2O_bar"] + q["p_AlO_bar"]) / q["p_Mg_bar"]).max()
    lines.append(f"- {T:.0f} K: p_Mg {e(q['p_Mg_bar'].min())}–{e(q['p_Mg_bar'].max())}, "
                 f"p_Ca {e(q['p_Ca_bar'].min())}–{e(q['p_Ca_bar'].max())}, "
                 f"p_Al {e(q['p_Al_bar'].min())}–{e(q['p_Al_bar'].max())}, "
                 f"p_Al2O {e(q['p_Al2O_bar'].min())}–{e(q['p_Al2O_bar'].max())}, "
                 f"p_AlO {e(q['p_AlO_bar'].min())}–{e(q['p_AlO_bar'].max())} bar; "
                 f"(p_Ca + p_Al + 2 p_Al2O + p_AlO)/p_Mg ≤ {ratio_T:.1e}")
lines += ["", "## 4. Carbides", "",
          "| Terrane | T (K) | pCO(SiC) (bar) | pCO Al4C3 (bar) | z Al4C3 (m) | pCO CaC2 (bar) | z CaC2 (m) | z SiC (m) |",
          "|---|---|---|---|---|---|---|---|"]
for i in range(len(d)):
    r = d.iloc[i]
    lines.append(f"| {r['Sample']} | {r['T(K)']:.0f} | {r['pCO_SiC_bar']:.3f} | {e(r['pCO_Al4C3_bar'])} | "
                 f"{e(r['z_Al4C3_m'])} | {e(r['pCO_CaC2_bar'])} | {e(r['z_CaC2_m'])} | {r['z_SiC_m']:.2f} |")
margin_CaC2 = R * d["T(K)"] * np.log(d["pCO_SiC_bar"] / d["pCO_CaC2_bar"]) / 1e3      # kJ/mol
lines += ["", f"Al4C3 needs pCO below {e(d['pCO_Al4C3_bar'].max())} bar ({d['Al4C3_over_SiC'].max():.0e} × pCO(SiC)); "
          f"CaC2 below {e(d['pCO_CaC2_bar'].max())} bar ({d['CaC2_over_SiC'].max():.0e} × pCO(SiC)). Neither forms "
          f"while SiC sets the gas. CaC2 is estimated (not in JANAF): ΔfG°(CaC2) would have to be "
          f"{margin_CaC2.min():.0f} kJ/mol more negative than the estimate for CaC2 to form at pCO(SiC) (estimate "
          "uncertain by about ±20 kJ/mol).", ""]
ratio = ((d["p_Ca_bar"] + d["p_Al_bar"] + 2 * d["p_Al2O_bar"] + d["p_AlO_bar"]) / d["p_Mg_bar"]).max()
lines += ["## Conclusion",
          f"With the gas buffered by SiC, Ca and Al vapours are at most {ratio:.0e} of the Mg vapour (itself "
          f"≤ {(d['p_Mg_bar'] / d['pCO_SiC_bar']).max() * 100:.2f} % of the CO), and Al4C3 and CaC2 cannot form, so "
          "the reduction of Al2O3 and CaO can be neglected."]
with open(folder + "results/thresholds/al_ca_check.md", "w") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))


# %%
# Carbides from the pure oxides: how far below the SiC + SiO2 + graphite buffer the fO2 must fall
# (Methods: "at least 4.8 and 5.2 log units below", the smallest values, at 1823 K)
gap = []
for T in [1573.0, 1623.0, 1673.0, 1723.0, 1773.0, 1823.0]:
    log_pCO_SiC = 0.5 * float(thermo.logK("smelt_SiC", T))        # SiO2 + 3C = SiC + 2CO, pure phases
    log_pCO_Al4C3 = float(thermo.logK("carb_Al4C3", T)) / 6         # 2Al2O3 + 9C = Al4C3 + 6CO
    log_pCO_CaC2 = logK_CaC2(T)                                      # CaO + 3C = CaC2 + CO
    # on the graphite-CO buffer, log fO2 = 2 log pCO - log K, so the fO2 gap is twice the log pCO gap
    gap.append({"T(K)": T, "Al4C3_dlogfO2": 2 * (log_pCO_SiC - log_pCO_Al4C3),
                "CaC2_dlogfO2": 2 * (log_pCO_SiC - log_pCO_CaC2)})
gap = pd.DataFrame(gap)
gap.to_csv(folder + "results/thresholds/carbide_fO2_gap.csv", index=False)
print(gap.round(2).to_string(index=False))
