# %%
# Enthalpy of the unreduced lavas from MAGEMin, 1823-1273 K (S-free, IW-6.0)
# Output: results/cooling_lava/enthalpy_grid.csv (one row per terrane and T) and enthalpy_check.csv (heat
#   released from T0 = 1823, 1773, 1673, 1573 K, MAGEMin and constant values).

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
import run_isothermal_open as iso

CP, L = 1405.0, 400e3                     # constant heat capacity (J/kg/K) and latent heat (J/kg)
TS = np.arange(1823.0, 1272.0, -10.0)     # temperatures (K)
ORDER = ["HMg", "RB", "N-HMg", "HAl", "IHK", "LMg-HAl", "N-LMg"]

comp = pd.read_csv(folder + "data/compositions.csv")
comp = comp[(comp["S_treatment"] == "S_free") & (comp["fO2_case"] == "IW-6.0")].set_index("Sample")


def get(out, names):
    """First readable field among `names` of a MAGEMin output (a number, or the first element of a list)."""
    for name in names:
        try:
            v = getattr(out, name)
        except Exception:
            continue
        try:
            return float(v)
        except Exception:
            try:
                return float(list(v)[0])
            except Exception:
                pass
    return np.nan


# %%
# MAGEMin enthalpy of each terrane at each T
rows = []
for s in ORDER:
    wt = comp.loc[s, iso.OXIDES].astype(float)
    for T in TS:
        source = "MAGEMin"
        try:
            out = iso.minimise(wt, T)
            r = activities.activities_point(wt, T, 1.0, out)
            if not r.get("converged", False) and s == "N-LMg":
                w2 = wt.copy()
                w2["Na2O"] *= 0.65
                out = iso.minimise(w2, T)
                r = activities.activities_point(w2, T, 1.0, out)
                source = "Na-scaled"
        except Exception as e:
            print(f"  {s} {T:.0f} K: {str(e)[:120]}")
            continue
        if not r.get("converged", False):
            print(f"  {s} {T:.0f} K: not converged")
            continue
        rows.append({"Sample": s, "T(K)": T, "src": source, "melt_frac": float(r["melt_frac"]),
                     "phases": r.get("phases", ""), "H_raw": get(out, ["enthalpy", "H", "H_system"]),
                     "s_cp": get(out, ["s_cp", "cp", "Cp"]), "M_sys": get(out, ["M_sys"])})
    n = 0
    for row in rows:
        if row["Sample"] == s:
            n = n + 1
    print(f"{s}: {n} points")

d = pd.DataFrame(rows).sort_values(["Sample", "T(K)"], ascending=[True, False])
# MAGEMin enthalpy in kJ per mol of system, M_sys in g per mol -> J/kg
d["H_J_kg"] = d["H_raw"] * 1e6 / d["M_sys"]

# %%
# Heat released from T0 to T: MAGEMin against constant Cp and L
out_rows = []
for s, g in d.groupby("Sample"):
    g = g.set_index("T(K)").sort_index(ascending=False)
    for T0 in [1823.0, 1773.0, 1673.0, 1573.0]:
        if T0 not in g.index:
            continue
        for T in g.index[g.index < T0]:
            q_MAGEMin = g["H_J_kg"][T0] - g["H_J_kg"][T]
            q_constant = CP * (T0 - T) + L * ((1 - g["melt_frac"][T]) - (1 - g["melt_frac"][T0]))
            if q_constant:
                ratio = q_MAGEMin / q_constant
            else:
                ratio = np.nan
            out_rows.append({"Sample": s, "T0(K)": T0, "T(K)": T, "Q_MAGEMin_J_kg": q_MAGEMin,
                             "Q_const_J_kg": q_constant, "ratio": ratio, "melt_frac": g["melt_frac"][T]})
res = pd.DataFrame(out_rows)
d.to_csv(folder + "results/cooling_lava/enthalpy_grid.csv", index=False)
res.to_csv(folder + "results/cooling_lava/enthalpy_check.csv", index=False)

pd.set_option("display.width", 200)
print("\nQ_MAGEMin / Q_const, from T0 down to 1450 K (> 1: the constants underestimate the heat; < 1: overestimate)")
sel = res[np.isclose(res["T(K)"], 1453.0) | np.isclose(res["T(K)"], 1443.0)]
print(sel.groupby(["Sample", "T0(K)"])["ratio"].first().unstack().round(3).to_string())
print("\nMAGEMin melt heat capacity above the liquidus (J/kg/K):",
      d[d["melt_frac"] > 0.999].groupby("Sample")["s_cp"].median().round(0).to_dict())
print("wrote results/cooling_lava/enthalpy_grid.csv and enthalpy_check.csv")
