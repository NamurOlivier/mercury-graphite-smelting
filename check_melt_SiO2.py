# %%
# Composition of the MELT (not of the bulk silicate) along the isothermal open paths
# Output: results/isothermal/melt_composition.csv (melt SiO2 of 45-47 wt% quoted in the Results)

import os
import sys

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

paths = isothermal_open_limits.load_paths()
paths = paths[paths["S_treatment"] == "S_free"]
rows = []
for (sample, T), p in paths.groupby(["Sample", "T(K)"]):
    q, reached = isothermal_open_limits.cut(p.sort_values("step"))
    points = {"start": q.iloc[0], "end": q.iloc[-1]}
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
            liq = cooling.liquid_wt(out)
            if liq is None:
                liq = {}
        except Exception as e:
            print(sample, T, label, str(e)[:80])
            liq = {}
        row = {"Sample": sample, "T(K)": T, "point": label, "n_SiC": r["n_SiC"], "O_Si_bulk": r["O_Si_bulk"],
               "melt_frac": r["melt_frac"], "phases": r.get("phases", ""), "SiO2_bulk_silicate": r["bulk_SiO2"]}
        for ox in liq:
            row["liq_" + ox] = liq[ox]
        rows.append(row)
    print(f"{sample} {T:.0f} K done")

d = pd.DataFrame(rows)
d.to_csv(folder + "results/isothermal/melt_composition.csv", index=False)

pd.set_option("display.width", 200)
columns = []
for c in ["Sample", "T(K)", "point", "n_SiC", "O_Si_bulk", "melt_frac", "SiO2_bulk_silicate", "liq_SiO2", "liq_MgO",
          "liq_Al2O3", "liq_CaO", "liq_Na2O"]:
    if c in d:
        columns.append(c)
print(d[d["T(K)"] == 1773][columns].round(2).to_string(index=False))
print("\nmelt SiO2 at the end of the paths (wt%), by temperature:")
print(d[d["point"] == "end"].pivot(index="Sample", columns="T(K)", values="liq_SiO2").round(1).to_string())
print("\nwrote results/isothermal/melt_composition.csv")
