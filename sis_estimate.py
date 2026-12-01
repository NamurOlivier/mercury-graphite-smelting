# %%
# Sulfide smelting at the end of the open-system cooling paths (supplementary figure)
# Input: results/cooling_lava/open_events.csv and open_events_SiS.csv
# Output: results/cooling_lava/sis_estimate.csv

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
import sulfide_smelting

keys = ["Sample", "S_treatment", "T0(K)"]

# events without SiS: first and last step of each path
ref = pd.read_csv(folder + "results/cooling_lava/open_events.csv").sort_values(keys + ["step"])
ref = ref[ref["S_treatment"] == "S_corrected"]
ref_first = ref.groupby(keys).first()
ref_last = ref.groupby(keys).last()

tables = []
for case in ["scss", "sat"]:
    e = sulfide_smelting.load_events(case)
    e = e[e["S_treatment"] == "S_corrected"]
    last = e.groupby(keys).last()
    out = pd.DataFrame({"aMgS": case,
                        "O_Si_start": ref_first["O_Si_bulk"],
                        "O_Si_end_noSiS": ref_last["O_Si_bulk"],
                        "O_Si_end_SiS": last["O_Si_bulk"],
                        "SiS_mol_kg": last["SiS_lost"],
                        "S_left_frac": last["S_left_frac"]}).reset_index()
    tables.append(out)

res = pd.concat(tables, ignore_index=True)
res["dOSi_noSiS"] = res["O_Si_end_noSiS"] - res["O_Si_start"]
res["dOSi_SiS"] = res["O_Si_end_SiS"] - res["O_Si_start"]
res.to_csv(folder + "results/cooling_lava/sis_estimate.csv", index=False)
print("wrote results/cooling_lava/sis_estimate.csv")

# %%
# range over the terranes of the change in O/Si without SiS, the extra change by SiS, and the S left
res["offset"] = res["dOSi_SiS"] - res["dOSi_noSiS"]
for case in ["scss", "sat"]:
    print(f"\naMgS case: {case}")
    for T0 in sorted(res["T0(K)"].unique()):
        q = res[(res["aMgS"] == case) & (res["T0(K)"] == T0)]
        print(f"T0 = {T0:.0f} K: dO/Si without SiS {q['dOSi_noSiS'].min():.3f} to {q['dOSi_noSiS'].max():.3f}, "
              f"SiS adds {q['offset'].min():.3f} to {q['offset'].max():.3f}, "
              f"S left {q['S_left_frac'].min():.3f} to {q['S_left_frac'].max():.3f}")
