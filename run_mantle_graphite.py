# %%
# Lava carrying its own graphite (mantle scenario), MAGEMin at every step
# Usage:
#   python run_mantle_graphite.py <A|B> <T0> [load_wt%=12] [samples...]   -> results/mantle_graphite/magemin_<case>_<T0>_<load>.csv

import os
import sys

import pandas as pd

folder = os.path.dirname(os.path.abspath(__file__)) + "/"
sys.path.append(folder)
import run_carbon_supply_open as cs

case = sys.argv[1]
T0 = float(sys.argv[2])
load = float(sys.argv[3]) if len(sys.argv) > 3 else 12.0
samples = sys.argv[4:] or ["HMg", "RB", "N-HMg", "HAl", "IHK", "LMg-HAl", "N-LMg"]

cs.REG_MODE = {"A": "inert", "B": "solid"}[case]
cs.T0 = T0
cs.cooling.T_C = T0
comps = pd.read_csv(folder + "data/compositions.csv")
comps = comps[comps["fO2_case"] == "IW-6.0"].set_index(["Sample", "S_treatment"])

out = folder + f"results/mantle_graphite/magemin_{case}_{int(T0)}_{load:g}.csv"
rows = []
for s in samples:
    e = cs.run_event(s, comps.loc[(s, "S_free")], load / 100, 1.0)
    e["case"] = case
    e["load_wt%"] = load
    e["graphite_left_wt%"] = (e.get("n_C", float("nan")) - e.get("C_used", float("nan"))) * cs.M_C / 10
    rows.append(e)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"{case} T0 {T0:.0f} {s:8s}: T {e.get('T_mix(K)', float('nan')):.0f} -> {e.get('T_end(K)', float('nan')):.0f} K, "
          f"SiC {e.get('n_SiC', float('nan')):.3f}, dO/Si {e.get('O_Si_start', float('nan')) - e.get('O_Si_after', float('nan')):.4f}, "
          f"C used {e.get('C_used', float('nan')):.3f}, {e['stopped_by']}", flush=True)
print("wrote", out)
