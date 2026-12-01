# %%
# Reduction against depth in one cooling lava, open system (Fig. 8)
# Input: results/cooling_lava/open_events.csv (and open_events_SiS.csv), through sulfide_smelting.load_events()
# Output: results/depth/open_window.csv    per terrane, S treatment, T0 and ΔP_b: z_start, z_end and O/Si at h =
#   0, 0.5, 1, 2, 5, 10 m results/depth/open_profiles.csv  O/Si against depth (0-30 m) for all T0, S treatments
#   and bubble sizes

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
import sulfide_smelting

RHO_G = 3000 * 3.7 / 1e5                     # bar per m
# bubble overpressure 2σ/r (bar), σ = 0.35 N/m
DP_B = {"none": 0.0, "r=1mm": 0.007, "r=100um": 0.07, "r=30um": 0.233, "r=10um": 0.7, "r=1um": 7.0}
DEPTHS = [0.0, 0.5, 1.0, 2.0, 5.0, 10.0]
# depth grid of the profiles (m): fine near the surface
GRID = np.unique(np.concatenate([np.linspace(0, 1, 201), np.linspace(1, 30, 233)]))


def path_pressure(p):
    """O/Si, Na lost and total gas pressure at each state of one open path (rows sorted by step)."""
    O_Si = p["O_Si_bulk"].to_numpy(float)
    Na = p["Na_lost_frac"].to_numpy(float)
    r_sum = p[["r_Na", "r_K", "r_Mg", "r_SiO", "r_SiS"]].fillna(0).sum(axis=1).to_numpy(float)
    P_tot = (p["pCO_SiC"].to_numpy(float) * (1 + r_sum))[1:]
    if len(P_tot) >= 2 and P_tot[-1] > 0 and P_tot[-2] > 0:
        P_tot = np.append(P_tot, P_tot[-1] ** 2 / P_tot[-2])
    else:
        P_tot = np.append(P_tot, P_tot[-1])
    return O_Si, Na, P_tot


def reached(O_Si, Na, P_tot, P_limit):
    """O/Si and Na lost reached by a parcel whose reaction stops when P_tot < P_limit."""
    if P_tot[0] < P_limit:
        return O_Si[0], Na[0]
    below = np.nonzero(P_tot < P_limit)[0]
    if len(below) == 0:
        return O_Si[-1], Na[-1]
    k = below[0]
    f = (np.log(P_tot[k - 1]) - np.log(P_limit)) / (np.log(P_tot[k - 1]) - np.log(P_tot[k]))
    return O_Si[k - 1] + f * (O_Si[k] - O_Si[k - 1]), Na[k - 1] + f * (Na[k] - Na[k - 1])


# %%
ev = sulfide_smelting.load_events()

rows = []
profiles = []
for (sample, S_treatment, T0), p in ev.groupby(["Sample", "S_treatment", "T0(K)"]):
    p = p.sort_values("step")
    if len(p) < 3 or p["pCO_SiC"].notna().sum() < 2:
        continue
    O_Si, Na, P_tot = path_pressure(p)
    for label in DP_B:
        dP = DP_B[label]
        r = {"Sample": sample, "S_treatment": S_treatment, "T0(K)": T0, "bubble_overpressure": label, "dP_bar": dP,
             "T_end(K)": p["T(K)"].iloc[-1], "O_Si_end_of_path": O_Si[-1],
             "z_start_m": max((P_tot[0] - dP) / RHO_G, 0.0), "z_end_m": max((P_tot[-1] - dP) / RHO_G, 0.0)}
        for h in DEPTHS:
            r[f"O_Si_at_{h:g}m"] = reached(O_Si, Na, P_tot, RHO_G * h + dP)[0]
        rows.append(r)
        for h in GRID:
            o, n = reached(O_Si, Na, P_tot, RHO_G * h + dP)
            profiles.append({"Sample": sample, "S_treatment": S_treatment, "T0(K)": T0, "bubble_overpressure": label,
                             "depth_m": h, "O_Si": o, "Na_lost_frac": n})

res = pd.DataFrame(rows)
res.to_csv(folder + "results/depth/open_window.csv", index=False)
pd.DataFrame(profiles).to_csv(folder + "results/depth/open_profiles.csv", index=False)
print("wrote results/depth/open_window.csv and open_profiles.csv\n")

show = ["Sample", "bubble_overpressure", "z_start_m", "z_end_m", "O_Si_at_0m", "O_Si_at_1m", "O_Si_at_2m", "O_Si_at_5m"]
q = res[(res["S_treatment"] == "S_free") & (res["T0(K)"] == 1773)]
print(q[show].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
