# %%
# Lava carrying its own graphite from the mantle (no regolith, no mixing step)
# Output: results/mantle_graphite/*.csv

import os

import numpy as np
import pandas as pd

folder = os.path.dirname(os.path.abspath(__file__)) + "/"
out = folder + "results/mantle_graphite/"
os.makedirs(out, exist_ok=True)
M_C = 12.011
LOADS = [0.1, 0.5, 1.0, 2.0, 4.0]                  # wt% graphite in the lava
RHO_G = 3000 * 3.7 / 1e5                           # bar per m (as depth_cooling_open.py)
GRID = np.unique(np.concatenate([np.linspace(0, 1, 201), np.linspace(1, 30, 233)]))

ev = pd.read_csv(folder + "results/cooling_lava/open_events_TClava.csv")
ev = ev[ev["S_treatment"] == "S_free"].sort_values(["Sample", "T0(K)", "step"])
ev["C_used"] = 3 * ev["n_SiC"] + ev["Na2O_lost"] + ev["K2O_lost"] + ev["MgO_lost"] + ev["SiO_lost"]

COLS = ["O_Si_bulk", "T(K)", "n_SiC", "Na_lost_frac", "C_used"]


def at_carbon(p, nC):
    """State where C_used = nC (interpolated), or the end of the path if it ends first."""
    c = p["C_used"].to_numpy()
    if nC >= c[-1]:
        e = p.iloc[-1]
        return {k: e[k] for k in COLS} | {"limit": "heat", "f": len(p) - 1}
    k = int(np.searchsorted(c, nC))
    a, b = p.iloc[k - 1], p.iloc[k]
    f = (nC - a["C_used"]) / (b["C_used"] - a["C_used"])
    return {key: a[key] + f * (b[key] - a[key]) for key in COLS} | {"limit": "graphite", "f": k - 1 + f}


rows = []
for (s, t0), p in ev.groupby(["Sample", "T0(K)"]):
    p = p.reset_index(drop=True)
    O0 = p["O_Si_bulk"].iloc[0]
    for L in LOADS:
        r = at_carbon(p, L * 1000 / 100 / M_C * 1.0)   # L wt% -> L*10 g C per kg -> /M_C mol
        rows.append({"Sample": s, "T0": t0, "load_wt%": L, "n_C": L * 10 / M_C, "O_Si_start": O0,
                     "O_Si": r["O_Si_bulk"], "dO_Si": O0 - r["O_Si_bulk"], "T": r["T(K)"], "n_SiC": r["n_SiC"],
                     "Na_lost": r["Na_lost_frac"], "C_used": r["C_used"], "limit": r["limit"],
                     "C_path_total": p["C_used"].iloc[-1]})
res = pd.DataFrame(rows)
res.to_csv(out + "surface_by_load.csv", index=False)

# graphite load at which each path switches from graphite- to heat-limited (= graphite consumed by the whole
# path)
sw = ev.groupby(["Sample", "T0(K)"]).agg(C_total=("C_used", "last"), dOSi_max=("O_Si_bulk", lambda x: x.iloc[0] - x.iloc[-1]),
                                         T_end=("T(K)", "last")).reset_index()
sw["switch_load_wt%"] = sw["C_total"] * M_C / 10
sw.to_csv(out + "switch_load.csv", index=False)

# ---------------- depth, T0 = 1773 K, 1 and 2 wt% ----------------
prof = []
for s, p in ev[ev["T0(K)"] == 1773].groupby("Sample"):
    p = p.reset_index(drop=True)
    O = p["O_Si_bulk"].to_numpy()
    C = p["C_used"].to_numpy()
    r_sum = p[["r_Na", "r_K", "r_Mg", "r_SiO"]].fillna(0).sum(axis=1).to_numpy()
    P = (p["pCO_SiC"].to_numpy() * (1 + r_sum))[1:]
    P = np.append(P, P[-1] ** 2 / P[-2])
    idx = np.arange(len(O), dtype=float)
    for L in [None, 1.0, 2.0]:
        fC = len(O) - 1.0 if L is None else at_carbon(p, L * 10 / M_C)["f"]
        for z in GRID:
            Plim = RHO_G * z
            if P[0] < Plim:
                fP = 0.0
            else:
                below = np.nonzero(P < Plim)[0]
                if len(below) == 0:
                    fP = len(O) - 1.0
                else:
                    k = below[0]
                    fP = k - 1 + (np.log(P[k - 1]) - np.log(Plim)) / (np.log(P[k - 1]) - np.log(P[k]))
            f = min(fP, fC)
            prof.append({"Sample": s, "load_wt%": "excess" if L is None else L, "depth_m": z,
                         "O_Si": float(np.interp(f, idx, O)), "dO_Si": O[0] - float(np.interp(f, idx, O)),
                         "limit": "pressure" if fP < fC else ("graphite" if L is not None and fC < len(O) - 1 else "heat")})
prof = pd.DataFrame(prof)
prof.to_csv(out + "depth_1773K.csv", index=False)

# ---------------- regolith comparison (inert, 400 K) ----------------
reg = []
for f, part in [["open_TR400.csv", ""], ["open_TR400_T0s.csv", "T0s"]]:
    d = pd.read_csv(folder + "results/carbon_supply/" + f).dropna(subset=["O_Si_after"])
    for (s, w, t0), g in d[d["w"].isin([0.01, 0.04])].groupby(["Sample", "w", "T0(K)"]):
        g = g.sort_values("f_R")
        drop = (g["O_Si_start"] - g["O_Si_after"]).values
        k = int(np.argmax(drop))
        e = g.iloc[k]
        reg.append({"Sample": s, "w": w, "T0": t0, "drop": max(drop[k], 0), "f_R": e["f_R"],
                    "C_load_wt%_of_lava": 100 * e["f_R"] * w, "stop": e["stopped_by"]})
reg = pd.DataFrame(reg)
reg.to_csv(out + "regolith_inert_400K.csv", index=False)
print("written", out)

# mantle path evaluated at the same graphite per kg of lava as the best regolith case
cmp = []
for _, g in reg.iterrows():
    p = ev[(ev["Sample"] == g["Sample"]) & (ev["T0(K)"] == g["T0"])].reset_index(drop=True)
    if len(p) == 0:
        continue
    r = at_carbon(p, g["C_load_wt%_of_lava"] * 10 / M_C)
    cmp.append({"Sample": g["Sample"], "T0": g["T0"], "w": g["w"], "regolith_drop": g["drop"], "f_R": g["f_R"],
                "C_wt%_lava": g["C_load_wt%_of_lava"], "mantle_drop_same_C": p["O_Si_bulk"].iloc[0] - r["O_Si_bulk"],
                "mantle_limit": r["limit"]})
pd.DataFrame(cmp).to_csv(out + "regolith_vs_mantle.csv", index=False)
