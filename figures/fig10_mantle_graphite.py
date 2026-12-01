# %%
# Figure 10: lava carrying its own graphite from the mantle (S-free, no regolith)
# Input: results/cooling_lava/open_events_TClava.csv, results/mantle_graphite/magemin_<case>_<T0>_<load>.csv
#   (run_mantle_graphite.py)

import glob
import os
import sys

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

if "__file__" in globals():
    folder = os.path.dirname(os.path.abspath(__file__))
else:
    folder = os.getcwd()
while not os.path.exists(os.path.join(folder, "thermo.py")) and folder != "/":
    folder = os.path.dirname(folder)
folder = folder + "/"
M_C = 12.011
CASE = "B"                       # unreacted graphite counted as solid

# style (as fig9_carbon.py)
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
ORDER = ["HMg", "RB", "N-HMg", "HAl", "IHK", "LMg-HAl", "N-LMg"]
COL = {"HMg": "#2a78d6", "RB": "#eb6834", "N-HMg": "#1baf7a", "HAl": "#eda100", "IHK": "#e87ba4",
       "LMg-HAl": "#008300", "N-LMg": "#6250d6"}
S = 2.0
plt.rcParams.update({"font.family": "Arial", "font.size": 8 * S, "axes.edgecolor": INK, "axes.linewidth": 0.8 * S,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "xtick.major.size": 3.5 * S, "ytick.major.size": 3.5 * S,
                     "xtick.major.width": 0.8 * S, "ytick.major.width": 0.8 * S})
YL = (1.05, 1.92)                  # as Fig. 6
LOADS = [1, 4, 12]                 # as Fig. 9 (2 wt% was also run: magemin_<case>_<T0>_2.csv)
LW = {1: 0.9 * S, 2: 1.4 * S, 4: 2.0 * S, 12: 2.0 * S}
LS = {1: "-", 2: "-", 4: "-", 12: (0, (2.5, 1.2))}
MK = {1: ("o", 2.5 * S), 2: ("s", 3.0 * S), 4: ("o", 3.5 * S), 12: ("*", 6.5 * S)}

# data
ev = pd.read_csv(folder + "results/cooling_lava/open_events_TClava.csv")
ev = ev[ev["S_treatment"] == "S_free"].sort_values(["Sample", "T0(K)", "step"])
ev["C_wt"] = (3 * ev["n_SiC"] + ev["Na2O_lost"] + ev["K2O_lost"] + ev["MgO_lost"] + ev["SiO_lost"]) * M_C / 10
mg = {}
for L in LOADS:
    files = glob.glob(folder + f"results/mantle_graphite/magemin_{CASE}_*_{L}.csv")
    m = pd.concat([pd.read_csv(x) for x in files])
    m = m[m["case"] == CASE].copy()
    m["dO"] = m["O_Si_start"] - m["O_Si_after"]
    mg[L] = m

fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.6 * S, 3.6 * S), gridspec_kw={"wspace": 0.22})

# (a) T0 = 1773 K
for s in ORDER:
    p = ev[(ev["Sample"] == s) & (ev["T0(K)"] == 1773)]
    y = p["O_Si_bulk"]
    ax.plot(p["C_wt"], y, color=COL[s], lw=1.4 * S, zorder=3)
    # beyond the end of the path the lava is heat-limited: the line joins the MAGEMin runs with more graphite,
    # which also credit the heat released by the unreacted graphite as it cools (so it rises slightly with the
    xs, ys = [p["C_wt"].iloc[-1]], [y.iloc[-1]]
    for L in LOADS:
        q = mg[L][(mg[L]["Sample"] == s) & (mg[L]["T0(K)"] == 1773)]
        if len(q) and L > xs[0]:
            xs.append(L)
            ys.append(q["O_Si_after"].iloc[0])
    ax.plot(xs, ys, color=COL[s], lw=0.9 * S, ls=(0, (1, 1.5)), zorder=3)
    for L in LOADS:
        q = mg[L][(mg[L]["Sample"] == s) & (mg[L]["T0(K)"] == 1773)]
        if len(q):
            mk, ms = MK[L]
            ax.plot(L, q["O_Si_after"].iloc[0], mk, ms=ms, color=COL[s], mec="white", mew=0.4 * S, zorder=4)
ax.set_xlim(0, 12.6)
ax.set_ylim(*YL)
ax.axhspan(1.1, 1.3, color="#d9d9d4", lw=0, zorder=0)
ax.text(0.03, (1.2 - YL[0]) / (YL[1] - YL[0]), "MESSENGER GRS 1.2 ± 0.1", transform=ax.transAxes, ha="left",
        va="center", color=INK)
ax.set_xlabel("Graphite carried by the lava (wt%)")
ax.set_ylabel("Bulk O/Si")
ax.grid(color=GRID, lw=0.5 * S)
ax.text(0.03, 0.97, "a", transform=ax.transAxes, fontweight="bold", fontsize=10 * S, va="top")
ax.text(0.97, 0.03, "$T_0$ = 1773 K", transform=ax.transAxes, ha="right", va="bottom", color=MUTED)

# (b) against T0
for s in ORDER:
    for L in LOADS:
        q = mg[L][mg[L]["Sample"] == s].sort_values("T0(K)")
        mk, ms = MK[L]
        bx.plot(q["T0(K)"], q["O_Si_after"], color=COL[s], lw=LW[L], ls=LS[L], marker=mk, ms=ms,
                mec="white" if L == 12 else COL[s], mew=0.4 * S if L == 12 else 1.0)
bx.set_xlim(1555, 1840)
bx.set_ylim(*YL)
bx.axhspan(1.1, 1.3, color="#d9d9d4", lw=0, zorder=0)
bx.set_xlabel("Starting temperature $T_0$ (K)")
bx.set_ylabel("Bulk O/Si")
bx.grid(color=GRID, lw=0.5 * S)
bx.text(0.03, 0.97, "b", transform=bx.transAxes, fontweight="bold", fontsize=10 * S, va="top")

# legends
fig.legend(handles=[Line2D([], [], color=COL[s], lw=2 * S, label=s) for s in ORDER], loc="upper center", ncol=7,
           frameon=False, bbox_to_anchor=(0.5, 0.0), handlelength=1.8, columnspacing=1.2)
h = [Line2D([], [], color=MUTED, lw=1.4 * S, label="Graphite-limited"),
     Line2D([], [], color=MUTED, lw=0.9 * S, ls=(0, (1, 1.5)), label="Heat-limited"),
     Line2D([], [], color=MUTED, lw=LW[1], marker="o", ms=MK[1][1], label="1 wt% graphite"),
     Line2D([], [], color=MUTED, lw=LW[4], marker="o", ms=MK[4][1], label="4 wt%"),
     Line2D([], [], color=MUTED, lw=LW[12], ls=LS[12], marker="*", ms=MK[12][1], mec="white", label="12 wt%"),
]
fig.legend(handles=h, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.07), handlelength=2.2,
           columnspacing=1.2, fontsize=7 * S)
fig.savefig(folder + "figures/fig10_mantle_graphite.png", dpi=200, bbox_inches="tight", facecolor="white")
fig.savefig(folder + "figures/fig10_mantle_graphite.pdf", bbox_inches="tight", facecolor="white")
print("saved figures/fig10_mantle_graphite.png and .pdf")
