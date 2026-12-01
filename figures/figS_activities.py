# %%
# Supplementary Fig. S5: oxide activities in the melt along the isothermal reduction paths at 1773 K (S-free),
# against the amount of SiO2 converted to SiC
# Input: results/isothermal/open_runs.csv (through isothermal_open_limits) Another temperature: change T below
#   (or python figS_activities.py 1673), which writes figS_activities_1673K.

import os
import sys

import numpy as np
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
sys.path.append(folder)
import thermo
import isothermal_open_limits

T = 1773.0
if len(sys.argv) > 1:
    T = float(sys.argv[1])

# %%
# Style
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
ORDER = ["HMg", "RB", "N-HMg", "HAl", "IHK", "LMg-HAl", "N-LMg"]
COL = {"HMg": "#2a78d6", "RB": "#eb6834", "N-HMg": "#1baf7a", "HAl": "#eda100", "IHK": "#e87ba4",
       "LMg-HAl": "#008300", "N-LMg": "#6250d6"}
S = 2.0
plt.rcParams.update({"font.family": "Arial", "font.size": 8 * S, "axes.edgecolor": INK, "axes.linewidth": 0.8 * S,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "xtick.major.size": 3.5 * S, "ytick.major.size": 3.5 * S, "xtick.minor.size": 2 * S,
                     "ytick.minor.size": 2 * S, "xtick.major.width": 0.8 * S, "ytick.major.width": 0.8 * S,
                     "xtick.minor.width": 0.6 * S, "ytick.minor.width": 0.6 * S})

# %%
# Data and figure
iso = isothermal_open_limits.load_paths()
iso = iso[(iso["S_treatment"] == "S_free") & (iso["T(K)"] == T)]

fig, axs = plt.subplots(2, 2, figsize=(10.4 * S, 7.6 * S), sharex=True, gridspec_kw={"hspace": 0.12, "wspace": 0.25})
(ax, bx), (cx, dx) = axs
# panels: [axis, column, label, log scale]
PANELS = [[ax, "aSiO2", "$a_\\mathrm{SiO_2}$", False], [bx, "aMgO", "$a_\\mathrm{MgO}$", False],
          [cx, "aNa2O", "$a_\\mathrm{Na_2O}$", True], [dx, "aK2O", "$a_\\mathrm{K_2O}$", True]]

for s in ORDER:
    p, reached = isothermal_open_limits.cut(iso[iso["Sample"] == s].sort_values("step"))
    if p.empty:
        continue
    c = COL[s]
    hit = p[p["O_Si_bulk"] <= 1.2]
    for a, column, label, log in PANELS:
        y = p[column]
        if column == "aK2O" and (s == "N-LMg" or not np.isfinite(y).any()):
            continue
        if s == "N-LMg" and column == "aNa2O":
            line_style = (0, (4, 2))
        else:
            line_style = "-"
        a.plot(p["n_SiC"], y, color=c, lw=1.6 * S, ls=line_style)
        a.plot(p["n_SiC"].iloc[-1], y.iloc[-1], "x", color=c, ms=5 * S, mew=1.2 * S, zorder=5)
        if len(hit):
            a.plot(hit["n_SiC"].iloc[0], hit[column].iloc[0], "D", ms=4 * S, mfc=c, mec=INK, mew=0.6 * S, zorder=6)
        # N-LMg: step where the minimisation switches from 65 % of the Na2O to the full Na2O
        switch = p["melt_source"].ne(p["melt_source"].shift()) & (p.index != p.index[0])
        if s == "N-LMg" and switch.any() and column in ["aSiO2", "aMgO"]:
            k = p.index[switch.values][0]
            a.plot(p["n_SiC"].loc[k], y.loc[k], "o", ms=4.5 * S, mfc="white", mec=c, mew=1.2 * S, zorder=6)

for a, column, label, log in PANELS:
    a.set_ylabel(label)
    a.grid(color=GRID, lw=0.5 * S)
    if log:
        a.set_yscale("log")
ax.set_ylim(0, None)
bx.set_ylim(0, None)
for a in [cx, dx]:
    a.set_xlabel("SiO$_2$ converted to SiC (mol per kg of initial lava)")
ax.set_xlim(0, None)

# right axis of (a): CO pressure of SiC formation, pCO = (K aSiO2)^1/2, i.e. aSiO2 = pCO² / K
K = 10 ** float(thermo.logK("smelt_SiC", T))
ax2 = ax.twinx()
lo, hi = ax.get_ylim()
ax2.set_ylim(lo, hi)
ticks = []
for pCO in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0, 1.2]:
    if lo <= pCO ** 2 / K <= hi:
        ticks.append(pCO)
ax2.set_yticks([pCO ** 2 / K for pCO in ticks])
ax2.set_yticklabels([f"{pCO:g}" for pCO in ticks])
ax2.set_ylabel("$p_\\mathrm{CO}$ of SiC formation (bar)")

for a, letter in [[ax, "a"], [bx, "b"]]:
    a.text(0.03, 0.96, letter, transform=a.transAxes, fontweight="bold", fontsize=10 * S, va="top")
for a, letter in [[cx, "c"], [dx, "d"]]:
    a.text(0.03, 0.04, letter, transform=a.transAxes, fontweight="bold", fontsize=10 * S, va="bottom")
ax.text(0.97, 0.96, f"{T:.0f} K", transform=ax.transAxes, ha="right", va="top", color=MUTED)

handles = []
for s in ORDER:
    handles.append(Line2D([], [], color=COL[s], lw=2 * S, label=s))
handles.append(Line2D([], [], color=MUTED, lw=0, marker="x", ms=5 * S, mew=1.2 * S, label="end of the path"))
handles.append(Line2D([], [], ls="none", marker="D", ms=4 * S, mfc=MUTED, mec=INK, mew=0.6 * S, label="O/Si = 1.2"))
handles.append(Line2D([], [], color=COL["N-LMg"], lw=1.6 * S, ls=(0, (4, 2)),
                      label="N-LMg, constant $\\gamma_\\mathrm{NaO_{0.5}}$"))
handles.append(Line2D([], [], ls="none", marker="o", ms=4.5 * S, mfc="white", mec=COL["N-LMg"], mew=1.2 * S,
                      label="N-LMg, MAGEMin"))
fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.04))
if T == 1773.0:
    name = "figS_activities"
else:
    name = f"figS_activities_{T:.0f}K"
fig.savefig(folder + "figures/" + name + ".png", dpi=200, bbox_inches="tight", facecolor="white")
fig.savefig(folder + "figures/" + name + ".pdf", bbox_inches="tight", facecolor="white")

# %%
# Numbers for the caption
rows = []
for s in ORDER:
    p, reached = isothermal_open_limits.cut(iso[iso["Sample"] == s].sort_values("step"))
    i = int(np.argmax(p["aNa2O"].values))
    rows.append({"Sample": s, "aSiO2_0": p["aSiO2"].iloc[0], "aSiO2_end": p["aSiO2"].iloc[-1],
                 "aMgO_0": p["aMgO"].iloc[0], "aMgO_end": p["aMgO"].iloc[-1], "aNa2O_0": p["aNa2O"].iloc[0],
                 "aNa2O_max": p["aNa2O"].max(), "aNa2O_end": p["aNa2O"].iloc[-1], "n_SiC_at_max": p["n_SiC"].iloc[i],
                 "aK2O_0": p["aK2O"].iloc[0], "aK2O_end": p["aK2O"].iloc[-1]})
pd.set_option("display.width", 200)
print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.3g}"))
print("saved figures/" + name + ".png and .pdf")
