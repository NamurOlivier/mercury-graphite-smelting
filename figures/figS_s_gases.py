# %%
# Supplementary Fig. S3: S-bearing gases and sulfide smelting
# Input: results/thresholds/s_gases_pCO.csv (s_gases.py), thresholds.csv, results/cooling_lava/sis_estimate.csv

import os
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

# %%
# Style
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
COL = {"SiS": "#2a78d6", "S2": "#eda100", "S": "#8a6d00", "COS": "#1baf7a", "CS": "#6250d6", "CS2": "#e87ba4",
       "SO": "#52514e", "SiC": "#eb6834"}
# cases of panels b and c: [label, colour, line style]
CASE = {"none": ["SiC only", INK, "-"],
        "scss": ["+ SiS, $a_\\mathrm{MgS}$ from SCSS", COL["SiS"], "-"],
        "sat": ["+ SiS, sulfide-saturated", COL["SiS"], (0, (4, 2))]}
S = 2.0
plt.rcParams.update({"font.family": "Arial", "font.size": 8 * S, "axes.edgecolor": INK, "axes.linewidth": 0.8 * S,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "xtick.major.size": 3.5 * S, "ytick.major.size": 3.5 * S, "xtick.minor.size": 2 * S,
                     "ytick.minor.size": 2 * S, "xtick.major.width": 0.8 * S, "ytick.major.width": 0.8 * S,
                     "xtick.minor.width": 0.6 * S, "ytick.minor.width": 0.6 * S})

fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(14.4 * S, 4.0 * S), gridspec_kw={"wspace": 0.32})

# %%
# (a) S gases against pCO at 1773 K (median of the terranes)
pc = pd.read_csv(folder + "results/thresholds/s_gases_pCO.csv")
med = pc.groupby("pCO_bar").median(numeric_only=True)
ax.plot(med.index, med.index, color=INK, lw=1.2 * S, ls=(0, (4, 2)))
ax.text(2.5e-3, 4.5e-3, "CO", color=INK, fontsize=7 * S, rotation=24)
label = {"S2": "S$_2$", "CS2": "CS$_2$"}
y_label = {}
for gas in ["SiS", "COS", "CS2", "S2", "CS", "S", "SO"]:
    if gas == "SiS":
        width = 1.6 * S
    else:
        width = 1.1 * S
    ax.plot(med.index, med["p_" + gas], color=COL[gas], lw=width)
    y_label[gas] = np.log10(med["p_" + gas].iloc[-1])

# keep the right-hand labels at least 0.55 log units apart
order = sorted(y_label, key=y_label.get)
for i in range(1, len(order)):
    if y_label[order[i]] - y_label[order[i - 1]] < 0.55:
        y_label[order[i]] = y_label[order[i - 1]] + 0.55
for gas in y_label:
    ax.text(12, 10 ** y_label[gas], label.get(gas, gas), color=COL[gas], fontsize=7 * S, va="center")

# CO pressure of SiC formation
thr = pd.read_csv(folder + "results/thresholds/thresholds.csv")
sic = thr[(thr["product"] == "SiC") & (thr["T(K)"] == 1773) & (thr["S_treatment"] == "S_free")]["pCO_bar"]
ax.axvspan(sic.min(), sic.max(), color=COL["SiC"], alpha=0.25, lw=0)
ax.text(sic.min() * 0.8, 1e-11, "SiC\nthreshold", color=COL["SiC"], fontsize=7 * S, ha="right")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(1e-3, 10)
ax.set_ylim(1e-12, 1e2)
ax.set_xlabel("$p_\\mathrm{CO}$ (bar)")
ax.set_ylabel("Partial pressure at 1773 K (bar)")
ax.grid(color=GRID, lw=0.5 * S)

# %%
# (b, c) End of the cooling paths
d = pd.read_csv(folder + "results/cooling_lava/sis_estimate.csv")
d = d[d["S_treatment"] == "S_corrected"].copy()
d["aMgS"] = d["aMgS"].astype(str)
for key in CASE:
    case_label, colour, line_style = CASE[key]
    if key == "none":
        g = d[d["aMgS"] == "scss"].groupby("T0(K)")["dOSi_noSiS"]
        S_left = None
    else:
        g = d[d["aMgS"] == key].groupby("T0(K)")["dOSi_SiS"]
        S_left = d[d["aMgS"] == key].groupby("T0(K)")["S_left_frac"]
    bx.fill_between(g.min().index, g.min(), g.max(), color=colour, alpha=0.15, lw=0)
    bx.plot(g.mean().index, g.mean(), color=colour, lw=1.6 * S, ls=line_style, marker="o", ms=3 * S)
    if S_left is not None:
        cx.fill_between(S_left.min().index, 100 * S_left.min(), 100 * S_left.max(), color=colour, alpha=0.15, lw=0)
        cx.plot(S_left.mean().index, 100 * S_left.mean(), color=colour, lw=1.6 * S, ls=line_style, marker="o",
                ms=3 * S)
bx.set_xlabel("Starting temperature $T_0$ (K)")
bx.set_ylabel("Change in O/Si at the lava surface")
bx.axhline(0, color=MUTED, lw=0.6 * S)
bx.grid(color=GRID, lw=0.5 * S)
cx.set_xlabel("Starting temperature $T_0$ (K)")
cx.set_ylabel("S left (%)")
cx.set_ylim(0, 105)
cx.grid(color=GRID, lw=0.5 * S)
handles = []
for key in CASE:
    case_label, colour, line_style = CASE[key]
    handles.append(Line2D([], [], color=colour, lw=1.6 * S, ls=line_style, marker="o", ms=3 * S, label=case_label))
bx.legend(handles=handles, loc="lower left", frameon=False, fontsize=7 * S)
for a, letter in [[ax, "a"], [bx, "b"], [cx, "c"]]:
    a.text(0.03, 0.97, letter, transform=a.transAxes, fontweight="bold", fontsize=10 * S, va="top")
fig.savefig(folder + "figures/figS_s_gases.png", dpi=200, bbox_inches="tight", facecolor="white")
fig.savefig(folder + "figures/figS_s_gases.pdf", bbox_inches="tight", facecolor="white")
print("saved figures/figS_s_gases.png and .pdf")
