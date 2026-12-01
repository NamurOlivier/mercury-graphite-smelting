# %%
# Figure 4: how far graphite can reduce each terrane at constant temperature (open system: the gas, with its Na,
# K, Mg and SiO vapours, is removed as it forms)
# Input: results/isothermal/open_runs.csv (through isothermal_open_limits.load_paths()), open_limits.csv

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
import isothermal_open_limits

# settings
S_TREATMENT = "S_free"
WITH_SIS = False
for arg in sys.argv[1:]:
    if arg.lower() in ["s_corrected", "s-corrected"]:
        S_TREATMENT = "S_corrected"
for arg in sys.argv[1:]:
    if S_TREATMENT == "S_corrected" and arg.lower() == "sis":
        WITH_SIS = True

if S_TREATMENT == "S_free":
    NAME = "fig4_reduction_limits"
elif WITH_SIS:
    NAME = "figS_reduction_limits_SiS"
else:
    NAME = "figS_reduction_limits_S-corrected"

T0 = 1773.0
OSI_OBS, OSI_ERR = 1.2, 0.1
M = isothermal_open_limits.M                    # molar masses

# %%
# Style
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
ORDER = ["HMg", "RB", "N-HMg", "HAl", "IHK", "LMg-HAl", "N-LMg"]
COL = {"HMg": "#2a78d6", "RB": "#eb6834", "N-HMg": "#1baf7a", "HAl": "#eda100", "IHK": "#e87ba4",
       "LMg-HAl": "#008300", "N-LMg": "#6250d6"}
S = 2.0                                         # scale factor, as in Fig. 2
LW = 1.6 * S                                    # line width of the paths
plt.rcParams.update({"font.family": "Arial", "font.size": 8 * S, "axes.edgecolor": INK, "axes.linewidth": 0.8 * S,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "axes.spines.top": True, "axes.spines.right": True,
                     "xtick.major.size": 3.5 * S, "ytick.major.size": 3.5 * S, "xtick.major.width": 0.8 * S,
                     "ytick.major.width": 0.8 * S})

# %%
# Data
paths = isothermal_open_limits.load_paths()


def open_path(sample, T):
    """Open-system path at T, cut where the melt falls to 50 % of the lava (silicate crystals + SiC solid)."""
    p = paths[(paths["Sample"] == sample) & (paths["S_treatment"] == S_TREATMENT) & (paths["T(K)"] == T)]
    p = p.sort_values("step").copy()
    m_noSiS = p["m_sil"] + (p["SiS_lost"] * (M["SiO2"] - M["MgO"])) / 1000
    if WITH_SIS:
        # with sulfide smelting: SiO2 of the silicate corrected for the SiO2 taken by SiS
        p["O_Si_noSiS"] = p["O_Si_bulk_noSiS"]
        p["bulk_SiO2"] = (p["bulk_SiO2"] / 100 * m_noSiS - p["SiS_lost"] * M["SiO2"] / 1000) / p["m_sil"] * 100
        return isothermal_open_limits.cut(p)[0]
    # S correction only, without sulfide smelting: undo the SiS terms
    p["O_Si_bulk"] = p["O_Si_bulk_noSiS"]
    p["phi_tot"] = p["melt_frac"] * m_noSiS / (m_noSiS + p["m_SiC"])
    return isothermal_open_limits.cut(p)[0]


fig = plt.figure(figsize=(7.6 * S, 7.6 * S))
gs = fig.add_gridspec(3, 2, hspace=0.12, wspace=0.34, width_ratios=[1.6, 1])
ax = fig.add_subplot(gs[0, 0])
mx = fig.add_subplot(gs[1, 0], sharex=ax)
bx = fig.add_subplot(gs[2, 0], sharex=ax)
# right column: end points against temperature
dx = fig.add_subplot(gs[0, 1], sharey=ax)
ex = fig.add_subplot(gs[1, 1], sharey=mx, sharex=dx)
fx = fig.add_subplot(gs[2, 1], sharey=bx, sharex=dx)

# %%
# (a-c) Paths at 1773 K
for s in ORDER:
    c = COL[s]
    p = open_path(s, T0)
    mx.plot(p["n_SiC"], p["bulk_SiO2"], color=c, lw=LW, ls="-")
    mx.plot(p["n_SiC"].iloc[-1], p["bulk_SiO2"].iloc[-1], "x", ms=5 * S, mew=1.0 * S, color=c, zorder=5)
    if WITH_SIS:
        # without sulfide smelting, for comparison
        ax.plot(p["n_SiC"], p["O_Si_noSiS"], color=c, lw=0.8 * S, ls=(0, (2, 2)), alpha=0.8)
    ax.plot(p["n_SiC"], p["O_Si_bulk"], color=c, lw=LW, ls="-")
    ax.plot(p["n_SiC"].iloc[-1], p["O_Si_bulk"].iloc[-1], "x", ms=5 * S, mew=1.0 * S, color=c, zorder=5)
    bx.plot(p["n_SiC"], 100 * p["Na_lost_frac"], color=c, lw=LW, ls="-")
    bx.plot(p["n_SiC"].iloc[-1], 100 * p["Na_lost_frac"].iloc[-1], "x", ms=5 * S, mew=1.0 * S, color=c, zorder=5)

    if p["O_Si_bulk"].min() <= OSI_OBS:
        # where the path reaches O/Si = 1.2 (O/Si decreases along the path, so interpolate on the reversed path)
        n12 = float(np.interp(OSI_OBS, p["O_Si_bulk"][::-1], p["n_SiC"][::-1]))
        bx.plot(n12, 100 * float(np.interp(n12, p["n_SiC"], p["Na_lost_frac"])), "D", ms=4.2 * S, mfc=c, mec=INK,
                mew=0.6 * S, zorder=6)
        mx.plot(n12, float(np.interp(n12, p["n_SiC"], p["bulk_SiO2"])), "D", ms=4.2 * S, mfc=c, mec=INK,
                mew=0.6 * S, zorder=6)

# %%
# (d-f) End points against temperature
end = pd.read_csv(folder + "results/isothermal/open_limits.csv")
end = end[end["S_treatment"] == S_TREATMENT]
if S_TREATMENT == "S_free":
    O_Si_column = "O_Si_end"
else:
    O_Si_column = "O_Si_end_noSiS"

if WITH_SIS:
    # end points recomputed from the paths, with SiS
    O_Si_column = "O_Si_end"
    rows = []
    for s in ORDER:
        for T in sorted(paths["T(K)"].unique()):
            q = open_path(s, T).iloc[-1]
            rows.append({"Sample": s, "T(K)": T, "O_Si_end": q["O_Si_bulk"], "SiO2_silicate_wt": q["bulk_SiO2"],
                         "Na_lost_frac": q["Na_lost_frac"], "S_left_frac": q["S_left_frac"],
                         "O_Si_noSiS": q["O_Si_noSiS"]})
    end = pd.DataFrame(rows)
    rise = end["O_Si_end"] - end["O_Si_noSiS"]
    print("end of paths, sulfide smelting raises O/Si by:", round(rise.min(), 3), "-", round(rise.max(), 3),
          "; S lost", round(1 - end["S_left_frac"].max(), 2), "-", round(1 - end["S_left_frac"].min(), 2))

for s in ORDER:
    e = end[end["Sample"] == s].sort_values("T(K)")
    dx.plot(e["T(K)"], 1 * e[O_Si_column], color=COL[s], lw=1.6 * S, marker="x", ms=4 * S, mew=1.0 * S)
    ex.plot(e["T(K)"], 1 * e["SiO2_silicate_wt"], color=COL[s], lw=1.6 * S, marker="x", ms=4 * S, mew=1.0 * S)
    fx.plot(e["T(K)"], 100 * e["Na_lost_frac"], color=COL[s], lw=1.6 * S, marker="x", ms=4 * S, mew=1.0 * S)
dx.axhspan(OSI_OBS - OSI_ERR, OSI_OBS + OSI_ERR, color="#d9d9d4", lw=0, zorder=0)
dx.axhline(OSI_OBS, color=MUTED, lw=0.8 * S, zorder=0.5)
for a, label in [[dx, "Bulk O/Si (wt)"], [ex, "SiO$_2$ in silicate (liquid + crystals, wt%)"], [fx, "Na loss (%)"]]:
    a.grid(color=GRID, lw=0.5 * S)
    a.tick_params(labelleft=True)
    a.set_ylabel(label)
for a in [dx, ex]:
    plt.setp(a.get_xticklabels(), visible=False)
fx.set_xlabel("Temperature (K)")
dx.set_xlim(1555, 1840)
dx.text(0.97, 0.95, "at 50 wt% melt", transform=dx.transAxes, ha="right", va="top", color=MUTED)

# %%
# Axes, labels and legends
ax.set_ylabel("Bulk O/Si (wt)")
ax.axhspan(OSI_OBS - OSI_ERR, OSI_OBS + OSI_ERR, color="#d9d9d4", lw=0, zorder=0)
ax.axhline(OSI_OBS, color=MUTED, lw=0.8 * S, zorder=0.5)
ax.text(0.97, OSI_OBS, "MESSENGER GRS\n1.2 ± 0.1", transform=ax.get_yaxis_transform(), color=INK, va="center",
        ha="right")
ax.set_ylim(0.45, 1.95)
ax.grid(color=GRID, lw=0.5 * S)
plt.setp(ax.get_xticklabels(), visible=False)
label = f"{T0:.0f} K"
if S_TREATMENT == "S_corrected":
    label = label + ", S-corrected"
    if WITH_SIS:
        label = label + ", with SiS"
ax.text(0.97, 0.95, label, transform=ax.transAxes, ha="right", va="top", color=MUTED)

mx.set_ylabel("SiO$_2$ in silicate (liquid + crystals, wt%)")
mx.grid(color=GRID, lw=0.5 * S)
plt.setp(mx.get_xticklabels(), visible=False)
bx.set_xlabel("SiO$_2$ converted to SiC (mol per kg of initial lava)")
bx.set_ylabel("Na loss (%)")
bx.set_ylim(0, 105)
bx.set_xlim(0, 9.2)
bx.grid(color=GRID, lw=0.5 * S)

# panel letters inside the panels (in each panel's empty corner)
letters = [[ax, "a", 0.02, 0.03, "bottom"], [mx, "b", 0.02, 0.03, "bottom"], [bx, "c", 0.02, 0.97, "top"],
           [dx, "d", 0.02, 0.03, "bottom"], [ex, "e", 0.02, 0.03, "bottom"], [fx, "f", 0.02, 0.97, "top"]]
for a, letter, x, y, va in letters:
    a.text(x, y, letter, transform=a.transAxes, fontweight="bold", fontsize=10 * S, va=va, ha="left", color=INK)

# legend of the terranes
terrane_lines = []
for s in ORDER:
    terrane_lines.append(Line2D([], [], color=COL[s], lw=2 * S, label=s))
fig.legend(handles=terrane_lines, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.04),
           handlelength=1.8, columnspacing=1.6)

# legend of the symbols
if WITH_SIS:
    label = "with sulfide smelting, 50 wt% melt, SiC counted as solid (cross)"
else:
    label = "50 wt% melt, SiC counted as solid (cross)"
handles = [Line2D([], [], color=MUTED, lw=LW, ls="-", marker="x", ms=4.5 * S, mew=1.0 * S, label=label)]
if WITH_SIS:
    handles.append(Line2D([], [], color=MUTED, lw=0.8 * S, ls=(0, (2, 2)), label="without sulfide smelting (a)"))
handles.append(Line2D([], [], ls="none", marker="D", ms=4.2 * S, mfc=MUTED, mec=INK, mew=0.6 * S,
                      label="O/Si = 1.2 (MESSENGER GRS)"))
fig.legend(handles=handles, loc="upper center", ncol=1, frameon=False, bbox_to_anchor=(0.5, -0.012),
           handlelength=2.4, columnspacing=1.4)

# %%
fig.savefig(folder + "figures/" + NAME + ".png", dpi=200, bbox_inches="tight", facecolor="white")
fig.savefig(folder + "figures/" + NAME + ".pdf", bbox_inches="tight", facecolor="white")
print("saved figures/" + NAME + ".png and .pdf")
