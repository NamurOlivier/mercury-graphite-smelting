# %%
# Figure 6: reduction by one cooling lava (heat-limited), open system
# Input: results/cooling_lava/open_events.csv, open_events_SiS.csv, open_events_TC1273.csv,
#   open_events_TClava.csv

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
sys.path.append(folder)
import sulfide_smelting

S_TREATMENT = "S_free"
for arg in sys.argv[1:]:
    if arg.lower() in ["s_corrected", "s-corrected"]:
        S_TREATMENT = "S_corrected"
if S_TREATMENT == "S_free":
    NAME = "fig6_heat"
else:
    NAME = "figS_heat_S-corrected"

OSI_OBS, OSI_ERR = 1.2, 0.1
T0 = 1773.0
XL = (T0 + 8, 1315)                    # temperature axis of (a, b): cooling from left to right
YL = (1.05, 1.92)

# %%
# Style
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
ORDER = ["HMg", "RB", "N-HMg", "HAl", "IHK", "LMg-HAl", "N-LMg"]
COL = {"HMg": "#2a78d6", "RB": "#eb6834", "N-HMg": "#1baf7a", "HAl": "#eda100", "IHK": "#e87ba4",
       "LMg-HAl": "#008300", "N-LMg": "#6250d6"}
S = 2.0
LW = 1.4 * S
plt.rcParams.update({"font.family": "Arial", "font.size": 8 * S, "axes.edgecolor": INK, "axes.linewidth": 0.8 * S,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.spines.top": True,
                     "axes.spines.right": True, "xtick.major.size": 3.5 * S, "ytick.major.size": 3.5 * S,
                     "xtick.major.width": 0.8 * S, "ytick.major.width": 0.8 * S})

# %%
# Data
events = sulfide_smelting.load_events()
events = events[events["S_treatment"] == S_TREATMENT]

fig = plt.figure(figsize=(7.8 * S, 6.4 * S))
gs = fig.add_gridspec(2, 2, height_ratios=[1.6, 1], width_ratios=[1.6, 1], hspace=0.12, wspace=0.34, bottom=0.16)
ax = fig.add_subplot(gs[0, 0])
bx = fig.add_subplot(gs[1, 0], sharex=ax)
cx = fig.add_subplot(gs[0, 1], sharey=ax)
dx = fig.add_subplot(gs[1, 1], sharey=bx, sharex=cx)
ax.axhspan(OSI_OBS - OSI_ERR, OSI_OBS + OSI_ERR, color="#d9d9d4", lw=0, zorder=0)
ax.axhline(OSI_OBS, color=MUTED, lw=0.8 * S, zorder=0.5)

# %%
# (a, b) Events starting at 1773 K
for s in ORDER:
    c = COL[s]
    p = events[(events["Sample"] == s) & (events["T0(K)"] == T0)].sort_values("step")
    if len(p):
        ax.plot(p["T(K)"], p["O_Si_bulk"], color=c, lw=LW, ls="-")
        ax.plot(p["T(K)"].iloc[-1], p["O_Si_bulk"].iloc[-1], "x", ms=5 * S, mew=1.0 * S, color=c, zorder=5)
        bx.plot(p["T(K)"], 100 * p["Na_lost_frac"], color=c, lw=LW, ls="-")
        bx.plot(p["T(K)"].iloc[-1], 100 * p["Na_lost_frac"].iloc[-1], "x", ms=5 * S, mew=1.0 * S, color=c, zorder=5)

# %%
# (c, d) End of the event against T0
last = events.sort_values("step").groupby(["Sample", "T0(K)"]).last().reset_index()
for s in ORDER:
    e = last[last["Sample"] == s].sort_values("T0(K)")
    cx.plot(e["T0(K)"], e["O_Si_bulk"], color=COL[s], lw=LW, marker="x", ms=4.5 * S, mew=1.0 * S)
    dx.plot(e["T0(K)"], 100 * e["Na_lost_frac"], color=COL[s], lw=LW, marker="x", ms=4.5 * S, mew=1.0 * S)

# sensitivity tests (all T0, S-free only): graphite at 1273 K and at the lava temperature
hot_tests = [["open_events_TC1273.csv", "graphite at 1273 K", (0, (3, 2)), "D"],
             ["open_events_TClava.csv", "graphite at lava temperature", (0, (1, 1.5)), "o"]]
hot_handles = []
if S_TREATMENT == "S_free":
    for file_name, label, line_style, marker in hot_tests:
        hot = pd.read_csv(folder + "results/cooling_lava/" + file_name)
        hot = hot.sort_values("step").groupby(["Sample", "T0(K)"]).last().reset_index()
        for s in ORDER:
            e = hot[hot["Sample"] == s].sort_values("T0(K)")
            if len(e):
                cx.plot(e["T0(K)"], e["O_Si_bulk"], color=COL[s], lw=0.9 * S, ls=line_style, marker=marker,
                        ms=3.5 * S, mfc="white", mec=COL[s], mew=1.0 * S, zorder=6)
                dx.plot(e["T0(K)"], 100 * e["Na_lost_frac"], color=COL[s], lw=0.9 * S, ls=line_style, marker=marker,
                        ms=3.5 * S, mfc="white", mec=COL[s], mew=1.0 * S, zorder=6)
        hot_handles.append(Line2D([], [], color=MUTED, lw=0.9 * S, ls=line_style, marker=marker, ms=3.5 * S,
                                  mfc="white", mec=MUTED, mew=1.0 * S, label=label))

cx.axhspan(OSI_OBS - OSI_ERR, OSI_OBS + OSI_ERR, color="#d9d9d4", lw=0, zorder=0)
cx.axhline(OSI_OBS, color=MUTED, lw=0.8 * S, zorder=0.5)
for a, label in [[cx, "Bulk O/Si"], [dx, "Na loss (%)"]]:
    a.grid(color=GRID, lw=0.5 * S)
    a.tick_params(labelleft=True)
    a.set_ylabel(label)
plt.setp(cx.get_xticklabels(), visible=False)
cx.set_xlim(1555, 1840)
dx.set_xlabel("Starting temperature $T_0$ (K)")
cx.text(0.97, 0.97, "end of the event", transform=cx.transAxes, ha="right", va="top", color=MUTED)
if hot_handles:
    first_handle = Line2D([], [], color=MUTED, lw=1.4 * S, marker="x", ms=4.5 * S, label="graphite at 400 K")
    cx.legend(handles=[first_handle] + hot_handles, loc="lower left", bbox_to_anchor=(0.0, 0.0), frameon=False,
              fontsize=6.5 * S)

# %%
# Axes, labels and legends
ax.set_xlim(*XL)
ax.set_ylim(*YL)
ax.set_ylabel("Bulk O/Si")
ax.grid(color=GRID, lw=0.5 * S)
plt.setp(ax.get_xticklabels(), visible=False)
ax.text(0.97, 0.97, f"$T_0$ = {T0:.0f} K", transform=ax.transAxes, ha="right", va="top", color=MUTED)
ax.text(0.03, (OSI_OBS - YL[0]) / (YL[1] - YL[0]), "MESSENGER GRS 1.2 ± 0.1", transform=ax.transAxes, ha="left",
        va="center", color=INK)
bx.set_xlabel("Temperature of the lava (K)")
bx.set_ylabel("Na loss (%)")
bx.set_ylim(0, None)
bx.grid(color=GRID, lw=0.5 * S)

# panel letters
letters = [[ax, "a", 0.97, 0.03, "bottom", "right"], [bx, "b", 0.03, 0.95, "top", "left"],
           [cx, "c", 0.97, 0.03, "bottom", "right"], [dx, "d", 0.03, 0.62, "top", "left"]]
for a, letter, x, y, va, ha in letters:
    a.text(x, y, letter, transform=a.transAxes, fontweight="bold", fontsize=10 * S, va=va, ha=ha, color=INK)

terrane_lines = []
for s in ORDER:
    terrane_lines.append(Line2D([], [], color=COL[s], lw=2 * S, label=s))
fig.legend(handles=terrane_lines, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.105),
           handlelength=1.8, columnspacing=1.4)
end_symbol = [Line2D([], [], color=MUTED, lw=LW, ls="-", marker="x", ms=4.5 * S, mew=1.0 * S,
                     label="50 wt% melt, SiC counted as solid (cross)")]
fig.legend(handles=end_symbol, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.045),
           handlelength=2.4, columnspacing=2.0)

fig.savefig(folder + "figures/" + NAME + ".png", dpi=200, bbox_inches="tight", pad_inches=0.3, facecolor="white")
fig.savefig(folder + "figures/" + NAME + ".pdf", bbox_inches="tight", pad_inches=0.3, facecolor="white")
print("saved figures/" + NAME + ".png and .pdf")
