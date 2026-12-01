# %%
# Figure 8: (a) bulk O/Si left by one cooling lava (T0 = 1773 K) against depth (S-free, open system); (b)
# deepest point reached by reduction (z_start) against T0, for the three bubble sizes.
# Input: results/depth/open_profiles.csv and open_window.csv (depth_cooling_open.py)

import os
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

if "__file__" in globals():
    folder = os.path.dirname(os.path.abspath(__file__))
else:
    folder = os.getcwd()
while not os.path.exists(os.path.join(folder, "thermo.py")) and folder != "/":
    folder = os.path.dirname(folder)
folder = folder + "/"

T0 = 1773.0

# %%
# Style
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
ORDER = ["HMg", "RB", "N-HMg", "HAl", "IHK", "LMg-HAl", "N-LMg"]
COL = {"HMg": "#2a78d6", "RB": "#eb6834", "N-HMg": "#1baf7a", "HAl": "#eda100", "IHK": "#e87ba4",
       "LMg-HAl": "#008300", "N-LMg": "#6250d6"}
S = 2.0
plt.rcParams.update({"font.family": "Arial", "font.size": 8 * S, "axes.edgecolor": INK, "axes.linewidth": 0.8 * S,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.spines.top": True,
                     "axes.spines.right": True, "xtick.major.size": 3.5 * S, "ytick.major.size": 3.5 * S,
                     "xtick.major.width": 0.8 * S, "ytick.major.width": 0.8 * S})
# bubble sizes: [name in the files, line style, label]
BUB = [["none", "-", "Large bubbles (no overpressure)"],
       ["r=100um", (0, (5, 1.5, 1, 1.5)), "Bubble radius 100 µm (0.07 bar)"],
       ["r=30um", (0, (1, 1.6)), "Bubble radius 30 µm (0.23 bar)"]]
BAND = {"r=100um": "#c9c8c2", "r=30um": "#e6e5df"}     # colour of the bands of the small bubbles

# %%
# Data
prof = pd.read_csv(folder + "results/depth/open_profiles.csv")
prof = prof[prof["S_treatment"] == "S_free"]
win = pd.read_csv(folder + "results/depth/open_window.csv")
win = win[win["S_treatment"] == "S_free"]

fig, (ax, bx) = plt.subplots(1, 2, figsize=(8.0 * S, 4.0 * S), gridspec_kw={"width_ratios": [1.15, 1], "wspace": 0.28})

# (a) O/Si against depth, one line per terrane and bubble size
for s in ORDER:
    for bubble, line_style, label in BUB:
        d = prof[(prof["Sample"] == s) & (prof["T0(K)"] == T0) & (prof["bubble_overpressure"] == bubble)]
        d = d.sort_values("depth_m")
        ax.plot(d["O_Si"], d["depth_m"], color=COL[s], lw=1.4 * S, ls=line_style, dash_capstyle="round")

# (b) small bubbles: envelope (min-max over the seven lavas) as a grey band outlined in the bubble's line style
for bubble, line_style, label in BUB[1:]:
    q = win[win["bubble_overpressure"] == bubble]
    env = q.groupby("T0(K)")["z_start_m"].agg(["min", "max"]).reset_index()
    bx.fill_between(env["T0(K)"], env["min"], env["max"], color=BAND[bubble], lw=0, zorder=1)
    for column in ["min", "max"]:
        bx.plot(env["T0(K)"], env[column], color=MUTED, lw=0.9 * S, ls=line_style, dash_capstyle="round", zorder=2)
# large bubbles, one line per terrane
for s in ORDER:
    w = win[(win["Sample"] == s) & (win["bubble_overpressure"] == "none")].sort_values("T0(K)")
    bx.plot(w["T0(K)"], w["z_start_m"], color=COL[s], lw=1.4 * S, marker="o", ms=3 * S, zorder=3)

# %%
# Axes, labels and legends
ax.set_ylim(8, 0)
ax.set_xlim(1.38, 1.9)
ax.set_xticks([1.4, 1.5, 1.6, 1.7, 1.8, 1.9])
ax.set_xlabel("Bulk O/Si after one lava")
ax.set_ylabel("Depth below the lava surface (m)")
ax.grid(color=GRID, lw=0.5 * S)
ax.text(0.03, 0.03, f"$T_0$ = {T0:.0f} K", transform=ax.transAxes, ha="left", va="bottom", color=MUTED)
bx.set_ylim(12, 0)
bx.set_xlim(1555, 1840)
bx.set_xlabel("Starting temperature $T_0$ (K)")
bx.set_ylabel("Deepest reduction (m)")
bx.grid(color=GRID, lw=0.5 * S)
ax.text(0.97, 0.03, "a", transform=ax.transAxes, fontweight="bold", fontsize=10 * S, ha="right", va="bottom", color=INK)
bx.text(0.03, 0.03, "b", transform=bx.transAxes, fontweight="bold", fontsize=10 * S, ha="left", va="bottom", color=INK)

terrane_lines = []
for s in ORDER:
    terrane_lines.append(Line2D([], [], color=COL[s], lw=2 * S, label=s))
fig.legend(handles=terrane_lines, loc="upper center", ncol=7, frameon=False, bbox_to_anchor=(0.5, 0.0),
           handlelength=1.8, columnspacing=1.2)
handles_a = []
for bubble, line_style, label in BUB:
    handles_a.append(Line2D([], [], color=MUTED, lw=1.4 * S, ls=line_style, label=label))
fig.legend(handles=handles_a, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.07),
           handlelength=2.6, title="(a)", title_fontsize=8 * S)
handles_b = [Line2D([], [], color=MUTED, lw=1.4 * S, marker="o", ms=3 * S, label="Large bubbles")]
for bubble, line_style, label in BUB[1:]:
    handles_b.append(Patch(facecolor=BAND[bubble], edgecolor=MUTED, lw=0.9 * S, ls=line_style,
                           label=label.split(" (")[0] + ", all terranes"))
fig.legend(handles=handles_b, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.17),
           handlelength=2.6, title="(b)", title_fontsize=8 * S)

fig.savefig(folder + "figures/fig8_window.png", dpi=200, bbox_inches="tight", facecolor="white")
fig.savefig(folder + "figures/fig8_window.pdf", bbox_inches="tight", facecolor="white")
print("saved figures/fig8_window.png and .pdf")
