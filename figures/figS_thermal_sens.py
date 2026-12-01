# %%
# Supplementary Fig. S14: sensitivity of the cooling of a 5 m-thick lava flow to (a) the starting temperature T0
# (1573-1823 K, k = 1.5 W/m/K) and (b) the thermal conductivity of the lava (1.5 W/m/K dense, 0.75 W/m/K
# vesicular, T0 = 1773 K).
# Input: results/thermal/flow_cooling.csv (thermal_flow_1d.py)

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

INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
S = 2.0
plt.rcParams.update({"font.family": "Arial", "font.size": 8 * S, "axes.edgecolor": INK, "axes.linewidth": 0.8 * S,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "xtick.major.size": 3.5 * S, "ytick.major.size": 3.5 * S, "xtick.minor.size": 2 * S,
                     "ytick.minor.size": 2 * S, "xtick.major.width": 0.8 * S, "ytick.major.width": 0.8 * S,
                     "xtick.minor.width": 0.6 * S, "ytick.minor.width": 0.6 * S})
HOUR = 3600.0

# %%
# Data
d = pd.read_csv(folder + "results/thermal/flow_cooling.csv")
d = d[d["H_flow_m"] == 5]
d["h"] = d["t_above_T50_s"] / HOUR


def draw(a, sub, colour, label):
    """Band (range of the terranes) and HAl line of the time above T50 against depth; returns a legend handle."""
    p = sub.pivot(index="depth_m", columns="Sample", values="h").dropna(how="all")
    a.fill_betweenx(p.index, p.min(axis=1), p.max(axis=1), color=colour, alpha=0.18, lw=0)
    a.plot(p["HAl"], p.index, color=colour, lw=1.8 * S, marker="o", ms=2.6 * S)
    return Line2D([], [], color=colour, lw=1.8 * S, marker="o", ms=2.6 * S, label=label)


fig, (ax, bx) = plt.subplots(1, 2, figsize=(13.0 * S, 5.4 * S), sharey=True, gridspec_kw={"wspace": 0.08})

# (a) starting temperature
colours = plt.cm.inferno(np.linspace(0.15, 0.75, 4))
handles = []
T0s = [1573.0, 1673.0, 1773.0, 1823.0]
for j in range(4):
    sub = d[(d["T0(K)"] == T0s[j]) & (d["k_lava"] == 1.5)]
    handles.append(draw(ax, sub, colours[j], f"$T_0$ = {T0s[j]:.0f} K"))
ax.legend(handles=handles, frameon=False, loc="lower left")
ax.text(0.97, 0.97, "5 m flow, k = 1.5 W m$^{-1}$ K$^{-1}$", transform=ax.transAxes, ha="right", va="top", color=MUTED)

# (b) conductivity of the lava
handles = [draw(bx, d[(d["T0(K)"] == 1773) & (d["k_lava"] == 1.5)], "#2a78d6", "k = 1.5 W m$^{-1}$ K$^{-1}$ (dense)"),
           draw(bx, d[(d["T0(K)"] == 1773) & (d["k_lava"] == 0.75)], "#eb6834",
                "k = 0.75 W m$^{-1}$ K$^{-1}$ (vesicular)")]
bx.legend(handles=handles, frameon=False, loc="lower left")
bx.text(0.97, 0.97, "5 m flow, $T_0$ = 1773 K", transform=bx.transAxes, ha="right", va="top", color=MUTED)

for a, letter, x in [[ax, "a", -0.14], [bx, "b", -0.02]]:
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xlim(1e-3, 1e4)
    a.set_xlabel("Time above 50 wt% crystals (h)")
    a.grid(color=GRID, lw=0.5 * S, which="major")
    a.text(x, 1.02, letter, transform=a.transAxes, fontweight="bold", fontsize=10 * S, va="bottom")
ax.set_ylim(5.0, 1e-3)
ax.set_ylabel("Depth below the flow surface (m)")
fig.savefig(folder + "figures/figS_thermal_sens.png", dpi=200, bbox_inches="tight", facecolor="white")
fig.savefig(folder + "figures/figS_thermal_sens.pdf", bbox_inches="tight", facecolor="white")

# %%
# Numbers for the text and caption (metaluminous terranes; N-LMg separately)
for (T0, k), g in d.groupby(["T0(K)", "k_lava"]):
    p = g.pivot(index="depth_m", columns="Sample", values="h")
    m = p.drop(columns="N-LMg")
    parts = []
    for z in [0.01, 0.1, 0.17, 1.0]:
        parts.append(f"{z:g} m {m.loc[z].min():.3g}-{m.loc[z].max():.3g} h (N-LMg {p.loc[z, 'N-LMg']:.3g})")
    print(f"T0={T0:.0f} k={k}: " + " | ".join(parts))
print("saved figures/figS_thermal_sens.png and .pdf")
