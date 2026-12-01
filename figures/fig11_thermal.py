# %%
# Figure 11: cooling of a lava flow on Mercury and the time available for smelting at each depth
# Input: results/thermal/flow_cooling.csv (thermal_flow_1d.py); panel (a) is recomputed (1 s)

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
import thermal_flow_1d

INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
S = 2.0
plt.rcParams.update({"font.family": "Arial", "font.size": 8 * S, "axes.edgecolor": INK, "axes.linewidth": 0.8 * S,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "xtick.major.size": 3.5 * S, "ytick.major.size": 3.5 * S, "xtick.minor.size": 2 * S,
                     "ytick.minor.size": 2 * S, "xtick.major.width": 0.8 * S, "ytick.major.width": 0.8 * S,
                     "xtick.minor.width": 0.6 * S, "ytick.minor.width": 0.6 * S})
HOUR = 3600.0
D_SI = 1e-11              # diffusivity of Si (m²/s)

fig, (ax, bx) = plt.subplots(1, 2, figsize=(8.4 * S, 4.2 * S), gridspec_kw={"wspace": 0.28, "width_ratios": [1, 1.15]})

# %%
# (a) Temperature against time, 5 m HAl flow
r = thermal_flow_1d.run("HAl", 5.0, 1773.0)
depths = [[0.01, "1 cm"], [0.1, "10 cm"], [0.5, "0.5 m"], [1.0, "1 m"], [2.0, "2 m"], [4.0, "4 m"]]
colours = plt.cm.viridis(np.linspace(0.05, 0.85, len(depths)))
t = r["t"]
for j in range(len(depths)):
    depth, label = depths[j]
    i = int(np.argmin(np.abs(r["z"] - depth)))
    ax.plot(np.maximum(t[1:], 1) / HOUR, r["T"][1:, i], color=colours[j], lw=1.6 * S, label=label)
ax.axhline(r["T50"], color=INK, lw=0.9 * S, ls=(0, (4, 2)))
ax.text(1.2e-3, r["T50"] + 8, f"50 wt% crystals ({r['T50']:.0f} K)", color=INK, va="bottom")
ax.set_xscale("log")
ax.set_xlim(1e-3, 5e3)
ax.set_ylim(1250, 1860)
ax.set_xlabel("Time after emplacement (h)")
ax.set_ylabel("Temperature (K)")
ax.legend(title="depth", frameon=False, loc="lower left")
ax.grid(color=GRID, lw=0.5 * S, which="major")
ax.text(0.03, 0.97, "HAl, 5 m flow, $T_0$ = 1773 K", transform=ax.transAxes, ha="left", va="top", color=MUTED)

# %%
# (b) Time above T50 against depth
d = pd.read_csv(folder + "results/thermal/flow_cooling.csv")
d = d[(d["T0(K)"] == 1773) & (d["k_lava"] == thermal_flow_1d.K_LAVA)]
# 5 m flows: table depth x terrane, in hours
five = d[d["H_flow_m"] == 5].pivot(index="depth_m", columns="Sample", values="t_above_T50_s").dropna(how="all") / HOUR
bx.fill_betweenx(five.index, five.min(axis=1), five.max(axis=1), color="#eda100", alpha=0.25, lw=0)
bx.plot(five["HAl"], five.index, color="#c98500", lw=1.8 * S, marker="o", ms=3 * S)
# HAl flows 1, 2 and 10 m thick
for H, line_style in [[1.0, (0, (1, 1.5))], [2.0, (0, (5, 1.5, 1, 1.5))], [10.0, (0, (4, 2))]]:
    e = d[(d["H_flow_m"] == H) & (d["Sample"] == "HAl")].set_index("depth_m")["t_above_T50_s"].dropna() / HOUR
    bx.plot(e.values, e.index, color=INK, lw=1.0 * S, ls=line_style)
# depths of full and half heat-limited reduction at T0 = 1773 K (S-free, large bubbles), deepest terrane
win = pd.read_csv(folder + "results/depth/open_window.csv")
win = win[(win["T0(K)"] == 1773) & (win["S_treatment"] == "S_free") & (win["bubble_overpressure"] == "none")]
z_full = win["z_end_m"].max()
prof = pd.read_csv(folder + "results/depth/open_profiles.csv")
prof = prof[(prof["T0(K)"] == 1773) & (prof["S_treatment"] == "S_free") & (prof["bubble_overpressure"] == "none")]
z_half = 0.0
for s, g in prof.groupby("Sample"):
    o = g.sort_values("depth_m")
    half = o["O_Si"].max() - (o["O_Si"].max() - o["O_Si"].min()) / 2
    z_half = max(z_half, o.loc[o["O_Si"] <= half, "depth_m"].max())
bx.axhspan(1e-3, z_full, color="#2a78d6", alpha=0.10, lw=0)
bx.axhspan(z_full, z_half, color="#2a78d6", alpha=0.04, lw=0)
print(f"shading: full reduction to {z_full:.3f} m, half to {z_half:.3f} m")
bx.text(4e3, 0.03, "full heat-limited\nreduction", ha="right", va="center", color="#1d5aa3")
bx.text(4e3, 0.26, "half heat-limited\nreduction", ha="right", va="center", color="#1d5aa3")
# time for Si to diffuse over half the spacing λ between graphite grains
for lam, label in [[10e-6, "λ = 10 µm"], [100e-6, "100 µm"], [1e-3, "1 mm"]]:
    t_lam = lam ** 2 / (4 * D_SI) / HOUR
    bx.axvline(t_lam, color=MUTED, lw=0.9 * S, ls=(0, (2, 2)))
    bx.text(t_lam / 1.15, 1.2e-3, label, rotation=90, va="top", ha="right", color=MUTED)
# slag experiments
bx.axvline(8.0, color="#b3261e", lw=1.2 * S)
bx.text(8.0 * 1.25, 1.2e-3, "half equilibrium in\nslag experiments", va="top", ha="left", color="#b3261e")
bx.set_xscale("log")
bx.set_yscale("log")
bx.set_xlim(1e-4, 5e3)
bx.set_ylim(5.0, 1e-3)
bx.set_xlabel("Time spent above 50 wt% crystals (h)")
bx.set_ylabel("Depth below the flow surface (m)")
bx.grid(color=GRID, lw=0.5 * S, which="major")
handles = [Line2D([], [], color="#c98500", lw=1.8 * S, marker="o", ms=3 * S, label="5 m flow (HAl; band: all terranes)"),
           Line2D([], [], color=INK, lw=1.0 * S, ls=(0, (1, 1.5)), label="1 m flow"),
           Line2D([], [], color=INK, lw=1.0 * S, ls=(0, (5, 1.5, 1, 1.5)), label="2 m flow"),
           Line2D([], [], color=INK, lw=1.0 * S, ls=(0, (4, 2)), label="10 m flow"),
           Line2D([], [], color=MUTED, lw=0.9 * S, ls=(0, (2, 2)), label="Si diffusion over λ/2")]
bx.legend(handles=handles, frameon=False, loc="lower left")

for a, letter in [[ax, "a"], [bx, "b"]]:
    a.text(-0.12, 1.02, letter, transform=a.transAxes, fontweight="bold", fontsize=10 * S, va="bottom")
fig.savefig(folder + "figures/fig11_thermal.png", dpi=200, bbox_inches="tight", facecolor="white")
fig.savefig(folder + "figures/fig11_thermal.pdf", bbox_inches="tight", facecolor="white")
print("saved figures/fig11_thermal.png and .pdf")
