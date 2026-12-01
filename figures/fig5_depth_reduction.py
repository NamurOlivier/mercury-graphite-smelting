# %%
# Figure 5: maximum reduction against depth, isothermal paths at 1773 K (S-free)
# Input: results/isothermal/open_runs.csv (through isothermal_open_limits)
# Output: figures/fig5_depth_reduction.png/.pdf and results/depth/open_depths_vs_T.csv (depth where SiC starts,
#   z_start, and depth above which the melt reaches the end of the path, z_full, 1573-1823 K)

import os
import sys

import numpy as np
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
sys.path.append(folder)
import isothermal_open_limits

T0 = 1773.0
SF = "S_free"
RHO_G = 3000 * 3.7 / 1e5                 # bar per m
Z = np.linspace(0, 8, 460)               # depths of panel (a) (m)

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

# %%
# Data and depth profile
paths = isothermal_open_limits.load_paths()


def profile(n, pCO, O_Si, n_end):
    """O/Si reached at each depth Z."""
    keep = n <= n_end + 1e-9
    n = n[keep]
    z_path = pCO[keep] / RHO_G
    O_Si = O_Si[keep]
    if len(z_path) > 5:
        # remove single-step MAGEMin glitches (running median of 5)
        z_path = pd.Series(z_path).rolling(5, center=True, min_periods=1).median().values
    out = np.full_like(Z, np.nan)
    for i in range(len(Z)):
        z = Z[i]
        if z > z_path[0]:
            continue
        below = np.where(z_path < z)[0]
        if len(below) == 0:
            out[i] = O_Si[-1]
        else:
            j = below[0]
            out[i] = np.interp(z, [z_path[j], z_path[j - 1]], [O_Si[j], O_Si[j - 1]])
    return out


def total_gas_pressure(p):
    """Total pressure of the gas: CO plus the vapours, pCO (1 + r_Na + r_K + r_Mg + r_SiO + r_SiS)."""
    return p["pCO_SiC"] * (1 + p[["r_Na", "r_K", "r_Mg", "r_SiO", "r_SiS"]].fillna(0).sum(axis=1))


fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.6 * S, 4.2 * S), gridspec_kw={"width_ratios": [1.6, 1], "wspace": 0.3})
ax.axvspan(1.1, 1.3, color="#d9d9d4", lw=0, zorder=0)

# %%
# (a) O/Si against depth at 1773 K
for s in ORDER:
    q = paths[(paths["Sample"] == s) & (paths["S_treatment"] == SF) & (paths["T(K)"] == T0)].sort_values("step")
    p, reached = isothermal_open_limits.cut(q)
    P_tot = total_gas_pressure(p)
    O_Si_depth = profile(p["n_SiC"].values, P_tot.values, p["O_Si_bulk"].values, p["n_SiC"].values[-1])
    ax.plot(O_Si_depth, Z, color=COL[s], lw=1.4 * S, ls="-")

# %%
# (b) Depth where SiC starts to form against temperature
BUB = {"100um": [0.07, (0, (5, 1.5, 1, 1.5)), "Bubble radius 100 µm (0.07 bar)"],
       "30um": [0.233, (0, (1, 1.6)), "Bubble radius 30 µm (0.23 bar)"]}
rows = []
for s in ORDER:
    for T in sorted(paths["T(K)"].unique()):
        q = paths[(paths["Sample"] == s) & (paths["S_treatment"] == SF) & (paths["T(K)"] == T)].sort_values("step")
        p, reached = isothermal_open_limits.cut(q)
        if not len(p):
            continue
        P_tot = total_gas_pressure(p).to_numpy()
        P_tot = pd.Series(P_tot).rolling(5, center=True, min_periods=1).median().to_numpy()
        row = {"Sample": s, "T": T, "z_start": P_tot[0] / RHO_G, "z_full": P_tot.min() / RHO_G}
        for k in BUB:
            dP = BUB[k][0]
            row["z_start_" + k] = max(P_tot[0] - dP, 0) / RHO_G
        for k in BUB:
            dP = BUB[k][0]
            row["z_full_" + k] = max(P_tot.min() - dP, 0) / RHO_G
        rows.append(row)
zz = pd.DataFrame(rows)

# small bubbles: envelope (min-max over the seven lavas) as a grey band outlined in the bubble's line style
BAND = {"100um": "#c9c8c2", "30um": "#e6e5df"}
for k in BUB:
    line_style = BUB[k][1]
    env = zz.groupby("T")["z_start_" + k].agg(["min", "max"]).reset_index()
    bx.fill_between(env["T"], env["min"], env["max"], color=BAND[k], lw=0, zorder=1)
    for column in ["min", "max"]:
        bx.plot(env["T"], env[column], color=MUTED, lw=0.9 * S, ls=line_style, dash_capstyle="round", zorder=2)
for s in ORDER:
    e = zz[zz["Sample"] == s].sort_values("T")
    bx.plot(e["T"], e["z_start"], color=COL[s], lw=1.4 * S, marker="o", ms=3 * S, zorder=3)
bx.set_ylim(11.5, 0)
bx.set_xlabel("Temperature (K)")
bx.set_ylabel("Depth at which SiC starts to form (m)")
bx.grid(color=GRID, lw=0.5 * S)
bubble_handles = [Line2D([], [], color=MUTED, lw=1.4 * S, marker="o", ms=3 * S, label="Large bubbles")]
for k in BUB:
    bubble_handles.append(Patch(facecolor=BAND[k], edgecolor=MUTED, lw=0.9 * S, ls=BUB[k][1],
                                label=BUB[k][2] + ", all terranes"))
zz.round(3).to_csv(folder + "results/depth/open_depths_vs_T.csv", index=False)

# %%
# Axes, labels and legends
ax.text(0.03, 0.03, "a", transform=ax.transAxes, fontweight="bold", fontsize=10 * S, va="bottom", color=INK)
bx.text(0.97, 0.97, "b", transform=bx.transAxes, fontweight="bold", fontsize=10 * S, va="top", ha="right", color=INK)
ax.set_ylim(7.4, 0)
ax.set_xlim(0.6, 1.95)
ax.set_xlabel("Bulk O/Si reached")
ax.set_ylabel("Depth below the lava surface (m)")
ax.grid(color=GRID, lw=0.5 * S)
ax.text(1.2, 7.35, "MESSENGER\nGRS", ha="center", va="bottom", color=INK)
ax.text(0.97, 0.97, f"{T0:.0f} K", transform=ax.transAxes, ha="right", va="top", color=MUTED)

terrane_lines = []
for s in ORDER:
    terrane_lines.append(Line2D([], [], color=COL[s], lw=2 * S, label=s))
fig.legend(handles=terrane_lines, loc="upper center", ncol=7, frameon=False, bbox_to_anchor=(0.5, 0.02),
           columnspacing=1.2, handlelength=1.6)
fig.legend(handles=bubble_handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.04),
           handlelength=2.6)

fig.savefig(folder + "figures/fig5_depth_reduction.png", dpi=200, bbox_inches="tight", facecolor="white")
fig.savefig(folder + "figures/fig5_depth_reduction.pdf", bbox_inches="tight", facecolor="white")
print("saved figures/fig5_depth_reduction.png and .pdf")
