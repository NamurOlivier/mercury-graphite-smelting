# %%
# Supplementary Fig. S7: gas formed if SiC does not form (S-free, central activities)
# Input: results/thresholds/vapour_only_gas.csv (vapour_only_gas.py)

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
# colours as in Fig. 2 (SiC orange, SiO yellow, Na pink, Mg green, K purple); CO dark, vapour-only gas blue
COL = {"SiC": "#eb6834", "vap": "#2a78d6", "CO": INK, "SiO": "#eda100", "Na": "#e87ba4", "Mg": "#1baf7a",
       "K": "#6250d6"}
S = 2.0
plt.rcParams.update({"font.family": "Arial", "font.size": 8 * S, "axes.edgecolor": INK, "axes.linewidth": 0.8 * S,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "xtick.major.size": 3.5 * S, "ytick.major.size": 3.5 * S, "xtick.minor.size": 2 * S,
                     "ytick.minor.size": 2 * S, "xtick.major.width": 0.8 * S, "ytick.major.width": 0.8 * S,
                     "xtick.minor.width": 0.6 * S, "ytick.minor.width": 0.6 * S})

# %%
# Data
d = pd.read_csv(folder + "results/thresholds/vapour_only_gas.csv")
d = d[d["T(K)"] <= 1823]
meta = d[d["Sample"] != "N-LMg"]
nlmg = d[d["Sample"] == "N-LMg"].set_index("T(K)").sort_index()


def geometric_middle(v):
    """Geometric middle of the range of positive values: sqrt(min x max)."""
    return np.exp(np.log(v.min() * v.max()) / 2)


def plain_number(value, position):
    """Tick labels as plain numbers (0.1, 1, 10) on a log axis."""
    return f"{value:g}"


fig, (ax, bx) = plt.subplots(1, 2, figsize=(8.4 * S, 4.2 * S), gridspec_kw={"wspace": 0.3})

# %%
# (a) Depth below which no bubble can form
for column, key in [["depth_SiC_m", "SiC"], ["depth_m", "vap"]]:
    g = meta.groupby("T(K)")[column]
    ax.fill_between(g.min().index, g.min(), g.max(), color=COL[key], alpha=0.25, lw=0)
    ax.plot(g.min().index, g.apply(geometric_middle), color=COL[key], lw=2 * S)
    ax.plot(nlmg.index, nlmg[column], color=COL[key], lw=1.5 * S, ls=(0, (4, 2)))
ax.set_yscale("log")
ax.set_ylim(15, 0.05)
ax.yaxis.set_major_formatter(plt.FuncFormatter(plain_number))
ax.set_xlim(1573, 1823)
ax.set_xlabel("Temperature (K)")
ax.set_ylabel("Depth below the lava surface (m)")
ax.grid(color=GRID, lw=0.5 * S, which="major")
ax.legend(handles=[Line2D([], [], color=COL["SiC"], lw=2 * S, label="SiC formation"),
                   Line2D([], [], color=COL["vap"], lw=2 * S, label="all vapours, no SiC"),
                   Line2D([], [], color=MUTED, lw=1.5 * S, ls=(0, (4, 2)), label="N-LMg")],
          frameon=False, loc="lower right")

# %%
# (b) Composition of the gas formed without SiC
for v in ["CO", "SiO", "Na", "Mg", "K"]:
    g = meta.groupby("T(K)")["x_" + v]
    bx.fill_between(g.min().index, g.min(), g.max(), color=COL[v], alpha=0.25, lw=0)
    bx.plot(g.mean().index, g.mean(), color=COL[v], lw=2 * S, label=v)
    bx.plot(nlmg.index, nlmg["x_" + v], color=COL[v], lw=1.5 * S, ls=(0, (4, 2)))
bx.set_xlim(1573, 1823)
bx.set_ylim(0, 0.7)
bx.set_xlabel("Temperature (K)")
bx.set_ylabel("Mole fraction in the gas (no SiC)")
bx.grid(color=GRID, lw=0.5 * S, which="major")
bx.legend(frameon=False, loc="upper left", ncol=3)

for a, letter in [[ax, "a"], [bx, "b"]]:
    a.text(-0.14, 1.02, letter, transform=a.transAxes, fontweight="bold", fontsize=10 * S, va="bottom")
fig.savefig(folder + "figures/figS_vapour_only.png", dpi=200, bbox_inches="tight", facecolor="white")
fig.savefig(folder + "figures/figS_vapour_only.pdf", bbox_inches="tight", facecolor="white")
print("saved figures/figS_vapour_only.png and .pdf")
