# %%
# Supplementary Fig. S8: composition of the gas formed with SiC along the reduction paths (S-free), as the ratio
# of the partial pressure of each vapour to that of CO, against the SiO2 converted to SiC
# Input: results/isothermal/open_runs.csv (through isothermal_open_limits), results/cooling_lava/open_events.csv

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
import isothermal_open_limits

T0 = 1773.0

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
# Data
iso = isothermal_open_limits.load_paths()
iso = iso[(iso["S_treatment"] == "S_free") & (iso["T(K)"] == T0)]
ev = pd.read_csv(folder + "results/cooling_lava/open_events.csv")
ev = ev[(ev["S_treatment"] == "S_free") & (ev["T0(K)"] == T0)]


def other_vapours(p):
    """(Mg + K + SiO) / CO of each row."""
    return p[["r_Mg", "r_K", "r_SiO"]].fillna(0).sum(axis=1)


def cooling_xy(p, column):
    """Cooling lava: gas of row k against n_SiC of row k-1."""
    p = p.sort_values("step")
    return p["n_SiC"].to_numpy()[:-1], p[column].to_numpy()[1:]


fig, axs = plt.subplots(2, 2, figsize=(10.4 * S, 7.6 * S), sharex="col",
                        gridspec_kw={"hspace": 0.12, "wspace": 0.22})
(ax, bx), (cx, dx) = axs

for s in ORDER:
    c = COL[s]
    # isothermal paths
    p, reached = isothermal_open_limits.cut(iso[iso["Sample"] == s].sort_values("step"))
    ax.plot(p["n_SiC"], p["r_Na"], color=c, lw=1.6 * S)
    ax.plot(p["n_SiC"].iloc[-1], p["r_Na"].iloc[-1], "x", color=c, ms=5 * S, mew=1.2 * S)
    other = other_vapours(p)
    cx.plot(p["n_SiC"], other, color=c, lw=1.6 * S)
    cx.plot(p["n_SiC"].iloc[-1], other.iloc[-1], "x", color=c, ms=5 * S, mew=1.2 * S)
    # cooling lava
    x, y = cooling_xy(ev[ev["Sample"] == s], "r_Na")
    bx.plot(x, y, color=c, lw=1.6 * S)
    bx.plot(x[-1], y[-1], "x", color=c, ms=5 * S, mew=1.2 * S)
    q = ev[ev["Sample"] == s].sort_values("step")
    x = q["n_SiC"].to_numpy()[:-1]
    y = other_vapours(q).to_numpy()[1:]
    dx.plot(x, y, color=c, lw=1.6 * S)
    dx.plot(x[-1], y[-1], "x", color=c, ms=5 * S, mew=1.2 * S)

# %%
# Axes, labels and legend
for a in axs.flat:
    a.set_yscale("log")
    a.grid(color=GRID, lw=0.5 * S, which="major")
for a in [ax, bx]:
    a.set_ylim(1e-3, 5)
for a in [cx, dx]:
    a.set_ylim(1e-4, 1e-1)
for a in [ax, bx]:
    a.axhline(1, color=MUTED, lw=0.8 * S, ls=(0, (4, 2)))
    plt.setp(a.get_xticklabels(), visible=False)
ax.set_ylabel("Na / CO in the gas")
bx.set_ylabel("Na / CO in the gas")
cx.set_ylabel("(Mg + K + SiO) / CO in the gas")
dx.set_ylabel("(Mg + K + SiO) / CO in the gas")
for a in [cx, dx]:
    a.set_xlabel("SiO$_2$ converted to SiC (mol per kg of initial lava)")
ax.set_xlim(0, None)
bx.set_xlim(0, None)
labels = [[ax, "a", "isothermal, 1773 K"], [bx, "b", "cooling lava, $T_0$ = 1773 K"],
          [cx, "c", "isothermal, 1773 K"], [dx, "d", "cooling lava, $T_0$ = 1773 K"]]
for a, letter, text in labels:
    a.text(0.03, 0.96, letter, transform=a.transAxes, fontweight="bold", fontsize=10 * S, va="top")
    a.text(0.10, 0.955, text, transform=a.transAxes, va="top", color=MUTED)
handles = []
for s in ORDER:
    handles.append(Line2D([], [], color=COL[s], lw=2 * S, label=s))
handles.append(Line2D([], [], color=MUTED, lw=0, marker="x", ms=5 * S, mew=1.2 * S, label="end of the path"))
fig.legend(handles=handles, loc="upper center", ncol=8, frameon=False, bbox_to_anchor=(0.5, 0.04))
fig.savefig(folder + "figures/figS_gas_paths.png", dpi=200, bbox_inches="tight", facecolor="white")
fig.savefig(folder + "figures/figS_gas_paths.pdf", bbox_inches="tight", facecolor="white")

# %%
# Numbers for the caption
rows = []
for s in ORDER:
    p, reached = isothermal_open_limits.cut(iso[iso["Sample"] == s].sort_values("step"))
    rows.append({"Sample": s, "iso_Na_max": p["r_Na"].max(), "iso_oth_max": other_vapours(p).max(),
                 "cool_Na_max": cooling_xy(ev[ev["Sample"] == s], "r_Na")[1].max(),
                 "cool_oth_max": other_vapours(ev[ev["Sample"] == s]).max()})
print(pd.DataFrame(rows).round(3).to_string(index=False))
print("saved figures/figS_gas_paths.png and .pdf")
