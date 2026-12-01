# %%
# Supplementary Fig. S1: effect of pressure (1-100 bar) on the melt, from MAGEMin
# Input: results/pressure/pressure_check.csv (run_pressure_check.py, MAGEMin)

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

R, DV_SOLID = 8.314, -3.42e-6          # J/mol/K; V_SiC - 3 V_graphite (m³/mol)
RHO_G = 3000 * 3.7 / 1e5               # bar per m

# %%
# Style
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
ORDER = ["HMg", "RB", "N-HMg", "HAl", "IHK", "LMg-HAl", "N-LMg"]
COL = {"HMg": "#2a78d6", "RB": "#eb6834", "N-HMg": "#1baf7a", "HAl": "#eda100", "IHK": "#e87ba4",
       "LMg-HAl": "#008300", "N-LMg": "#6250d6"}
LS = {"a(SiO2)_SiO2_l": "-", "a(MgO)_MgO_cr": (0, (4, 2)), "a(Na2O)_Na2O_l": (0, (1, 1.6))}     # line style
LAB = {"a(SiO2)_SiO2_l": "SiO$_2$", "a(MgO)_MgO_cr": "MgO", "a(Na2O)_Na2O_l": "Na$_2$O"}
S = 2.0
plt.rcParams.update({"font.family": "Arial", "font.size": 8 * S, "axes.edgecolor": INK, "axes.linewidth": 0.8 * S,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.spines.top": True,
                     "axes.spines.right": True, "xtick.major.size": 3.5 * S, "ytick.major.size": 3.5 * S,
                     "xtick.major.width": 0.8 * S, "ytick.major.width": 0.8 * S,
                     "xtick.minor.size": 2 * S, "xtick.minor.width": 0.6 * S})

# %%
# Data: depth limit of SiC at each pressure
d = pd.read_csv(folder + "results/pressure/pressure_check.csv")
d = d[d["converged"].fillna(False).astype(bool)]

z_SiC = []
for i in range(len(d)):
    T = d["T(K)"].iloc[i]
    P = d["P(bar)"].iloc[i]
    K = 10 ** thermo.logK("smelt_SiC", T) * np.exp(-DV_SOLID * (P - 1.0) * 1e5 / (R * T))
    z_SiC.append(np.sqrt(K * d["a(SiO2)_SiO2_l"].iloc[i]) / RHO_G)
d["z_SiC_m"] = z_SiC

# changes from 1 bar, for every terrane, reduction step and pressure
rows = []
for (sample, n), g in d.groupby(["Sample", "n_SiO2_removed"]):
    ref = g[g["P(bar)"] == 1.0]
    if ref.empty:
        continue
    ref = ref.iloc[0]
    for i in range(len(g)):
        r = g.iloc[i]
        row = {"Sample": sample, "n": n, "P": r["P(bar)"],
               "melt": 100 * (r["melt_frac"] - ref["melt_frac"]), "z": 100 * (r["z_SiC_m"] / ref["z_SiC_m"] - 1)}
        for column in LS:
            if column == "a(Na2O)_Na2O_l" and r["melt_source"] != "MAGEMin":
                row[column] = np.nan
            else:
                row[column] = np.log10(r[column]) - np.log10(ref[column])
        rows.append(row)
changes = pd.DataFrame(rows)


def largest(v):
    """Change of largest magnitude over the reduction steps (NaN ignored)."""
    v = v.dropna()
    if len(v) == 0:
        return np.nan
    return v.iloc[np.argmax(np.abs(v.values))]


# one curve per terrane: the reduction step with the largest change at each pressure
rows = []
for (sample, P), g in changes.groupby(["Sample", "P"]):
    row = {"Sample": sample, "P": P}
    for column in list(LS) + ["melt", "z"]:
        row[column] = largest(g[column])
    rows.append(row)
env = pd.DataFrame(rows)

# %%
# Figure
fig, axs = plt.subplots(1, 3, figsize=(9.6 * S, 3.4 * S), gridspec_kw={"wspace": 0.42})
for ax in axs:
    ax.axvspan(1, 10, color="#d9d9d4", lw=0, zorder=0)
for sample, g in env.groupby("Sample"):
    g = g.sort_values("P")
    for column in LS:
        axs[0].plot(g["P"], g[column], color=COL[sample], lw=1.2 * S, ls=LS[column])
    axs[1].plot(g["P"], g["melt"], color=COL[sample], lw=1.2 * S)
    axs[2].plot(g["P"], g["z"], color=COL[sample], lw=1.2 * S)

ylabels = ["Change in log activity", "Change in melt fraction (% points)", "Change in SiC depth limit (%)"]
for j in range(3):
    ax = axs[j]
    letter = "abc"[j]
    ax.set_xscale("log")
    ax.set_xlim(1, 100)
    ax.set_xlabel("Pressure (bar)")
    ax.set_ylabel(ylabels[j])
    ax.grid(color=GRID, lw=0.5 * S)
    ax.axhline(0, color=MUTED, lw=0.6 * S)
    if letter == "b":
        ax.text(0.04, 0.04, letter, transform=ax.transAxes, fontweight="bold", fontsize=10 * S, va="bottom", ha="left")
    else:
        ax.text(0.04, 0.96, letter, transform=ax.transAxes, fontweight="bold", fontsize=10 * S, va="top", ha="left")
    lo, hi = ax.get_ylim()
    ax.set_ylim(min(lo, 0) * 1.05, max(hi, 0) * 1.05)

terrane_lines = []
for s in ORDER:
    terrane_lines.append(Line2D([], [], color=COL[s], lw=2 * S, label=s))
fig.legend(handles=terrane_lines, loc="upper center", ncol=7, frameon=False, bbox_to_anchor=(0.5, 0.0),
           handlelength=1.8, columnspacing=1.2)
oxide_lines = []
for column in LS:
    oxide_lines.append(Line2D([], [], color=MUTED, lw=0.9 * S, ls=LS[column], label=LAB[column]))
fig.legend(handles=oxide_lines, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.08),
           handlelength=2.6, columnspacing=2.0, title="(a) oxide", title_fontsize=8 * S)
fig.savefig(folder + "figures/figS_pressure.png", dpi=200, bbox_inches="tight", facecolor="white")
fig.savefig(folder + "figures/figS_pressure.pdf", bbox_inches="tight", facecolor="white")

# %%
# Numbers for the caption
print("max |change| from 1 bar at 10 and 100 bar:")
for P in [10.0, 100.0]:
    rows = []
    for (sample, n), g in d.groupby(["Sample", "n_SiO2_removed"]):
        r1 = g[g["P(bar)"] == 1.0]
        rp = g[g["P(bar)"] == P]
        if len(r1) and len(rp):
            rows.append({"dlog_aSiO2": abs(np.log10(rp["a(SiO2)_SiO2_l"].iloc[0] / r1["a(SiO2)_SiO2_l"].iloc[0])),
                         "dmelt_pct": abs(100 * (rp["melt_frac"].iloc[0] - r1["melt_frac"].iloc[0])),
                         "dz_pct": abs(100 * (rp["z_SiC_m"].iloc[0] / r1["z_SiC_m"].iloc[0] - 1))})
    print(f"  {P:.0f} bar:", pd.DataFrame(rows).max().round(4).to_dict())
print("saved figures/figS_pressure.png and .pdf")
