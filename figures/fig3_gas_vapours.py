# %%
# Figure 3: gas released at the onset of SiC formation (S-free compositions)
# Input: results/isothermal/open_runs.csv (through isothermal_open_limits.load_paths())
# Output: figures/fig3_gas_vapours.png/.pdf or figures/figS_gas_molfrac.png/.pdf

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
import thermo
import isothermal_open_limits

MOLFRAC = False                                  # True: Supplementary Fig. S6 (mole fractions)
if len(sys.argv) > 1 and sys.argv[1] == "molfrac":
    MOLFRAC = True

VAP = ["Na", "SiO", "Mg", "K", "CO2"]

# %%
# Style
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
VCOL = {"Na": "#e87ba4", "SiO": "#eda100", "Mg": "#1baf7a", "K": "#6250d6", "CO2": "#52514e", "SiS": "#2a78d6"}
S = 2.0
plt.rcParams.update({"font.family": "Arial", "font.size": 8 * S, "axes.edgecolor": INK, "axes.linewidth": 0.8 * S,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.spines.top": True,
                     "axes.spines.right": True, "xtick.major.size": 3.5 * S, "ytick.major.size": 3.5 * S,
                     "xtick.major.width": 0.8 * S, "ytick.major.width": 0.8 * S,
                     "xtick.minor.size": 2 * S, "ytick.minor.size": 2 * S})

# %%
# Data: gas at the onset of reduction
paths = isothermal_open_limits.load_paths()
paths_Sfree = paths[paths["S_treatment"] == "S_free"]
paths_Scorr = paths[paths["S_treatment"] == "S_corrected"]


def onset(df, with_sis=False):
    """Gas at the onset of reduction (first step of each path)."""
    f = df.sort_values("step").groupby(["Sample", "T(K)"]).first().reset_index()
    # CO2 from 2CO = C + CO2 at the CO pressure of SiC formation: pCO2/pCO = K pCO
    r_CO2 = []
    for i in range(len(f)):
        T = f["T(K)"].iloc[i]
        pCO = f["pCO_SiC"].iloc[i]
        r_CO2.append(10 ** float(thermo.logK("CO_disprop", T)) * pCO)
    f["r_CO2"] = r_CO2

    columns = []
    for v in VAP:
        columns.append("r_" + v)
    if with_sis:
        columns.append("r_SiS")
    f[columns] = f[columns].fillna(0.0)
    if MOLFRAC:
        total = 1 + f[columns].sum(axis=1)
        f[columns] = f[columns].div(total, axis=0)
        f["r_CO"] = 1 / total
    return f


fig, ax = plt.subplots(figsize=(4.4 * S, 3.6 * S))

# %%
# Vapours (S-free compositions)
first = onset(paths_Sfree)
handles = []
label_shift = {"Na": 1.5, "SiO": 0.65, "K": 1.6, "CO2": 0.6}
label_text = {"CO2": "CO$_2$"}
for v in VAP:
    f = first[first["r_" + v] > 0]
    g = f.groupby("T(K)")["r_" + v]
    T = g.min().index
    lo = 100 * g.min()
    hi = 100 * g.max()
    med = 100 * g.median()
    ax.fill_between(T, lo, hi, color=VCOL[v], alpha=0.25, lw=0)
    ax.plot(T, med, color=VCOL[v], lw=1.6 * S)
    handles.append(Line2D([], [], color=VCOL[v], lw=1.6 * S, label=label_text.get(v, v)))

# SiS: S-corrected compositions, dashed
first_S = onset(paths_Scorr, with_sis=True)
g = first_S[first_S["r_SiS"] > 0].groupby("T(K)")["r_SiS"]
T = g.min().index
lo = 100 * g.min()
hi = 100 * g.max()
med = 100 * g.median()
ax.fill_between(T, lo, hi, color=VCOL["SiS"], alpha=0.15, lw=0)
ax.plot(T, med, color=VCOL["SiS"], lw=1.6 * S, ls=(0, (5, 2)))
handles.append(Line2D([], [], color=VCOL["SiS"], lw=1.6 * S, ls=(0, (5, 2)), label="SiS (S-corrected compositions)"))

ax.set_yscale("log")
ax.set_ylim(1e-3, 3e2)
ax.set_xlim(1573, 1823)
ax.set_xlabel("Temperature (K)")

if MOLFRAC:
    # CO: the rest of the gas (S-free compositions)
    g = first.groupby("T(K)")["r_CO"]
    ax.fill_between(g.min().index, 100 * g.min(), 100 * g.max(), color=INK, alpha=0.15, lw=0)
    ax.plot(g.median().index, 100 * g.median(), color=INK, lw=1.6 * S)
    handles.insert(0, Line2D([], [], color=INK, lw=1.6 * S, label="CO"))
    ax.set_ylabel("Mole fraction in the gas (%)")
else:
    ax.set_ylabel("Vapour pressure / $p_\\mathrm{CO}$ (%)")
ax.grid(color=GRID, lw=0.5 * S)
if MOLFRAC:
    # notes in the gap between CO and the vapours, right side
    ax.set_ylim(1e-3, 150)
    ax.text(1815, 40, "onset of reduction", ha="right", va="center", color=MUTED)
else:
    ax.text(0.03, 0.97, "onset of reduction", transform=ax.transAxes, ha="left", va="top", color=MUTED)

ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=4, frameon=False,
          handlelength=1.8, columnspacing=1.4)

# %%
if MOLFRAC:
    name = "figS_gas_molfrac"
else:
    name = "fig3_gas_vapours"
fig.savefig(folder + "figures/" + name + ".png", dpi=200, bbox_inches="tight", facecolor="white")
fig.savefig(folder + "figures/" + name + ".pdf", bbox_inches="tight", facecolor="white")
print("saved figures/" + name + ".png and .pdf")

if MOLFRAC:
    # numbers for the caption
    for v in VAP + ["CO"]:
        print(v, "%.3g-%.3g %%" % (100 * first["r_" + v].min(), 100 * first["r_" + v].max()))
    print("SiS", "%.3g-%.3g %%" % (100 * first_S["r_SiS"][first_S["r_SiS"] > 0].min(), 100 * first_S["r_SiS"].max()))
