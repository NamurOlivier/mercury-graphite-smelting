# %%
# Figure 1: metal-oxide buffers, SiC saturation and graphite-CO isobars at 1 bar (thermo.py, JANAF), with the
# oxygen fugacity of Mercury's interior (IW-5.4 to -6.5; Namur et al.
# Output: figures/fig1_redox_buffers.png and .pdf

import os
import sys

import numpy as np
import matplotlib.pyplot as plt

if "__file__" in globals():
    folder = os.path.dirname(os.path.abspath(__file__))
else:
    folder = os.getcwd()
while not os.path.exists(os.path.join(folder, "thermo.py")) and folder != "/":
    folder = os.path.dirname(folder)
folder = folder + "/"
sys.path.append(folder)
import thermo

# %%
# Style
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#d9d8d4"
COL = {"K_K2O": "#6250d6", "Na_Na2O": "#e87ba4", "IW": "#0b0b0b",
       "Si_SiO2": "#2a78d6", "Mg_MgO": "#1baf7a", "SiC": "#eb6834", "band": "#eda100",
       "Al_Al2O3": "#8a6d00", "Ca_CaO": "#1a9aa6"}
S = 2.0                              # scale factor
plt.rcParams.update({"font.family": "Arial", "mathtext.fontset": "custom", "mathtext.rm": "Arial",
                     "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold", "font.size": 8 * S,
                     "axes.edgecolor": INK, "axes.linewidth": 0.8 * S,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "xtick.direction": "in",
                     "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
                     "xtick.major.size": 3.5 * S, "ytick.major.size": 3.5 * S,
                     "xtick.major.width": 0.8 * S, "ytick.major.width": 0.8 * S})

TMIN, TMAX = 1273.0, 1873.0
YMIN, YMAX = -44.0, -6.0            # -44: Ca-CaO visible from 1273 K; -6: IW visible up to 1873 K
T = np.linspace(TMIN, TMAX, 241)

fig, ax = plt.subplots(figsize=(5.4 * S, 3.9 * S))
ax.set_xlim(TMIN, TMAX)
ax.set_ylim(YMIN, YMAX)

# %%
# Graphite-CO isobars
isobars = [[1e3, "1 kbar"], [10, "10 bar"], [0.1, "100 mbar"], [1e-3, "1 mbar"], [1e-5, "0.01 mbar"],
           [1e-7, "0.0001 mbar"]]
for pCO, label in isobars:
    y = thermo.logfO2_CCO(T, pCO)
    ax.plot(T, y, ls=(0, (4, 3)), lw=0.7 * S, color=MUTED, zorder=2)
    if YMIN + 1 < y[-1] < YMAX - 0.5:
        if pCO == 1e3:
            ax.text(TMAX - 6, y[-1] - 0.45, label, ha="right", va="top", fontsize=6.5 * S, color=MUTED)
        else:
            ax.text(TMAX - 6, y[-1] + 0.45, label, ha="right", va="bottom", fontsize=6.5 * S, color=MUTED)

# Mercury's interior
ax.fill_between(T, thermo.logfO2_from_dIW(-6.5, T), thermo.logfO2_from_dIW(-5.4, T), color=COL["band"], alpha=0.35,
                lw=0, zorder=1, label="Mercury interior, IW−5.4 to −6.5\n(Namur et al. 2016, 2026)")

# %%
# Metal-oxide buffers (1 bar, pure phases) and SiC saturation
aSi_SiC = 10 ** thermo.log_aSi_SiC_saturation(T)
buffers = [
    ["K_K2O", thermo.logfO2_metal_oxide("K_K2O", T), "K–K$_2$O"],
    ["Na_Na2O", thermo.logfO2_metal_oxide("Na_Na2O", T), "Na–Na$_2$O"],
    ["IW", thermo.logfO2_IW_oneill(T), "Fe–wüstite (IW)"],
    ["Si_SiO2", thermo.logfO2_SiSiO2(T), "Si–SiO$_2$"],
    ["Mg_MgO", thermo.logfO2_metal_oxide("Mg_MgO", T), "Mg–MgO"],
    ["Al_Al2O3", thermo.logfO2_metal_oxide("Al_Al2O3", T), "Al–Al$_2$O$_3$"],
    ["Ca_CaO", thermo.logfO2_metal_oxide("Ca_CaO", T), "Ca–CaO"],
    ["SiC", thermo.logfO2_SiSiO2(T, aSi=aSi_SiC), "SiC + SiO$_2$ + graphite"],
]
for key, y, label in buffers:
    ax.plot(T, y, lw=1.4 * S, color=COL[key], label=label, zorder=3)
ax.plot([], [], ls=(0, (4, 3)), lw=0.7 * S, color=MUTED, label="graphite–CO at the $p_\\mathrm{CO}$ marked")

ax.set_xlabel("Temperature [K]")
ax.set_ylabel(r"log $f_\mathrm{O_2}$")
ax.grid(color=GRID, lw=0.5 * S)
# legend below the axes: the Al-Al2O3 and Ca-CaO curves run through the lower right of the plot
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=6.5 * S, frameon=False)

# %%
fig.savefig(folder + "figures/fig1_redox_buffers.png", dpi=200, bbox_inches="tight", facecolor="white")
fig.savefig(folder + "figures/fig1_redox_buffers.pdf", bbox_inches="tight", facecolor="white")
print("saved figures/fig1_redox_buffers.png and .pdf")
