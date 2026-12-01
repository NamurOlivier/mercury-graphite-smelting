# %%
# Supplementary Fig. S4: heat released by a cooling lava, MAGEMin enthalpy against a constant heat capacity (Cp
# = 1405 J/kg/K) and latent heat of crystallisation (L = 400 kJ/kg), unreduced S-free lavas
# Input: results/cooling_lava/enthalpy_grid.csv (check_enthalpy.py, MAGEMin)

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

CP, L = 1405.0, 400e3                # constant heat capacity (J/kg/K) and latent heat (J/kg)

# %%
# Style
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
ORDER = ["HMg", "RB", "N-HMg", "HAl", "IHK", "LMg-HAl", "N-LMg"]
COL = {"HMg": "#2a78d6", "RB": "#eb6834", "N-HMg": "#1baf7a", "HAl": "#eda100", "IHK": "#e87ba4",
       "LMg-HAl": "#008300", "N-LMg": "#6250d6"}
S = 2.0
plt.rcParams.update({"font.family": "Arial", "font.size": 8 * S, "axes.edgecolor": INK, "axes.linewidth": 0.8 * S,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "xtick.major.size": 3.5 * S, "ytick.major.size": 3.5 * S,
                     "xtick.major.width": 0.8 * S, "ytick.major.width": 0.8 * S})

# %%
# Data
g = pd.read_csv(folder + "results/cooling_lava/enthalpy_grid.csv")
g["H"] = g["H_raw"] * 1e6 / g["M_sys"]                         # J per kg of silicate


def heat(h, T0, T):
    """Heat released from T0 to T (J/kg): from the MAGEMin enthalpy, and from constant Cp and L."""
    T = h.index[np.argmin(np.abs(h.index - T))]
    q_MAGEMin = h["H"][T0] - h["H"][T]
    q_constant = CP * (T0 - T) + L * (h["melt_frac"][T0] - h["melt_frac"][T])
    return q_MAGEMin, q_constant


fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.0 * S, 4.3 * S), gridspec_kw={"wspace": 0.3})
for s in ORDER:
    h = g[g["Sample"] == s].set_index("T(K)").sort_index()
    T0 = 1773.0
    Ts = h.index[h.index < T0][::-1]
    q_MAGEMin = []
    q_constant = []
    for T in Ts:
        a, b = heat(h, T0, T)
        q_MAGEMin.append(a)
        q_constant.append(b)
    q_MAGEMin = np.array(q_MAGEMin)
    q_constant = np.array(q_constant)
    ax.plot(Ts, q_MAGEMin / 1e3, color=COL[s], lw=1.6 * S)
    ax.plot(Ts, q_constant / 1e3, color=COL[s], lw=1.0 * S, ls=(0, (4, 2)))
    bx.plot(Ts, q_MAGEMin / q_constant, color=COL[s], lw=1.6 * S)

# %%
# Axes, labels and legends
ax.set_xlim(1780, 1265)
bx.set_xlim(1780, 1265)
ax.set_xlabel("Temperature (K)")
bx.set_xlabel("Temperature (K)")
ax.set_ylabel("Heat released from 1773 K (kJ kg$^{-1}$)")
bx.set_ylabel("MAGEMin / constant $C_p$ and $L$")
for a in [bx]:
    a.axhline(1, color=MUTED, lw=0.8 * S)
for a in [ax, bx]:
    a.grid(color=GRID, lw=0.5 * S)
handles = [Line2D([], [], color=MUTED, lw=1.6 * S, label="MAGEMin enthalpy"),
           Line2D([], [], color=MUTED, lw=1.0 * S, ls=(0, (4, 2)), label="constant $C_p$, $L$")]
ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.06, 1.0), frameon=False, fontsize=7 * S)
for a, letter, y, va in [[ax, "a", 0.97, "top"], [bx, "b", 0.03, "bottom"]]:
    a.text(0.02, y, letter, transform=a.transAxes, fontweight="bold", fontsize=10 * S, va=va)
terrane_lines = []
for s in ORDER:
    terrane_lines.append(Line2D([], [], color=COL[s], lw=2 * S, label=s))
fig.legend(handles=terrane_lines, loc="upper center", ncol=7, frameon=False, bbox_to_anchor=(0.5, 0.0))
fig.savefig(folder + "figures/figS_enthalpy.png", dpi=200, bbox_inches="tight", facecolor="white")
fig.savefig(folder + "figures/figS_enthalpy.pdf", bbox_inches="tight", facecolor="white")

# %%
# Numbers for the caption
print("melt Cp from enthalpy above liquidus (J/kg/K):")
for s, h in g.groupby("Sample"):
    m = h[h["melt_frac"] > 0.999].sort_values("T(K)")
    if len(m) > 2:
        print("  ", s, round(float(np.median(np.gradient(m["H"], m["T(K)"])))))
print("saved figures/figS_enthalpy.png and .pdf")
