# %%
# Figure 2: gas pressure thresholds of the smelting reactions (S-free compositions)
# Input: results/thresholds/thresholds.csv (smelting_thresholds.py)
# Output: figures/fig2_thresholds.png and .pdf

import os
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

# %%
# Data
d = pd.read_csv(folder + "results/thresholds/thresholds.csv")
d = d[(d["S_treatment"] == "S_free") & (d["T(K)"] <= 1823)]
cen = d[d["variant"] == "central"]
meta = cen[cen["Sample"] != "N-LMg"]

rho_g = 3000 * 3.7 / 1e5                     # bar per m (rho = 3000 kg/m3, g = 3.7 m/s2)


def geometric_middle(values):
    """Geometric middle of the range of a series of positive values: sqrt(min x max)."""
    return np.exp(np.log(values.min() * values.max()) / 2)


def middle_vs_T(data, product, column):
    """Geometric middle over the terranes of one column (pCO_bar or P_total_bar) for one product, at each T."""
    q = data[data["product"] == product]
    return q.groupby("T(K)")[column].apply(geometric_middle)


# %%
# Style
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
# colours as in Fig. 1 (Fe-wüstite black, Si-SiO2 blue, SiC orange, Na pink, Mg green, K purple, Al brown, Ca
# teal)
COL = {"SiC": "#eb6834", "Na": "#e87ba4", "Si": "#2a78d6", "SiO": "#eda100",
       "Mg": "#1baf7a", "K": "#6250d6", "Fe": "#0b0b0b", "Al": "#8a6d00", "Ca": "#1a9aa6"}
LAB = {"Fe": "FeO → Fe", "SiC": "SiO$_2$ → SiC", "Si": "SiO$_2$ → Si", "SiO": "SiO$_2$ → SiO(g)",
       "Na": "Na$_2$O → Na(g)", "NLMg": "Na$_2$O → Na(g), N-LMg", "Mg": "MgO → Mg(g)", "K": "K$_2$O → K(g)",
       "Al": "Al$_2$O$_3$ → Al(g) + Al$_2$O(g)", "Ca": "CaO → Ca(g)"}
S = 2.0                                      # scale factor: the figure is S x a 5.6-inch column
plt.rcParams.update({"font.family": "Arial", "font.size": 8 * S, "axes.edgecolor": INK, "axes.linewidth": 0.8 * S,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "hatch.linewidth": 0.8 * S,
                     "xtick.major.size": 3.5 * S, "ytick.major.size": 3.5 * S, "xtick.minor.size": 2 * S,
                     "ytick.minor.size": 2 * S, "xtick.major.width": 0.8 * S, "ytick.major.width": 0.8 * S,
                     "xtick.minor.width": 0.6 * S, "ytick.minor.width": 0.6 * S})

fig, (ax, bx) = plt.subplots(2, 1, figsize=(5.6 * S, 7.4 * S),
                             gridspec_kw={"height_ratios": [1.5, 1.1], "hspace": 0.45})

# %%
# (a) Threshold CO pressures
for product in ["Fe", "SiC", "Si", "SiO", "Na", "Mg", "K", "Al", "Ca"]:
    if product == "Fe":
        # band over the three fO2 cases, line at IW-6.0
        fe = cen[cen["product"] == "Fe"]
        lo = fe.groupby("T(K)")["pCO_bar"].min()
        hi = fe.groupby("T(K)")["pCO_bar"].max()
        mid = fe[fe["fO2_case"] == "IW-6.0"].groupby("T(K)")["pCO_bar"].first()
    else:
        # band over the terranes, line at its geometric middle (Na: metaluminous terranes only)
        if product == "Na":
            q = meta[meta["product"] == product]
        else:
            q = cen[cen["product"] == product]
        lo = q.groupby("T(K)")["pCO_bar"].min()
        hi = q.groupby("T(K)")["pCO_bar"].max()
        mid = q.groupby("T(K)")["pCO_bar"].apply(geometric_middle)
    ax.fill_between(lo.index, lo, hi, color=COL[product], alpha=0.25, lw=0)
    ax.plot(mid.index, mid, color=COL[product], lw=2 * S)

# N-LMg Na2O: hatched band between the low and high activities, dashed line at the central one
nl = d[(d["Sample"] == "N-LMg") & (d["product"] == "Na")]
nl_low = nl[nl["variant"] == "low"].set_index("T(K)")["pCO_bar"]
nl_high = nl[nl["variant"] == "high"].set_index("T(K)")["pCO_bar"]
nl_central = nl[nl["variant"] == "central"].set_index("T(K)")["pCO_bar"]
ax.fill_between(nl_low.index, nl_low, nl_high, facecolor="none", edgecolor=COL["Na"], hatch="///", lw=0, alpha=0.4)
ax.plot(nl_central.index, nl_central, color=COL["Na"], lw=1.5 * S, ls=(0, (4, 2)))

# legend: a band and a line for each reaction
handles, labels = [], []
for k in ["Fe", "SiC", "Si", "SiO", "Na", "NLMg", "Mg", "K", "Al", "Ca"]:
    if k == "NLMg":
        band = Patch(facecolor="none", edgecolor=COL["Na"], hatch="///", lw=0, alpha=0.4)
        line = Line2D([], [], color=COL["Na"], lw=1.5 * S, ls=(0, (4, 2)))
    else:
        band = Patch(color=COL[k], alpha=0.25, lw=0)
        line = Line2D([], [], color=COL[k], lw=2 * S)
    handles.append((band, line))
    labels.append(LAB[k])
ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.13),
          ncol=4, frameon=False, fontsize=7 * S, handlelength=2.2, columnspacing=1.2)

ax.text(1580, 2.6, "IW−5.4 to −6.5", fontsize=6.5 * S, color=MUTED)
ax.set_yscale("log")
ax.set_ylim(1e-6, 30)
ax.set_ylabel("Threshold CO pressure (bar)")
ax.text(0.02, 0.97, "a", transform=ax.transAxes, fontweight="bold", fontsize=10 * S, va="top", color=INK)

# %%
# (b) Depths: which reactions graphite drives at each depth
fe60 = cen[(cen["fO2_case"] == "IW-6.0")]
z_Fe = middle_vs_T(fe60, "Fe", "P_total_bar") / rho_g
z_SiC = middle_vs_T(meta, "SiC", "P_total_bar") / rho_g
z_Na = middle_vs_T(meta, "Na", "P_total_bar") / rho_g
z_NLMg = nl[nl["variant"] == "central"].set_index("T(K)")["P_total_bar"] / rho_g
z_Mg = middle_vs_T(cen, "Mg", "P_total_bar") / rho_g
z_K = middle_vs_T(cen, "K", "P_total_bar") / rho_g
z_Al = middle_vs_T(cen, "Al", "P_total_bar") / rho_g
z_Ca = middle_vs_T(cen, "Ca", "P_total_bar") / rho_g

T = z_SiC.index.to_numpy()
top, bottom = 1e-5, 200                                     # depth axis limits (m)

# shaded zones, from the surface down
zones = [
    [np.full(len(T), top), z_Na.reindex(T).values, "#f8d3e1", "SiC forms, Na$_2$O also reduced", [1665, 0.012]],
    [z_Na.reindex(T).values, z_SiC.reindex(T).values, "#f9cdb8", "",
     [1797, np.sqrt(z_Na.loc[1773] * z_NLMg.loc[1773]) * 1.1]],
    [z_SiC.reindex(T).values, z_Fe.reindex(T).values, "#dcdcd8", "only FeO reduced", None],
    [z_Fe.reindex(T).values, np.full(len(T), bottom), "#f6f6f3", "graphite inert", None],
]
for lo, hi, colour, label, position in zones:
    bx.fill_between(T, lo, hi, color=colour, lw=0)
    if position is None:
        j = len(T) // 2
        position = [1700, np.sqrt(lo[j] * hi[j])]
    if label:
        bx.text(position[0], position[1], label, ha="center", va="center", fontsize=7 * S, color=INK)

bx.plot(T, z_Na.reindex(T), color=COL["Na"], lw=1.5 * S)
bx.plot(T, z_SiC.reindex(T), color=COL["SiC"], lw=1.5 * S)
bx.plot(T, z_Fe.reindex(T), color=COL["Fe"], lw=1.5 * S)
bx.plot(z_NLMg.index, z_NLMg, color=COL["Na"], lw=1.2 * S, ls=(0, (4, 2)))
bx.plot(T, z_Mg.reindex(T), color=COL["Mg"], lw=1.2 * S)
bx.plot(T, z_K.reindex(T), color=COL["K"], lw=1.2 * S)
bx.plot(T, z_Al.reindex(T), color=COL["Al"], lw=1.2 * S)
bx.plot(T, z_Ca.reindex(T), color=COL["Ca"], lw=1.2 * S)

# line labels, each just above its line (shallower on the inverted axis)
bx.text(1580, z_Mg.iloc[0] * 0.8, LAB["Mg"], color=COL["Mg"], fontsize=6.5 * S, va="bottom")
bx.text(1640, np.interp(1660, z_Na.index, z_Na.values) * 0.85, LAB["Na"], color=COL["Na"], fontsize=6.5 * S,
        va="bottom")
bx.text(1580, z_NLMg.iloc[0] * 0.8, LAB["NLMg"], color=COL["Na"], fontsize=6.5 * S, va="bottom")
bx.text(1818, z_K.loc[1773] * 2.2, LAB["K"], color=COL["K"], fontsize=6.5 * S, va="top", ha="right")
bx.text(1580, z_Al.iloc[0] * 0.8, LAB["Al"], color=COL["Al"], fontsize=6.5 * S, va="bottom")
bx.text(1580, z_Ca.iloc[0] * 0.8, LAB["Ca"], color=COL["Ca"], fontsize=6.5 * S, va="bottom")

bx.set_yscale("log")
bx.set_ylim(bottom, top)
bx.set_yticks([1e-5, 1e-4, 0.001, 0.01, 0.1, 1, 10, 100])
bx.set_yticklabels(["10$^{-5}$", "10$^{-4}$", "0.001", "0.01", "0.1", "1", "10", "100"])
bx.set_ylabel("Depth below the lava surface (m)")
bx.text(0.02, 0.03, "b", transform=bx.transAxes, fontweight="bold", fontsize=10 * S, va="bottom", color=INK)

for a in [ax, bx]:
    a.set_xlim(1573, 1823)
    a.set_xticks([1600, 1700, 1800])
    a.set_xlabel("Temperature (K)")
ax.grid(color=GRID, lw=0.5 * S)

# %%
# Save
fig.savefig(folder + "figures/fig2_thresholds.png", dpi=250, bbox_inches="tight", facecolor="white")
fig.savefig(folder + "figures/fig2_thresholds.pdf", bbox_inches="tight", facecolor="white")
print("saved figures/fig2_thresholds.png and .pdf")
