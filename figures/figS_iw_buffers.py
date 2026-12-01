# %%
# Supplementary Fig. S2: the iron-wüstite (IW) buffer at 1 bar, 1273-1823 K

import os
import sys

import numpy as np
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
import iw_hirschmann

# %%
# Style
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
COL = {"oneill": "#0b0b0b", "hirsch": "#2a78d6", "janaf": "#eb6834"}
S = 2.0
plt.rcParams.update({"font.family": "Arial", "font.size": 8 * S, "axes.edgecolor": INK, "axes.linewidth": 0.8 * S,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "xtick.direction": "in",
                     "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
                     "xtick.major.size": 3.5 * S, "ytick.major.size": 3.5 * S,
                     "xtick.major.width": 0.8 * S, "ytick.major.width": 0.8 * S})

# %%
# The three IW buffers
TMIN, TMAX = 1273.0, 1823.0
T = np.linspace(TMIN, TMAX, 221)
T_janaf = np.arange(1300.0, 1801.0, 100.0)
iw = {"oneill": thermo.logfO2_IW_oneill(T),
      "hirsch": iw_hirschmann.IW_Hirsch_HP(1.0, T),
      "janaf": thermo.logfO2_IW_janaf(T)}
ref = iw["oneill"]
ref_janaf_T = thermo.logfO2_IW_oneill(T_janaf)
y_janaf = thermo.logfO2_IW_janaf(T_janaf)

fig, axs = plt.subplots(1, 2, figsize=(9.6 * S, 3.6 * S), gridspec_kw={"wspace": 0.3})
axs[0].plot(T, iw["oneill"], color=COL["oneill"], lw=1.3 * S)
axs[0].plot(T, iw["hirsch"], color=COL["hirsch"], ls=(0, (5, 2)), lw=1.3 * S)
axs[0].plot(T, iw["janaf"], color=COL["janaf"], ls=(0, (1, 1.5)), lw=1.3 * S)
axs[0].plot(T_janaf, y_janaf, "o", color=COL["janaf"], ms=3 * S, mec="white", mew=0.4 * S)
axs[1].plot(T, iw["oneill"] - ref, color=COL["oneill"], lw=1.3 * S)
axs[1].plot(T, iw["hirsch"] - ref, color=COL["hirsch"], ls=(0, (5, 2)), lw=1.3 * S)
axs[1].plot(T, iw["janaf"] - ref, color=COL["janaf"], ls=(0, (1, 1.5)), lw=1.3 * S)
axs[1].plot(T_janaf, y_janaf - ref_janaf_T, "o", color=COL["janaf"], ms=3 * S, mec="white", mew=0.4 * S)

for ax in axs:
    ax.set_xlim(TMIN, TMAX)
    ax.set_xlabel("Temperature (K)")
    ax.grid(color=GRID, lw=0.5 * S)
    ax.axvspan(1644, TMAX, color="#efeeea", lw=0, zorder=0)    # beyond O'Neill's calibration (wüstite melts)
axs[0].set_ylabel(r"log $f_{\mathrm{O_2}}$ (bar)")
axs[1].set_ylabel(r"log $f_{\mathrm{O_2}}$ − O'Neill (1988)")
axs[1].set_ylim(-0.035, 0.01)
axs[1].text(1652, -0.032, "O'Neill (1988)\nextrapolated", color=MUTED, fontsize=7 * S, va="bottom")
axs[0].text(0.04, 0.96, "a", transform=axs[0].transAxes, fontweight="bold", fontsize=10 * S, va="top")
axs[1].text(0.04, 0.96, "b", transform=axs[1].transAxes, fontweight="bold", fontsize=10 * S, va="top")

handles = [Line2D([], [], color=COL["oneill"], lw=1.3 * S, label="O'Neill (1988)"),
           Line2D([], [], color=COL["hirsch"], lw=1.3 * S, ls=(0, (5, 2)), label="Hirschmann-type model"),
           Line2D([], [], color=COL["janaf"], lw=1.3 * S, ls=(0, (1, 1.5)), marker="o", ms=3 * S, mec="white",
                  label="JANAF, Fe$_{0.947}$O (Chase 1998)")]
axs[0].legend(handles=handles, loc="lower right", frameon=False, handlelength=2.6)
fig.savefig(folder + "figures/figS_iw_buffers.png", dpi=200, bbox_inches="tight", facecolor="white")
fig.savefig(folder + "figures/figS_iw_buffers.pdf", bbox_inches="tight", facecolor="white")

# numbers for the caption
for name in ["hirsch", "janaf"]:
    dif = iw[name] - ref
    print(f"{name:7s} − O'Neill: {dif.min():+.3f} to {dif.max():+.3f} (mean |Δ| {np.abs(dif).mean():.3f})")
dif = iw["hirsch"] - iw["janaf"]
print(f"hirsch − janaf: {dif.min():+.3f} to {dif.max():+.3f}")
print("saved figures/figS_iw_buffers.png and .pdf")
