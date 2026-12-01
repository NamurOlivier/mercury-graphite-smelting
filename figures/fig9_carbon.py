# %%
# Figure 9: graphite supplied by entrained regolith (S-free)
# Input: results/carbon_supply/open_TR400*.csv and open_TR1273*.csv (run_carbon_supply_open.py),
#   results/cooling_lava/open_events.csv (O/Si of the lava before smelting)
# Output: the figure, and results/carbon_supply/fig9_carbon_summary_*.csv and fig9_best_vs_T0_*.csv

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
import sulfide_smelting

REGOLITH = "inert"
if len(sys.argv) > 1 and sys.argv[1] in ["inert", "solid", "assim"]:
    REGOLITH = sys.argv[1]
W12 = "w12" in sys.argv[1:]
W_LIST = [0.01, 0.04, 0.12] if W12 else [0.01, 0.04]

SF, T0 = "S_free", 1773.0
# file suffix, figure name and table suffix of each regolith treatment
SUFFIX = {"inert": "", "solid": "_regsolid", "assim": "_assim"}[REGOLITH]
FIGNAME = {"inert": "fig9_carbon_inert", "solid": "figS_carbon_solid", "assim": "figS_carbon_assim"}[REGOLITH]
OUT = {"inert": "_inert", "solid": "_solid", "assim": "_assimilation"}[REGOLITH]
if W12:
    FIGNAME, OUT = FIGNAME + "_w12", OUT + "_w12"
# panels: [regolith temperature, result file, largest f_R on the axis]
PANELS = [[400.0, "open_TR400" + SUFFIX + ".csv", 0.9], [1273.0, "open_TR1273" + SUFFIX + ".csv", 4.0]]
carbon_folder = folder + "results/carbon_supply/"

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
LW = {0.01: 0.9 * S, 0.04: 2.0 * S, 0.12: 2.0 * S}   # line width for 1, 4 and 12 wt% graphite
LS = {0.01: "-", 0.04: "-", 0.12: (0, (2.5, 1.2))}    # line style (12 wt%: dashed)
YL = (1.42, 1.9) if W12 else (1.44, 1.9)

# %%
# Data: O/Si of the lavas before smelting (start of the cooling-lava events)
events = sulfide_smelting.load_events()
events = events[(events["S_treatment"] == SF) & (events["T0(K)"] == T0)]

fig = plt.figure(figsize=(7.6 * S, 7.0 * S))
gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1], hspace=0.32, wspace=0.12)
axs = [fig.add_subplot(gs[0, 0])]
axs.append(fig.add_subplot(gs[0, 1], sharey=axs[0]))
plt.setp(axs[1].get_yticklabels(), visible=False)
cxs = [fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]

# %%
# (a, b) O/Si against f_R, T0 = 1773 K
summary = []
for j in range(2):
    ax = axs[j]
    T_C, file_name, x_max = PANELS[j]
    d_all = pd.read_csv(carbon_folder + file_name).dropna(subset=["O_Si_after"])
    for s in ORDER:
        p = events[events["Sample"] == s].sort_values("step")
        O_Si_0 = p["O_Si_bulk"].iloc[0]
        for w in W_LIST:
            d = d_all[(d_all["Sample"] == s) & (d_all["w"] == w)].sort_values("f_R")
            if d.empty:
                continue
            f = np.r_[0.0, d["f_R"]]
            y = np.r_[O_Si_0, d["O_Si_after"]]
            ax.plot(f, y, color=COL[s], lw=LW[w], ls=LS[w], solid_capstyle="round", dash_capstyle="round", clip_on=True)
            k = int(np.argmin(y))
            summary.append({"T_C(K)": T_C, "model": "open", "Sample": s, "w": w, "O_Si_start": O_Si_0,
                            "O_Si_min": y[k], "drop": O_Si_0 - y[k], "f_R_at_min": f[k]})
    ax.set_xlim(0, x_max)
    ax.set_ylim(*YL)
    ax.set_xlabel(r"Regolith entrained, $f_\mathrm{R}$ (kg per kg of lava)")
    ax.grid(color=GRID, lw=0.5 * S)
    ax.text(0.97, 0.03, f"$T_0$ = {T0:.0f} K\nregolith at {T_C:.0f} K", transform=ax.transAxes, ha="right",
            va="bottom", color=MUTED)
    ax.text(0.03, 0.03, "ab"[j], transform=ax.transAxes, fontweight="bold", fontsize=10 * S, va="bottom", ha="left",
            color=INK)
axs[0].set_ylabel("Bulk O/Si of lava–regolith mixture")

# %%
# (c, d) Largest decrease in O/Si against T0
summary_table = pd.DataFrame(summary)
best_rows = []
for j in range(2):
    cx = cxs[j]
    T_C, file_name, x_max = PANELS[j]
    file_T0s = file_name.replace(".csv", "_T0s.csv")
    try:
        other_T0 = pd.read_csv(carbon_folder + file_T0s).dropna(subset=["O_Si_after"])
    except FileNotFoundError:
        other_T0 = pd.DataFrame()
    for s in ORDER:
        for w in W_LIST:
            points = []
            m = summary_table[(summary_table["T_C(K)"] == T_C) & (summary_table["Sample"] == s)
                              & (summary_table["w"] == w)]
            if len(m):
                points.append((T0, float(m["drop"].iloc[0])))
            if len(other_T0):
                q = other_T0[(other_T0["Sample"] == s) & (other_T0["w"] == w)]
                for t0, g in q.groupby("T0(K)"):
                    points.append((float(t0), float((g["O_Si_start"] - g["O_Si_after"]).max())))
            points.sort()
            if points:
                x = [a for a, b in points]
                y = [b for a, b in points]
                if w == 0.12:                                   # 12 wt%: dashed line, stars
                    cx.plot(x, y, color=COL[s], lw=LW[w], ls=LS[w], marker="*", ms=6.5 * S, mec="white",
                            mew=0.4 * S)
                    for a, b in points:
                        best_rows.append({"T_C(K)": T_C, "Sample": s, "w": w, "T0(K)": a, "drop_max": b})
                    continue
                if w == 0.01:
                    marker_size = 2.5 * S
                else:
                    marker_size = 3.5 * S
                cx.plot(x, y, color=COL[s], lw=LW[w], marker="o", ms=marker_size)
                for a, b in points:
                    best_rows.append({"T_C(K)": T_C, "Sample": s, "w": w, "T0(K)": a, "drop_max": b})
    cx.set_xlim(1555, 1840)
    cx.set_ylim(0, None)
    cx.margins(y=0.12)
    cx.grid(color=GRID, lw=0.5 * S)
    cx.set_xlabel("Starting temperature $T_0$ (K)")
    cx.text(0.03, 0.97, "cd"[j], transform=cx.transAxes, fontweight="bold", fontsize=10 * S, va="top", color=INK)
    cx.text(0.97, 0.03, f"regolith at {T_C:.0f} K", transform=cx.transAxes, ha="right", va="bottom", color=MUTED)
    if not len(other_T0):
        cx.text(0.5, 0.5, file_T0s + " not found\n(only T$_0$ = 1773 K)", transform=cx.transAxes, ha="center",
                color="#b00000", fontsize=7 * S)
cxs[0].set_ylabel("Largest decrease in O/Si")
pd.DataFrame(best_rows).to_csv(carbon_folder + "fig9_best_vs_T0" + OUT + ".csv", index=False)

# %%
# Legends and save
terrane_lines = []
for s in ORDER:
    terrane_lines.append(Line2D([], [], color=COL[s], lw=2 * S, label=s))
fig.legend(handles=terrane_lines, loc="upper center", ncol=7, frameon=False, bbox_to_anchor=(0.5, 0.04),
           handlelength=1.8, columnspacing=1.2)
width_lines = [Line2D([], [], color=MUTED, lw=LW[0.01], label="1 wt% graphite in regolith"),
               Line2D([], [], color=MUTED, lw=LW[0.04], label="4 wt% graphite in regolith")]
if W12:
    width_lines.append(Line2D([], [], color=MUTED, lw=LW[0.12], ls=LS[0.12], label="12 wt% graphite in regolith"))
fig.legend(handles=width_lines, loc="upper center", ncol=len(width_lines), frameon=False, bbox_to_anchor=(0.5, 0.0),
           handlelength=2.4, columnspacing=1.6)
fig.savefig(folder + "figures/" + FIGNAME + ".png", dpi=200, bbox_inches="tight", facecolor="white")
fig.savefig(folder + "figures/" + FIGNAME + ".pdf", bbox_inches="tight", facecolor="white")

summary_table.to_csv(carbon_folder + "fig9_carbon_summary" + OUT + ".csv", index=False)
print(summary_table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
print("saved figures/" + FIGNAME + ".png and .pdf")
