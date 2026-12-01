# %%
# Figure 7: effect of S on the reduction reached by one cooling lava (open system)
# Input: results/cooling_lava/open_events.csv (run_cooling_lava_open.py all) and open_events_SiS.csv
#   (run_cooling_lava_open.py sis). Without open_events_SiS.csv, the post-processed estimate of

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

T0 = 1773.0

# %%
# Style
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
ORDER = ["HMg", "RB", "N-HMg", "HAl", "IHK", "LMg-HAl", "N-LMg"]
COL = {"HMg": "#2a78d6", "RB": "#eb6834", "N-HMg": "#1baf7a", "HAl": "#eda100", "IHK": "#e87ba4",
       "LMg-HAl": "#008300", "N-LMg": "#6250d6"}
# the three cases: [label, colour, horizontal shift of the symbols]
CASE = {"free": ["S-free", "#9a9993", -0.22],
        "corr": ["S-corrected, no SiS", "#8fb8e8", 0.0],
        "sis": ["S-corrected, with SiS", "#1f4e96", 0.22]}
S = 2.0
plt.rcParams.update({"font.family": "Arial", "font.size": 8 * S, "axes.edgecolor": INK, "axes.linewidth": 0.8 * S,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "xtick.major.size": 3.5 * S, "ytick.major.size": 3.5 * S,
                     "xtick.major.width": 0.8 * S, "ytick.major.width": 0.8 * S})

# %%
# Data: first and last step of each event
keys = ["Sample", "S_treatment", "T0(K)"]
ev = pd.read_csv(folder + "results/cooling_lava/open_events.csv").sort_values(keys + ["step"])
try:
    sis = pd.read_csv(folder + "results/cooling_lava/open_events_SiS.csv").sort_values(keys + ["step"])
    note = ""
except FileNotFoundError:
    import sulfide_smelting
    sis = sulfide_smelting.add_sis(ev[ev["S_treatment"] == "S_corrected"].copy(), "cool")
    note = "estimate without heat feedback (open_events_SiS.csv not found)"
first = ev.groupby(keys).first()
last = ev.groupby(keys).last()
sis_first = sis.groupby(keys).first()
sis_last = sis.groupby(keys).last()

fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.0 * S, 3.8 * S), gridspec_kw={"wspace": 0.28, "width_ratios": [1.5, 1]})

# %%
# (a) O/Si before and after one lava
ax.axhspan(1.1, 1.3, color="#d9d9d4", lw=0, zorder=0)
ax.text(0.98, 1.2, "MESSENGER GRS 1.2 ± 0.1", transform=ax.get_yaxis_transform(), va="center", ha="right", color=INK)
rows = []
for i in range(len(ORDER)):
    s = ORDER[i]
    # [O/Si before, O/Si after] for each case
    values = {"free": [first.loc[(s, "S_free", T0)]["O_Si_bulk"], last.loc[(s, "S_free", T0)]["O_Si_bulk"]],
              "corr": [first.loc[(s, "S_corrected", T0)]["O_Si_bulk"], last.loc[(s, "S_corrected", T0)]["O_Si_bulk"]],
              "sis": [sis_first.loc[(s, "S_corrected", T0)]["O_Si_bulk"],
                      sis_last.loc[(s, "S_corrected", T0)]["O_Si_bulk"]]}
    for case in values:
        before, after = values[case]
        x = i + CASE[case][2]
        colour = CASE[case][1]
        ax.plot([x, x], [before, after], color=colour, lw=1.6 * S, zorder=2)
        ax.plot(x, before, "o", ms=4 * S, mfc="white", mec=colour, mew=1.0 * S, zorder=3)
        ax.plot(x, after, "o", ms=4.5 * S, color=colour, mec="white", mew=0.4 * S, zorder=3)
    rows.append({"Sample": s, "free_start": values["free"][0], "corr_start": values["corr"][0],
                 "sis_start": values["sis"][0], "free_end": values["free"][1], "corr_end": values["corr"][1],
                 "sis_end": values["sis"][1]})
ax.set_xticks(range(len(ORDER)))
ax.set_xticklabels(ORDER)
ax.set_xlim(-0.6, len(ORDER) - 0.4)
ax.set_ylabel("Bulk O/Si")
ax.grid(axis="y", color=GRID, lw=0.5 * S)
ax.text(0.98, 0.97, f"$T_0$ = {T0:.0f} K", transform=ax.transAxes, ha="right", va="top", color=MUTED)
handles = []
for case in CASE:
    handles.append(Line2D([], [], color=CASE[case][1], lw=1.6 * S, marker="o", ms=4.5 * S, mec="white",
                          label=CASE[case][0]))
handles.append(Line2D([], [], color=MUTED, lw=0, marker="o", ms=4 * S, mfc="white", mec=MUTED,
                      label="before smelting"))
ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 0.27), frameon=False, fontsize=7 * S)

# %%
# (b) S lost as SiS against T0
for s in ORDER:
    g = sis_last.xs(s, level="Sample").xs("S_corrected", level="S_treatment").sort_index()
    bx.plot(g.index, 100 * (1 - g["S_left_frac"]), color=COL[s], lw=1.6 * S, marker="o", ms=3.5 * S)
bx.set_xlabel("Starting temperature $T_0$ (K)")
bx.set_ylabel("S loss (as SiS, %)")
bx.set_ylim(0, None)
bx.grid(color=GRID, lw=0.5 * S)
terrane_lines = []
for s in ORDER:
    terrane_lines.append(Line2D([], [], color=COL[s], lw=2 * S, label=s))
bx.legend(handles=terrane_lines, loc="lower right", frameon=False, fontsize=7 * S, ncol=2)
for a, letter in [[ax, "a"], [bx, "b"]]:
    a.text(0.02, 0.97, letter, transform=a.transAxes, fontweight="bold", fontsize=10 * S, va="top")
if note:
    fig.text(0.5, -0.02, note, ha="center", color="#b00000", fontsize=7 * S)
fig.savefig(folder + "figures/fig7_sulfur.png", dpi=200, bbox_inches="tight", facecolor="white")
fig.savefig(folder + "figures/fig7_sulfur.pdf", bbox_inches="tight", facecolor="white")

# %%
# Numbers for the text
r = pd.DataFrame(rows).set_index("Sample")
r["drop_free"] = r["free_start"] - r["free_end"]
r["drop_sis"] = r["sis_start"] - r["sis_end"]
r["SiS_offset"] = r["sis_end"] - r["corr_end"]
r["sis_minus_free_end"] = r["sis_end"] - r["free_end"]
pd.set_option("display.width", 200)
print(r.round(3).to_string())
print("saved figures/fig7_sulfur.png and .pdf", note)
