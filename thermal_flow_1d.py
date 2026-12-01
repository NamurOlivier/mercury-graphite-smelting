# %%
# How long each depth of a lava flow on Mercury stays hot enough to smelt (Fig. 11, Fig. S14)
# Input: results/cooling_lava/enthalpy_grid.csv (check_enthalpy.py, MAGEMin)
# Output: results/thermal/flow_cooling.csv (time above T50 for each terrane, flow thickness, starting
#   temperature, conductivity and depth). About 15 s.

import os
import sys
import numpy as np
import pandas as pd
from scipy.linalg import solve_banded

if "__file__" in globals():
    folder = os.path.dirname(os.path.abspath(__file__))
else:
    folder = os.getcwd()
while not os.path.exists(os.path.join(folder, "thermo.py")) and folder != "/":
    folder = os.path.dirname(folder)
folder = folder + "/"
sys.path.append(folder)
import equations as eq

SIGMA_SB = eq.SIGMA_SB    # Stefan-Boltzmann constant
EPS = 0.9                 # emissivity of basaltic lava
T_SPACE = 100.0           # K (radiation sink; irrelevant at lava temperatures)
RHO_LAVA = 3000.0         # kg/m3, as for the lithostatic pressure
K_LAVA = 1.5              # W/m/K, reference; vesicular lava 0.75 tested
RHO_REG = 1660.0          # regolith density (Fagents et al. 2010)
K_REG = 0.1               # W/m/K, regolith (0.011 cold to ~0.25 hot; Rumpf et al. 2013)
T_REG = 400.0             # K, starting temperature of the regolith
H_REG = 20.0              # m of regolith below the flow

DEPTHS = np.array([0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.17, 0.25, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 7.0, 10.0])


h_reg = eq.h_regolith      # enthalpy of the regolith (J/kg), integral of Eq. cpR


# %%
# Enthalpy of the lava (MAGEMin)
enthalpy_grid = pd.read_csv(folder + "results/cooling_lava/enthalpy_grid.csv")


def enthalpy_table(sample):
    """T (K), h (J/kg) and melt fraction on the MAGEMin grid, extended below the lowest T of the grid with the heat
    capacity of the (almost) solid lava."""
    q = enthalpy_grid[enthalpy_grid["Sample"] == sample].sort_values("T(K)")
    T = q["T(K)"].values.astype(float)
    H = q["H_J_kg"].values.astype(float)
    m = q["melt_frac"].values.astype(float)
    cp_solid = (H[5] - H[0]) / (T[5] - T[0])
    T_low = np.arange(300.0, T[0], 10.0)
    H_low = H[0] - cp_solid * (T[0] - T_low)
    m_low = np.full(len(T_low), m[0])
    return np.r_[T_low, T], np.r_[H_low, H], np.r_[m_low, m]


def t50(sample):
    """Temperature (K) at which the unreduced lava is 50 wt% crystalline."""
    T, H, m = enthalpy_table(sample)
    return float(np.interp(0.5, m, T))


# %%
# The model
def grid(H_lava, d0=2e-4, H_reg=H_REG):
    """Cell faces (m): geometric from d0 (0.2 mm) at the surface (x1.06, at most 2 cm), refined again towards the
    base of the lava, then H_reg m of regolith (from 2 mm, x1.1, at most 0.5 m)."""
    faces = [0.0]
    d = d0
    while faces[-1] < H_lava:
        faces.append(faces[-1] + d)
        d = min(d * 1.06, 0.02, max(2e-3, 0.25 * (H_lava - faces[-1])))
    faces[-1] = H_lava
    d = 2e-3
    while faces[-1] < H_lava + H_reg:
        faces.append(faces[-1] + d)
        d = min(d * 1.1, 0.5)
    faces = np.array(faces)
    centres = 0.5 * (faces[1:] + faces[:-1])
    return faces, centres, np.diff(faces)


def surface_flux(T1, k1, dz1):
    """Radiation from the extrapolated surface temperature T_s (option surface="extrapolated")."""
    r4 = EPS * SIGMA_SB
    G0 = 2.0 * k1 / dz1
    Ts = T1
    for iteration in range(50):
        f = G0 * (T1 - Ts) - r4 * (Ts ** 4 - T_SPACE ** 4)
        step = f / (G0 + 4 * r4 * Ts ** 3)
        Ts = Ts + step
        if abs(step) < 1e-10:
            break
    q = G0 * (T1 - Ts)
    Gr = 4 * r4 * Ts ** 3
    return q, G0 * Gr / (G0 + Gr), Ts


def run(sample, H_lava=5.0, T0=1773.0, k_lava=K_LAVA, t_max=3.0e8, d0=2e-4, dt_scale=1.0, surface="cell",
        k_reg=K_REG, H_reg=H_REG):
    """Cooling of a flow of thickness H_lava (m) starting at T0 (K)."""
    T_tab, H_tab, m_tab = enthalpy_table(sample)
    T50 = float(np.interp(0.5, m_tab, T_tab))
    faces, z, dz = grid(H_lava, d0, H_reg)
    lava = z < H_lava
    n = len(z)
    rho = np.where(lava, RHO_LAVA, RHO_REG)
    k = np.where(lava, k_lava, k_reg)
    T = np.where(lava, T0, T_REG).astype(float)

    def h_of(Tx):
        # enthalpy of every cell (J/kg) in Eq. thermal: lava from MAGEMin, regolith from h_reg
        return np.where(lava, np.interp(Tx, T_tab, H_tab), h_reg(Tx))

    # thermal conductance between neighbouring cells (W m⁻² K⁻¹)
    G = 2.0 / (dz[:-1] / k[:-1] + dz[1:] / k[1:])

    t = 0.0
    dt = 0.05 * dt_scale
    above = np.zeros(n)
    t_hist = [0.0]
    T_hist = [T.copy()]
    while t < t_max:
        h_old = h_of(T)
        Tn = T.copy()
        for iteration in range(6):               # Picard iterations on h(T) and radiation
            dT = 0.5
            cap = rho * dz * (h_of(Tn + dT) - h_of(Tn - dT)) / (2 * dT) / dt     # J m⁻² K⁻¹ s⁻¹
            rhs = rho * dz * (h_old - h_of(Tn)) / dt + cap * Tn

            # tridiagonal matrix (banded form for solve_banded): conduction between neighbours
            ab = np.zeros((3, n))
            diag = cap.copy()
            diag[:-1] += G
            diag[1:] += G
            ab[1] = diag
            ab[0, 1:] = -G
            ab[2, :-1] = -G

            # radiation from the top cell (Eq. thermal_top), linearised: εσT⁴ ≈ εσ(4 Tn³ T - 3 Tn⁴)
            if surface == "extrapolated":
                q, dq, Ts = surface_flux(Tn[0], k[0], dz[0])
                ab[1, 0] += dq
                rhs[0] += dq * Tn[0] - q
            else:
                r4 = EPS * SIGMA_SB
                ab[1, 0] += 4 * r4 * Tn[0] ** 3
                rhs[0] += 3 * r4 * Tn[0] ** 4 + r4 * T_SPACE ** 4

            Tnew = solve_banded((1, 1), ab, rhs)
            if np.max(np.abs(Tnew - Tn)) < 0.01:
                Tn = Tnew
                break
            Tn = Tnew

        # time above T50: fraction of the step spent above T50 (linear interpolation within the step)
        a0 = T - T50
        a1 = Tn - T50
        frac = np.where((a0 > 0) & (a1 > 0), 1.0, np.where((a0 > 0) & (a1 <= 0), a0 / (a0 - a1 + 1e-30), 0.0))
        above += frac * dt

        T = Tn
        t += dt
        t_hist.append(t)
        T_hist.append(T.copy())
        if T[lava].max() < T50:
            break
        dt = min(dt * 1.08, dt_scale * max(0.05, 0.02 * t), dt_scale * 6 * 3600.0)

    above_at_depths = np.interp(DEPTHS, z, above)
    above_at_depths[DEPTHS >= H_lava] = np.nan
    i_last = int(np.argmax(np.where(lava, above, -1.0)))
    return {"T50": T50, "z": z, "lava": lava, "t": np.array(t_hist), "T": np.array(T_hist), "above": above_at_depths,
            "z_last": float(z[i_last]), "t_last": float(above[i_last]), "n_cells": n}


# %%
# All cases
if __name__ == "__main__":
    samples = ["HAl", "HMg", "IHK", "LMg-HAl", "N-HMg", "N-LMg", "RB"]
    cases = []
    for s in samples:
        for H in [1.0, 2.0, 5.0, 10.0]:
            cases.append([s, H, 1773.0, K_LAVA])
    for s in samples:
        for T0 in [1573.0, 1673.0, 1823.0]:
            cases.append([s, 5.0, T0, K_LAVA])
    for s in samples:
        cases.append([s, 5.0, 1773.0, 0.75])

    rows = []
    for s, H, T0, k_lava in cases:
        r = run(s, H, T0, k_lava)
        for j in range(len(DEPTHS)):
            rows.append({"Sample": s, "H_flow_m": H, "T0(K)": T0, "k_lava": k_lava, "T50(K)": r["T50"],
                         "depth_m": DEPTHS[j], "t_above_T50_s": r["above"][j]})
        print(f"{s:8s} H={H:4.1f} m T0={T0:.0f} k={k_lava}: done (T50 = {r['T50']:.0f} K)")
    d = pd.DataFrame(rows)
    d.to_csv(folder + "results/thermal/flow_cooling.csv", index=False)

    print("\nTime above T50 (hours), 5 m flow, T0 = 1773 K:")
    ref = d[(d["H_flow_m"] == 5) & (d["T0(K)"] == 1773) & (d["k_lava"] == K_LAVA)]
    for depth in DEPTHS:
        q = ref[ref["depth_m"] == depth]
        print(f"{depth:6.3f} m:", "  ".join(f"{s} {v / 3600:.3f}" for s, v in zip(q["Sample"], q["t_above_T50_s"])))
    print("\nwrote results/thermal/flow_cooling.csv")
