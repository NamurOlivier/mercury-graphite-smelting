# %%
# Graphite supplied by entrained regolith, open system, MAGEMin at every step (Fig. 9)
# Usage:
#   python run_carbon_supply_open.py test 400
#   python run_carbon_supply_open.py all 400
#   python run_carbon_supply_open.py all 1273
#   python run_carbon_supply_open.py allT0 400
#   python run_carbon_supply_open.py allT0fill 400
# Output: results/carbon_supply/open_TR400.csv, open_TR1273.csv (+ _regsolid / _assim, + _T0s for allT0); one
#   row per event, saved after every event; re-running skips events already done and redoes events without

import os
import sys
import time

import numpy as np
import pandas as pd

if "__file__" in globals():
    folder = os.path.dirname(os.path.abspath(__file__))
else:
    folder = os.getcwd()
while not os.path.exists(os.path.join(folder, "thermo.py")) and folder != "/":
    folder = os.path.dirname(folder)
folder = folder + "/"
sys.path.append(folder)
import run_isothermal_open as iso
import run_cooling_lava_open as cooling
import heat_fix
import equations as eq

# GRAPHITE_HEAT is set in run_event: True for "inert"/"solid" (graphite consumed heated from T_C in ΔH_eff),
# False for "assim" (graphite heated in Eq. mixB and cooled with the lava)

M_C = 12.011                     # g/mol
T_SW = eq.T_SW                   # 1000 K: Eq. cpR changes from the Rumpf Cp to the MAGEMin value
T0 = 1773.0                      # starting temperature of the lava (main runs)
SF = "S_free"
REG_MODE = "inert"               # regolith treatment (set by main)
SUFFIX = {"inert": "", "solid": "_regsolid", "assim": "_assim"}      # file name suffix of each treatment


h_reg = eq.h_regolith            # enthalpy of the regolith (J/kg), integral of Eq. cpR


# %%
# f_R grids
def make_grid(step, last_regular, fR_max=None, last=None):
    """f_R values step, 2 step, ..."""
    fr = np.arange(step, last_regular + 1e-9, step)
    if fR_max is not None:
        fr = np.r_[fr, np.arange(fR_max, last + 1e-9, step)]
    return np.round(fr, 4)


# inert case, T0 = 1773 K: per regolith temperature and terrane, the same for 1 and 4 wt% graphite (the f_R
# values of open_TR400.csv and open_TR1273.csv: a regular grid, then, where it ends earlier, the f_R,max of the
GRID_INERT = {
    400.0: {"HAl": make_grid(0.025, 0.5, 0.5065, 0.6315), "HMg": make_grid(0.025, 0.475, 0.4782, 0.5782),
            "IHK": make_grid(0.025, 0.6, 0.6007, 0.7507), "LMg-HAl": make_grid(0.025, 0.525, 0.5265, 0.6515),
            "N-HMg": make_grid(0.025, 0.5, 0.5188, 0.6438), "N-LMg": make_grid(0.025, 0.8, 0.8024, 1.0024),
            "RB": make_grid(0.025, 0.5, 0.5096, 0.6346)},
    1273.0: {"HAl": make_grid(0.05, 2.55, 2.5941, 3.1941), "HMg": make_grid(0.05, 2.8, 2.8172, 3.5172),
             "IHK": make_grid(0.05, 4.9), "LMg-HAl": make_grid(0.05, 2.8, 2.8273, 3.5273),
             "N-HMg": make_grid(0.05, 3.0, 3.0306, 3.7806), "N-LMg": make_grid(0.05, 4.9),
             "RB": make_grid(0.05, 3.0, 3.0178, 3.7678)},
}
W_GRAPHITE = [0.01, 0.04, 0.12]  # graphite in the regolith (mass fraction)
# options A and B: finer, lower f_R grids (counting the regolith as solid or assimilating it limits f_R much
# more)
GRID_AB = {400.0: np.round(np.arange(0.025, 0.601, 0.025), 4), 1273.0: np.round(np.arange(0.05, 5.001, 0.05), 4)}
# 12 wt% graphite (options A and B): the best f_R is much smaller, grid to f_R = 1.0 at 1273 K
GRID_AB_W12 = {400.0: GRID_AB[400.0], 1273.0: np.round(np.arange(0.05, 1.001, 0.05), 4)}
# other T0: reduced f_R grids around the best cases found at 1773 K, per regolith temperature and w
T0_OTHER = [1573.0, 1623.0, 1673.0, 1723.0, 1823.0]
GRID = {(400.0, 0.04): np.arange(0.0, 0.601, 0.05), (400.0, 0.01): np.arange(0.2, 0.801, 0.05),
        (1273.0, 0.04): np.arange(0.0, 1.401, 0.1), (1273.0, 0.01): np.arange(0.6, 3.601, 0.2),
        # 12 wt% graphite (inert): best f_R at 1773 K is 0.20-0.225 (400 K), 0.25-0.30 (1273
        # K)
        (400.0, 0.12): np.arange(0.025, 0.401, 0.025), (1273.0, 0.12): np.arange(0.05, 0.801, 0.05)}
# extra f_R below the grid for 1 wt% graphite at the lowest T0 (mode allT0fill): [T0s, w, f_R values]
FILL = {400.0: [[1573.0, 1623.0], 0.01, np.arange(0.025, 0.176, 0.025)],
        1273.0: [[1573.0, 1623.0], 0.01, np.arange(0.1, 0.501, 0.1)]}

# Diagnostics (recorded only, they do not change the calculation), reset for each event and written as columns:
# n_bisect_incomplete = root searches stopped by a MAGEMin failure during the bisection, max_bracket_K = widest
diagnostics = {"n_bisect_incomplete": 0, "max_bracket_K": 0.0, "n_min_active": 0}


def reset_diagnostics():
    diagnostics["n_bisect_incomplete"] = 0
    diagnostics["max_bracket_K"] = 0.0
    diagnostics["n_min_active"] = 0


# %%
# Temperature from the heat balance
def solve_T(f, T_hi):
    """Highest T ≤ T_hi with f(T) ≥ 0 (f(T) = heat balance at T, decreasing towards T_hi)."""
    f_hi, s_hi = f(T_hi)
    if f_hi is None:
        return None, "MAGEMin failed"
    if f_hi >= 0:
        return T_hi, s_hi
    hi, lo, s_lo, dT, Tt = T_hi, None, None, 2.0, T_hi
    while Tt > cooling.T_MIN:
        Tt = max(Tt - dT, cooling.T_MIN)
        ft, st_t = f(Tt)
        if ft is None:
            return None, "MAGEMin failed"
        if ft >= 0:
            lo, s_lo = Tt, st_t
            break
        hi = Tt
        dT = min(2 * dT, 50.0)
    if lo is None:
        return None, "heat (T < T_min)"
    for i in range(12):                              # bisection to ~0.5 K
        mid = 0.5 * (lo + hi)
        f_mid, s_mid = f(mid)
        if f_mid is None:
            diagnostics["n_bisect_incomplete"] += 1
            break
        if f_mid >= 0:
            lo, s_lo = mid, s_mid
        else:
            hi = mid
        if hi - lo < 0.5:
            break
    diagnostics["max_bracket_K"] = max(diagnostics["max_bracket_K"], hi - lo)
    return lo, s_lo


# %%
# One event: one lava with f_R kg of regolith containing w graphite
def run_event(sample, comp, fR, w):
    mol = {}
    for ox in iso.OXIDES:
        mol[ox] = float(comp[ox]) * 10 / iso.M[ox]              # mol per kg lava
    Si0 = mol["SiO2"]
    O0 = sum([mol[ox] * iso.N_O[ox] for ox in iso.OXIDES])
    Na0 = mol["Na2O"]
    nC = fR * w * 1000 / M_C                                      # mol C per kg lava
    x = {}                                                        # SiC formed and oxides lost (mol/kg)
    for k in cooling.RXN:
        x[k] = 0.0
    reset_diagnostics()
    base = {"Sample": sample, "S_treatment": SF, "T0(K)": T0, "T_C(K)": cooling.T_C, "f_R": fR, "w": w, "n_C": nC,
            "reg_mode": REG_MODE}
    st0 = cooling.state(mol, T0, sample)
    if st0 is None:
        result = dict(base)
        result["stopped_by"] = "MAGEMin failed at T0"
        return result
    X0 = (1 - st0["phi"]) * cooling.m_sil(mol)
    assim = REG_MODE == "assim"
    # inert/solid: the graphite consumed is heated from T_C to its reaction temperature in ΔH_eff
    # (Eq. Heff, second term); assim: the graphite is heated in Eq. mixB and cools with the lava (Qgr)
    cooling.GRAPHITE_HEAT = not assim
    if assim:
        m_rs = fR * (1 - w)                       # assimilated regolith silicate, kg per kg lava
    else:
        m_rs = 0.0

    heat = {"Qrel": 0.0, "Qgr": 0.0, "QSiC": 0.0}

    def heat_left(Tt, s2, mol_t, Q, T_ref=None, s_ref=None, n_free=0.0, n_SiC=0.0):
        """Heat released by the lava minus heat consumed (reactions Q and heating of the regolith) at Tt."""
        released = cooling.heat_released(T_ref, Tt, s_ref, s2, mol_t, T0, X0, heat["Qrel"])
        if released is None:
            return None
        if T_ref is not None:
            Tr = T_ref
        else:
            Tr = Tt
        # SiC formed before this step cools from Tr to Tt
        released = released + heat["QSiC"] + n_SiC * (heat_fix.H_SiC(Tr) - heat_fix.H_SiC(Tt))
        if assim:
            # regolith already in the silicate; the free graphite cools with it
            return released - Q + heat["Qgr"] + n_free * (eq.H_C(Tr) - eq.H_C(Tt))
        # regolith silicate f_R (1 - w) with Cp_R (Eq. cpR), graphite still
        # present (n_free) with JANAF H_C; the graphite consumed is in Q (ΔH_eff with T_C)
        return (released - Q - eq.heat_regolith(fR * (1 - w), cooling.T_C, Tt)
                - n_free * (eq.H_C(Tt) - eq.H_C(cooling.T_C)))

    def solid_extra(C_used):
        """Mass (kg per kg lava) counted as solid besides silicate crystals and SiC."""
        if REG_MODE == "solid":
            return fR - C_used * M_C / 1000
        if assim:
            return (nC - C_used) * M_C / 1000
        return 0.0

    # 1.
    cache = {}
    if assim:
        # enthalpy of the regolith silicate at T_C, on the MAGEMin scale (same composition as the lava)
        if cooling.T_C >= T_SW:
            sR = cooling.state(mol, cooling.T_C, sample, prefer=st0["melt_source"])
            if sR is not None:
                hR = sR["H"]
            else:
                hR = np.nan
        else:
            s_sw = cooling.state(mol, T_SW, sample, prefer=st0["melt_source"])
            if s_sw is not None:
                hR = s_sw["H"] - (h_reg(T_SW) - h_reg(cooling.T_C))
            else:
                hR = np.nan
        if not np.isfinite(hR):
            result = dict(base)
            result["stopped_by"] = "MAGEMin failed for the regolith"
            return result
        m_lava = cooling.m_sil(mol)

    def balance_mixing(Tt):
        """Heat balance of the mixing of lava and regolith at the trial temperature Tt."""
        key = round(Tt, 2)
        if key not in cache:
            cache[key] = cooling.state(mol, Tt, sample, prefer=st0["melt_source"])
        s2 = cache[key]
        if s2 is None:
            return None, None
        if assim:
            # lava (T0) + regolith silicate (T_C) + graphite (T_C) -> mixture at Tt (Eq. mixB)
            if not (np.isfinite(st0["H"]) and np.isfinite(s2["H"])):
                return None, None
            h = eq.mixing_assimilated(m_lava, st0["H"], s2["H"], m_rs, hR, nC, cooling.T_C, Tt)
            return h, s2
        h = heat_left(Tt, s2, mol, 0.0, T0, st0, n_free=nC)
        if h is None:
            return None, None
        return h, s2

    T, st = solve_T(balance_mixing, T0)
    if T is None:
        result = dict(base)
        result["stopped_by"] = st
        return result
    if assim:
        # from here on, the silicate is lava + regolith (same composition)
        for ox in mol:
            mol[ox] = mol[ox] * (1 + m_rs)
        heat["Qrel"] = 0.0
    elif cooling.HEAT == "MAGEMin":
        heat["Qrel"] = cooling.heat_released(T0, T, st0, st, mol, T0, X0, 0.0)
        if heat["Qrel"] is None:
            result = dict(base)
            result["stopped_by"] = "MAGEMin enthalpy missing"
            return result
    T_mix = T
    Q = 0.0
    C_used = 0.0
    why = "max steps"
    cooling.dH_dissol.clear()

    # 2.
    ms = cooling.m_sil(mol)
    if st["phi"] * ms / (ms + solid_extra(0.0)) < cooling.MELT_MIN:
        why = "melt < 50 % after mixing"
    else:
        for step in range(1, cooling.MAX_STEPS + 1):
            if C_used >= nC * (1 - 1e-9):
                why = "carbon"
                break
            cooling.set_dissol(mol, T, sample, st["melt_source"])
            pCO, r = cooling.gas(st, T, mol)
            dCO, frac = eq.split_step(r, cooling.STEP)
            C_step = dCO + dCO * frac / 2
            if C_used + C_step > nC:
                # last step: limited by the carbon left
                dCO *= (nC - C_used) / C_step
                C_step = nC - C_used
            d = eq.amounts(dCO, frac, r, mol)
            if dCO * r["Na"] / 2 > mol["Na2O"] or dCO * r["K"] / 2 > mol["K2O"] or dCO * r["Mg"] > mol["MgO"]:
                diagnostics["n_min_active"] += 1
            new = dict(mol)
            new["SiO2"] -= d["SiC"] + d["SiO"]
            new["Na2O"] -= d["Na"]
            new["K2O"] -= d["K"]
            new["MgO"] -= d["Mg"]
            cache = {}

            def balance(Tt):
                """Heat balance after this step at the trial temperature Tt (> 0: enough heat)."""
                key = round(Tt, 2)
                if key not in cache:
                    cache[key] = cooling.state(new, Tt, sample, prefer=st["melt_source"])
                s2 = cache[key]
                if s2 is None:
                    return None, None
                key_T = round(T, 2)
                if cooling.HEAT == "MAGEMin" and key_T not in cache:
                    cache[key_T] = cooling.state(new, T, sample, prefer=st["melt_source"])
                Q_trial = Q + eq.heat_consumed(d, {k: cooling.dH_eff(k, Tt) for k in d})
                # inert/solid: graphite left after the step; assim: graphite present at the start of
                # the step cools from T to Tt (the part consumed then reacts at Tt)
                if assim:
                    n_free = nC - C_used
                else:
                    n_free = nC - C_used - C_step
                h = heat_left(Tt, s2, new, Q_trial, T, cache.get(key_T), n_free=n_free, n_SiC=x["SiC"])
                if h is None:
                    return None, None
                return h, s2

            T_new, s_new = solve_T(balance, T)
            if T_new is None:
                why = s_new
                break
            if cooling.HEAT == "MAGEMin":
                heat["Qrel"] = cooling.heat_released(T, T_new, cache.get(round(T, 2)), s_new, new, T0, X0,
                                                     heat["Qrel"])
                if heat["Qrel"] is None:
                    why = "MAGEMin enthalpy missing"
                    break
            Q += eq.heat_consumed(d, {k: cooling.dH_eff(k, T_new) for k in d})
            if assim:
                heat["Qgr"] += (nC - C_used) * (eq.H_C(T) - eq.H_C(T_new))
            heat["QSiC"] += x["SiC"] * (heat_fix.H_SiC(T) - heat_fix.H_SiC(T_new))
            mol = new
            T = T_new
            st = s_new
            C_used += C_step
            for k in d:
                x[k] += d[k]
            ms = cooling.m_sil(mol)
            mc = x["SiC"] * cooling.M_SIC / 1000
            if st["phi"] * ms / (ms + mc + solid_extra(C_used)) < cooling.MELT_MIN:
                why = "melt < 50 %"
                break
            if T <= cooling.T_MIN + 1e-6:
                why = "heat (T < T_min)"
                break

    # 3.
    ms = cooling.m_sil(mol)
    mc = x["SiC"] * cooling.M_SIC / 1000
    if assim:
        # the mixture is all the silicate the GRS sees
        O = O0 * (1 + m_rs) - 2 * x["SiC"] - x["Na"] - x["K"] - x["Mg"] - 2 * x["SiO"]
        Si = Si0 * (1 + m_rs) - x["SiO"]
        O_Si_after = O / Si * iso.WT
        Na_total = Na0 * (1 + m_rs)
    else:
        O = O0 - 2 * x["SiC"] - x["Na"] - x["K"] - x["Mg"] - 2 * x["SiO"]
        Si = Si0 - x["SiO"]
        m_reg = fR * (1 - w)
        O_Si_after = (O + m_reg * O0) / (Si + m_reg * Si0) * iso.WT
        Na_total = Na0
    result = dict(base)
    result.update({"T_mix(K)": T_mix, "T_end(K)": T, "C_used": C_used, "n_SiC": x["SiC"], "Na2O_lost": x["Na"],
                   "K2O_lost": x["K"], "MgO_lost": x["Mg"], "SiO_lost": x["SiO"], "Na_lost_frac": x["Na"] / Na_total,
                   "melt_frac": st["phi"], "phi_tot": st["phi"] * ms / (ms + mc),
                   "phi_mix": st["phi"] * ms / (ms + mc + solid_extra(C_used)), "heat_used_J_kg": Q,
                   "heat_SiC_J_kg": heat["QSiC"],
                   "heat_model": cooling.HEAT, "dissol": cooling.DISSOL,
                   "O_Si_start": O0 / Si0 * iso.WT, "O_Si_after": O_Si_after,
                   "melt_source": st["melt_source"], "stopped_by": why})
    result.update(diagnostics)
    return result


# %%
# Running the events and saving them
def run_jobs(jobs, file_name, have, rows, start_T0):
    """Run the events in jobs ([T0, sample, f_R, w]) that are not yet done, saving after each one."""
    global T0
    comps = pd.read_csv(folder + "data/compositions.csv")
    comps = comps[comps["fO2_case"] == "IW-6.0"].set_index(["Sample", "S_treatment"])
    dead = set()
    if len(rows) and REG_MODE != "inert":
        # on resuming, keep the stops at mixing already found
        for row in rows:
            if row.get("stopped_by") == "melt < 50 % after mixing":
                dead.add((row["Sample"], row["w"], row["T0(K)"]) if start_T0 is None else (row["Sample"], row["w"]))
    t0 = time.time()
    for i in range(len(jobs)):
        t0_event, sample, fR, w = jobs[i]
        if start_T0 is None:
            key, case = (sample, fR, w, t0_event), (sample, w, t0_event)
        else:
            key, case = (sample, round(fR, 4), w), (sample, w)
        if key in have or (REG_MODE != "inert" and case in dead):
            continue
        T0 = t0_event
        e = run_event(sample, comps.loc[(sample, SF)], fR, w)
        if e.get("stopped_by") == "melt < 50 % after mixing":
            dead.add(case)
        rows.append(e)
        pd.DataFrame(rows).to_csv(file_name, index=False)
        print(f"[{i + 1}/{len(jobs)}] T0 {t0_event:.0f} {sample:8s} w {w:.2f} f_R {fR:.3f}: "
              f"T {e.get('T_mix(K)', np.nan):.0f} -> {e.get('T_end(K)', np.nan):.0f} K, "
              f"SiC {e.get('n_SiC', np.nan):.3f}, Na lost {e.get('Na_lost_frac', np.nan):.2f}, "
              f"dO/Si {e.get('O_Si_start', np.nan) - e.get('O_Si_after', np.nan):.4f}, {e['stopped_by']}  "
              f"({time.time() - t0:.0f} s)")
    T0 = 1773.0
    print("wrote", file_name)


def read_done(file_name):
    """Events already in the file (those without a result are run again)."""
    try:
        done = pd.read_csv(file_name)
    except FileNotFoundError:
        return pd.DataFrame()
    if len(done) and "O_Si_after" in done:
        done = done[done["O_Si_after"].notna()]
    return done


def main(mode="test", T_C=400.0, regolith="inert"):
    """T0 = 1773 K: modes "test" and "all"."""
    global REG_MODE
    REG_MODE = regolith
    T_C = float(T_C)
    cooling.T_C = T_C
    if T_C not in GRID_INERT:
        raise ValueError(f"no f_R grid for regolith at {T_C:.0f} K (GRID_INERT has {sorted(GRID_INERT)})")
    if mode == "test":
        jobs = []
        for sample in ["HAl", "N-LMg"]:
            for fR in [0.1, 0.3]:
                jobs.append([1773.0, sample, fR, 0.04])
        file_name = folder + "results/carbon_supply/open_test" + SUFFIX[REG_MODE] + ".csv"
        done = pd.DataFrame()
    else:
        jobs = []
        for sample in sorted(GRID_INERT[T_C]):
            for w in W_GRAPHITE:
                if REG_MODE == "inert":
                    grid = GRID_INERT[T_C][sample]
                elif w == 0.12:
                    grid = GRID_AB_W12[T_C]
                else:
                    grid = GRID_AB[T_C]
                for fR in grid:
                    jobs.append([1773.0, sample, float(round(fR, 4)), float(w)])
        file_name = folder + f"results/carbon_supply/open_TR{T_C:.0f}" + SUFFIX[REG_MODE] + ".csv"
        done = read_done(file_name)
    rows = done.to_dict("records")
    have = set()
    if len(done):
        for a, b, c in done[["Sample", "f_R", "w"]].values:
            have.add((a, round(b, 4), c))
    run_jobs(jobs, file_name, have, rows, start_T0=1773.0)


def main_allT0(T_C=400.0, fill=False, regolith="inert"):
    """Best cases at the other starting temperatures, on reduced f_R grids (open_TR{T_C}_T0s.csv)."""
    global REG_MODE
    REG_MODE = regolith
    T_C = float(T_C)
    cooling.T_C = T_C
    file_name = folder + f"results/carbon_supply/open_TR{T_C:.0f}" + SUFFIX[REG_MODE] + "_T0s.csv"
    done = read_done(file_name)
    rows = done.to_dict("records")
    have = set()
    if len(done):
        for a, b, c, d in done[["Sample", "f_R", "w", "T0(K)"]].values:
            have.add((a, round(b, 4), c, d))
    samples = sorted(GRID_INERT[T_C])
    jobs = []
    if fill:
        T0s, w_fill, grid = FILL[T_C]
        for t0 in T0s:
            for sample in samples:
                for fR in grid:
                    jobs.append([t0, sample, round(float(fR), 4), w_fill])
    else:
        for t0 in T0_OTHER:
            for sample in samples:
                for w in [0.04, 0.01, 0.12]:
                    if REG_MODE == "inert":
                        grid = GRID[(T_C, w)]
                    elif w == 0.12:
                        grid = GRID_AB_W12[T_C]
                    else:
                        grid = GRID_AB[T_C]
                    for fR in grid:
                        if fR > 0:
                            jobs.append([t0, sample, round(float(fR), 4), w])
    run_jobs(jobs, file_name, have, rows, start_T0=None)


if __name__ == "__main__":
    # python run_carbon_supply_open.py <all|test|allT0|allT0fill> <T_C> [inert|solid|assim]
    arguments = sys.argv[1:]
    if not arguments:
        arguments = ["test"]
    regolith = "inert"
    if len(arguments) > 2:
        regolith = arguments[2]
    if regolith not in SUFFIX:
        raise ValueError(f"regolith treatment must be one of {list(SUFFIX)}")
    T_C = 400.0
    if len(arguments) > 1:
        T_C = float(arguments[1])
    if arguments[0] in ["allT0", "allT0fill"]:
        if arguments[0] == "allT0fill" and regolith != "inert":
            raise ValueError("allT0fill is only needed for the inert case (the A/B grids already start at low f_R)")
        main_allT0(T_C, fill=arguments[0] == "allT0fill", regolith=regolith)
    else:
        main(arguments[0], T_C, regolith=regolith)
