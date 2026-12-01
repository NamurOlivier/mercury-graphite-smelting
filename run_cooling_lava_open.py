# %%
# One cooling lava in an open system, with MAGEMin at every step
# Usage:
#   python run_cooling_lava_open.py test
#   python run_cooling_lava_open.py all
#   python run_cooling_lava_open.py sis_test
#   python run_cooling_lava_open.py sis
#   python run_cooling_lava_open.py hotC
#   python run_cooling_lava_open.py hotT

import os
import json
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
import equations as eq
import activities
import run_isothermal_open as iso
import sulfide_smelting
import heat_fix

physical = json.load(open(folder + "data/scenarios.json"))["physical"]
CP = physical["Cp_melt_J_kg_K"]          # constant heat capacity (HEAT = "constant" only)
L = physical["latent_heat_J_kg"]         # constant latent heat (HEAT = "constant" only)

HEAT = "MAGEMin"          # heat released from MAGEMin enthalpies ("constant": Cp and L)
DISSOL = True             # add the enthalpy of taking the oxides out of the melt
GRAPHITE_HEAT = True
T_C = 400.0               # temperature of the graphite (K)
T_MIN = 1273.0            # lowest temperature (K)
MELT_MIN = 0.50           # stop at 50 % melt
STEP = 0.02               # mol oxide reduced per kg starting melt per step
MAX_STEPS = 400
T0S = [1573.0, 1623.0, 1673.0, 1723.0, 1773.0, 1823.0]      # starting temperatures
M_SIC = 40.0962
MOLAR_MASSES = {"SiO2": 60.0843, "Al2O3": 101.9613, "CaO": 56.0774, "MgO": 40.3044, "FeO": 71.844,
                "K2O": 94.196, "Na2O": 61.9789, "TiO2": 79.8658, "Cr2O3": 151.990, "H2O": 18.01528}

# processes along the paths: SiC formation and the vapours (reactions of Table 2 in equations.PATH_REACTION)
RXN = ["SiC", "Na", "K", "Mg", "SiO"]
H_C = eq.H_C                                         # molar enthalpy of graphite (JANAF), Eq. HC


# %%
# Enthalpy of the reactions
dH_dissol = {}            # δH_i (J/mol) of the current step, set by set_dissol()
# oxide taken from the melt by each reaction (+1) or returned to it (-1)
OXIDE_OF = {"SiC": {"SiO2": 1}, "SiO": {"SiO2": 1}, "Na": {"Na2O": 1}, "K": {"K2O": 1}, "Mg": {"MgO": 1},
            "SiS": {"SiO2": 1, "MgO": -1}}
ACTIVITY_COLUMN = {"SiO2": "a(SiO2)_SiO2_l", "Na2O": "a(Na2O)_Na2O_l", "MgO": "a(MgO)_MgO_cr", "K2O": "a(K2O)_K2O_cr"}
DT_DISSOL = 5.0           # K, for the temperature derivative of the activities


def set_dissol(mol, T, sample, source="MAGEMin"):
    """Third term of Eq. Heff, R T² (∂ln a_i/∂T)_n (J per mol oxide), for the step starting at (mol, T): extra heat
    consumed when oxide i is taken from the melt + crystals instead of from its pure standard state."""
    global dH_dissol
    if not DISSOL:
        dH_dissol = {}
        return dH_dissol
    wt = iso.wt_from_mol(mol)
    if source == "Na-scaled":
        wt = wt.copy()
        wt["Na2O"] *= 0.65
    low = iso.point(wt, T - DT_DISSOL)
    high = iso.point(wt, T + DT_DISSOL)
    new = dict(dH_dissol)
    if low.get("converged", False) and high.get("converged", False):
        for ox in ACTIVITY_COLUMN:
            a1 = float(low.get(ACTIVITY_COLUMN[ox], np.nan))
            a2 = float(high.get(ACTIVITY_COLUMN[ox], np.nan))
            if a1 > 0 and a2 > 0:
                new[ox] = eq.dH_extraction(a1, a2, T, DT_DISSOL)
            else:
                new[ox] = 0.0
    if sample == "N-LMg" or iso.nak_al(mol) >= 0.9 or source != "MAGEMin":
        new["Na2O"] = eq.dH_extraction_constant_gamma(iso.GAMMA_NA_1673)
        if sample == "N-LMg":
            new["K2O"] = 0.0
    dH_dissol = new
    return dH_dissol


def dH_eff(key, T):
    """Eq. Heff: heat consumed per mol of reaction `key` (SiC, Na, K, Mg, SiO, SiS) at T (J/mol)."""
    extraction = 0.0                                 # third term of Eq. Heff (DISSOL)
    if DISSOL:
        terms = []
        for ox in OXIDE_OF[key]:
            terms.append(OXIDE_OF[key][ox] * dH_dissol.get(ox, 0.0))
        extraction = sum(terms)
    if GRAPHITE_HEAT:
        T_graphite = T_C
    else:
        T_graphite = None
    return eq.dH_eff(eq.PATH_REACTION[key], T, T_graphite, extraction)


def m_sil(mol):
    """Mass (kg) of the silicate part per kg of starting melt."""
    return sum([max(mol[ox], 0.0) * iso.M[ox] for ox in iso.OXIDES]) / 1000.0


# %%
# State of the lava (MAGEMin)
def liquid_wt(out):
    """Liquid composition (wt% oxides) from a MAGEMin output, or None."""
    try:
        names = [str(x) for x in out.oxides]
        phases = [str(x) for x in out.ph]
        if "liq" not in phases:
            return None
        i = phases.index("liq")
        k = 0
        for j in range(i):
            if int(out.ph_type[j]) == 1:
                k = k + 1
        solution = out.SS_vec[k]
        try:
            comp = np.array([float(c) for c in solution.Comp_wt])
        except Exception:
            # mole fractions -> wt
            x = np.array([float(c) for c in solution.Comp])
            comp = x * np.array([MOLAR_MASSES.get(n, 0.0) for n in names])
        comp = 100 * comp / comp.sum()
        return dict(zip(names, comp))
    except Exception:
        return None


def point_liq(wt, T):
    """iso.point, plus the liquid composition (for the S solubility)."""
    try:
        out = iso.minimise(wt, T)
        r = activities.activities_point(wt, T, 1.0, out)
        r["liq_wt"] = liquid_wt(out)
        r["H_J_kg"] = iso.enthalpy_J_kg(out)
        return r
    except Exception as e:
        return {"converged": False, "error": str(e)[:200]}


def state(mol, T, sample, prefer="MAGEMin", liq=False):
    """MAGEMin at the current bulk and T -> melt fraction, activities and enthalpy (None if MAGEMin fails)."""
    wt = iso.wt_from_mol(mol)
    w2 = wt.copy()
    w2["Na2O"] *= 0.65
    order = [["MAGEMin", wt]]
    if sample == "N-LMg":
        if prefer == "Na-scaled":
            order = [["Na-scaled", w2], ["MAGEMin", wt]]
        else:
            order = [["MAGEMin", wt], ["Na-scaled", w2]]
    r = None
    source = None
    for src, w in order:
        if liq:
            r = point_liq(w, T)
        else:
            r = iso.point(w, T)
        if r.get("converged", False):
            source = src
            break
    if source is None:
        return None

    gamma_Na = np.exp(np.log(iso.GAMMA_NA_1673) * 1673.0 / T)
    if sample == "N-LMg" or iso.nak_al(mol) >= 0.9 or source != "MAGEMin":
        aNa2O = (gamma_Na * iso.x_naO05(mol)) ** 2
        Na_source = "constant gamma"
    else:
        aNa2O = float(r["a(Na2O)_Na2O_l"])
        Na_source = "MAGEMin"
    if sample == "N-LMg":
        aK2O = np.nan
    else:
        aK2O = float(r.get("a(K2O)_K2O_cr", np.nan))
    if source == "MAGEMin":
        liq_wt = r.get("liq_wt")
    else:
        liq_wt = None
    return {"phi": float(r["melt_frac"]), "aSiO2": float(r["a(SiO2)_SiO2_l"]), "aMgO": float(r["a(MgO)_MgO_cr"]),
            "aK2O": aK2O, "aNa2O": aNa2O, "aNa2O_source": Na_source, "melt_source": source,
            "phases": r.get("phases", ""), "liq_wt": liq_wt, "H": float(r.get("H_J_kg", np.nan))}


def heat_released(T, Tt, s_T, s_t, mol_t, T0, X0, Q_released):
    """Heat released by the lava (J per kg of starting melt) from T0 down to the trial temperature Tt, for the bulk
    mol_t of this step."""
    if HEAT == "MAGEMin":
        if s_T is None or not np.isfinite(s_T["H"]) or not np.isfinite(s_t["H"]):
            return None
        return Q_released + eq.heat_released(m_sil(mol_t), s_T["H"], s_t["H"])      # Eq. heat, left side
    return CP * (T0 - Tt) + L * ((1 - s_t["phi"]) * m_sil(mol_t) - X0)


# %%
# Gas
def a_MgS(sis, T, pCO, mol, st=None):
    """MgS activity for sulfide smelting (0 without sulfide)."""
    if not sis or sis["S"] <= 0:
        return 0.0
    logfO2 = float(eq.logfO2_CCO(T, pCO))                    # Eq. CCO2
    if st:
        m_melt = max(st["phi"] * m_sil(mol), 1e-6)            # kg melt per kg starting melt
        liq = st.get("liq_wt")
    else:
        m_melt = max(1.0 * m_sil(mol), 1e-6)
        liq = None
    S_wt = sis["S"] * sulfide_smelting.M_S / (10 * m_melt)    # wt% S in the melt
    if liq:
        comp = {}
        for o in sulfide_smelting.M_OX:
            comp[o] = liq.get(o, 0.0)
    else:
        comp = iso.wt_from_mol(mol)
    sis["S_melt_wt"] = S_wt
    sis["SCSS_wt"] = sulfide_smelting.scss(comp, T, logfO2)
    return sis["X_MgS"] * min(1.0, S_wt / sis["SCSS_wt"])


def gas(st, T, mol, sis=None):
    """pCO of SiC formation (Eq. thrSiC) and the vapour/CO ratios r_i of the gas (Eqs. pNa, rSiS)."""
    if mol["K2O"] > 1e-9:
        aK = st["aK2O"]
    else:
        aK = np.nan                                  # no K left: no K vapour
    pCO, r = eq.gas_with_SiC(T, st["aSiO2"], st["aNa2O"], st["aMgO"], aK)
    if sis is not None:
        a = a_MgS(sis, T, pCO, mol, st)
        sis["aMgS"] = a
        r["SiS"] = eq.ratio_SiS_SiC(T, a, st["aMgO"])
    return pCO, r


# %%
# One cooling lava
def run_event(sample, S_treatment, T0, comp, with_sis=False):
    """One cooling lava starting at T0; one row per step."""
    mol = {}
    for ox in iso.OXIDES:
        mol[ox] = float(comp[ox]) * 10 / iso.M[ox]                # mol per kg starting melt
    sis = None
    if with_sis:
        n_MgS = comp["MgS_removed"] / sulfide_smelting.M_MGS
        n_CaS = comp["CaS_removed"] / sulfide_smelting.M_CAS
        S0 = float(sulfide_smelting.S_wt[sample]) * 10 / sulfide_smelting.M_S       # mol S per kg
        sis = {"S0": S0, "X_MgS": n_MgS / (n_MgS + n_CaS), "aMgS": np.nan}
        sis["S"] = sis["S0"]
    Si0 = mol["SiO2"]
    O0 = sum([mol[ox] * iso.N_O[ox] for ox in iso.OXIDES])
    Na0 = mol["Na2O"]
    x = {}                                           # SiC formed and oxides lost (mol/kg)
    for k in RXN:
        x[k] = 0.0
    x["SiS"] = 0.0
    dH_dissol.clear()
    st = state(mol, T0, sample, liq=with_sis)
    if st is None:
        return [{"Sample": sample, "S_treatment": S_treatment, "T0(K)": T0, "step": 0,
                 "stopped_by": "MAGEMin failed at T0"}]
    X0 = (1 - st["phi"]) * m_sil(mol)
    T = T0
    Q = 0.0
    Q_released = 0.0
    Q_SiC = 0.0
    rows = []
    why = "max steps"

    def record(step, st, T, pCO=np.nan, r=None):
        ms = m_sil(mol)
        mc = x["SiC"] * M_SIC / 1000
        O = O0 - 2 * x["SiC"] - x["Na"] - x["K"] - x["Mg"] - 2 * x["SiO"] - x["SiS"]
        row = {"Sample": sample, "S_treatment": S_treatment, "T0(K)": T0, "step": step, "T(K)": T,
               "n_SiC": x["SiC"], "Na2O_lost": x["Na"], "K2O_lost": x["K"], "MgO_lost": x["Mg"],
               "SiO_lost": x["SiO"], "Na_lost_frac": x["Na"] / Na0, "melt_frac": st["phi"],
               "phi_tot": st["phi"] * ms / (ms + mc), "SiC_wt_pct": 100 * mc / (ms + mc), "heat_used_J_kg": Q,
               "heat_SiC_J_kg": Q_SiC,
               "heat_model": HEAT, "dissol": DISSOL}
        for ox in ACTIVITY_COLUMN:
            row[f"dH_dissol_{ox}_kJ"] = dH_dissol.get(ox, np.nan) / 1e3
        row["O_Si_bulk"] = O / (Si0 - x["SiO"] - x["SiS"]) * iso.WT
        row["aSiO2"] = st["aSiO2"]
        row["aNa2O"] = st["aNa2O"]
        row["aNa2O_source"] = st["aNa2O_source"]
        row["melt_source"] = st["melt_source"]
        row["phases"] = st["phases"]
        row["pCO_SiC"] = pCO
        if r:
            for k in r:
                row["r_" + k] = r[k]
        if sis:
            row["SiS_lost"] = x["SiS"]
            row["S_left_frac"] = sis["S"] / sis["S0"]
            row["aMgS"] = sis["aMgS"]
            row["S_melt_wt"] = sis.get("S_melt_wt", np.nan)
            row["SCSS_wt"] = sis.get("SCSS_wt", np.nan)
        wt = iso.wt_from_mol(mol)
        for ox in wt.index:
            row["bulk_" + ox] = wt[ox]
        rows.append(row)

    record(0, st, T)
    if rows[-1]["phi_tot"] < MELT_MIN:
        why = "melt < 50 % at T0"
    else:
        for step in range(1, MAX_STEPS + 1):
            set_dissol(mol, T, sample, st["melt_source"])
            pCO, r = gas(st, T, mol, sis)
            r_SiS = r.get("SiS", 0.0)

            # amounts reduced in this step (Σ Δx_i = STEP mol of oxides), in the proportions of the gas
            dCO, frac = eq.split_step(r, STEP)
            d = eq.amounts(dCO, frac, r, mol)
            if sis is not None:
                d["SiS"] = min(dCO * r_SiS, sis["S"])
            new = dict(mol)
            new["SiO2"] -= d["SiC"] + d["SiO"] + d.get("SiS", 0.0)
            new["Na2O"] -= d["Na"]
            new["K2O"] -= d["K"]
            new["MgO"] += d.get("SiS", 0.0) - d["Mg"]
            cache = {}

            def balance(Tt):
                """Heat balance after this step at the trial temperature Tt (> 0: enough heat)."""
                key = round(Tt, 2)
                if key not in cache:
                    cache[key] = state(new, Tt, sample, prefer=st["melt_source"], liq=with_sis)
                s2 = cache[key]
                if s2 is None:
                    return None, None
                if HEAT == "MAGEMin" and round(T, 2) not in cache:
                    cache[round(T, 2)] = state(new, T, sample, prefer=st["melt_source"], liq=with_sis)
                released = heat_released(T, Tt, cache.get(round(T, 2)), s2, new, T0, X0, Q_released)
                if released is None:
                    return None, None
                # SiC formed before this step cools from T to Tt (the SiC of this step forms at Tt)
                released = released + Q_SiC + x["SiC"] * (heat_fix.H_SiC(T) - heat_fix.H_SiC(Tt))
                dQ = eq.heat_consumed(d, {k: dH_eff(k, Tt) for k in d})          # Eq. heat, right side
                return released - (Q + dQ), s2

            # bracket: f(T) < 0 (heat missing at the current T); step down until f ≥ 0
            hi = T
            f_hi, s_hi = balance(T)
            if f_hi is None:
                why = "MAGEMin failed"
                break
            if f_hi >= 0:
                lo = T
                s_new = s_hi
            else:
                lo, f_lo, s_lo, dT = None, None, None, 2.0
                Tt = T
                while Tt - dT >= T_MIN:
                    Tt -= dT
                    ft, st_t = balance(Tt)
                    if ft is None:
                        break
                    if ft >= 0:
                        lo, f_lo, s_lo = Tt, ft, st_t
                        break
                    hi, f_hi = Tt, ft
                    dT *= 2
                if lo is None:
                    if Tt - dT < T_MIN:
                        why = "heat (T < T_min)"
                    else:
                        why = "MAGEMin failed"
                    break
                for i in range(10):                    # bisection to ~0.5 K
                    mid = 0.5 * (lo + hi)
                    f_mid, s_mid = balance(mid)
                    if f_mid is None:
                        break
                    if f_mid >= 0:
                        lo, s_lo = mid, s_mid
                    else:
                        hi = mid
                    if hi - lo < 0.5:
                        break
                s_new = s_lo
            T_new = lo

            # accept the step
            Q += eq.heat_consumed(d, {k: dH_eff(k, T_new) for k in d})
            Q_SiC += x["SiC"] * (heat_fix.H_SiC(T) - heat_fix.H_SiC(T_new))
            if HEAT == "MAGEMin":
                Q_released = heat_released(T, T_new, cache.get(round(T, 2)), s_new, new, T0, X0, Q_released)
                if Q_released is None:
                    why = "MAGEMin enthalpy missing"
                    break
            mol = new
            for k in d:
                x[k] += d[k]
            if sis is not None:
                sis["S"] -= d["SiS"]
            T = T_new
            st = s_new
            record(step, st, T, pCO, r)
            if rows[-1]["phi_tot"] < MELT_MIN:
                why = "melt < 50 %"
                break
            if T <= T_MIN + 1e-6:
                why = "heat (T < T_min)"
                break
    for row in rows:
        row["stopped_by"] = why
    return rows


# %%
# All events
def main(mode="test"):
    global T_C, GRAPHITE_HEAT
    comps = pd.read_csv(folder + "data/compositions.csv")
    comps = comps[comps["fO2_case"] == "IW-6.0"].set_index(["Sample", "S_treatment"])
    with_sis = mode in ["sis", "sis_test"]
    if mode == "hotC":
        T_C = 1273.0                                 # graphite preheated to 1273 K
    if mode == "hotT":
        GRAPHITE_HEAT = False
    file_names = {"test": "open_test.csv", "sis_test": "open_SiS_test.csv", "sis": "open_events_SiS.csv",
                  "hotC": "open_events_TC1273.csv", "hotT": "open_events_TClava.csv"}
    file_name = folder + "results/cooling_lava/" + file_names.get(mode, "open_events.csv")

    if mode in ["test", "sis_test"]:
        done = pd.DataFrame()
    else:
        try:
            done = pd.read_csv(file_name)
        except FileNotFoundError:
            done = pd.DataFrame()
    rows = done.to_dict("records")
    have = set()
    if len(done):
        for key in done[["Sample", "S_treatment", "T0(K)"]].drop_duplicates().values:
            have.add(tuple(key))

    jobs = []
    if mode == "test":
        jobs = [["HAl", "S_free", 1773.0], ["N-LMg", "S_free", 1773.0]]
    elif mode == "sis_test":
        jobs = [["HAl", "S_corrected", 1773.0]]
    else:
        for sample, S_treatment in comps.index:
            if mode in ["hotC", "hotT"] and S_treatment != "S_free":
                continue
            if mode == "sis" and S_treatment != "S_corrected":
                continue
            for T0 in T0S:
                jobs.append([sample, S_treatment, T0])

    t0 = time.time()
    for sample, S_treatment, T0 in jobs:
        if (sample, S_treatment, T0) in have:
            continue
        event = run_event(sample, S_treatment, T0, comps.loc[(sample, S_treatment)], with_sis=with_sis)
        for row in event:
            if GRAPHITE_HEAT:
                row["T_C(K)"] = T_C
            else:
                row["T_C(K)"] = np.nan
        rows += event
        pd.DataFrame(rows).to_csv(file_name, index=False)
        e = event[-1]
        line = (f"{sample:8s} {S_treatment:12s} T0 {T0:.0f} K: {len(event) - 1:3d} steps, "
                f"T_end {e.get('T(K)', np.nan):.0f} K, SiC {e.get('n_SiC', np.nan):.2f}, "
                f"Na lost {e.get('Na_lost_frac', np.nan):.2f}, "
                f"O/Si {event[0].get('O_Si_bulk', np.nan):.3f} -> {e.get('O_Si_bulk', np.nan):.3f}, ")
        if with_sis:
            line = line + f"S left {e.get('S_left_frac', np.nan):.2f}, "
        print(line + f"{e['stopped_by']}  ({time.time() - t0:.0f} s)")
    print("wrote", file_name)


if __name__ == "__main__":
    mode = "test"
    if len(sys.argv) > 1:
        mode = sys.argv[1]
    main(mode)
