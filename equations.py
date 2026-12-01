# %%
# The equations of the Methods (thermodynamic framework, smelting reactions, gas pressure thresholds), one
# function per equation, with the symbols of the manuscript.

import os
import sys
import numpy as np

if "__file__" in globals():
    folder = os.path.dirname(os.path.abspath(__file__))
else:
    folder = os.getcwd()
while not os.path.exists(os.path.join(folder, "thermo.py")) and folder != "/":
    folder = os.path.dirname(folder)
folder = folder + "/"
sys.path.append(folder)
import thermo

R = 8.314462618          # gas constant (J/mol/K)

# %%
# Smelting reactions (Eqs. sFe-sSiS) and their equilibrium constants
REACTION = {
    "CCO1": "C_CO",
    "CO2":  "CO_disprop",
    "sSi":  "smelt_Si",
    "sSiC": "smelt_SiC",
    "sNa":  "smelt_Na",
    "sMg":  "smelt_Mg",
    "sK":   "smelt_K",
    "sCa":  "smelt_Ca",
    "sAl":  "smelt_Al",
    "sAl2O": "smelt_Al2O",
    "sAlO": "smelt_AlO",
    "sSiO": "SiO2_C_SiO",
    "sSiS": "smelt_SiS",
}

# vapour-producing reactions (Eqs. sNa-sSiO): oxide j releases m vapour atoms (molecules) A and n CO (Eq. Kj)
VAPOUR = {
    # reaction oxide m n
    "Na":  ["sNa",   "Na2O",  2, 1],
    "K":   ["sK",    "K2O",   2, 1],
    "Mg":  ["sMg",   "MgO",   1, 1],
    "Ca":  ["sCa",   "CaO",   1, 1],
    "Al":  ["sAl",   "Al2O3", 2, 3],
    "Al2O": ["sAl2O", "Al2O3", 1, 2],
    "AlO": ["sAlO",  "Al2O3", 2, 1],
    "SiO": ["sSiO",  "SiO2",  1, 1],
}


def logK(reaction, T):
    """log10 of the equilibrium constant of a reaction of the manuscript (Table 2), e.g. logK("sNa", 1773)."""
    value = np.asarray(thermo.logK(REACTION[reaction], T), dtype=float)
    if value.ndim == 0:
        return float(value)
    return value


def K(reaction, T):
    """Equilibrium constant of a reaction of the manuscript (Table 2), e.g. K("sNa", 1773)."""
    return 10 ** logK(reaction, T)


# %%
# Oxygen fugacity: IW and graphite-CO (Eqs. IWmu, CCO2, CO2CO)
def logfO2_IW(T):
    """Eq. IWmu: iron-wüstite buffer at 1 bar (O'Neill), valid above 1184 K (extrapolated above 1644 K)."""
    if np.any(np.asarray(T) <= 1184.0):
        raise ValueError("Eq. IWmu is used above 1184 K only")
    mu = -550915.0 + 269.106 * T - 16.9484 * T * np.log(T)      # RT ln fO2 (J/mol)
    return mu / (R * T * np.log(10))


def logfO2_CCO(T, pCO, aC=1.0):
    """Eq. CCO2: oxygen fugacity of the graphite-CO buffer at the CO pressure pCO (fCO = pCO)."""
    return 2 * np.log10(pCO) - 2 * np.log10(aC) - logK("CCO1", T)


def ratio_CO2_CO(T, pCO):
    """Eq. CO2CO: pCO2/pCO in equilibrium with graphite."""
    return K("CO2", T) * pCO


# %%
# Gas pressure of each reaction (Eqs. thrFe, thrSiC, thrvap)
def pCO_Fe(T, dIW):
    """Eq. thrFe: CO pressure below which graphite reduces FeO, the melt being at ΔIW."""
    logfO2 = logfO2_IW(T) + dIW
    return (K("CCO1", T) * 10 ** logfO2) ** 0.5


def pCO_SiC(T, aSiO2):
    """Eq. thrSiC: CO pressure below which graphite reduces SiO2 to SiC (SiC and graphite pure)."""
    return (K("sSiC", T) * aSiO2) ** 0.5


def pCO_Si(T, aSiO2, aSi=1.0):
    """Eq. sSi alone: CO pressure below which graphite reduces SiO2 to Si metal (pure Si: aSi = 1)."""
    return (K("sSi", T) * aSiO2 / aSi) ** 0.5


def pCO_vapour(vapour, T, a_j):
    """Eq. thrvap: CO pressure below which graphite reduces oxide j if this reaction alone makes the gas (pA = m/n
    pCO)."""
    reaction, oxide, m, n = VAPOUR[vapour]
    return ((n / m) ** m * K(reaction, T) * a_j) ** (1 / (m + n))


# %%
# Vapour pressures at a given CO pressure (Eq. Kj solved for pA; Eq. pNa at pCO = pCO^SiC)
def p_vapour(vapour, T, a_j, pCO):
    """Eq. Kj solved for the vapour pressure: pA = (K_j a_j / pCO^n)^(1/m)."""
    reaction, oxide, m, n = VAPOUR[vapour]
    return (K(reaction, T) * a_j / pCO ** n) ** (1 / m)


def ratio_SiS(T, aMgS, aSiO2, aMgO, pCO):
    """SiS/CO in the gas (Eq. sSiS): K(sSiS) = pSiS pCO aMgO / (aMgS aSiO2), so pSiS/pCO = K aMgS aSiO2 / (aMgO
    pCO²)."""
    return K("sSiS", T) * aMgS * aSiO2 / (aMgO * pCO ** 2)


# %%
# All vapour-producing reactions together, without SiC (Eq. vaponly)
def pCO_vapour_only(T, activities):
    """Eq. vaponly: common CO pressure of all vapour-producing reactions (no SiC)."""
    from scipy.optimize import brentq
    included = []
    for v in VAPOUR:
        if np.isfinite(activities.get(v, np.nan)):
            included.append(v)

    def balance(log_p):
        # log of the CO released with the vapours minus log pCO (zero at the solution)
        co = []
        for v in included:
            reaction, oxide, m, n = VAPOUR[v]
            co.append(n / m * p_vapour(v, T, activities[v], np.exp(log_p)))
        return np.log(sum(co)) - log_p

    pCO = float(np.exp(brentq(balance, np.log(1e-14), np.log(1e4))))
    p = {}
    for v in included:
        p[v] = p_vapour(v, T, activities[v], pCO)
    return pCO, p


# Al gases released by Al2O3 reduction (Eqs. sAl, sAl2O, sAlO)
AL_GASES = ["Al", "Al2O", "AlO"]


def pCO_Al(T, a_Al2O3):
    """Threshold of Al2O3 reduction (text after Eq. thrNa): Al, Al2O and AlO form together, and the gas made by
    Al2O3 alone has Al:O = 2:3, so pCO^Al = 3/2 pAl + 2 pAl2O + ½ pAlO (Eq. vaponly restricted to the Al gases),
    each pressure from Eq. Kj."""
    return pCO_vapour_only(T, {v: a_Al2O3 for v in AL_GASES})


# %%
# Total gas pressure and depth (Eqs. Pgas, XCO, bubble)
def X_CO_reaction(vapour):
    """Mole fraction of CO in the gas of a vapour-producing reaction alone: n/(m+n) (1/3, 1/2, 3/5 or 2/3)."""
    reaction, oxide, m, n = VAPOUR[vapour]
    return n / (m + n)


def X_CO_with_vapours(pCO, p_vapours):
    """Eq. XCO: mole fraction of CO when the gas also contains the vapours p_i (dict or list) in equilibrium."""
    if isinstance(p_vapours, dict):
        p_vapours = list(p_vapours.values())
    return pCO / (pCO + sum(p_vapours))


def P_gas(pCO, X_CO):
    """Eq. Pgas: total pressure of the gas."""
    return pCO / X_CO


def depth(P_gas_bar, rho=3000.0, g=3.7, sigma=0.35, r=None):
    """Eq. bubble: maximum depth (m) at which the gas can form bubbles of radius r (m); r = None: large bubbles."""
    P = P_gas_bar * 1e5                                  # Pa
    if r is not None:
        P = P - 2 * sigma / r
    return P / (rho * g)


# %%
# Reduction paths: gas with SiC, oxides reduced at each step, heat balance

# %%
# Gas in equilibrium with melt, graphite and SiC (Eqs. thrSiC, pNa, rSiS)
def gas_with_SiC(T, aSiO2, aNa2O, aMgO, aK2O=np.nan, aMgS=None):
    """CO pressure set by SiC (Eq. thrSiC) and the vapour/CO ratios r_A = p_A^SiC / p_CO^SiC of the gas (Eq. pNa):
    Na, K, Mg and SiO (Ca and Al are neglected along the paths), and SiS if aMgS is given (Eq. rSiS)."""
    pCO = pCO_SiC(T, aSiO2)
    r = {}
    r["Na"] = p_vapour("Na", T, max(aNa2O, 0), pCO) / pCO
    if np.isfinite(aK2O) and aK2O > 0:
        r["K"] = p_vapour("K", T, aK2O, pCO) / pCO
    else:
        r["K"] = 0.0
    r["Mg"] = p_vapour("Mg", T, aMgO, pCO) / pCO
    r["SiO"] = p_vapour("SiO", T, aSiO2, pCO) / pCO
    if aMgS is not None:
        r["SiS"] = ratio_SiS_SiC(T, aMgS, aMgO)
    return pCO, r


def ratio_SiS_SiC(T, aMgS, aMgO):
    """Eq. rSiS: pSiS/pCO at the CO pressure set by SiC, K(sSiS) aMgS / (K(sSiC) aMgO)."""
    return K("sSiS", T) * aMgS / (K("sSiC", T) * aMgO)


def CO_from_SiC(r):
    """Fraction of the CO made by SiC formation: 1 - Σ (oxide per vapour) r_A (the rest comes with the vapours)."""
    return 1 - r["Na"] / 2 - r["K"] / 2 - r["Mg"] - r["SiO"] - r.get("SiS", 0.0)


def split_step(r, step, frac=None):
    """One step of a path: Σ_i Δx_i = step (mol of oxide per kg of starting lava), in the proportions of the gas."""
    if frac is None:
        frac = max(CO_from_SiC(r), 0.0)
    per_CO = frac / 2 + r["Na"] / 2 + r["K"] / 2 + r["Mg"] + r["SiO"] + r.get("SiS", 0.0)
    return step / per_CO, frac


def amounts(dCO, frac, r, mol):
    """Δx_i of each reaction for dCO mol of CO (no more Na2O, K2O and MgO than left in the melt)."""
    d = {"SiC": dCO * frac / 2,
         "Na": min(dCO * r["Na"] / 2, mol["Na2O"]),
         "K": min(dCO * r["K"] / 2, mol["K2O"]),
         "Mg": min(dCO * r["Mg"], mol["MgO"]),
         "SiO": dCO * r["SiO"]}
    return d


# %%
# Heat (Eqs. heat, Heff)
T_GRAPHITE = np.array([298.15, 400, 500, 600, 800, 1000, 1200, 1400, 1500, 1600, 1700, 1800, 1900, 2000])
H_GRAPHITE = np.array([0, 1.039, 2.365, 3.943, 7.637, 11.795, 16.240, 20.879, 23.253, 25.658, 28.090, 30.547,
                       33.026, 35.525])

# reaction (Table 2) of each process along the paths
PATH_REACTION = {"SiC": "sSiC", "Na": "sNa", "K": "sK", "Mg": "sMg", "SiO": "sSiO", "SiS": "sSiS"}


def H_C(T):
    """Molar enthalpy of graphite, H(T) - H(298) (J/mol), JANAF; H_C(T) - H_C(T_C) is the integral of Eq. Heff."""
    return float(np.interp(T, T_GRAPHITE, H_GRAPHITE)) * 1e3


def nu_C(reaction):
    """ν_i: mol of graphite used by a reaction (3 for SiC formation, 1 for the vapour-producing reactions)."""
    return -thermo.REACTIONS[REACTION[reaction]]["C"]


def dH_reaction(reaction, T):
    """Δr H_i(T) (J/mol) from JANAF, oxide in its pure standard state (first term of Eq. Heff, Table 2)."""
    return float(thermo.dH_reaction(REACTION[reaction], T))


def dH_extraction(a_low, a_high, T, dT):
    """Third term of Eq. Heff: R T² (∂ln a_i/∂T)_n from the activities at T - dT and T + dT (J/mol)."""
    return R * T ** 2 * (np.log(a_high) - np.log(a_low)) / (2 * dT)


def dH_extraction_constant_gamma(gamma_1673, T_ref=1673.0):
    """Third term of Eq. Heff for Na2O with RT ln γ(NaO0.5) constant (N-LMg): -2 R T_ref ln γ (192 kJ/mol)."""
    return -2 * R * T_ref * np.log(gamma_1673)


def dH_eff(reaction, T, T_C=None, extraction=0.0):
    """Eq. Heff: ΔH_eff,i(T) = Δr H_i(T) + ν_i [H_C(T) - H_C(T_C)] + extraction (J/mol)."""
    h = dH_reaction(reaction, T)
    if T_C is not None:
        h = h + nu_C(reaction) * (H_C(T) - H_C(T_C))
    else:
        h = h + 0.0
    h += extraction
    return h


def heat_released(m_sil, h_before, h_after):
    """Left side of Eq. heat: heat released by the silicate, m_sil [h(T_k-1) - h(T_k)] (J per kg of lava)."""
    return m_sil * (h_before - h_after)


def heat_consumed(dx, dH):
    """Right side of Eq. heat: Σ_i Δx_i ΔH_eff,i (J per kg of lava)."""
    return sum([dx[i] * dH[i] for i in dx])


# %%
# Regolith (Eqs. cpR, mix, mixB)
CP_A, CP_B = 1185.0, 1.12e5      # Eq. cpR below 1000 K (Rumpf et al. 2013)
CP_HOT, T_SW = 1220.0, 1000.0    # Eq. cpR above 1000 K (MAGEMin)


def cp_regolith(T):
    """Eq. cpR: heat capacity of the regolith (J/kg/K)."""
    T = np.asarray(T, dtype=float)
    return np.where(T <= T_SW, CP_A - CP_B / T, CP_HOT)


def h_regolith(T):
    """Enthalpy of the regolith (J/kg, up to a constant), the integral of Eq. cpR: CP_A T - CP_B ln T up to 1000 K,
    then CP_HOT (T - 1000) above; continuous at 1000 K."""
    T = np.asarray(T, dtype=float)
    h_low = CP_A * np.minimum(T, T_SW) - CP_B * np.log(np.minimum(T, T_SW))
    h = np.where(T <= T_SW, h_low, CP_A * T_SW - CP_B * np.log(T_SW) + CP_HOT * (T - T_SW))
    if h.ndim == 0:
        return float(h)
    return h


def heat_regolith(fR, T_C, T):
    """Right side of Eq. mix: heat to bring f_R kg of regolith from T_C to T, f_R ∫ Cp,reg dT (J per kg of lava)."""
    return fR * (h_regolith(T) - h_regolith(T_C))


def mixing_assimilated(m_lava, h_T0, h_T1, m_reg, h_reg_TC, n_C, T_C, T1):
    """Eq. mixB written as a balance (zero at T1): heat released by the lava minus heat taken by the regolith
    silicate and its graphite, m_lava [h(T0) - h(T1)] - m_reg [h(T1) - h(T_C)] - n_C [H_C(T1) - H_C(T_C)], with
    m_reg = f_R (1 - w) and h per kg of silicate."""
    return m_lava * (h_T0 - h_T1) - m_reg * (h_T1 - h_reg_TC) - n_C * (H_C(T1) - H_C(T_C))


# %%
# Thermal model (Eq. thermal_top)
SIGMA_SB = 5.670374e-8           # Stefan-Boltzmann constant (W/m2/K4)


def radiation(T, emissivity=0.9, T_space=100.0):
    """Eq. thermal_top: heat flux radiated by the surface of the flow, ε σ_SB (T⁴ - T_space⁴) (W/m2)."""
    return emissivity * SIGMA_SB * (T ** 4 - T_space ** 4)
