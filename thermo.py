# %%
# Standard-state thermodynamics for graphite smelting on Mercury

import os
import numpy as np
import pandas as pd

if "__file__" in globals():
    folder = os.path.dirname(os.path.abspath(__file__))
else:
    folder = os.getcwd()
while not os.path.exists(os.path.join(folder, "thermo.py")) and folder != "/":
    folder = os.path.dirname(folder)
folder = folder + "/"

R = 8.314462618          # gas constant (J/mol/K)
LN10 = np.log(10.0)

# %%
# 1.
janaf = pd.read_csv(folder + "data/janaf.csv", float_precision="round_trip")

# one table (T, ΔfH°, ΔfG°) per species
JANAF = {}
for species in janaf["species"].unique():
    q = janaf[janaf["species"] == species]
    JANAF[species] = np.column_stack([q["T_K"].values, q["dfH_kJ_mol"].values, q["dfG_kJ_mol"].values])

# elements in their reference states: ΔfG° = ΔfH° = 0 at all T
REFERENCE_ELEMENTS = ["C", "O2", "Si", "Fe", "Mg", "Na", "K", "Ca", "Al", "S2"]

# gaseous species (fugacity in bar in the equilibrium constants)
GASES = ["O2", "CO_g", "CO2_g", "SiO_g", "Mg_g", "Na_g", "K_g", "S2", "S_g", "COS_g", "CS_g", "CS2_g", "SiS_g", "SO_g",
         "Al_g", "Al2O_g", "AlO_g", "Ca_g"]


def janaf_value(species, T, column):
    """ΔfH° (column 1) or ΔfG° (column 2) of a species at T, in J/mol, interpolated linearly in the JANAF table."""
    T = np.asarray(T, dtype=float)
    if species in REFERENCE_ELEMENTS:
        return np.zeros_like(T)
    table = JANAF[species]
    T_min, T_max = table[0, 0], table[-1, 0]
    if np.any(T < T_min - 1e-9) or np.any(T > T_max + 1e-9):
        raise ValueError(f"{species}: T outside the tabulated range {T_min:.0f}-{T_max:.0f} K")
    return np.interp(T, table[:, 0], table[:, column]) * 1e3      # kJ -> J


def dfG(species, T):
    """Standard Gibbs energy of formation ΔfG°(T) in J/mol."""
    return janaf_value(species, T, 2)


def dfH(species, T):
    """Standard enthalpy of formation ΔfH°(T) in J/mol."""
    return janaf_value(species, T, 1)


# %%
# 2. Reactions
REACTIONS = {
    # --- oxygen buffers (per mol O2)
    "Si_SiO2":      {"Si": -1, "O2": -1, "SiO2_l": 1},
    "Si_SiO2_cr":   {"Si": -1, "O2": -1, "SiO2_crist": 1},
    "C_CO":         {"C": -2, "O2": -1, "CO_g": 2},
    "C_CO2":        {"C": -1, "O2": -1, "CO2_g": 1},
    "CO_CO2":       {"CO_g": -2, "O2": -1, "CO2_g": 2},
    "Fe_FeO_l":     {"Fe": -2, "O2": -1, "FeO_l": 2},
    "IW_JANAF":     {"Fe": -1.894, "O2": -1, "Fe0947O": 2},
    "Mg_MgO":       {"Mg": -2, "O2": -1, "MgO_cr": 2},
    "Na_Na2O":      {"Na": -4, "O2": -1, "Na2O_l": 2},
    "K_K2O":        {"K": -4, "O2": -1, "K2O_cr": 2},                  # K-K2O(cr), ≤2000 K
    "Al_Al2O3":     {"Al": -4 / 3, "O2": -1, "Al2O3_cr": 2 / 3},
    "Ca_CaO":       {"Ca": -2, "O2": -1, "CaO_cr": 2},
    # --- carbide and SiO
    "Si_SiC":       {"Si": -1, "C": -1, "SiC": 1},
    "SiO2_C_SiO":   {"SiO2_l": -1, "C": -1, "SiO_g": 1, "CO_g": 1},
    "SiO2_Si_SiO":  {"SiO2_l": -1, "Si": -1, "SiO_g": 2},
    "CO_disprop":   {"CO_g": -2, "C": 1, "CO2_g": 1},
    # --- smelting reactions
    "smelt_Si":     {"SiO2_l": -1, "C": -2, "Si": 1, "CO_g": 2},
    "smelt_SiC":    {"SiO2_l": -1, "C": -3, "SiC": 1, "CO_g": 2},
    "smelt_Fe":     {"FeO_l": -1, "C": -1, "Fe": 1, "CO_g": 1},
    "smelt_Fe_wus": {"Fe0947O": -1, "C": -1, "Fe": 0.947, "CO_g": 1},
    "smelt_Na":     {"Na2O_l": -1, "C": -1, "Na_g": 2, "CO_g": 1},
    "smelt_SiS":    {"MgS_cr": -1, "SiO2_l": -1, "C": -1, "MgO_cr": 1, "SiS_g": 1, "CO_g": 1},
    "smelt_K":      {"K2O_cr": -1, "C": -1, "K_g": 2, "CO_g": 1},      # K2O + C = 2K(g) + CO, ≤2000 K
    "smelt_Mg":     {"MgO_cr": -1, "C": -1, "Mg_g": 1, "CO_g": 1},
    "smelt_Ca":     {"CaO_cr": -1, "C": -1, "Ca_g": 1, "CO_g": 1},
    "smelt_Al":     {"Al2O3_cr": -1, "C": -3, "Al_g": 2, "CO_g": 3},
    "smelt_Al2O":   {"Al2O3_cr": -1, "C": -2, "Al2O_g": 1, "CO_g": 2},
    "smelt_AlO":    {"Al2O3_cr": -1, "C": -1, "AlO_g": 2, "CO_g": 1},
    "carb_Al4C3":   {"Al2O3_cr": -2, "C": -9, "Al4C3_cr": 1, "CO_g": 6},
    # --- S-bearing gases with graphite and sulfide (s_gases.py)
    "MgS_O2":       {"MgS_cr": -1, "O2": -0.5, "MgO_cr": 1, "S2": 0.5},
    "CaS_O2":       {"CaS_cr": -1, "O2": -0.5, "CaO_cr": 1, "S2": 0.5},
    "COS_f":        {"CO_g": -1, "S2": -0.5, "COS_g": 1},
    "CS_f":         {"C": -1, "S2": -0.5, "CS_g": 1},
    "CS2_f":        {"C": -1, "S2": -1, "CS2_g": 1},
    "SiS_f":        {"SiO2_l": -1, "C": -2, "S2": -0.5, "SiS_g": 1, "CO_g": 2},
    "S_f":          {"S2": -0.5, "S_g": 1},
    "SO_f":         {"S2": -0.5, "O2": -0.5, "SO_g": 1},
}


def dG_reaction(reaction, T):
    """ΔrG°(T) in J, per reaction as written."""
    terms = []
    for species in REACTIONS[reaction]:
        terms.append(REACTIONS[reaction][species] * dfG(species, T))
    return sum(terms)


def dH_reaction(reaction, T):
    """ΔrH°(T) in J, per reaction as written."""
    terms = []
    for species in REACTIONS[reaction]:
        terms.append(REACTIONS[reaction][species] * dfH(species, T))
    return sum(terms)


def logK(reaction, T):
    """log10 of the equilibrium constant, log K = -ΔrG° / (RT ln 10)."""
    T = np.asarray(T, dtype=float)
    return -dG_reaction(reaction, T) / (R * T * LN10)


# %%
# 3.
def logfO2_IW_oneill(T):
    """Iron-wüstite buffer of O'Neill (1988), 1 bar (Namur et al."""
    T = np.asarray(T, dtype=float)
    lnT = np.log(T)
    mu = np.where(
        T < 1042.0,
        -605568.0 + 1366.420 * T - 182.7955 * T * lnT + 0.103592 * T**2,
        np.where(
            T <= 1184.0,
            -519113.0 + 59.129 * T + 8.9276 * T * lnT,
            -550915.0 + 269.106 * T - 16.9484 * T * lnT,
        ),
    )
    return mu / (R * T * LN10)


def logfO2_IW_janaf(T):
    """Iron-wüstite from JANAF Fe0.947O (aFe = aFeO = 1); ≤2500 K."""
    return -logK("IW_JANAF", T)


def dIW(logfO2, T):
    """Convert an absolute log fO2 to ΔIW (IW of O'Neill 1988)."""
    return np.asarray(logfO2) - logfO2_IW_oneill(T)


def logfO2_from_dIW(delta, T):
    """Convert ΔIW to an absolute log fO2 (IW of O'Neill 1988)."""
    return np.asarray(delta) + logfO2_IW_oneill(T)


def logfO2_CCO(T, fCO=1.0, aC=1.0):
    """Graphite-CO: log fO2 = 2 log fCO - 2 log aC - log K (Namur et al."""
    return 2 * np.log10(fCO) - 2 * np.log10(aC) - logK("C_CO", T)


def logfO2_SiSiO2(T, aSi=1.0, aSiO2=1.0, standard_state="liquid"):
    """Si-SiO2 buffer: log fO2 = log aSiO2 - log aSi - log K (Namur et al."""
    if standard_state == "liquid":
        reaction = "Si_SiO2"
    else:
        reaction = "Si_SiO2_cr"
    return np.log10(aSiO2) - np.log10(aSi) - logK(reaction, T)


def logfO2_metal_oxide(reaction, T):
    """log fO2 of a pure metal-oxide buffer written per mol O2 (all activities 1)."""
    return -logK(reaction, T)


def log_aSi_SiC_saturation(T, aC=1.0):
    """Maximum log aSi with graphite present (Si + C = SiC, aSiC = 1): any higher aSi turns Si + C into SiC."""
    return -logK("Si_SiC", T) - np.log10(aC)


# %%
# 4.
def pCO_smelting(reaction, T, a=None):
    """Equilibrium CO pressure (bar) of a smelting reaction; below this pCO the reaction goes to the right."""
    if a is None:
        a = {}
    nu = REACTIONS[reaction]
    nCO = nu["CO_g"]

    # move the activities of the condensed phases to the K side
    rhs = logK(reaction, T)
    vapours = []
    for species in nu:
        if species == "CO_g":
            continue
        if species in GASES:
            vapours.append([species, nu[species]])
            continue
        rhs = rhs - nu[species] * np.log10(a.get(species, 1.0))

    n_vapour = []
    const_terms = []
    for species, v in vapours:
        n_vapour.append(v)
        const_terms.append(v * np.log10(v / nCO))
    n_total = nCO + sum(n_vapour)
    const = sum(const_terms)
    return 10 ** ((rhs - const) / n_total)
