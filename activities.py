# %%
# Oxide activities in Mercury melts from MAGEMin_C ("ig"), on JANAF standard states

import numpy as np

R = 8.314462618e-3                       # kJ/mol/K
MELT_BASIS = "mass"                      # melt fraction by mass (MAGEMin ph_frac_wt); "molar" = ph_frac

# %%
# JANAF apparent Gibbs energies (Holland-Powell convention)
GEF_T = np.arange(1000.0, 3001.0, 100.0)
JANAF_GAPP = {
    "SiO2_l": [-902.661, [76.186, 80.430, 84.509, 88.425, 92.184, 95.794, 99.263, 102.619,
                          105.881, 109.050, 112.128, 115.118, 118.021, 120.842, 123.582,
                          126.247, 128.839, 131.360, 133.816, 136.207, 138.538]],
    "SiO2_crist": [-905.489, [75.885, 80.004, 83.974, 87.791, 91.459, 94.983, 98.370,
                              101.628, 104.765, 107.787, 110.702, 113.517, 116.237, 118.868,
                              121.416, 123.885, 126.280, 128.606, 130.865, 133.062, 135.200]],
    "MgO_cr": [-601.241, [49.262, 52.488, 55.569, 58.512, 61.325, 64.017, 66.596, 69.071,
                          71.449, 73.737, 75.942, 78.070, 80.125, 82.114, 84.039, 85.905,
                          87.716, 89.476, 91.187, 92.851, 94.473]],
    "MgO_l": [-532.609, [70.704, 73.930, 77.012, 79.955, 82.768, 85.459, 88.039, 90.513,
                         92.891, 95.180, 97.385, 99.512, 101.579, 103.599, 105.571, 107.498,
                         109.379, 111.216, 113.011, 114.764, 116.477]],
    "Na2O_l": [-372.843, [144.776, 151.911, 158.649, 165.023, 171.061, 176.792, 182.244,
                          187.438, 192.398, 197.142, 201.686, 206.047, 210.238, 214.271,
                          218.158, 221.908, 225.531, 229.034, 232.426, 235.712, 238.900]],
    "Na2O_cr": [-417.982, [115.355, 121.351, 127.111, 133.031, 138.945, 144.545, 149.866,
                           154.936, 159.778, 164.414, 168.861]],                        # Na-012 (≤2000 K)
    "K2O_cr": [-363.171, [141.627, 148.496, 155.112, 161.489, 167.647, 173.601, 179.369,
                          184.965, 190.403, 195.696, 200.854]],                         # K-012 (≤2000 K)
    "CaO_cr": [-635.089, [62.463, 65.904, 69.183, 72.309, 75.293, 78.146, 80.876, 83.494, 86.007,
                          88.425, 90.754]],                                             # Ca-027 (≤2000 K)
    "Al2O3_cr": [-1675.692, [102.245, 109.884, 117.211, 124.233, 130.965, 137.425, 143.628, 149.592,
                             155.333, 160.864, 166.201]],                               # Al-096, alpha (≤2000 K)
}

# MAGEMin component -> JANAF standard state used for its activity
STANDARD_STATE = {"SiO2": "SiO2_l", "MgO": "MgO_cr", "Na2O": "Na2O_l", "K2O": "K2O_cr"}


def G_app(species, T):
    """JANAF apparent Gibbs energy (kJ/mol), Holland-Powell convention."""
    dfH298, gef = JANAF_GAPP[species]
    T_table = GEF_T[: len(gef)]
    T = np.asarray(T, dtype=float)
    if np.any(T < T_table[0]) or np.any(T > T_table[-1]):
        raise ValueError(f"{species}: T outside {T_table[0]:.0f}-{T_table[-1]:.0f} K")
    return dfH298 - T * np.interp(T, T_table, gef) / 1e3


def activity_from_mu(mu_kJ, species, T):
    """Activity relative to a JANAF standard state from a chemical potential (kJ/mol)."""
    with np.errstate(over="ignore"):
        return np.exp((mu_kJ - G_app(species, T)) / (R * T))


# %%
# MAGEMin
jl = None
data = None


def start_magemin():
    """Start Julia through juliacall and initialise MAGEMin_C ("ig") on first use."""
    global jl, data
    if jl is None:
        from juliacall import Main
        try:
            Main.seval("using MAGEMin_C")
        except Exception:
            Main.seval('import Pkg; Pkg.add(name="MAGEMin_C", version="2.4.5")')
            Main.seval("using MAGEMin_C")
        version = str(Main.seval("string(pkgversion(MAGEMin_C))"))
        if version != "2.4.5":
            print(f"Warning: MAGEMin_C {version} is installed; the paper used 2.4.5 (results may differ slightly)")
        data = Main.seval('Initialize_MAGEMin("ig", verbose=false)')
        jl = Main
    return jl, data


def chemical_potentials(out):
    """{component: μ (kJ/mol)} from a MAGEMin output (converted from J/mol if needed)."""
    names = []
    for x in out.oxides:
        names.append(str(x))
    mu = []
    for g in out.Gamma:
        mu.append(float(g))
    mu = np.array(mu)
    if np.nanmax(np.abs(mu)) > 1e4:          # values in J/mol
        mu = mu / 1e3
    return dict(zip(names, mu))


def melt_fraction(out, basis=None):
    """Fraction of liquid in the silicate assemblage: by mass (ph_frac_wt) or molar (ph_frac)."""
    if basis is None:
        basis = MELT_BASIS
    if basis == "mass":
        fractions = out.ph_frac_wt
    else:
        fractions = out.ph_frac
    for phase, f in zip(list(out.ph), list(fractions)):
        if str(phase) == "liq":
            return float(f)
    return 0.0


def activities_point(wt, T_K, P_bar, out):
    """Activities for one MAGEMin output: from Gamma (JANAF standard states) and as reported by MAGEMin (its own
    reference phases), with the consistency offsets, melt fraction, phases and chemical potentials."""
    mu = chemical_potentials(out)
    try:
        status = int(out.status)
    except Exception:
        status = -1
    phases = []
    for p in out.ph:
        phases.append(str(p))
    row = {"T(K)": T_K, "P(bar)": P_bar, "melt_frac": melt_fraction(out), "status": status,
           "phases": "+".join(phases)}

    # activities on JANAF standard states
    for component in STANDARD_STATE:
        state = STANDARD_STATE[component]
        if component in mu:
            try:
                row[f"a({component})_{state}"] = activity_from_mu(mu[component], state, T_K)
            except ValueError:
                row[f"a({component})_{state}"] = np.nan
    if "SiO2" in mu:
        row["a(SiO2)_crist"] = activity_from_mu(mu["SiO2"], "SiO2_crist", T_K)

    # activities reported by MAGEMin
    for name in ["aSiO2", "aMgO", "aFeO"]:
        try:
            row[name + "_MAGEMin"] = float(getattr(out, name))
        except Exception:
            row[name + "_MAGEMin"] = np.nan

    # consistency: log10 difference between the Gamma route (crystal reference) and MAGEMin's own value
    row["dlog_aSiO2_check"] = np.log10(row.get("a(SiO2)_crist", np.nan)) - np.log10(row["aSiO2_MAGEMin"])
    row["dlog_aMgO_check"] = np.log10(row.get("a(MgO)_MgO_cr", np.nan)) - np.log10(row["aMgO_MAGEMin"])
    for component in mu:
        row[f"mu({component})"] = mu[component]

    # failed minimisation: activities > 10 (or infinite) are not physical (NaN = not computed, not a failure)
    acts = []
    for k in row:
        if k.startswith("a(") and not np.isnan(float(row[k])):
            acts.append(float(row[k]))
    acts = np.array(acts, dtype=float)
    row["converged"] = bool(len(acts) and np.all(np.isfinite(acts)) and np.all(acts < 10))
    if not row["converged"]:
        for k in list(row):
            if k.startswith("a(") or k.startswith("dlog_"):
                row[k] = np.nan
    return row
