# %%
# IW buffer at high pressure (Hirschmann-type model), used for Supplementary Fig. S2

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

R_GAS = 8.314   # J/mol/K
T0 = 298.15     # K, reference temperature of the EOS


# %%
# Vinet EOS with thermal expansion (Komabayashi 2014)
def vinet_volume(P, T, V0, K0, Kp, alpha0, delta0, kappa=1.4):
    """Molar volume (cm³/mol) at P (GPa) and T (K): Vinet isotherm at T0, then thermal expansion with alpha =
    alpha0 exp(-delta0/kappa (1 - (V/V0)^kappa))."""
    def vinet(x):
        # x = (V/V0)^(1/3) at T0
        return 3 * K0 * (1 - x) / x**2 * np.exp(1.5 * (Kp - 1) * (1 - x)) - P

    x = brentq(vinet, 0.2, 1.5, xtol=1e-12)
    V = V0 * x**3
    alpha = alpha0 * np.exp(-delta0 / kappa * (1 - (V / V0)**kappa))
    return V * np.exp(alpha * (T - T0))


def VdP(P, T, eos):
    """∫V dP from 0 to P (GPa) at temperature T, in J/mol."""
    integral, error = quad(vinet_volume, 0.0, P, args=(T, *eos), epsabs=1e-8, epsrel=1e-8, limit=200)
    return 1e3 * integral


# %%
# Fe: SGTE Gibbs energies + pressure correction
FE_PHASES = {
    # a b c d e f g h
    "fcc": {
        "lowT":  (-236.7,     132.416,  -24.6643, -0.00375752, -5.8927e-8, 77359,   0,         0),
        "highT": (-27097.396, 300.253,  -46.0,     0,           0,          0,       0,         2.78854e31),
        "eos":   (6.82, 163.4, 5.38, 7e-5, 5.5),
    },
    "bcc_alpha": {
        "lowT":  (1225.7,     124.134,  -23.5143, -0.00439752, -5.8927e-8, 77359,   0,         0),
        "highT": (-25383.581, 299.313,  -46.0,     0,           0,          0,       0,         2.2960e31),
        "eos":   (7.092, 163.4, 5.38, 7e-5, 5.5),
    },
    "hcp": {
        "lowT":  (-2480.08,   136.725,  -24.6643, -0.00375752, -5.8927e-8, 77358.5, 0,         0),
        "highT": (-29340.780, 304.562,  -46.0,     0,           0,          0,       0,         2.79e31),
        "eos":   (6.753, 163.4, 5.38, 5.8e-5, 5.1),
    },
    "bcc_delta": {
        "lowT":  (5970.7,     124.134,  -23.5143, -0.00439752, -5.8927e-8, 77358.5, 0,         0),
        "highT": (-20638.581, 299.313,  -46.0,     0,           0,          0,       0,         2.30e31),
        "eos":   (7.092, 163.4, 5.38, 7e-5, 5.5),
    },
}


def G_mag_bcc(T, Tc=1043.0, p=0.4, beta=2.22):
    """Magnetic Gibbs energy of bcc-α Fe (J/mol), Inden-Hillert-Jarl form."""
    t = T / Tc
    D = 518 / 1125 + 11692 / 15975 * (1 / p - 1)
    if t < 1:
        g = 1 - (79 / (140 * p * t) + 474 / 497 * (1 / p - 1) * (t**3 / 6 + t**9 / 135 + t**15 / 600)) / D
    else:
        g = -(t**-5 / 10 + t**-15 / 315 + t**-25 / 1500) / D
    return g * R_GAS * T * np.log(beta + 1)


def G_Fe(T, P):
    """Gibbs energy (J/mol) of the stable solid Fe phase at T (K) and P (GPa)."""
    G = {}
    for name in FE_PHASES:
        phase = FE_PHASES[name]
        if T < 1811:
            a, b, c, d, e, f, g, h = phase["lowT"]
        else:
            a, b, c, d, e, f, g, h = phase["highT"]
        G[name] = (a + b * T + c * T * np.log(T) + d * T**2 + e * T**3 + f / T + g * T**7 + h * T**-9
                   + VdP(P, T, phase["eos"]))
    G["bcc_alpha"] += G_mag_bcc(T)

    # stable phase = lowest Gibbs energy (first one in case of a tie)
    stable = None
    for name in G:
        if stable is None or G[name] < G[stable]:
            stable = name
    return G[stable], stable


# %%
# Iron oxides and O2 (Hidayat et al. 2015)
G_FEO      = (-285203.5,   274.2455, -49.19444, -0.004678477,  297568.8,    574.4469,  0)
G_FEO15    = (-523138.5,   73.37019, -26.96809, -0.008836071,  1498519,     25471.09,  0)
G_O2_HIGHT = (-13137.52,   25.32003, -33.627,   -0.00119159,   525809.556,  0,         1.356111e-8)
G_O2_LOWT  = (-6961.7445, -51.0057,  -22.271,   -0.0101977,   -7629.7484,   0,         1.32369e-8)   # T < 1000 K

EOS_FEO   = (12.256, 149,  3.83, 4.5e-5, 4.25)
EOS_FEO15 = (16.372, 1499, 3.83, 4.5e-5, 4.25)

Q00, Q10 = -5.94e4, 4.27e4   # FeO-FeO1.5 mixing parameters (J/mol)


def G_poly(coeffs, T):
    """Gibbs energy polynomial G(T) = a + bT + cT lnT + dT² + e/T + f lnT + gT³."""
    a, b, c, d, e, f, g = coeffs
    return a + b * T + c * T * np.log(T) + d * T**2 + e / T + f * np.log(T) + g * T**3


def RTlng_FeO(x):
    """RT ln(gamma) of FeO as a function of x = X_FeO1.5."""
    return (Q00 + 2 * Q10 * (1 - x)) * x**2


def RTlng_FeO15(x):
    """RT ln(gamma) of FeO1.5 as a function of x = X_FeO1.5."""
    return (1 - x)**2 * (Q00 + Q10 - 2 * Q10 * x)


# %%
# IW buffer
def IW_Hirsch_HP_one_T(p_bar, T):
    """log10 fO2 of the IW buffer at p_bar (bar) and one temperature T (K)."""
    P = p_bar / 1e4                                    # bar -> GPa
    G_FeO = G_poly(G_FEO, T) + VdP(P, T, EOS_FEO)
    G_FeO15 = G_poly(G_FEO15, T) + VdP(P, T, EOS_FEO15)
    if T < 1000:
        G_O2 = G_poly(G_O2_LOWT, T)
    else:
        G_O2 = G_poly(G_O2_HIGHT, T)
    G_fe, phase = G_Fe(T, P)

    # Fe saturation, 3 FeO = 2 FeO1.5 + Fe: solve for x = X_FeO1.5 in log space (x can be < 1e-9 at high P)
    dG_sat = 3 * G_FeO - 2 * G_FeO15 - G_fe

    def residual(u):
        x = np.exp(u)
        return (0.5 * dG_sat + R_GAS * T * (1.5 * np.log1p(-x) - u)
                + 1.5 * RTlng_FeO(x) - RTlng_FeO15(x))

    u = brentq(residual, -700.0, np.log(0.999), xtol=1e-14)
    x = np.exp(u)

    # FeO + 1/4 O2 = FeO1.5
    dG_ox = G_FeO15 - G_FeO - 0.25 * G_O2
    return 4 / (2.303 * R_GAS * T) * (dG_ox + R_GAS * T * (u - np.log1p(-x))
                                      + RTlng_FeO15(x) - RTlng_FeO(x))


def IW_Hirsch_HP(p_bar, t_k):
    """log10 fO2 of the IW buffer at pressure p_bar (bar, one value) and temperature(s) t_k (K, one value or a
    list)."""
    if np.ndim(t_k) == 0:
        return IW_Hirsch_HP_one_T(p_bar, float(t_k))
    result = []
    for T in t_k:
        result.append(IW_Hirsch_HP_one_T(p_bar, float(T)))
    return np.array(result)


if __name__ == "__main__":
    print(IW_Hirsch_HP(50e4, 1573))
