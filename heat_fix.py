# %%
# Enthalpy of beta-SiC, for the heat released by SiC as it cools (run_cooling_lava_open.py,
# run_carbon_supply_open.py)

import numpy as np

T_SIC = np.array([298.15, 300, 400, 500, 600, 700, 800, 900, 1000, 1100, 1200, 1300, 1400, 1500, 1600, 1700,
                  1800, 1900, 2000, 2100, 2200])
H_SIC = np.array([0.0, 0.050, 3.133, 6.784, 10.814, 15.115, 19.618, 24.278, 29.065, 33.956, 38.932, 43.983,
                  49.097, 54.266, 59.484, 64.745, 70.044, 75.377, 80.742, 86.136, 91.556])     # kJ/mol


def H_SiC(T):
    """Molar enthalpy of beta-SiC, H(T) - H(298.15) (J/mol), JANAF C-101."""
    return float(np.interp(T, T_SIC, H_SIC)) * 1e3
