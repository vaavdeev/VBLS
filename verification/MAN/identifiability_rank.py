"""
=================================================================
  VBLS — Viability Boundaries of Living Systems
  Author:     Vasiliy Avdeev (independent researcher)
  Monograph:  VBLS_THEORY
=================================================================

  Copyright (c) 2026 Vasiliy Avdeev. Licensed under CC BY-NC-ND 4.0 -- see
  LICENSE in the repository root, or https://creativecommons.org/licenses/by-nc-nd/4.0/
  SPDX-License-Identifier: CC-BY-NC-ND-4.0
=================================================================
VBLS — Which state variables determine the parameters (Section 19.1.1).

A local check on the human calibration (Section 17.1). For each of the seven
parameters (mu, lambda, sigma_0, alpha, nu_0, nu, rho) the derivative of the
trajectory with respect to the logarithm of the parameter is computed by central
differences (relative step 0.001) at 15 ages from 5 to 75 years. The matrix of these
sensitivities for a chosen set of observed variables is decomposed into singular
values. A full rank means that the parameters are locally identifiable in principle;
the ratio of the largest singular value to the smallest shows how badly the worst
combination of parameters is determined in practice.

Known quantities: the inflow, the environmental throughput, both thresholds, the
initial state. This is not an analysis of structural identifiability.

Integration: LSODA, rtol 1e-11, atol 1e-13. Run time: about 3 s.
"""

import sys

import numpy as np
from scipy.integrate import solve_ivp

sys.stdout.reconfigure(encoding='utf-8')

BASE = dict(mu=1.50, lam=0.30, sigma_0=0.0162, alpha=0.030, nu_0=0.006, nu=0.060, rho=0.002)
E_STAR, E0 = 0.04, 0.10
Y0 = [E0, 0.01, 0.96, 0.99]
PHI_CAP = 0.003
AGES = np.arange(5.0, 76.0, 5.0)
STEP = 1e-3
NAMES = list(BASE)
INDEX = {'E': 0, 'Sigma': 1, 'eta_abs': 2, 'R': 3}


def phi_in(t):
    return (1.0 - np.exp(-t / 10.0)) * np.exp(-max(0.0, t - 60.0) / 30.0)


def trajectory(p):
    """E, Sigma, eta_abs, R at the chosen ages."""
    def rhs(t, y):
        E, S, eta, R = y
        F = p['mu'] * E**2 + p['lam'] * E
        g = max(0.0, min(1.0, (E - E_STAR) / (E0 - E_STAR)))
        return [eta * phi_in(t) - F,
                max(0.0, p['sigma_0'] * F - R * PHI_CAP),
                -p['alpha'] * S * eta,
                -p['nu_0'] * R - p['nu'] * S * R + p['rho'] * g * max(0.0, 1.0 - S) * (1.0 - R)]
    return solve_ivp(rhs, [0.0, 76.0], Y0, t_eval=AGES, method='LSODA',
                     rtol=1e-11, atol=1e-13, max_step=0.25).y


D = []
for name in NAMES:
    up = trajectory({**BASE, name: BASE[name] * (1 + STEP)})
    down = trajectory({**BASE, name: BASE[name] * (1 - STEP)})
    D.append((up - down) / (2 * STEP))
D = np.array(D)                                    # parameter x variable x age

print('=' * 78)
print('  VBLS — sensitivity matrix of seven parameters, human calibration (Section 19.1.1)')
print('=' * 78)
print(f"  {'observed':26s} {'rank':>4s} {'largest/smallest':>17s}   weakest direction")
for observed in (['Sigma', 'R'], ['E', 'Sigma', 'R'], ['E', 'Sigma', 'eta_abs', 'R'], ['Sigma'], ['R'], ['E']):
    M = np.concatenate([D[:, INDEX[v], :] for v in observed], axis=1).T
    s, vt = np.linalg.svd(M, full_matrices=False)[1:]
    rank = int((s > 1e-6 * s[0]).sum())
    weak = sorted(zip(NAMES, vt[-1]), key=lambda x: -abs(x[1]))[:2]
    print(f"  {', '.join(observed):26s} {rank:4d} {s[0] / s[-1]:17.0f}   "
          + ', '.join(f'{n} {abs(c):.2f}' for n, c in weak))
