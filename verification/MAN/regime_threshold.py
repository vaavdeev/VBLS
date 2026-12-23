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
VBLS — Which slowing of the reserve wear switches the death channel (Section 19.2.5).

On the human calibration (Section 17.1) the rates of the wear of the repair reserve
R are slowed by a factor k, together and one at a time:
  nu   — wear by accumulated damage, the term -nu*Sigma*R of equation (4.1);
  nu_0 — spontaneous wear, the term -nu_0*R.

What is printed:
  1. The threshold k at which the E-channel comes first, with the inflow of the
     calibration (it declines after the age of 60) and without the late decline.
     The same threshold for a system whose rates are all sc = 3 times faster and
     whose inflow runs on its own clock: it does not change, so the condition is a
     ratio of rates, not an absolute value of nu_0.
  2. The spread of t_B under a +-50% change of lambda and of E* for several
     slowings of the wear and for a smaller damage production sigma_0.

Integration: LSODA, rtol 1e-9, atol 1e-11. Run time: about 10 s.
"""

import sys

import numpy as np
from scipy.integrate import solve_ivp

sys.stdout.reconfigure(encoding='utf-8')

# Human calibration (Section 17.1)
BASE = dict(mu=1.50, lam=0.30, sigma_0=0.0162, alpha=0.030,
            nu_0=0.006, nu=0.060, rho=0.002, R_star=0.15, E_star=0.04)
E0, SIGMA0, ETA0, R0 = 0.10, 0.01, 0.96, 0.99
PHI_CAP = 0.003


def run(over=None, decline=True, sc=1.0):
    """Lifetime and death channel. sc multiplies all rates; the inflow runs on the same clock."""
    p = {**BASE, **(over or {})}

    def phi_in(s):
        late = np.exp(-max(0.0, s - 60.0) / 30.0) if decline else 1.0
        return (1.0 - np.exp(-s / 10.0)) * late

    def rhs(t, y):
        E, S, eta, R = y
        F = p['mu'] * E**2 + p['lam'] * E
        g = max(0.0, min(1.0, (E - p['E_star']) / (E0 - p['E_star'])))
        return [sc * (eta * phi_in(t * sc) - F),
                sc * max(0.0, p['sigma_0'] * F - R * PHI_CAP),
                -sc * p['alpha'] * S * eta,
                sc * (-p['nu_0'] * R - p['nu'] * S * R
                      + p['rho'] * g * max(0.0, 1.0 - S) * (1.0 - R))]

    def reserve(t, y):
        return y[3] - p['R_star']

    def potential(t, y):
        return y[0] - p['E_star']

    for event in (reserve, potential):
        event.terminal, event.direction = True, -1
    sol = solve_ivp(rhs, [0.0, 3000.0 / sc], [E0, SIGMA0, ETA0, R0], method='LSODA',
                    events=(reserve, potential), rtol=1e-9, atol=1e-11, max_step=1.0 / sc)
    t_r = sol.t_events[0][0] if sol.t_events[0].size else np.inf
    t_e = sol.t_events[1][0] if sol.t_events[1].size else np.inf
    return (t_r, 'R') if t_r < t_e else (t_e, 'E')


def slowed(kind, k):
    """The rates of the wear multiplied by k: 'nu', 'both' or 'nu_0'."""
    out = {}
    if kind in ('nu', 'both'):
        out['nu'] = BASE['nu'] * k
    if kind in ('nu_0', 'both'):
        out['nu_0'] = BASE['nu_0'] * k
    return out


def threshold(kind, decline=True, sc=1.0):
    """The factor k at which the channel changes (bisection on [0.001, 1]); None if it does not change."""
    lo, hi = 1e-3, 1.0
    if run(slowed(kind, lo), decline, sc)[1] == run(slowed(kind, hi), decline, sc)[1]:
        return None
    for _ in range(14):
        mid = 0.5 * (lo + hi)
        if run(slowed(kind, mid), decline, sc)[1] == 'E':
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


print('=' * 78)
print('  VBLS — slowing of the reserve wear and the death channel (Section 19.2.5)')
print('=' * 78)
print('\n1. Threshold factor k at which the E-channel comes first')
LABEL = {'nu': 'nu only', 'both': 'nu_0 and nu together', 'nu_0': 'nu_0 only'}
for decline in (True, False):
    print('   inflow', 'with the late decline of the calibration' if decline else 'without a late decline')
    for kind in ('nu', 'both', 'nu_0'):
        k = threshold(kind, decline)
        if k is None:
            t, ch = run(slowed(kind, 0.01), decline)
            print(f'     {LABEL[kind]:22s} the channel does not change down to k = 0.001; '
                  f'at k = 0.01 t_B = {t:.1f} yr, {ch}-channel')
        else:
            print(f'     {LABEL[kind]:22s} k = {k:.3f}, that is {1 / k:.2f} times slower')
k3 = threshold('nu', True, 3.0)
print(f'   all rates three times faster, nu only: k = {k3:.3f}, that is {1 / k3:.2f} times slower')

print('\n2. Lifetime and its spread under a +-50% change of lambda and of E*')
print(f"   {'case':34s} {'t_B, yr':>8s} {'channel':>8s} {'lambda':>8s} {'E*':>8s}")
CASES = [('human calibration', {}),
         ('nu_0 and nu four times smaller', slowed('both', 0.25)),
         ('nu four times smaller', slowed('nu', 0.25)),
         ('nu ten times smaller', slowed('nu', 0.1)),
         ('nu_0 four times smaller', slowed('nu_0', 0.25)),
         ('nu_0 a hundred times smaller', slowed('nu_0', 0.01)),
         ('sigma_0 four times smaller', {'sigma_0': BASE['sigma_0'] / 4})]
for name, over in CASES:
    t, ch = run(over)
    spread = []
    for q in ('lam', 'E_star'):
        ends = [run({**over, q: BASE[q] * f})[0] for f in (0.5, 1.5)]
        spread.append(abs(ends[1] - ends[0]) / t * 100.0)
    print(f'   {name:34s} {t:8.1f} {ch:>8s} {spread[0]:7.1f}% {spread[1]:7.1f}%')
