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
VBLS — Where the exponent psi = 1 in T_max ~ (nu*)^(-psi) comes from (Section 17.2.6)

Data: Whittemore et al. (2019) PNAS, 9 species. The regression over the seven species of
cluster 1 gives psi = 0.935 +/- 0.066. The script asks which differences between species
give an exponent close to one in the full system (S) with a common threshold R*:

  A  all rates and the inflow run in the time scale of the species (Appendix D.3.1);
  B  only the spontaneous wear nu_0 differs, the other parameters stay human;
  C  nu_0 and the damage-driven wear nu differ by one factor, the other parameters stay human.

In A the exponent equals one whatever the law by which the reserve declines. In B and C it is
smaller, because the accumulation of damage keeps the human pace. The threshold is common to
all species in every run; three values are taken: the human calibration (0.15), the mean
computed telomere residual of cluster 1 (0.446) and that of all nine species (0.514).

Run: python exponent_origin.py
Output: stdout only, no figures.
"""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.stats import linregress, t as student_t

# ── Data (Tables S1 + S2, Whittemore 2019): L0_kb, rate_bp_yr, T_max, residual_% at T_max ──
raw = [
    ("Mouse",              50.0, 7000,   4.0, 44.0),
    ("Goat",               10.4,  363,  20.8, 27.4),
    ("Audouin's gull",     35.0,  771,  25.0, 44.9),
    ("Reindeer",           19.8,  531,  21.8, 41.5),
    ("Griffon vulture",    19.8,  209,  41.4, 56.3),
    ("Bottlenose dolphin", 90.7,  766,  51.6, 56.4),
    ("American flamingo",  21.0,  105,  60.0, 70.0),
    ("Sumatran elephant",  36.3,  109,  65.5, 80.3),
    ("Human",              15.0,   71, 122.5, 42.0),
]
species = [d[0] for d in raw]
nu_star = np.array([d[2] / (d[1] * 1000.0) for d in raw])   # fractional loss per year [1/yr]
T_max   = np.array([d[3] for d in raw])
residual = np.array([d[4] for d in raw]) / 100.0
cluster1 = residual < 0.60                                  # R-channel species, n = 7

# ── Human calibration of system (S), Section 17.1 (the same values as MAN/human_lifespan.py) ──
MU, LAM, SIGMA_0, ALPHA = 1.50, 0.30, 0.0162, 0.030
NU_0, NU, RHO, PHI_CAP  = 0.006, 0.060, 0.002, 0.003
E_STAR, R_STAR          = 0.04, 0.15
Y0 = [0.10, 0.01, 0.96, 0.99]                               # E, Sigma, eta_abs, R at birth


def phi_in(t):
    """Inflow: growth to a plateau, decline after 60 years of the human time scale."""
    return (1.0 - np.exp(-t / 10.0)) * np.exp(-max(0.0, t - 60.0) / 30.0)


def lifetime(nu_0=NU_0, nu=NU, r_star=R_STAR, scale=1.0):
    """t_B and the channel of death; scale multiplies every rate and runs the inflow in scaled time."""
    def field(t, y):
        E, Sigma, eta, R = max(y[0], 0.0), max(y[1], 0.0), y[2], y[3]
        F = MU * E * E + LAM * E
        g = min(1.0, max(0.0, (E - E_STAR) / (Y0[0] - E_STAR)))
        return [scale * (eta * phi_in(scale * t) - F),
                scale * max(0.0, SIGMA_0 * F - R * PHI_CAP),
                -scale * ALPHA * Sigma * eta,
                scale * (-nu_0 * R - nu * Sigma * R + RHO * g * max(0.0, 1.0 - Sigma) * (1.0 - R))]

    def cross_R(t, y):
        return y[3] - r_star

    def cross_E(t, y):
        # E starts above E* and may dip after birth; the event is a downward crossing
        return y[0] - E_STAR

    cross_R.terminal = cross_E.terminal = True
    cross_R.direction = cross_E.direction = -1
    sol = solve_ivp(field, (0.0, 600.0 / scale), Y0, method='LSODA', rtol=1e-9, atol=1e-11,
                    max_step=1.0 / scale, events=(cross_R, cross_E))
    if sol.t_events[0].size:
        return sol.t_events[0][0], 'R'
    if sol.t_events[1].size:
        return sol.t_events[1][0], 'E'
    raise RuntimeError('no threshold reached')


def exponent(times, mask):
    """psi of T ~ (nu*)^(-psi) over the chosen species."""
    return -linregress(np.log(nu_star[mask]), np.log(np.asarray(times)[mask])).slope


# ── 1. Data ───────────────────────────────────────────────────────────────────────────────
print('1. DATA, regression of log T_max on log nu*')
low = {}
for label, mask in (('seven species of cluster 1', cluster1), ('all nine species', np.ones(9, bool))):
    q = linregress(np.log(nu_star[mask]), np.log(T_max[mask]))
    half = student_t.ppf(0.975, mask.sum() - 2) * q.stderr
    low[label] = -q.slope - half
    print(f'   {label:28s} psi = {-q.slope:.3f} +/- {q.stderr:.3f}, '
          f'95% interval {-q.slope - half:.2f} to {-q.slope + half:.2f}')

# ── 2. Full system (S) ────────────────────────────────────────────────────────────────────
factor = nu_star / nu_star[species.index('Human')]          # ratio to the human rate
cases = [
    ('A  all rates and the inflow in the time scale of the species', lambda i, r: lifetime(r_star=r, scale=factor[i])),
    ('B  only nu_0, nu_0 = 0.006 x nu*/nu*(human)', lambda i, r: lifetime(nu_0=NU_0 * factor[i], r_star=r)),
    ('B  only nu_0, nu_0 = nu*', lambda i, r: lifetime(nu_0=nu_star[i], r_star=r)),
    ('C  nu_0 and nu by the factor nu*/nu*(human)', lambda i, r: lifetime(nu_0=NU_0 * factor[i], nu=NU * factor[i], r_star=r)),
]
print('\n2. FULL SYSTEM (S), exponent of t_B over the seven species of cluster 1')
seven = np.where(cluster1)[0]
partial = []
for r_star in (R_STAR, residual[cluster1].mean(), residual.mean()):
    print(f'   common threshold R* = {r_star:.3f}')
    for label, run in cases:
        times = np.full(9, np.nan)
        channels = ''
        for i in seven:
            times[i], ch = run(i, r_star)
            channels += ch
        psi = exponent(times, cluster1)
        if not label.startswith('A'):
            partial.append((r_star, psi))
        print(f'      {label:62s} psi = {psi:.3f}   channel {channels}')

print('\n3. SUMMARY')
print(f'   B and C: psi from {min(p for _r, p in partial):.2f} to {max(p for _r, p in partial):.2f}; '
      f'lower bound of the data, seven species: {low["seven species of cluster 1"]:.2f}')
