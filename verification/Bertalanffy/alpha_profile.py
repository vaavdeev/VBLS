"""
Copyright (c) 2026 Vasiliy Avdeev. Licensed under CC BY-NC-ND 4.0 -- see
LICENSE in the repository root, or https://creativecommons.org/licenses/by-nc-nd/4.0/
SPDX-License-Identifier: CC-BY-NC-ND-4.0

VBLS — Which values of the effective rate alpha_eff do the cod data allow? (Appendix D.4.3, D.4.7)
==================================================================================================
Atlantic cod (Gadus morhua), ICES DATRAS NS-IBTS, 1989–2026.

The growth model of Section 18.5 (eq. 18.2, 18.4; K = b = k/3)

    u(t) = A * K/(K - alpha) * exp(-alpha*t0) * [exp(-alpha*(t-t0)) - exp(-K*(t-t0))]
    length L = u,   mass M = u^3,   alpha = 0 is the von Bertalanffy function (VBGF)

is fitted to the class means in four ways: length and mass, each with weights 1/SE and without weights.
For every fixed alpha the parameters {A, K, t0} are fitted anew (profile of the sum of squares SS).

Printed for each way: the best alpha; the 95% interval, n*ln(SS/SS_min) <= 3.84; dAIC = AIC(VBGF) - AIC(VBLS)
at alpha_eff = 0.042 and at the best alpha, at an equal number of fitted parameters; the age of the peak
t* = t0 + ln(K/alpha)/(K - alpha) at 0.042 and its lowest value over the interval.

Result. The value 0.042 accepted in D.4.3 lies inside all four intervals. The intervals begin at zero (at 0.008
for the length without weights) and end between 0.13 and 0.23 per year: the data bound alpha_eff from above.
VBLS describes the growth no worse than VBGF in all four ways; the advantage is small. The peak of the mass lies
beyond the fitted ages for every alpha of the intervals.
The model is symmetric in alpha and K, so near alpha = K the two rates cannot be told apart, and a free fit of
both ends there.

Units of LengthClass (DATRAS): cm for LengthCode 1 and 5, mm for LengthCode '.' and 0.

Run: python alpha_profile.py        (console only)
"""

import os

import numpy as np
import pandas as pd
from scipy.optimize import brentq, least_squares, minimize_scalar

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(HERE, 'Unaggregated trawl and biological information_2026-04-27 11_14_11.csv')
MIN_N = 30                      # smallest age class used in the fits, as in mass_cod_EN.py
ALPHA = 0.042                   # accepted value, D.4.3
CHI2_95 = 3.84

df = pd.read_csv(DATA_FILE, low_memory=False,
                 usecols=['LengthCode', 'LengthClass', 'IndividualAge', 'IndividualWeight'])
code = df['LengthCode'].astype(str).str.strip()
df['Length_cm'] = np.where(code.isin(['.', '0']), df['LengthClass'] / 10.0, df['LengthClass'])
aged = df[df['IndividualAge'] > 0]
weighed = aged[aged['IndividualWeight'] > 0].copy()
weighed['Mass_kg'] = weighed['IndividualWeight'] / 1000.0


def u(t, A, K, t0, a):
    s = t - t0
    if abs(K - a) < 1e-7:
        return A * K * np.exp(-a * t0) * s * np.exp(-K * s)
    return A * K / (K - a) * np.exp(-a * t0) * (np.exp(-a * s) - np.exp(-K * s))


def peak(p, a):
    if a <= 0:
        return np.inf
    return p[2] + (1 / a if abs(p[1] - a) < 1e-7 else np.log(p[1] / a) / (p[1] - a))


def profile(title, table, column, power, starts, weighted):
    g = table.groupby('IndividualAge')[column].agg(['count', 'mean', 'std']).reset_index()
    g = g[g['count'] >= MIN_N]
    t, y, n = g['IndividualAge'].to_numpy(float), g['mean'].to_numpy(), len(g)
    se = (g['std'] / np.sqrt(g['count'])).to_numpy() if weighted else np.ones(n)
    seen = {}

    def fit(a):
        """The sum of squares and {A, K, t0} at a fixed alpha; starts: the two nearest fits already made and the fixed ones."""
        a = round(float(a), 6)
        if a not in seen:
            near = [seen[k][1] for k in sorted(seen, key=lambda k: abs(k - a))[:2]]
            best = None
            for x0 in near + [(A0, K0, 0.05) for A0, K0 in (starts if len(near) < 2 else starts[1:3])]:
                r = least_squares(lambda p: (np.clip(u(t, p[0], p[1], p[2], a), 0, None) ** power - y) / se, x0,
                                  bounds=([1e-3, 1e-4, -3], [1e5, 3, 0.95]),
                                  x_scale=[abs(x0[0]), max(x0[1], 1e-3), 0.1], max_nfev=600)
                if best is None or 2 * r.cost < best[0]:
                    best = (2 * r.cost, r.x)
            seen[a] = best
        return seen[a]

    grid = np.arange(0, 0.3001, 0.02)
    ss = np.array([fit(a)[0] for a in grid])
    i = int(np.argmin(ss))
    best = minimize_scalar(lambda a: fit(a)[0], bounds=(max(0, grid[i] - 0.02), grid[i] + 0.02), method='bounded',
                           options={'xatol': 1e-3}).x
    low = min(fit(best)[0], ss[i])

    def excess(a):
        return n * np.log(fit(a)[0] / low) - CHI2_95

    inside = [a for a in grid if excess(a) <= 0]
    lo = 0.0 if excess(0.0) <= 0 else brentq(excess, max(0, min(inside) - 0.02), min(inside), xtol=1e-3)
    hi = brentq(excess, max(inside), max(inside) + 0.02, xtol=1e-3)

    def daic(a):
        return n * np.log(fit(0.0)[0] / fit(a)[0])

    def rmse(a):
        return np.sqrt(np.mean((np.clip(u(t, *fit(a)[1], a), 0, None) ** power - y) ** 2))

    earliest = min(peak(fit(a)[1], a) for a in seen.copy() if lo <= a <= hi and a > 0)
    print(f"\n{title}, {'weights 1/SE' if weighted else 'no weights'}: {n} age classes ({t.min():.0f}–{t.max():.0f} yr), "
          f"{int(g['count'].sum()):,} fish")
    print(f'  best alpha {best:.3f}; 95% interval {lo:.3f}–{hi:.3f} per year; {ALPHA} inside: {lo <= ALPHA <= hi}')
    print(f'  dAIC(VBGF - VBLS) {daic(ALPHA):+.1f} at {ALPHA}, {daic(best):+.1f} at the best alpha; '
          f'RMSE VBGF {rmse(0.0):.3f}, VBLS at {ALPHA} {rmse(ALPHA):.3f}')
    print(f'  peak t* {peak(fit(ALPHA)[1], ALPHA):.1f} yr at {ALPHA}; over the interval not earlier than {earliest:.1f} yr; none at alpha = 0')
    print('  profile, alpha: dAIC  ' + '  '.join(f'{a:.2f}: {daic(a):+.1f}' for a in grid[::2]))
    return lo, hi, earliest


STARTS_L = [(120, 0.2), (200, 0.1), (400, 0.05), (900, 0.02)]
STARTS_M = [(3.4, 0.15), (5.5, 0.09), (10, 0.05), (20, 0.02)]
bounds = [profile('Length, cm', aged, 'Length_cm', 1, STARTS_L, True), profile('Length, cm', aged, 'Length_cm', 1, STARTS_L, False),
          profile('Mass, kg', weighed, 'Mass_kg', 3, STARTS_M, True), profile('Mass, kg', weighed, 'Mass_kg', 3, STARTS_M, False)]
print(f'\nAll four ways: lower ends {min(b[0] for b in bounds):.3f}–{max(b[0] for b in bounds):.3f}, '
      f'upper ends {min(b[1] for b in bounds):.2f}–{max(b[1] for b in bounds):.2f} per year; '
      f'peak not earlier than {min(b[2] for b in bounds):.0f} yr')
