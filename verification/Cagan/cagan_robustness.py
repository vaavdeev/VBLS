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
VBLS — Robustness of the Cagan estimate in Section 17.3
=================================================================

Section 17.3 reports the regression of the somatic-mutation rate on maximum
longevity, rate ~ T_max^phi (VBLS with consistent scaling gives phi = -1), over all
15 species, with T_max from AnAge for every species and no species excluded after
looking at the data. The rate is estimated as in Cagan et al. (2022): burden
divided by age, mean over the crypts of an individual, then over the individuals.
This script checks how far the estimate depends on

  1. single species (leave-one-out);
  2. the kind of the interval (Student's t against the bootstrap over species);
  3. the measure of lifespan: T_max of AnAge against the age by which 80% of the
     individuals reaching adulthood have died (Cagan et al. 2022, Supplementary
     Table 6), and the reference T_max of the cat: 30 yr (AnAge, a captive record)
     against 19 yr (the median of the literature maxima in the same table) and 17 yr;
  4. the estimator of the rate: burden/age against the slope of a straight line with
     a free intercept fitted to the individual means (ten species with at least two
     ages; burden/age is kept for the five species with a single age).

Data: Table_4.csv, Table_6_lifespan80.csv (Cagan et al. 2022), ../AnAge/anage_data.csv

Run: python cagan_robustness.py
"""
import csv
import os

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ANAGE_FILE = os.path.join(HERE, '..', 'AnAge', 'anage_data.csv')

# species of Table_4.csv -> AnAge genus and species (the domestic ferret is listed under Mustela putorius)
ANAGE_NAME = {
    'Rat':                     ('Rattus', 'norvegicus'),
    'Mouse':                   ('Mus', 'musculus'),
    'Ferret':                  ('Mustela', 'putorius'),
    'Rabbit':                  ('Oryctolagus', 'cuniculus'),
    'Cow':                     ('Bos', 'taurus'),
    'Tiger':                   ('Panthera', 'tigris'),
    'Dog':                     ('Canis', 'familiaris'),
    'Lion':                    ('Panthera', 'leo'),
    'Cat':                     ('Felis', 'catus'),
    'Naked mole-rat':          ('Heterocephalus', 'glaber'),
    'Black-and-white colobus': ('Colobus', 'guereza'),
    'Ring-tailed lemur':       ('Lemur', 'catta'),
    'Giraffe':                 ('Giraffa', 'camelopardalis'),
    'Horse':                   ('Equus', 'caballus'),
    'Human':                   ('Homo', 'sapiens'),
}
RNG = np.random.default_rng(20260730)


def read(path):
    with open(path, encoding='utf-8-sig') as f:
        return list(csv.DictReader(f, delimiter=';'))


def anage_tmax():
    rows = read(ANAGE_FILE)
    out = {}
    for name, (genus, species) in ANAGE_NAME.items():
        hit = [r for r in rows if r['Genus'] == genus and r['Species'] == species]
        if len(hit) != 1:
            raise SystemExit(f'AnAge: {genus} {species} found {len(hit)} times')
        out[name] = float(hit[0]['Maximum longevity (yrs)'])
    return out


def rates():
    """species -> (burden/age, slope with a free intercept or None)."""
    ind = {}
    for r in read(os.path.join(HERE, 'Table_4.csv')):
        try:
            age, burden = float(r['Age_years']), float(r['Substitution_burden'])
            rate = float(r['Substitution_rate_per_year'])
        except ValueError:
            continue
        if r['Species'] in ANAGE_NAME:
            ind.setdefault(r['Species'], {}).setdefault(r['Individual'], []).append((age, burden, rate))
    ratio, slope = {}, {}
    for sp, d in ind.items():
        m = np.array([np.mean(v, axis=0) for v in d.values()])
        ratio[sp] = float(m[:, 2].mean())
        slope[sp] = float(np.polyfit(m[:, 0], m[:, 1], 1)[0]) if len(np.unique(m[:, 0])) >= 2 else ratio[sp]
    return ratio, slope


TMAX = anage_tmax()
LIFE80 = {r['Species']: float(r['Lifespan_80_yr']) for r in read(os.path.join(HERE, 'Table_6_lifespan80.csv'))}
RATIO, SLOPE = rates()
NAMES = sorted(ANAGE_NAME, key=TMAX.get)


def fit(rate, life, names=NAMES):
    return stats.linregress(np.log10([life[s] for s in names]), np.log10([rate[s] for s in names]))


def bootstrap(rate, life, n=10000):
    x, y = np.log10([life[s] for s in NAMES]), np.log10([rate[s] for s in NAMES])
    b = []
    for _ in range(n):
        i = RNG.integers(0, len(x), len(x))
        if len(set(x[i])) >= 3:
            b.append(np.polyfit(x[i], y[i], 1)[0])
    return np.percentile(b, [2.5, 97.5])


def show(tag, rate, life, boot=True):
    f = fit(rate, life)
    q = stats.t.ppf(0.975, len(NAMES) - 2) * f.stderr
    p = 2 * stats.t.sf(abs((f.slope + 1) / f.stderr), len(NAMES) - 2)
    prod = np.array([rate[s] * life[s] for s in NAMES])
    line = (f"  {tag:46s} phi={f.slope:+.3f} +- {f.stderr:.3f}  R^2={f.rvalue**2:.3f}  "
            f"t 95% [{f.slope - q:+.3f}; {f.slope + q:+.3f}]  p(phi=-1)={p:.3f}")
    if boot:
        lo, hi = bootstrap(rate, life)
        line += f"  bootstrap 95% [{lo:+.3f}; {hi:+.3f}]"
    print(line + f"  product: CV {prod.std() / prod.mean() * 100:.0f}%, range {prod.max() / prod.min():.1f}x")
    return f.slope


def head(text):
    print()
    print("=" * 76)
    print(text)
    print("=" * 76)


head("0. THE ESTIMATE OVER ALL 15 SPECIES")
print(f"  {'species':24s} {'burden/age':>10s} {'slope':>8s} {'T_max':>7s} {'80%':>6s}")
for s in NAMES:
    print(f"  {s:24s} {RATIO[s]:10.1f} {SLOPE[s]:8.1f} {TMAX[s]:7.1f} {LIFE80[s]:6.1f}")
phi15 = show("burden/age, T_max (AnAge)", RATIO, TMAX)

head("1. LEAVE-ONE-OUT (burden/age, T_max)")
loo = {s: fit(RATIO, TMAX, [x for x in NAMES if x != s]).slope for s in NAMES}
for s in NAMES:
    print(f"  without {s:24s} phi={loo[s]:+.3f}  ({loo[s] - phi15:+.3f})")
v = np.array(list(loo.values()))
worst = max(loo, key=lambda s: abs(loo[s] - phi15))
print(f"\n  range [{v.min():+.3f}; {v.max():+.3f}], sd={v.std():.3f}; most influential species: {worst}")

head("2-3. MEASURE OF LIFESPAN")
show("burden/age, 80% lifespan (Cagan et al.)", RATIO, LIFE80)
for tm in (19.0, 17.0):
    show(f"burden/age, T_max, cat at {tm:.0f} yr", RATIO, dict(TMAX, Cat=tm))

head("4. ESTIMATOR OF THE RATE")
show("slope with a free intercept, T_max", SLOPE, TMAX)
show("slope with a free intercept, 80% lifespan", SLOPE, LIFE80)
