"""
=================================================================
  Paper 3 — scaling of longevity and metabolic rate in birds and mammals
  Author:     Vasiliy Avdeev (independent researcher)
=================================================================

  Copyright (c) 2026 Vasiliy Avdeev. Licensed under the MIT License -- see
  LICENSE in this folder.
  SPDX-License-Identifier: MIT
=================================================================
Paper 3 — complementarity of the scaling exponents of longevity and metabolic
rate. Ordinary least squares, fixed effects, measurement-error analysis and the
second compilation; the phylogenetic fits are in paper3_pgls_trees.R and
paper3_tax_pgls.R, the figures in paper3_figures.py.

Lifetime energy expenditure per unit body mass, E = T_max * P / M, is independent
of body mass M if and only if the exponents of T_max ~ M^a and P ~ M^chi are
complementary, a + chi = 1. In ordinary least squares on log10 data the slope of
log10(T_max * P / M) on log10 M equals a + chi - 1 exactly (the slope is linear
in the response), and its standard error includes the covariance between the
two exponents, which the quadrature sum of their separate errors leaves out.
The output calls this sum S; the paper writes it delta.

Sections of the output:
  1. data: records per class, data-quality fields;
  2. exponents per class: chi, a, the sum S = a + chi - 1 with its exact
     standard error, the quadrature error, residual correlation;
  3. orders: S per order with its exact standard error, and the F test of
     equal slopes across the orders;
  4. within-order and within-family estimates (taxon fixed effects);
  5. covariance of a with chi across mammalian orders: slope, its standard
     error, tests against 0 and against -1, reliability of the spread of chi;
  6. bird-mammal contrast of chi, a and S;
  7. measurement error in log10 M: the error needed to produce the observed S
     under three placements of the error, and what that error would imply for
     the residual scatter; benchmark from the two body-mass fields of AnAge;
  8. longevity exponent with the adult-weight field of AnAge;
  9. S with data-quality covariates (specimen origin, sample size, quality);
 10. subsets by specimen origin and by data quality;
 11. the same quantities in an independent compilation (Escala 2022);
 12. species shared by the two compilations: which input sets the sign of S;
 13. ratio restriction (log T = c + b1 log P + b2 log M) and the exact
     decomposition of the slope of log T on log(P/M), both compilations;
 14. curvature on log-log axes;
 15. internal consistency of the Escala file and the sums without the
     inconsistent rows.

Data: ../AnAge/anage_data.csv (AnAge Build 15, semicolon-delimited);
      ../Escala/escala_data.csv (Escala 2022, Sci. Rep. 12:2407).
Run:  python paper3_checks.py
Out:  paper3_checks.out.txt and paper3_checks_results.csv (next to this script)
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ANAGE = os.path.join(HERE, '..', 'AnAge', 'anage_data.csv')
ESCALA = os.path.join(HERE, '..', 'Escala', 'escala_data.csv')
OUT = os.path.join(HERE, 'paper3_checks.out.txt')

MIN_N_ORDER_MAM = 15
MIN_N_ORDER_AVES = 10

RESULTS_CSV = os.path.join(HERE, 'paper3_checks_results.csv')

_lines = []
_results = []


def say(s=''):
    print(s)
    _lines.append(s)


def record(dataset, method, quantity, est, se=np.nan, n=np.nan, note=''):
    """Collect a number for paper3_checks_results.csv (read by paper3_figures.py)."""
    _results.append(dict(dataset=dataset, method=method, quantity=quantity,
                         estimate=float(est), se=float(se), n=n, note=note))


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------

def ols(y, X):
    """OLS with an explicit design matrix. Returns coef, se, df, residuals."""
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    n, k = X.shape
    rank = np.linalg.matrix_rank(X)
    df = n - rank
    s2 = resid @ resid / df
    cov = s2 * np.linalg.pinv(X.T @ X)
    return beta, np.sqrt(np.diag(cov)), df, resid


def slope(x, y):
    """Simple OLS slope: value, standard error, df, intercept, residuals."""
    X = np.column_stack([np.ones_like(x), x])
    b, se, df, r = ols(y, X)
    return b[1], se[1], df, b[0], r


def p_two(t, df):
    return 2.0 * stats.t.sf(abs(t), df)


def logs(g):
    lM = np.log10(g['M'].values)
    lP = np.log10(g['P'].values)
    lT = np.log10(g['T'].values)
    return lM, lP, lT


def exponents(g):
    """chi, a, S = a + chi - 1 (exact SE), quadrature SE, residual correlation."""
    lM, lP, lT = logs(g)
    chi, se_chi, df, _, rP = slope(lM, lP)
    a, se_a, _, _, rT = slope(lM, lT)
    S, se_S, _, _, _ = slope(lM, lT + lP - lM)
    return dict(n=len(g), chi=chi, se_chi=se_chi, a=a, se_a=se_a, S=S, se_S=se_S,
                df=df, se_quad=float(np.hypot(se_chi, se_a)),
                r_res=float(np.corrcoef(rP, rT)[0, 1]),
                sd_rP=float(np.sqrt(np.mean(rP ** 2))), sd_rT=float(np.sqrt(np.mean(rT ** 2))),
                var_lM=float(np.var(lM)), dec=float(np.ptp(lM)),
                ident=float(S - (a + chi - 1.0)))


def fe_slope(g, by):
    """Pooled within-group slope of y on log10 M with group fixed effects."""
    lM, lP, lT = logs(g)
    groups = g[by].fillna('unknown').astype(str).values
    levels, idx = np.unique(groups, return_inverse=True)
    D = np.zeros((len(g), len(levels)))
    D[np.arange(len(g)), idx] = 1.0
    X = np.column_stack([lM, D])
    res = {}
    for name, y in (('chi', lP), ('a', lT), ('S', lT + lP - lM)):
        b, se, df, _ = ols(y, X)
        res[name] = (b[0], se[0], df)
    counts = pd.Series(idx).value_counts()
    res['groups'] = len(levels)
    res['groups_ge2'] = int((counts >= 2).sum())
    res['n_in_ge2'] = int(counts[counts >= 2].sum())
    return res


def equal_slopes(g, by):
    """F test of one common slope of log10(T P / M) on log10 M against a separate slope per group (group intercepts in both)."""
    lM, lP, lT = logs(g)
    y = lT + lP - lM
    levels, idx = np.unique(g[by].astype(str).values, return_inverse=True)
    D = np.zeros((len(g), len(levels)))
    D[np.arange(len(g)), idx] = 1.0
    _, _, df0, r0 = ols(y, np.column_stack([D, lM]))
    _, _, df1, r1 = ols(y, np.column_stack([D, D * lM[:, None]]))
    q = df0 - df1
    F = (r0 @ r0 - r1 @ r1) / q / (r1 @ r1 / df1)
    return F, q, df1, stats.f.sf(F, q, df1)


def fmt(v, se):
    return f"{v:+.4f} +- {se:.4f}"


# ----------------------------------------------------------------------------
# 1. data
# ----------------------------------------------------------------------------

def load_anage():
    d = pd.read_csv(ANAGE, sep=';', encoding='utf-8-sig')
    for col, src in (('M', 'Body mass (g)'), ('T', 'Maximum longevity (yrs)'),
                     ('P', 'Metabolic rate (W)'), ('AW', 'Adult weight (g)')):
        d[col] = pd.to_numeric(d[src], errors='coerce')
    full = d
    base = d[(d['M'] > 0) & (d['T'] > 0) & (d['P'] > 0)].copy()
    n_low = int((base['Data quality'] == 'low').sum())
    base = base[base['Data quality'] != 'low'].copy()
    return full, base, n_low


def section1(full, base, n_low):
    say('=' * 100)
    say('1. DATA (AnAge Build 15)')
    say('=' * 100)
    say(f"records in file: {len(full)}; data-quality 'low' in file: {int((full['Data quality'] == 'low').sum())}")
    say(f"records with body mass, maximum longevity and metabolic rate: {len(base) + n_low}; "
        f"of them with quality 'low': {n_low}")
    dup = (base['Genus'] + ' ' + base['Species']).duplicated().sum()
    say(f"duplicated binomials among them: {dup}")
    say('records by class: ' + ', '.join(f"{k} {v}" for k, v in base['Class'].value_counts().items()))
    mam = base[base['Class'] == 'Mammalia']
    for label, g in (('Mammalia', mam), ('Mammalia excl. Chiroptera', mam[mam['Order'] != 'Chiroptera']),
                     ('Aves', base[base['Class'] == 'Aves'])):
        say(f"  {label:26s} n={len(g):3d}  origin: {g['Specimen origin'].value_counts().to_dict()}")
        say(f"  {'':26s}        sample size: {g['Sample size'].value_counts().to_dict()}")
        say(f"  {'':26s}        quality: {g['Data quality'].value_counts().to_dict()}")
        say(f"  {'':26s}        orders {g['Order'].nunique()}, families {g['Family'].nunique()}, "
            f"genera {g['Genus'].nunique()}")


# ----------------------------------------------------------------------------
# 2. exponents per class
# ----------------------------------------------------------------------------

def section2(sets):
    say('\n' + '=' * 100)
    say('2. EXPONENTS PER CLASS  (OLS, log10; S = a + chi - 1 = slope of log10(T*P/M) on log10 M)')
    say('=' * 100)
    say(f"{'set':27s} {'n':>4} {'dec':>4}  {'chi':>17}  {'a':>17}  {'S (exact SE)':>17}  "
        f"{'t':>6} {'p':>9}  {'95% CI':>18}  {'quadSE':>7} {'ratio':>5}  {'r_res':>6}")
    rows = {}
    for label, g in sets:
        e = exponents(g)
        t = e['S'] / e['se_S']
        tq = stats.t.ppf(0.975, e['df'])
        say(f"{label:27s} {e['n']:>4} {e['dec']:>4.1f}  {fmt(e['chi'], e['se_chi']):>17}  "
            f"{fmt(e['a'], e['se_a']):>17}  {fmt(e['S'], e['se_S']):>17}  {t:>6.2f} {p_two(t, e['df']):>9.2e}  "
            f"[{e['S'] - tq * e['se_S']:+.3f}, {e['S'] + tq * e['se_S']:+.3f}]  {e['se_quad']:>7.4f} "
            f"{e['se_S'] / e['se_quad']:>5.2f}  {e['r_res']:>+6.3f}")
        rows[label] = e
        record('AnAge ' + label, 'OLS', 'delta', e['S'], e['se_S'], e['n'])
        record('AnAge ' + label, 'OLS', 'chi', e['chi'], e['se_chi'], e['n'])
        record('AnAge ' + label, 'OLS', 'a', e['a'], e['se_a'], e['n'])
    say('\n  identity check |S - (a + chi - 1)| (must be ~1e-15): ' +
        ', '.join(f"{k}: {abs(v['ident']):.1e}" for k, v in rows.items()))
    say('  quadrature z (separate standard errors added in quadrature) versus exact z:')
    for k, v in rows.items():
        say(f"    {k:27s} quadrature {abs(v['S']) / v['se_quad']:4.1f} sigma   exact {abs(v['S']) / v['se_S']:4.1f} sigma")
    say('  r_res is the correlation of the residuals of log P and log T about their mass regressions;')
    say('  a negative r_res makes the quadrature error an overestimate, a positive one an underestimate.')
    say('  Fold change of T*P/M across the observed mass range implied by S (10^(|S| * range)):')
    for k, v in rows.items():
        say(f"    {k:27s} range {v['dec']:.2f} dex: x{10 ** (abs(v['S']) * v['dec']):.2f}")
    return rows


# ----------------------------------------------------------------------------
# 3. orders
# ----------------------------------------------------------------------------

def section3(mam, aves):
    say('\n' + '=' * 100)
    say('3. ORDERS  (OLS within each order; exact SE of S)')
    say('=' * 100)
    out = {}
    for label, g0, nmin in (('Mammalia', mam, MIN_N_ORDER_MAM), ('Aves', aves, MIN_N_ORDER_AVES)):
        say(f"{label} orders with n >= {nmin}:")
        say(f"  {'order':18s} {'n':>4}  {'chi':>17}  {'a':>17}  {'S':>17}  {'p(S=0)':>9}  {'95% CI':>18}")
        rows = []
        for name, g in g0.groupby('Order'):
            if len(g) < nmin:
                continue
            e = exponents(g)
            t = e['S'] / e['se_S']
            tq = stats.t.ppf(0.975, e['df'])
            p = p_two(t, e['df'])
            rows.append((name, e, p))
            record('AnAge ' + label, 'order ' + name, 'delta', e['S'], e['se_S'], e['n'])
            say(f"  {name:18s} {e['n']:>4}  {fmt(e['chi'], e['se_chi']):>17}  {fmt(e['a'], e['se_a']):>17}  "
                f"{fmt(e['S'], e['se_S']):>17}  {p:>9.2e}  [{e['S'] - tq * e['se_S']:+.3f}, {e['S'] + tq * e['se_S']:+.3f}]")
        neg = sum(1 for _, e, _ in rows if e['S'] < 0)
        sig = sum(1 for _, e, p in rows if e['S'] < 0 and p < 0.05)
        say(f"  -> S < 0 in {neg} of {len(rows)} orders; significantly (p < 0.05) in {sig}")
        if len(rows) > 1:
            F, q, df, p = equal_slopes(g0[g0['Order'].isin([r[0] for r in rows])], 'Order')
            record('AnAge ' + label, 'orders, equal slopes', 'F', F, np.nan, sum(e['n'] for _, e, _ in rows), f'p = {p:.4g}')
            say(f"  -> equal S in these orders: F({q},{df}) = {F:.2f}, p = {p:.2f}")
        out[label] = rows
    return out


# ----------------------------------------------------------------------------
# 4. within-taxon estimates
# ----------------------------------------------------------------------------

def within_var(g, by):
    """Variance of log10 M left after removing the taxon means (population form)."""
    lM = np.log10(g['M'].values)
    grp = g[by].fillna('unknown').astype(str).values
    dev = lM - pd.Series(lM).groupby(grp).transform('mean').values
    return float(np.mean(dev ** 2)), float(np.var(lM))


def section4(sets):
    say('\n' + '=' * 100)
    say('4. WITHIN-TAXON ESTIMATES  (pooled slopes with order or family fixed effects)')
    say('=' * 100)
    say('  A fixed effect per taxon removes all between-taxon differences in level (grade shifts);')
    say('  the slopes are then estimated from variation within taxa only.')
    res = {}
    for label, g in sets:
        for by in ('Order', 'Family'):
            r = fe_slope(g, by)
            S, se, df = r['S']
            t = S / se
            say(f"  {label:27s} by {by:6s}: groups {r['groups']:3d} (with >=2 species: {r['groups_ge2']:3d}, "
                f"{r['n_in_ge2']} species)  chi_w {fmt(*r['chi'][:2])}  a_w {fmt(*r['a'][:2])}  "
                f"S_w {fmt(S, se)}  t={t:+.2f} p={p_two(t, df):.1e}")
            res[(label, by)] = r
            if by == 'Order':
                dec = float(np.ptp(np.log10(g['M'].values)))
                say(f"  {'':27s}           fold change of T*P/M across the full mass range ({dec:.2f} dex) "
                    f"at this slope: x{10 ** (abs(S) * dec):.2f}")
            record('AnAge ' + label, 'within ' + by.lower(), 'delta', S, se, len(g))
            record('AnAge ' + label, 'within ' + by.lower(), 'chi', r['chi'][0], r['chi'][1], len(g))
            record('AnAge ' + label, 'within ' + by.lower(), 'a', r['a'][0], r['a'][1], len(g))
    say('\n  Sensitivity of the within-taxon sums to error in log10 M (placement A, shared error).')
    say('  Removing taxon means removes true mass variance but not error variance, so the reliability')
    say('  within taxa, L_w = 1 - s_u^2 / Var_w(log10 M), is lower than across all species.')
    say('  Bias of S_w from an error of sd s_u, if the true exponents were complementary: -(1 - L_w).')
    for label, g in sets:
        for by in ('Order', 'Family'):
            Vw, V = within_var(g, by)
            S = res[(label, by)]['S'][0]
            Lreq = 1.0 + S  # required reliability: a_w + chi_w = L_w
            su_req = np.sqrt(max(0.0, (1.0 - Lreq) * Vw))
            bias = ', '.join(f"s_u={su:.3f}: {-(su ** 2) / Vw:+.3f}" for su in (0.05, 0.08, 0.12, 0.165))
            say(f"  {label:27s} by {by:6s}: Var_w(log10 M) {Vw:.3f} (all species {V:.3f}); "
                f"error sd needed for S_w = {S:+.3f}: {su_req:.3f} dex; bias at {bias}")
    return res


# ----------------------------------------------------------------------------
# 5. covariance of a with chi across orders
# ----------------------------------------------------------------------------

def section5(orders):
    say('\n' + '=' * 100)
    say('5. COVARIANCE OF a WITH chi ACROSS MAMMALIAN ORDERS  (complementarity requires slope -1)')
    say('=' * 100)
    rows = orders['Mammalia']
    chi = np.array([e['chi'] for _, e, _ in rows])
    a = np.array([e['a'] for _, e, _ in rows])
    se_chi = np.array([e['se_chi'] for _, e, _ in rows])
    b, se, df, _, _ = slope(chi, a)
    tq = stats.t.ppf(0.975, df)
    r = np.corrcoef(chi, a)[0, 1]
    say(f"  orders: {len(rows)}  slope {b:+.3f} +- {se:.3f}  (df {df})  r {r:+.3f}")
    say(f"  95% CI [{b - tq * se:+.2f}, {b + tq * se:+.2f}]")
    say(f"  p(slope = 0)  = {p_two(b / se, df):.3f}")
    say(f"  p(slope = -1) = {p_two((b + 1.0) / se, df):.3f}")
    v_obs = np.var(chi, ddof=1)
    v_err = np.mean(se_chi ** 2)
    say(f"  spread of chi across orders: variance {v_obs:.5f} (sd {np.sqrt(v_obs):.4f}); "
        f"mean sampling variance of chi {v_err:.5f}")
    say(f"  -> share of the observed spread due to sampling error: {v_err / v_obs:.2f}; "
        f"reliability of the spread ~ {max(0.0, 1 - v_err / v_obs):.2f}")
    say('  With few orders and a narrow spread of chi, the slope across orders is weakly determined;')
    say('  the per-order sums S (section 3) and the within-order sums (section 4) carry the test.')
    return dict(b=b, se=se, df=df)


# ----------------------------------------------------------------------------
# 6. bird-mammal contrast
# ----------------------------------------------------------------------------

def section6(cls):
    say('\n' + '=' * 100)
    say('6. BIRD-MAMMAL CONTRAST  (independent samples; complementarity requires Delta a = -Delta chi)')
    say('=' * 100)
    av = cls['Aves']
    for mlabel in ('Mammalia excl. Chiroptera', 'Mammalia'):
        m = cls[mlabel]
        dchi = av['chi'] - m['chi']
        se_dchi = np.hypot(av['se_chi'], m['se_chi'])
        da = av['a'] - m['a']
        se_da = np.hypot(av['se_a'], m['se_a'])
        dS = av['S'] - m['S']
        se_dS = np.hypot(av['se_S'], m['se_S'])
        say(f"  Aves minus {mlabel}:")
        say(f"    Delta chi = {fmt(dchi, se_dchi)}  (z {dchi / se_dchi:+.1f})")
        say(f"    Delta a   = {fmt(da, se_da)}  required {-dchi:+.4f}; "
            f"shortfall {da + dchi:+.4f} +- {np.hypot(se_da, se_dchi):.4f}")
        say(f"    Delta S   = {fmt(dS, se_dS)}  (z {dS / se_dS:+.1f})")


# ----------------------------------------------------------------------------
# 7. measurement error in log10 M
# ----------------------------------------------------------------------------

def section7(sets, base):
    say('\n' + '=' * 100)
    say('7. MEASUREMENT ERROR IN log10 M  (classical error u, independent of everything else)')
    say('=' * 100)
    say('  Errors in P and T_max enter only the responses and do not bias a, chi or S.')
    say('  Error in log10 M attenuates a slope by the reliability L = Var(true)/Var(observed).')
    say('  Three placements of the error, each assuming the true exponents are complementary:')
    say('    A  shared: the same recorded mass is wrong for both regressions;  L = a + chi')
    say('    B  only the longevity regression is affected;                   L = a / (1 - chi)')
    say('    C  only the metabolic regression is affected;                   L = chi / (1 - a)')
    say('  Required error sd = sqrt((1 - L) * Var(log10 M)). The error alone would leave a residual')
    say('  variance of at least b_obs^2 (1 - L) / L * Var(log10 M) about the affected regression.')
    for label, g in sets:
        e = exponents(g)
        V = e['var_lM']
        say(f"\n  {label} (n={e['n']}, Var(log10 M)={V:.4f}, residual sd: log P {e['sd_rP']:.3f}, "
            f"log T {e['sd_rT']:.3f} dex)")
        for tag, L, bobs, sd_obs, what in (
                ('A', e['a'] + e['chi'], e['chi'], e['sd_rP'], 'log P'),
                ('B', e['a'] / (1.0 - e['chi']), e['a'], e['sd_rT'], 'log T'),
                ('C', e['chi'] / (1.0 - e['a']), e['chi'], e['sd_rP'], 'log P')):
            su = np.sqrt((1.0 - L) * V)
            min_res = np.sqrt(bobs ** 2 * (1.0 - L) / L * V)
            say(f"    {tag}: L={L:.3f}  error sd {su:.3f} dex (x{10 ** su:.2f})  implied residual sd of {what} "
                f">= {min_res:.3f} dex vs observed {sd_obs:.3f}  -> "
                f"{'inconsistent' if min_res > sd_obs else 'not excluded by scatter'}")
    say('\n  Simulation check of placement A (2000 replicates, seed 20261011): true exponents complementary,')
    say('  no intrinsic scatter, the required error added to log10 M.')
    rng = np.random.default_rng(20261011)
    for label, g in sets:
        if label == 'Mammalia':
            continue
        lM, lP, lT = logs(g)
        e = exponents(g)
        L = e['a'] + e['chi']
        V = e['var_lM']
        chi_t = e['chi'] / L
        mu = lM.mean()
        S_sim, sdP_sim = [], []
        for _ in range(2000):
            x_true = mu + np.sqrt(L) * (lM - mu)
            x_obs = x_true + rng.normal(0.0, np.sqrt((1.0 - L) * V), len(lM))
            yP = chi_t * x_true
            S_sim.append(slope(x_obs, yP + (1.0 - chi_t) * x_true - x_obs)[0])
            sdP_sim.append(np.sqrt(np.mean(slope(x_obs, yP)[4] ** 2)))
        say(f"    {label:27s} mean S {np.mean(S_sim):+.4f} (sd {np.std(S_sim):.4f}; data {e['S']:+.4f});  "
            f"residual sd of log P from the error alone {np.mean(sdP_sim):.3f} dex "
            f"(bound {np.sqrt(e['chi'] ** 2 * (1 - L) / L * V):.3f}; observed total {e['sd_rP']:.3f})")
    say('\n  A mass-dependent bias in recorded metabolic rate, P_rec = P * M^k, shifts chi and S by k;')
    say('  a bias that is constant within a class changes intercepts only and leaves chi, a and S intact.')
    say('  Bias exponent k needed to produce the observed S alone (k = S), as a fold change of the bias:')
    for label, g in sets:
        e = exponents(g)
        sd = np.sqrt(e['var_lM'])
        say(f"    {label:27s} k = {e['S']:+.4f}:  across +-1 sd of log10 M ({2 * sd:.2f} dex) x{10 ** (abs(e['S']) * 2 * sd):.2f};  "
            f"across the full range ({e['dec']:.1f} dex) x{10 ** (abs(e['S']) * e['dec']):.2f}")
    say('\n  Benchmark: two body-mass fields of AnAge for the same species')
    say("  ('Body mass (g)' accompanies the metabolic record; 'Adult weight (g)' is the adult mass):")
    for label, g in (('Mammalia', base[base['Class'] == 'Mammalia']),
                     ('Mammalia excl. Chiroptera', base[(base['Class'] == 'Mammalia') & (base['Order'] != 'Chiroptera')]),
                     ('Aves', base[base['Class'] == 'Aves'])):
        h = g[g['AW'] > 0]
        dlt = np.log10(h['AW'].values) - np.log10(h['M'].values)
        say(f"    {label:27s} n={len(h):3d}  mean {np.mean(dlt):+.3f}  sd {np.std(dlt, ddof=1):.3f} dex  "
            f"median |diff| {np.median(np.abs(dlt)):.3f} dex  share |diff|>0.3 dex {np.mean(np.abs(dlt) > 0.3):.3f}")


# ----------------------------------------------------------------------------
# 8. adult weight
# ----------------------------------------------------------------------------

def section8(sets):
    say('\n' + '=' * 100)
    say("8. LONGEVITY EXPONENT WITH THE 'ADULT WEIGHT' FIELD  (chi keeps the mass of the metabolic record)")
    say('=' * 100)
    for label, g in sets:
        h = g[g['AW'] > 0]
        a_aw, se_aw, _, _, _ = slope(np.log10(h['AW'].values), np.log10(h['T'].values))
        e = exponents(h)
        S_mix = a_aw + e['chi'] - 1.0
        say(f"  {label:27s} n={len(h):3d}  a(adult weight) {fmt(a_aw, se_aw)}  a(body mass) {fmt(e['a'], e['se_a'])}  "
            f"a_aw + chi - 1 = {S_mix:+.4f} (quadrature SE {np.hypot(se_aw, e['se_chi']):.4f})")


# ----------------------------------------------------------------------------
# 9. data-quality covariates
# ----------------------------------------------------------------------------

def dummies(series, ref):
    s = series.fillna('unknown').astype(str)
    levels = [lv for lv in sorted(s.unique()) if lv != ref]
    return np.column_stack([(s == lv).astype(float).values for lv in levels]) if levels else np.zeros((len(s), 0)), levels


def section9(sets):
    say('\n' + '=' * 100)
    say('9. S WITH DATA-QUALITY COVARIATES  (log10(T*P/M) ~ log10 M + origin + sample size + quality)')
    say('=' * 100)
    for label, g in sets:
        lM, lP, lT = logs(g)
        y = lT + lP - lM
        cols = [np.ones(len(g)), lM]
        names = []
        for field, ref in (('Specimen origin', 'captivity'), ('Sample size', 'medium'), ('Data quality', 'acceptable')):
            Dm, lv = dummies(g[field], ref)
            if Dm.shape[1]:
                cols.append(Dm)
                names += [f"{field}={x}" for x in lv]
        X = np.column_stack(cols)
        b, se, df, _ = ols(y, X)
        t = b[1] / se[1]
        record('AnAge ' + label, 'covariates', 'delta', b[1], se[1], len(g))
        say(f"  {label:27s} n={len(g):3d}  S_adj {fmt(b[1], se[1])}  t={t:+.2f} p={p_two(t, df):.1e}  "
            f"(covariates: {', '.join(names)})")
        for nm, bv, sv in zip(names, b[2:], se[2:]):
            say(f"  {'':27s}        {nm:30s} {fmt(bv, sv)}")


# ----------------------------------------------------------------------------
# 10. subsets
# ----------------------------------------------------------------------------

def section10(base):
    say('\n' + '=' * 100)
    say('10. SUBSETS BY SPECIMEN ORIGIN AND DATA QUALITY')
    say('=' * 100)
    mam = base[(base['Class'] == 'Mammalia') & (base['Order'] != 'Chiroptera')]
    aves = base[base['Class'] == 'Aves']
    strict = lambda x: x[(x['Data quality'] == 'acceptable') & (x['Sample size'].isin(['medium', 'large']))]
    subsets = (
        ('Mammalia excl. Chir., captivity', mam[mam['Specimen origin'] == 'captivity']),
        ('Aves, wild', aves[aves['Specimen origin'] == 'wild']),
        ('Aves, captivity', aves[aves['Specimen origin'] == 'captivity']),
        ('Aves, acceptable & medium/large', strict(aves)),
        ('Aves, Passeriformes', aves[aves['Order'] == 'Passeriformes']),
        ('Aves, non-passerines', aves[aves['Order'] != 'Passeriformes']),
    )
    for label, g in subsets:
        if len(g) < 10:
            say(f"  {label:34s} n={len(g)} (too few)")
            continue
        e = exponents(g)
        t = e['S'] / e['se_S']
        record('AnAge subset', label, 'delta', e['S'], e['se_S'], e['n'])
        say(f"  {label:34s} n={e['n']:3d}  chi {fmt(e['chi'], e['se_chi'])}  a {fmt(e['a'], e['se_a'])}  "
            f"S {fmt(e['S'], e['se_S'])}  p={p_two(t, e['df']):.1e}")


# ----------------------------------------------------------------------------
# 11. Escala (2022) compilation
# ----------------------------------------------------------------------------

def load_escala():
    """Escala (2022) compilation: all rows, mammals, mammals without the human, birds."""
    df = pd.read_csv(ESCALA, sep=';')
    df = df.dropna(subset=['M[kg]', 'P[kJ/day]', 'Tls_calc[yr]'])
    df = df[df['Tls_calc[yr]'] > 0].copy()
    df = df.rename(columns={'M[kg]': 'M', 'P[kJ/day]': 'P', 'Tls_calc[yr]': 'T'})
    mam = df[df['Class'].str.contains('MAMMAL', na=False)]
    mam_nh = mam[~mam['Species'].str.contains('sapiens', na=False)]
    birds = df[df['Class'].str.contains('AVES', na=False)]
    return df, mam, mam_nh, birds


def section11(cls):
    say('\n' + '=' * 100)
    say('11. INDEPENDENT COMPILATION: Escala (2022)  (lifespan as compiled there; M in kg, P in kJ/day)')
    say('=' * 100)
    df, mam, mam_nh, birds = load_escala()
    say(f"  rows: mammals {len(mam)} (excl. human {len(mam_nh)}), birds {len(birds)}; "
        f"duplicated species names: mammals {mam_nh['Species'].duplicated().sum()}, "
        f"birds {birds['Species'].duplicated().sum()}")
    res = {}
    for label, g in (('Escala mammals excl. human', mam_nh), ('Escala birds', birds)):
        e = exponents(g)
        t = e['S'] / e['se_S']
        say(f"  {label:27s} n={e['n']:3d}  dec {e['dec']:.1f}  chi {fmt(e['chi'], e['se_chi'])}  "
            f"a {fmt(e['a'], e['se_a'])}  S {fmt(e['S'], e['se_S'])}  t={t:+.2f} p={p_two(t, e['df']):.1e}  "
            f"r_res {e['r_res']:+.3f}")
        res[label] = e
        record(label, 'OLS', 'delta', e['S'], e['se_S'], e['n'])
        record(label, 'OLS', 'chi', e['chi'], e['se_chi'], e['n'])
        record(label, 'OLS', 'a', e['a'], e['se_a'], e['n'])
    # duplicates averaged in log space
    for label, g in (('Escala birds, duplicates averaged', birds),):
        gg = g.assign(lM=np.log10(g['M']), lP=np.log10(g['P']), lT=np.log10(g['T']))
        gg = gg.groupby('Species', as_index=False)[['lM', 'lP', 'lT']].mean()
        gg = gg.assign(M=10 ** gg['lM'], P=10 ** gg['lP'], T=10 ** gg['lT'])
        e = exponents(gg)
        say(f"  {label:34s} n={e['n']:3d}  S {fmt(e['S'], e['se_S'])}")
    m, b = res['Escala mammals excl. human'], res['Escala birds']
    dchi = b['chi'] - m['chi']
    da = b['a'] - m['a']
    say(f"  Escala: birds minus mammals  Delta chi {fmt(dchi, np.hypot(b['se_chi'], m['se_chi']))}  "
        f"Delta a {fmt(da, np.hypot(b['se_a'], m['se_a']))}  required Delta a {-dchi:+.4f}")
    say('\n  Side by side (S = a + chi - 1, exact SE):')
    for k1, k2 in (('Mammalia excl. Chiroptera', 'Escala mammals excl. human'), ('Aves', 'Escala birds')):
        say(f"    {k1:27s} AnAge {fmt(cls[k1]['S'], cls[k1]['se_S'])}   |   {k2:27s} {fmt(res[k2]['S'], res[k2]['se_S'])}")
    say('\n  Escala, within-order estimates (order = suffix of the Class field):')
    for label, g in (('Escala mammals excl. human', mam_nh), ('Escala birds', birds)):
        g = g.assign(Order=g['Class'].str.split('_', n=1).str[1])
        r = fe_slope(g, 'Order')
        S, se, dfe = r['S']
        record(label, 'within order', 'delta', S, se, len(g))
        say(f"    {label:27s} orders {r['groups']:2d} (>=2 species: {r['groups_ge2']:2d})  chi_w {fmt(*r['chi'][:2])}  "
            f"a_w {fmt(*r['a'][:2])}  S_w {fmt(S, se)}  p={p_two(S / se, dfe):.1e}")
    return df, mam_nh, birds


# ----------------------------------------------------------------------------
# 12. species shared by AnAge and Escala
# ----------------------------------------------------------------------------

def shared_species(base, esc, cl):
    """Species present in both compilations, matched on genus + species (lower case, letters
    only); Escala duplicates averaged in log space. Returns all matches and those without
    Chiroptera. Suffix _an: AnAge (M in g, P in W, T = maximum longevity); _es: Escala
    (M in kg, P in kJ/day, T = lifespan as compiled there)."""
    an = base.copy()
    an['key'] = (an['Genus'].astype(str) + an['Species'].astype(str)).str.lower().str.replace(r'[^a-z]', '', regex=True)
    e = esc.copy()
    e['key'] = e['Species'].astype(str).str.lower().str.replace(r'[^a-z]', '', regex=True)
    e = e.groupby('key', as_index=False)[['M', 'P', 'T']].agg(lambda s: 10 ** np.mean(np.log10(s)))
    a_ = an[an['Class'] == cl][['key', 'M', 'P', 'T', 'Order']]
    j = a_.merge(e, on='key', suffixes=('_an', '_es'))
    j_nb = j[j['Order'] != 'Chiroptera'] if cl == 'Mammalia' else j
    return j, j_nb


def section12(base, esc_mam, esc_birds):
    say('\n' + '=' * 100)
    say('12. SPECIES SHARED BY AnAge AND Escala (2022)  (which input changes the sign?)')
    say('=' * 100)
    for label, esc, cl in (('mammals', esc_mam, 'Mammalia'), ('birds', esc_birds, 'Aves')):
        j, j_nb = shared_species(base, esc, cl)
        say(f"  {label}: shared species {len(j)} (excl. Chiroptera: {len(j_nb)})")
        if len(j_nb) < 15:
            continue
        j = j_nb
        dT = np.log10(j['T_an']) - np.log10(j['T_es'])
        dP = np.log10(j['P_an'] * 86.4) - np.log10(j['P_es'])                       # W -> kJ/day
        dM = np.log10(j['M_an'] / 1000.0) - np.log10(j['M_es'])                      # g -> kg
        lMan = np.log10(j['M_an'])
        say(f"    log10 ratios AnAge/Escala: T mean {dT.mean():+.3f} sd {dT.std(ddof=1):.3f}; "
            f"P mean {dP.mean():+.3f} sd {dP.std(ddof=1):.3f}; M mean {dM.mean():+.3f} sd {dM.std(ddof=1):.3f}")
        bT, seT, _, _, _ = slope(lMan.values, dT.values)
        bP, seP, _, _, _ = slope(lMan.values, dP.values)
        record('shared ' + label, 'log T ratio on log M', 'slope', bT, seT, len(j))
        record('shared ' + label, 'log P ratio on log M', 'slope', bP, seP, len(j))
        say(f"    slope on log10 M of log(T_AnAge/T_Escala) {fmt(bT, seT)} (p={p_two(bT / seT, len(j) - 2):.1e});  "
            f"of log(P_AnAge/P_Escala) {fmt(bP, seP)} (p={p_two(bP / seP, len(j) - 2):.2f})")
        say(f"    geometric-mean ratio T_AnAge/T_Escala x{10 ** dT.mean():.3f};  P_AnAge/P_Escala x{10 ** dP.mean():.3f}")
        say("    (with P and M held at one source, the difference between the two S values of that source equals")
        say("     the slope of log(T_AnAge/T_Escala) on log M of that source: a paired test of the lifespan source)")
        combos = (('T AnAge, P AnAge, M AnAge', j['T_an'], j['P_an'], j['M_an']),
                  ('T Escala, P Escala, M Escala', j['T_es'], j['P_es'], j['M_es']),
                  ('T AnAge, P Escala, M Escala', j['T_an'], j['P_es'], j['M_es']),
                  ('T Escala, P AnAge, M AnAge', j['T_es'], j['P_an'], j['M_an']))
        for name, T, P, M in combos:
            g = pd.DataFrame({'M': M.values, 'P': P.values, 'T': T.values})
            ex = exponents(g)
            record('shared ' + label, name, 'delta', ex['S'], ex['se_S'], ex['n'])
            say(f"    {name:30s} n={ex['n']:3d}  chi {fmt(ex['chi'], ex['se_chi'])}  a {fmt(ex['a'], ex['se_a'])}  "
                f"S {fmt(ex['S'], ex['se_S'])}")
        # within orders (order of AnAge; fixed effect of order), added 06.11.2026
        say('    within orders (fixed effect of the AnAge order):')
        lev, idx = np.unique(j['Order'].astype(str).values, return_inverse=True)
        Dm = np.zeros((len(j), len(lev)))
        Dm[np.arange(len(j)), idx] = 1.0
        bw, sew, dfw, _ = ols(dT.values, np.column_stack([lMan.values, Dm]))
        record('shared ' + label, 'log T ratio on log M, within order', 'slope', bw[0], sew[0], len(j))
        say(f"      slope of log(T_AnAge/T_Escala) on log10 M {fmt(bw[0], sew[0])} (p={p_two(bw[0] / sew[0], dfw):.1e}; "
            f"orders {len(lev)}, df {dfw})")
        for name, T, P, M in combos:
            g = pd.DataFrame({'M': M.values, 'P': P.values, 'T': T.values, 'Order': j['Order'].values})
            S_w, se_w, df_w = fe_slope(g, 'Order')['S']
            record('shared ' + label, name + ', within order', 'delta', S_w, se_w, len(g))
            say(f"      {name:30s} S_w {fmt(S_w, se_w)} (p={p_two(S_w / se_w, df_w):.2f})")


# ----------------------------------------------------------------------------
# 13. ratio restriction and the composition of p_scale, both compilations
# ----------------------------------------------------------------------------

def two_predictor(g):
    """log T = c + b1 log P + b2 log M; tests of b1 + b2 = 0 and (b1, b2) = (-1, +1);
    decomposition of p_scale (slope of log T on log(P/M)) into a mass-axis slope a/beta
    and the fixed-mass slope b1, with weights beta^2 Var(log M) and Var(u)."""
    lM, lP, lT = logs(g)
    X = np.column_stack([np.ones_like(lM), lP, lM])
    b, se, df, resid = ols(lT, X)
    s2 = resid @ resid / df
    V = s2 * np.linalg.inv(X.T @ X)
    Rr = np.array([0.0, 1.0, 1.0])
    ssum = b[1] + b[2]
    se_sum = float(np.sqrt(Rr @ V @ Rr))
    R2 = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    dv = R2 @ b - np.array([-1.0, 1.0])
    F = float(dv @ np.linalg.inv(R2 @ V @ R2.T) @ dv / 2.0)
    pF = float(stats.f.sf(F, 2, df))
    r = np.corrcoef(lP, lM)[0, 1]
    vif = 1.0 / (1.0 - r ** 2)
    beta, _, _, _, u = slope(lM, lP - lM)
    a, _, _, _, _ = slope(lM, lT)
    Vm, Vu = np.var(lM), np.var(u)
    w = beta ** 2 * Vm / (beta ** 2 * Vm + Vu)
    p_scale, se_p, _, _, _ = slope(lP - lM, lT)
    mix = w * (a / beta) + (1.0 - w) * b[1]
    return dict(n=len(g), b1=b[1], se_b1=se[1], b2=b[2], se_b2=se[2], sum=ssum, se_sum=se_sum,
                p_sum=p_two(ssum / se_sum, df), F=F, pF=pF, df=df, r=r, vif=vif,
                along=a / beta, w=w, p_scale=p_scale, se_p=se_p, mix=mix, Vu_over_Vm=Vu / Vm)


def section13(base, esc_mam, esc_birds):
    say('\n' + '=' * 100)
    say('13. RATIO RESTRICTION AND THE COMPOSITION OF p_scale  (OLS; log T = c + b1 log P + b2 log M)')
    say('=' * 100)
    say('  H_ratio: b1 + b2 = 0 (mass and metabolic rate act only through P/M).')
    say('  H_strict: b1 = -1 and b2 = +1 (lifespan inversely proportional to P/M).')
    say('  p_scale = w * (a / beta) + (1 - w) * b1 exactly, with w = beta^2 Var(log M) / Var(log P/M).')
    mam = base[(base['Class'] == 'Mammalia') & (base['Order'] != 'Chiroptera')]
    sets = (('AnAge Mammalia excl. Chiroptera', mam),
            ('AnAge Aves', base[base['Class'] == 'Aves']),
            ('Escala mammals excl. human', esc_mam),
            ('Escala birds', esc_birds))
    for label, g in sets:
        t = two_predictor(g)
        say(f"\n  {label} (n={t['n']}):  r(log P, log M) {t['r']:.4f}  VIF {t['vif']:.1f}")
        say(f"    b1 {fmt(t['b1'], t['se_b1'])}   b2 {fmt(t['b2'], t['se_b2'])}   b1+b2 {fmt(t['sum'], t['se_sum'])}  "
            f"p={t['p_sum']:.1e}   H_strict F(2,{t['df']}) = {t['F']:.1f}, p={t['pF']:.1e}")
        say(f"    p_scale {fmt(t['p_scale'], t['se_p'])} = {t['w']:.3f} x (a/beta = {t['along']:+.3f}) + "
            f"{1 - t['w']:.3f} x (b1 = {t['b1']:+.3f});  mix {t['mix']:+.4f}  (diff {t['mix'] - t['p_scale']:.1e})")
        say(f"    Var(u)/Var(log M) = {t['Vu_over_Vm']:.4f}")
        for q, est, se in (('b1', t['b1'], t['se_b1']), ('b2', t['b2'], t['se_b2']),
                           ('b1+b2', t['sum'], t['se_sum']), ('b_PM', t['p_scale'], t['se_p']),
                           ('w', t['w'], np.nan), ('a/beta', t['along'], np.nan),
                           ('F_strict', t['F'], np.nan)):
            record(label, 'two predictors (OLS)', q, est, se, t['n'])
        # Classical noise in log P attenuates b1 by the reliability L_u of u and leaves a/beta intact.
        # Under H_ratio with exponent p = a/beta, b1 = L_u * p; the noise share 1 - L_u that would
        # reconcile H_ratio with the data, and the share that would make b1 = -1:
        Lu_ratio = t['b1'] / t['along']
        Lu_strict = -t['b1']
        if Lu_ratio > 0:
            say(f"    noise share of Var(u) that reconciles H_ratio (p = a/beta): {1 - Lu_ratio:.2f};  "
                f"that makes b1 = -1: {1 - Lu_strict:.2f}")
        else:
            say(f"    b1 has the sign opposite to a/beta (or is zero): classical noise in log P cannot reconcile "
                f"H_ratio (it shrinks b1 towards zero, it does not change its sign)")


# ----------------------------------------------------------------------------
# 14. curvature on log-log axes
# ----------------------------------------------------------------------------

def section14(sets):
    say('\n' + '=' * 100)
    say('14. CURVATURE  (y = c + b x + q x^2, x = log10 M centred; S is then the slope at the mean mass)')
    say('=' * 100)
    for label, g in sets:
        lM, lP, lT = logs(g)
        x = lM - lM.mean()
        X = np.column_stack([np.ones_like(x), x, x ** 2])
        parts = []
        for name, y in (('log P', lP), ('log T', lT), ('log(T*P/M)', lT + lP - lM)):
            b, se, df, _ = ols(y, X)
            parts.append(f"{name}: q {fmt(b[2], se[2])} (p={p_two(b[2] / se[2], df):.2f}), slope at mean {b[1]:+.4f}")
        say(f"  {label:27s} " + ';  '.join(parts))


# ----------------------------------------------------------------------------
# 15. internal consistency of the Escala file
# ----------------------------------------------------------------------------

def _num(s):
    try:
        return float(str(s).strip())
    except ValueError:
        return np.nan


def section15():
    say('\n' + '=' * 100)
    say('15. INTERNAL CONSISTENCY OF THE Escala FILE  (column PTls against P * T * 365)')
    say('=' * 100)
    say('  The file carries the product P * T (kJ) as a separate column. Rows where that column differs')
    say('  from P * T * 365 by more than 5% flag a possible transcription error in P, T or the product.')
    df, mam, mam_nh, birds = load_escala()
    out = {}
    for label, g in (('Escala mammals excl. human', mam_nh), ('Escala birds', birds)):
        ptl = g['PTls[kJ]'].map(_num)
        ratio = ptl / (g['P'] * g['T'] * 365.0)
        bad = (ratio - 1.0).abs() > 0.05
        say(f"  {label}: {int(bad.sum())} of {len(g)} rows inconsistent")
        for _, r in g[bad].assign(ratio=ratio[bad]).iterrows():
            say(f"    {r['Species']:26s} M {r['M']:.4g} kg  P {r['P']:.5g} kJ/day  T {r['T']:.4g} yr  "
                f"PTls/(P*T*365) {r['ratio']:.3f}")
        e_all = exponents(g)
        e_ok = exponents(g[~bad])
        record(label, 'consistent rows only', 'delta', e_ok['S'], e_ok['se_S'], e_ok['n'])
        say(f"    S all rows {fmt(e_all['S'], e_all['se_S'])} (n={e_all['n']});  "
            f"consistent rows only {fmt(e_ok['S'], e_ok['se_S'])} (n={e_ok['n']})")
        g2 = g[~bad].assign(Order=g[~bad]['Class'].str.split('_', n=1).str[1])
        r2 = fe_slope(g2, 'Order')
        say(f"    within orders, consistent rows only: S_w {fmt(r2['S'][0], r2['S'][1])}")
        record(label, 'within order, consistent rows only', 'delta', r2['S'][0], r2['S'][1], len(g2))
        out[label] = (e_all, e_ok)
    return out


def main():
    full, base, n_low = load_anage()
    section1(full, base, n_low)
    mam = base[base['Class'] == 'Mammalia']
    mam_nb = mam[mam['Order'] != 'Chiroptera']
    aves = base[base['Class'] == 'Aves']
    sets = [('Mammalia', mam), ('Mammalia excl. Chiroptera', mam_nb), ('Aves', aves),
            ('Reptilia', base[base['Class'] == 'Reptilia']), ('Amphibia', base[base['Class'] == 'Amphibia'])]
    cls = section2(sets)
    orders = section3(mam, aves)
    section4(sets[:3])
    section5(orders)
    section6(cls)
    section7(sets[:3], base)
    section8(sets[:3])
    section9(sets[:3])
    section10(base)
    _, esc_mam, esc_birds = section11(cls)
    section12(base, esc_mam, esc_birds)
    section13(base, esc_mam, esc_birds)
    section14(sets[:3] + [('Escala mammals excl. human', esc_mam), ('Escala birds', esc_birds)])
    section15()
    with open(OUT, 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(_lines) + '\n')
    pd.DataFrame(_results).to_csv(RESULTS_CSV, index=False, float_format='%.6g')
    print(f"\nwritten: {OUT}\n         {RESULTS_CSV}")


if __name__ == '__main__':
    sys.exit(main())
