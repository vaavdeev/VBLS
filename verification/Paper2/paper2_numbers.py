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
VBLS — Paper 2 (the living start): numbers and figures.

Integrates the exact vector field of the canonical system (Appendix A.1 of the
monograph; equations (1)-(5) of the paper): the restoration term carries
max(0, 1 - Sigma), g(E) is clipped to [0, 1], and the state is not projected
onto [0, 1]. Memory is the permanent trace, eta = eta0 * exp(-alpha * H) with
dH/dt = Sigma. All environments are stationary (Phi_in and Phi_cap constant).
For every configuration the constant E0 of g equals the initial potential.

Outputs (printed and written to paper2_numbers.out.txt):
  1. exact quantities of the illustrative parameter set, in rational arithmetic:
     Sigma_crit, R_bal(0), R_bal(Sigma0), F(E*), F(E0), sigma0 F(E0), sigma0 F(E*);
  2. the resource thresholds of Proposition 2 for eta_crit = 1/2 and
     delta_eta / kappa_eta = Phi_in / 24 (Phi_mem, Phi_attr, Phi_life_min, Phi_res);
  3. Example 1: an undamaged stationary start that never ages (Phi_cap = 0.003)
     and one with a damage-free window followed by ageing (Phi_cap = 0.0025);
  4. Table 2 of the paper: violated conditions in a stationary
     environment, with the bounds of Propositions 1(ii) and 3;
  5. the separation tau* of Proposition 1(i) next to the reserve boundary;
  6. Proposition 5(c): a configuration that stays in the living set for ever
     but is not a living start (Barrier III violated);
  7. for the Supplementary Material: the characteristic times of the barriers,
     the applicability criterion N_memory^crit and the range of the provisioning law;
  8. the Discussion: inflows at which an undamaged configuration is a living start but its
     reserve later reaches the threshold, and those at which it does so without any damage.
Figures: paper2_fig1.png (structure of the set of living starts) and
paper2_fig2.png (trajectories), written next to this script.
"""

import math
import os
from decimal import Decimal, getcontext
from fractions import Fraction as Fr

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.spines.top'] = False
plt.rcParams['axes.spines.right'] = False

HERE = os.path.dirname(os.path.abspath(__file__))
getcontext().prec = 40

# ---------------------------------------------------------------------------
# Illustrative parameter set (Table 1 of Paper 1; monograph Section 17.1),
# exact rationals and floats; time in model units
# ---------------------------------------------------------------------------
PQ = dict(mu=Fr(3, 2), lam=Fr(3, 10), sigma0=Fr(81, 5000), alpha=Fr(3, 100), nu0=Fr(3, 500),
          nu=Fr(3, 50), rho=Fr(1, 500), R_star=Fr(3, 20), E_star=Fr(1, 25), E0=Fr(1, 10))
P = {k: float(v) for k, v in PQ.items()}
ETA0 = Fr(24, 25)          # initial efficiency of the examples
ETA_CRIT = Fr(1, 2)        # critical level of Barrier III in the examples
RTOL, ATOL = 1e-10, 1e-13  # integrator tolerances (LSODA)

OUT = []


def say(s=''):
    print(s)
    OUT.append(s)


def F(E, p):
    return p['mu'] * E * E + p['lam'] * E if E > 0 else 0 * E


def g(E, p):
    return min(1.0, max(0.0, (E - p['E_star']) / (p['E0'] - p['E_star'])))


def R_bal(S, E, p):
    a = p['rho'] * g(E, p) * max(0.0, 1.0 - S)
    return a / (a + p['nu0'] + p['nu'] * S)


def R_bal_q(S, p=PQ):
    """Frozen attractor at g = 1, exact."""
    a = p['rho'] * (1 - S)
    return a / (a + p['nu0'] + p['nu'] * S)


def sigma_crit_q(p=PQ):
    a, b = p['rho'] * (1 - p['R_star']), p['R_star']
    return (a - p['nu0'] * b) / (p['nu'] * b + a)


def rhs(t, y, p, phi_in, phi_cap, eta0):
    E, S, H, R = y
    eta = eta0 * math.exp(-p['alpha'] * H)
    dE = eta * phi_in - F(E, p)
    dS = max(0.0, p['sigma0'] * F(E, p) - R * phi_cap)
    dR = -p['nu0'] * R - p['nu'] * S * R + p['rho'] * g(E, p) * max(0.0, 1.0 - S) * (1.0 - R)
    return [dE, dS, S, dR]


def run(p, E0, S0, R0, eta0, phi_in, phi_cap, T, max_step=1.0, dense=False):
    """Integrate past the thresholds; return the solution and the first crossings
    of E = E*, R = R* and of the kink sigma0 F(E) = R Phi_cap (onset of damage)."""
    def eE(t, y, *a):
        return y[0] - p['E_star']
    eE.direction = -1

    def eR(t, y, *a):
        return y[3] - p['R_star']
    eR.direction = -1

    def eK(t, y, *a):
        return p['sigma0'] * F(y[0], p) - y[3] * phi_cap
    eK.direction = 1

    sol = solve_ivp(rhs, [0.0, T], [E0, S0, 0.0, R0], args=(p, phi_in, phi_cap, eta0), method='LSODA',
                    rtol=RTOL, atol=ATOL, max_step=max_step, events=[eE, eR, eK], dense_output=dense)
    first = [ev[0] if len(ev) else math.inf for ev in sol.t_events]
    return sol, first[0], first[1], first[2]


def fmt(x, n=2):
    return ('%.' + str(n) + 'f') % x if math.isfinite(x) else 'none'


def main():
    say('== 1. Illustrative parameter set: exact values (rational arithmetic)')
    sc = sigma_crit_q()
    say('rho (1 - R*) - nu0 R* = %s = %.6g' % (PQ['rho'] * (1 - PQ['R_star']) - PQ['nu0'] * PQ['R_star'],
                                           float(PQ['rho'] * (1 - PQ['R_star']) - PQ['nu0'] * PQ['R_star'])))
    say('Sigma_crit = %s = %.5f' % (sc, float(sc)))
    say('R_bal(0) = %s; R_bal(0.01) = %s = %.5f' % (R_bal_q(Fr(0)), R_bal_q(Fr(1, 100)), float(R_bal_q(Fr(1, 100)))))
    FsQ, F0Q = F(PQ['E_star'], PQ), F(PQ['E0'], PQ)
    say('F(E*) = %s = %.6g; F(E0) = %s = %.6g' % (FsQ, float(FsQ), F0Q, float(F0Q)))
    say('sigma0 F(E0) = %s = %.6g; sigma0 F(E*) = %s = %.6g'
        % (PQ['sigma0'] * F0Q, float(PQ['sigma0'] * F0Q), PQ['sigma0'] * FsQ, float(PQ['sigma0'] * FsQ)))
    phi_st_q = F0Q / ETA0
    phi_st = float(phi_st_q)
    say('stationary inflow at eta0 = %s: Phi_in = F(E0)/eta0 = %s = %.6f' % (ETA0, phi_st_q, phi_st))
    thr_q = PQ['sigma0'] * F0Q / R_bal_q(Fr(0))
    say('non-ageing threshold of Example 1: Phi_cap >= sigma0 F(E0)/R_bal(0) = %s = %.6f' % (thr_q, float(thr_q)))

    say('\n== 2. Resource thresholds (Proposition 2), eta_crit = %s, delta/kappa = Phi_in/24' % ETA_CRIT)
    dk = Decimal(phi_st_q.numerator) / Decimal(phi_st_q.denominator) / Decimal(24)
    Fs = Decimal(FsQ.numerator) / Decimal(FsQ.denominator)
    ec = Decimal(ETA_CRIT.numerator) / Decimal(ETA_CRIT.denominator)
    phi_mem = dk * ec / (1 - ec)
    phi_attr = (Fs + (Fs * Fs + 4 * Fs * dk).sqrt()) / 2
    phi_life = max(Fs / ec, phi_mem)
    phi_res = max(phi_mem, phi_attr)
    resid = phi_attr * phi_attr / (phi_attr + dk) - Fs
    say('delta/kappa = %.9f; Phi_mem = %.6f; Phi_attr = %.6f; Phi_life_min = %.6f; Phi_res = %.6f'
        % (dk, phi_mem, phi_attr, phi_life, phi_res))
    say('residual eta0(Phi_attr) Phi_attr - F(E*) = %.1e' % resid)
    say('eta0 at Phi_in = %.6f: %.4f' % (phi_st, float(Decimal(phi_st) / (Decimal(phi_st) + dk))))

    say('\n== 3. Example 1: stationary start, Sigma0 = 0, eta0 = 0.96, R0 = 0.99, Phi_in = %.6f' % phi_st)
    sA, tEA, tRA, tKA = run(P, P['E0'], 0.0, 0.99, float(ETA0), phi_st, 0.003, T=20000.0, max_step=5.0)
    say('(a) Phi_cap = 0.003: t_E = %s, t_R = %s, onset of damage = %s; max Sigma = %.1e; E in [%.6f, %.6f]; R(T) = %.6f'
        % (fmt(tEA), fmt(tRA), fmt(tKA), sA.y[1].max(), sA.y[0].min(), sA.y[0].max(), sA.y[3][-1]))
    rb0 = P['rho'] / (P['rho'] + P['nu0'])
    r_w = P['sigma0'] * F(P['E0'], P) / 0.0025
    t_w = math.log((0.99 - rb0) / (r_w - rb0)) / (P['rho'] + P['nu0'])
    sB, tEB, tRB, tKB = run(P, P['E0'], 0.0, 0.99, float(ETA0), phi_st, 0.0025, T=5000.0, max_step=1.0, dense=True)
    say('(b) Phi_cap = 0.0025: r_w = %.6f; t_w by formula = %.3f; onset of damage by integration = %.3f'
        % (r_w, t_w, tKB))
    tBB = min(tEB, tRB)
    say('    t_B = %.2f via %s (t_B^E on the continuation = %s)' % (tBB, 'R' if tRB <= tEB else 'E', fmt(tEB)))

    say('\n== 4. Violated conditions (Table 2): stationary environment,')
    say('   Sigma0 = 0.01, R0 = 0.99, eta0 = 0.96, Phi_in = %.6f, Phi_cap = 0.003 unless stated' % phi_st)
    rows = []
    base = dict(p=dict(P), E0=P['E0'], S0=0.01, R0=0.99, eta0=float(ETA0), phi_in=phi_st, phi_cap=0.003)
    rows.append(('all four conditions hold', '-', dict(base)))
    rows.append(('Barrier II violated', 'Phi_cap = 0.0005', dict(base, phi_cap=0.0005)))
    rows.append(('Barrier I violated', 'rho = 0.0008', dict(base, p=dict(P, rho=0.0008))))
    # weaker provisioning, delta/kappa = 0.15: eta0 = 0.1 / (0.1 + 0.15) = 0.40 < eta_crit
    rows.append(('Barrier III violated', 'eta0 = 0.40, Phi_in = 0.1', dict(base, eta0=0.40, phi_in=0.1)))
    rows.append(('Barriers I and II violated, R0 next to R*', 'rho = 0.0008, R0 = 0.16', dict(base, p=dict(P, rho=0.0008), R0=0.16)))
    # the provisioning constants of the base case (delta/kappa = Phi_in/24 = 1/512) are kept, so that
    # the initial efficiency follows the provisioning law eta0 = Phi_in / (Phi_in + delta/kappa)
    eta_low = 0.01 / (0.01 + float(dk))
    rows.append(('inflow condition violated', 'Phi_in = 0.01, eta0 = %.4f' % eta_low,
                 dict(base, phi_in=0.01, eta0=eta_low)))
    results = {}
    for name, change, c in rows:
        s, tE, tR, tK = run(c['p'], c['E0'], c['S0'], c['R0'], c['eta0'], c['phi_in'], c['phi_cap'],
                            T=5000.0, max_step=1.0, dense=True)
        tB = min(tE, tR)
        ch = 'R' if tR <= tE else 'E'
        p = c['p']
        bound = ''
        if p['rho'] * (1 - c['S0']) * (1 - p['R_star']) < (p['nu0'] + p['nu'] * c['S0']) * p['R_star']:
            rb = p['rho'] * (1 - c['S0']) / (p['rho'] * (1 - c['S0']) + p['nu0'] + p['nu'] * c['S0'])
            k0 = p['rho'] * (1 - c['S0']) + p['nu0'] + p['nu'] * c['S0']
            bound = 'bound (10) = %.2f' % (math.log((c['R0'] - rb) / (p['R_star'] - rb)) / k0)
        if c['eta0'] * c['phi_in'] < F(p['E_star'], p):
            bound = 'bound = %.2f' % ((c['E0'] - p['E_star']) / (F(p['E_star'], p) - c['eta0'] * c['phi_in']))
        say('%-36s %-26s t_B = %8.2f via %s   %s' % (name, change, tB, ch, bound))
        results[name] = (s, tB, ch)
        if name == 'all four conditions hold':
            tt = np.linspace(0.0, tB, 200001)
            Y = s.sol(tt)
            att = np.array([R_bal(Y[1][i], Y[0][i], p) for i in range(len(tt))]) - p['R_star']
            i0 = int(np.argmax(att <= 0.0)) if np.any(att <= 0.0) else None
            say('   moving attractor reaches R* at t = %s; onset of damage growth at t = %s; Sigma(t_B) = %.4f'
                % (('%.1f' % tt[i0]) if i0 is not None else 'never', fmt(tK, 1), Y[1][-1]))

    say('\n== 5. Separation tau* of Proposition 1(i): Sigma0 = 0.074 < Sigma_crit, eta0 = 0.96, Phi_max = %.6f' % phi_st)
    S0 = 0.074
    sl = solve_ivp(lambda t, y: [-F(y[0], P)], [0.0, 50.0], [P['E0']], method='LSODA', rtol=1e-12, atol=1e-14,
                   dense_output=True)

    def psi(t):
        El = sl.sol(t)[0]
        Su = S0 + P['sigma0'] * (P['E0'] - El + float(ETA0) * phi_st * t)
        return R_bal(Su, El, P) - P['R_star']
    tau = brentq(psi, 1e-9, 50.0, xtol=1e-12) if psi(50.0) < 0 else math.inf
    say('R_bal(Sigma0) - R* = %.6f; tau* = %.5f' % (psi(0.0), tau))

    def psi_at(S0x):
        def f(t):
            El = sl.sol(t)[0]
            Su = S0x + P['sigma0'] * (P['E0'] - El + float(ETA0) * phi_st * t)
            return R_bal(Su, El, P) - P['R_star']
        return f
    f01 = psi_at(0.01)
    tau01 = brentq(f01, 1e-9, 50.0, xtol=1e-12) if f01(50.0) < 0 else math.inf
    say('configuration of Table 1, Sigma0 = 0.01: R_bal(Sigma0) - R* = %.6f; tau* = %.5f '
        '(E_low there = %.5f, g = %.4f)' % (f01(0.0), tau01, sl.sol(tau01)[0], g(sl.sol(tau01)[0], P)))
    crude = Fr(74, 1000) + PQ['sigma0'] * PQ['E0']
    say('without the E_low term the bound at t_A is Sigma0 + sigma0 E0 = %.5f > Sigma_crit; R_bal there = %.5f < R*'
        % (float(crude), float(R_bal_q(crude))))

    say('\n== 6. Proposition 5(c): stationary start, Sigma0 = 0, eta0 = 0.40 (kappa Phi_in/delta = 2/3), Phi_cap = 0.003')
    phi_c = float(F0Q / Fr(2, 5))
    sC, tEC, tRC, tKC = run(P, P['E0'], 0.0, 0.99, 0.40, phi_c, 0.003, T=20000.0, max_step=5.0)
    say('Phi_in = %.4f; t_E = %s, t_R = %s, onset of damage = %s; max Sigma = %.1e; E(T) = %.6f; R(T) = %.6f'
        % (phi_c, fmt(tEC), fmt(tRC), fmt(tKC), sC.y[1].max(), sC.y[0][-1], sC.y[3][-1]))
    say('Barrier III: eta0 = 0.40 < eta_crit = 0.5 (violated); inflow: eta0 Phi_in = %.4f > F(E*) = %.4f'
        % (0.40 * phi_c, F(P['E_star'], P)))

    say('\n== 7. Supplementary Material: characteristic times and the applicability criterion (values of Table 1)')
    tau_cyc = 1.0 / (P['rho'] * (1 - 0.01))
    tau_rep = 1.0 / (0.99 * 0.003)
    tau_mem = math.sqrt(2.0 / (P['alpha'] * P['sigma0'] * F(P['E_star'], P)))
    n_crit = math.sqrt(P['alpha'] / (2.0 * P['sigma0'] * F(P['E_star'], P)))
    say('tau_R^cyc = 1/[rho (1 - Sigma0)] = %.2f; tau_repair = 1/(R0 Phi_cap) = %.2f; '
        'tau_memory = sqrt(2/(alpha sigma0 F(E*))) = %.2f' % (tau_cyc, tau_rep, tau_mem))
    say('N_memory^crit = sqrt(alpha/(2 sigma0 F(E*))) = %.3f' % n_crit)
    x_lo, x_hi = Fr(1, 9), Fr(9)
    say('provisioning: eta0 = x/(1+x) is %s at x = %s and %s at x = %s (ratio of x: %s)'
        % (x_lo / (1 + x_lo), x_lo, x_hi / (1 + x_hi), x_hi, x_hi / x_lo))

    say('\n== 8. Discussion: the inflow condition against the persistence of the reserve (Sigma0 = 0, R0 = 0.99, Phi_cap = 0.003)')

    def inflow_for(w):
        """Inflow at which eta0(Phi) Phi = w under the provisioning law (14)."""
        return (w + math.sqrt(w * w + 4.0 * w * float(dk))) / 2.0
    g_a = P['nu0'] * P['R_star'] / (P['rho'] * (1.0 - P['R_star']))
    E_a = P['E_star'] + g_a * (P['E0'] - P['E_star'])
    phi_lo, phi_hi = inflow_for(F(P['E_star'], P)), inflow_for(F(E_a, P))
    phi_nd = inflow_for(P['R_star'] * 0.003 / P['sigma0'])
    say('all four conditions hold above Phi_in = %.6f; the equilibrium of the potential keeps R_bal(0, E) above R* '
        'only above Phi_in = %.6f (g = %.4f, E = %.5f there)' % (phi_lo, phi_hi, g_a, E_a))
    say('production at the equilibrium of the potential stays below the export at R* up to Phi_in = %.6f' % phi_nd)
    for x in (0.02, 0.0296, 0.0297, 0.031, 0.04):
        e0x = x / (x + float(dk))
        s8, tE8, tR8, tK8 = run(P, P['E0'], 0.0, 0.99, e0x, x, 0.003, T=2000.0)
        t8 = min(tE8, tR8)
        S8 = float(np.interp(t8, s8.t, s8.y[1])) if math.isfinite(t8) else s8.y[1].max()
        say('Phi_in = %.4f: eta0 = %.4f; t_E = %s, t_R = %s, onset of damage = %s; Sigma at the exit = %.1e'
            % (x, e0x, fmt(tE8), fmt(tR8), fmt(tK8) if tK8 < t8 else 'none before the exit', S8))

    # ------------------------------------------------------------------ figures
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.0))
    # (a) reserve boundary in the (Sigma0, rho/nu0) plane, nu/nu0 = 10, R* = 0.15
    s = np.linspace(0.0, 0.3, 400)
    nr = P['nu'] / P['nu0']
    curve = (1 + nr * s) * P['R_star'] / ((1 - s) * (1 - P['R_star']))
    ax[0].fill_between(s, curve, 1.2, color='0.88')
    ax[0].plot(s, curve, 'k-', lw=1.5)
    ax[0].plot([0.01], [P['rho'] / P['nu0']], 'ko', ms=5)
    ax[0].plot([0.0, float(sc)], [P['rho'] / P['nu0']] * 2, 'k:', lw=1)
    ax[0].plot([float(sc)] * 2, [0.0, P['rho'] / P['nu0']], 'k:', lw=1)
    ax[0].text(0.012, 0.36, r'$\Sigma_0=0.01$', fontsize=9)
    ax[0].text(float(sc) + 0.006, 0.05, r'$\Sigma_{crit}$', fontsize=10)
    ax[0].text(0.15, 1.02, 'Barrier I holds', fontsize=9)
    ax[0].text(0.17, 0.25, r'$R_{bal}(\Sigma_0)<R^*$', fontsize=9)
    ax[0].set_xlim(0, 0.3)
    ax[0].set_ylim(0, 1.2)
    ax[0].set_xlabel(r'$\Sigma_0$')
    ax[0].set_ylabel(r'$\rho/\nu_0$')
    ax[0].set_title(r'(a) reserve boundary $\mathcal{M}_{min}$', fontsize=10, loc='left')
    # (b) Barrier II region in the (E0, R0) plane
    R0s = np.linspace(P['R_star'], 1.0, 400)

    def e_max(R0, cap):
        y = R0 * cap / P['sigma0']
        return (-P['lam'] + np.sqrt(P['lam'] ** 2 + 4 * P['mu'] * y)) / (2 * P['mu'])
    em = e_max(R0s, 0.003)
    ax[1].fill_betweenx(R0s, P['E_star'], em, color='0.88')
    ax[1].plot(em, R0s, 'k-', lw=1.5, label=r'$\Phi_{cap}=0.003$')
    em2 = e_max(R0s, 0.0005)
    ok2 = em2 > P['E_star']
    ax[1].plot(em2[ok2], R0s[ok2], 'k--', lw=1.2, label=r'$\Phi_{cap}=0.0005$')
    ax[1].axvline(P['E_star'], color='k', ls=':', lw=1)
    ax[1].plot([P['E0']], [0.99], 'ko', ms=5)
    ax[1].text(P['E_star'] + 0.004, 0.2, r'$E^*$', fontsize=10)
    ax[1].set_xlim(0.0, 0.3)
    ax[1].set_ylim(P['R_star'], 1.02)
    ax[1].set_xlabel(r'$E_0$')
    ax[1].set_ylabel(r'$R_0$')
    ax[1].legend(frameon=False, fontsize=9, loc='lower right')
    ax[1].set_title('(b) Barrier II', fontsize=10, loc='left')
    # (c) resource conditions along Phi_in
    ph = np.linspace(1e-6, 0.06, 600)
    dkf = float(dk)
    h = ph * ph / (ph + dkf)
    ax[2].plot(ph, h, 'k-', lw=1.5, label=r'$\eta_0(\Phi_{in})\,\Phi_{in}$')
    ax[2].axhline(float(Fs), color='k', ls=':', lw=1)
    ax[2].text(0.0405, float(Fs) + 0.0012, r'$F(E^*)$', fontsize=10)
    for x, lab, ls in ((float(phi_mem), r'$\Phi_{mem}$', '-.'), (float(phi_attr), r'$\Phi_{attr}$', '--'),
                       (float(phi_life), r'$\Phi_{life}^{min}$', ':')):
        ax[2].axvline(x, color='0.35', ls=ls, lw=1)
        ax[2].text(x + 0.0006, 0.044, lab, fontsize=9, rotation=90, va='top')
    ax[2].plot([phi_st], [phi_st * phi_st / (phi_st + dkf)], 'ko', ms=5)
    ax[2].set_xlim(0, 0.06)
    ax[2].set_ylim(0, 0.06)
    ax[2].set_xlabel(r'$\Phi_{in}$')
    ax[2].legend(frameon=False, fontsize=9, loc='lower right')
    ax[2].set_title('(c) Barrier III and inflow condition', fontsize=10, loc='left')
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, 'paper2_fig1.png'), dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.0))
    for k, (name, title) in enumerate((('all four conditions hold', '(a) above the reserve boundary'),
                                       ('Barrier I violated', '(b) below the reserve boundary'))):
        sol, tB, ch = results[name]
        tt = np.linspace(0.0, tB, 3000)
        Y = sol.sol(tt)
        pp = dict(P, rho=0.0008) if 'violated' in name else P
        att = [R_bal(Y[1][i], Y[0][i], pp) for i in range(len(tt))]
        ax[k].plot(tt, Y[3], 'k-', lw=1.5, label=r'$R(t)$')
        ax[k].plot(tt, att, 'k--', lw=1.2, label=r'$R_{bal}(\Sigma(t),E(t))$')
        ax[k].axhline(P['R_star'], color='k', ls=':', lw=1)
        ax[k].text(0.02 * tB, P['R_star'] + 0.02, r'$R^*$', fontsize=10)
        ax[k].axvline(tB, color='0.5', lw=0.8)
        if 'violated' in name:
            rb = pp['rho'] * 0.99 / (pp['rho'] * 0.99 + pp['nu0'] + pp['nu'] * 0.01)
            k0 = pp['rho'] * 0.99 + pp['nu0'] + pp['nu'] * 0.01
            tb2 = np.linspace(0.0, 420.0, 600)
            ax[k].plot(tb2, rb + (0.99 - rb) * np.exp(-k0 * tb2), 'k:', lw=1.2, label='bound of Prop. 1(ii)')
            ax[k].set_xlim(0, 430)
        else:
            ax[k].set_xlim(0, tB * 1.03)
        ax[k].set_ylim(0, 1.02)
        ax[k].set_xlabel('time (model units)')
        ax[k].legend(frameon=False, fontsize=9, loc='upper right')
        ax[k].set_title(title, fontsize=10, loc='left')
    tt = np.linspace(0.0, 1000.0, 4001)
    Y = sB.sol(tt)
    alive = tt <= tBB
    ax[2].plot(tt[alive], Y[1][alive], 'k-', lw=1.5, label=r'$\Sigma(t)$, $\Phi_{cap}=0.0025$')
    ax[2].plot(tt[~alive], Y[1][~alive], 'k:', lw=1.2)
    ax[2].plot([0, 1000], [0, 0], 'k--', lw=1.2, label=r'$\Sigma(t)$, $\Phi_{cap}=0.003$')
    ax[2].axvline(tKB, color='0.5', lw=0.8)
    ax[2].axvline(tBB, color='0.5', lw=0.8)
    ax[2].text(tKB + 10, 0.075, r'$t_A+t_w$', fontsize=9)
    ax[2].text(tBB + 10, 0.075, r'$t_B$', fontsize=9)
    ax[2].set_xlim(0, 1000)
    ax[2].set_ylim(-0.005, 0.12)
    ax[2].set_xlabel('time (model units)')
    ax[2].legend(frameon=False, fontsize=9, loc='upper left')
    ax[2].set_title(r'(c) undamaged stationary starts', fontsize=10, loc='left')
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, 'paper2_fig2.png'), dpi=200)
    plt.close(fig)
    say('\nFigures written: paper2_fig1.png, paper2_fig2.png')

    with open(os.path.join(HERE, 'paper2_numbers.out.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(OUT) + '\n')


if __name__ == '__main__':
    main()
