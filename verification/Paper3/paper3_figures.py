"""
=================================================================
  Paper 3 — scaling of longevity and metabolic rate in birds and mammals
  Author:     Vasiliy Avdeev (independent researcher)
=================================================================

  Copyright (c) 2026 Vasiliy Avdeev. Licensed under the MIT License -- see
  LICENSE in this folder.
  SPDX-License-Identifier: MIT
=================================================================
Paper 3 — figures.

Reads the result tables written by paper3_checks.py, paper3_pgls_trees.R,
paper3_upham.R, paper3_tax_pgls.R and paper3_birdtree.R (run those first) and the two data files,
and writes:

  paper3_fig1.png   delta = a + chi - 1 by data set and method (95% intervals)
  paper3_fig2.png   species in both compilations: (a) ratio of maximum recorded
                    to compiled lifespan against body mass; (b) delta for the four
                    combinations of lifespan and metabolic source
  paper3_fig3.png   composition of the slope b_PM of log T on log(P/M):
                    mass-axis slope a/beta, fixed-mass slope b1, weights
  paper3_figS1.png  lifetime energy expenditure per kilogram against body mass,
                    with the pooled and the within-order slopes

and paper3_figures.out.txt with every plotted number.

Run:  python paper3_figures.py
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
import paper3_checks as pc  # noqa: E402  (same folder; functions only, main() is not run)

# colours: validated two-slot categorical palette (blue, orange); text in neutral inks
C_MAM = '#2a78d6'
C_AVES = '#eb6834'
INK = '#0b0b0b'
INK2 = '#52514e'
GRID = '#e3e2de'
SEC_PER_YEAR = 365.25 * 86400.0

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 8.5, 'axes.titlesize': 9, 'axes.labelsize': 8.5,
    'xtick.labelsize': 8, 'ytick.labelsize': 8, 'axes.edgecolor': INK2, 'axes.labelcolor': INK,
    'xtick.color': INK2, 'ytick.color': INK2, 'text.color': INK, 'axes.spines.top': False,
    'axes.spines.right': False, 'axes.linewidth': 0.8, 'savefig.dpi': 300,
})

_out = []


def note(s=''):
    print(s)
    _out.append(s)


def get(df, **kw):
    m = np.ones(len(df), bool)
    for k, v in kw.items():
        m &= (df[k] == v).values
    r = df[m]
    if len(r) != 1:
        raise KeyError(f"{kw}: {len(r)} rows")
    return r.iloc[0]


def load_tables():
    chk = pd.read_csv(os.path.join(HERE, 'paper3_checks_results.csv'))
    trees = pd.read_csv(os.path.join(HERE, 'paper3_pgls_trees_results.csv'))
    tax = pd.read_csv(os.path.join(HERE, 'paper3_tax_pgls_results.csv'))
    upham = pd.read_csv(os.path.join(HERE, 'paper3_upham_results.csv'))
    return chk, trees, tax, upham


# ----------------------------------------------------------------------------
# Figure 1
# ----------------------------------------------------------------------------

def figure1(chk, trees, tax, upham):
    M = 'AnAge Mammalia excl. Chiroptera'
    rows = []  # (group, label, est, se, colour, filled)

    def add(group, label, r, colour, filled=True):
        rows.append((group, label, float(r['estimate']), float(r['se']), colour, filled))

    g = 'Mammals excl. bats: maximum recorded lifespan (AnAge)'
    add(g, 'OLS, all species (n = 318)', get(chk, dataset=M, method='OLS', quantity='delta'), C_MAM)
    add(g, 'Within orders (fixed effects)', get(chk, dataset=M, method='within order', quantity='delta'), C_MAM)
    add(g, 'PGLS, Open Tree of Life (n = 316)',
        get(trees, tree='Open Tree of Life', method='PGLS', quantity='delta'), C_MAM)
    add(g, 'PGLS, dated tree (n = 305)', get(trees, tree='dated', method='PGLS', quantity='delta'), C_MAM)
    add(g, 'PGLS, Upham et al. tree (n = 312)',
        get(upham, set='AnAge, mammals without bats', method='PGLS', quantity='delta'), C_MAM)
    add(g, 'PGLS, taxonomic tree', get(tax, dataset=M, method='taxonomic proxy PGLS, resolution 1',
                                        quantity='delta'), C_MAM)
    add(g, 'Nested random intercepts', get(tax, dataset=M, method='nested random intercepts',
                                           quantity='delta'), C_MAM)
    add(g, 'OLS with data-quality covariates', get(chk, dataset=M, method='covariates', quantity='delta'), C_MAM)
    g = 'Mammals incl. bats (AnAge)'
    add(g, 'OLS, all species (n = 350)', get(chk, dataset='AnAge Mammalia', method='OLS', quantity='delta'), C_MAM)
    add(g, 'Within orders', get(chk, dataset='AnAge Mammalia', method='within order', quantity='delta'), C_MAM)
    g = 'Birds: maximum recorded lifespan (AnAge)'
    A = 'AnAge Aves'
    add(g, 'OLS, all species (n = 167)', get(chk, dataset=A, method='OLS', quantity='delta'), C_AVES)
    add(g, 'Within orders (fixed effects)', get(chk, dataset=A, method='within order', quantity='delta'), C_AVES)
    add(g, 'Within families (fixed effects)', get(chk, dataset=A, method='within family', quantity='delta'), C_AVES)
    bt = pd.read_csv(os.path.join(HERE, 'paper3_birdtree_summary.csv'))
    r = get(bt, subset='all species', quantity='delta')
    rows.append((g, 'PGLS, BirdTree (median of %d trees)' % int(r['trees']), float(r['median']), float(r['pooled_se']),
                 C_AVES, True))
    add(g, 'PGLS, taxonomic tree', get(tax, dataset=A, method='taxonomic proxy PGLS, resolution 1',
                                        quantity='delta'), C_AVES)
    add(g, 'Nested random intercepts', get(tax, dataset=A, method='nested random intercepts',
                                           quantity='delta'), C_AVES)
    add(g, 'OLS with data-quality covariates', get(chk, dataset=A, method='covariates', quantity='delta'), C_AVES)
    g = 'Mammals: compiled lifespan (Escala 2022)'
    E = 'Escala mammals excl. human'
    add(g, 'OLS, all species (n = 94)', get(chk, dataset=E, method='OLS', quantity='delta'), C_MAM, False)
    add(g, 'Within orders', get(chk, dataset=E, method='within order', quantity='delta'), C_MAM, False)
    add(g, 'PGLS, Upham et al. tree (n = 93)',
        get(upham, set='second compilation, mammals', method='PGLS', quantity='delta'), C_MAM, False)
    g = 'Birds: compiled lifespan (Escala 2022)'
    B = 'Escala birds'
    add(g, 'OLS, all records (n = 125)', get(chk, dataset=B, method='OLS', quantity='delta'), C_AVES, False)
    add(g, 'Within orders', get(chk, dataset=B, method='within order', quantity='delta'), C_AVES, False)

    # layout: group header rows plus one row per estimate
    ypos, labels, heads = [], [], []
    y = 0.0
    last = None
    for grp, lab, *_ in rows:
        if grp != last:
            y -= 0.5 if last is not None else 0.0
            heads.append((y, grp))
            y -= 1.0
            last = grp
        ypos.append(y)
        labels.append(lab)
        y -= 1.0
    fig, ax = plt.subplots(figsize=(6.6, 0.205 * (len(rows) + len(heads) + 2)))
    ax.axvline(0.0, color=INK2, lw=0.9, zorder=1)
    for yy, (grp, lab, est, se, col, filled) in zip(ypos, rows):
        lo, hi = est - 1.96 * se, est + 1.96 * se
        ax.plot([lo, hi], [yy, yy], color=col, lw=1.6, solid_capstyle='round', zorder=2)
        ax.plot([est], [yy], marker='o', ms=6.5, color=col, mfc=col if filled else 'white',
                mec=col, mew=1.6, zorder=3)
        note(f"Fig1  {grp:56s} {lab:36s} {est:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    ax.set_yticks(ypos)
    ax.set_yticklabels(labels)
    for yy, grp in heads:
        ax.text(-0.329, yy, grp, ha='left', va='center', fontsize=8.5, fontweight='bold', color=INK,
                bbox=dict(facecolor='white', edgecolor='none', pad=1.0), zorder=5)
    ax.set_xlim(-0.33, 0.12)
    ax.set_ylim(min(ypos) - 0.8, 0.8)
    ax.set_xlabel(r'$\delta = a + \chi - 1$  (slope of $\log_{10}$ lifetime energy per unit mass on $\log_{10} M$)')
    ax.grid(axis='x', color=GRID, lw=0.6)
    ax.tick_params(axis='y', length=0)
    ax.spines['left'].set_visible(False)
    leg = [Line2D([], [], color=C_MAM, marker='o', lw=1.6, ms=6, label='mammals'),
           Line2D([], [], color=C_AVES, marker='o', lw=1.6, ms=6, label='birds'),
           Line2D([], [], color=INK2, marker='o', lw=0, ms=6, label='AnAge (filled)'),
           Line2D([], [], color=INK2, marker='o', mfc='white', lw=0, ms=6, label='Escala 2022 (open)')]
    ax.legend(handles=leg, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=4, frameon=False, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, 'paper3_fig1.png'))
    plt.close(fig)


# ----------------------------------------------------------------------------
# Figure 2
# ----------------------------------------------------------------------------

def figure2(chk):
    full, base, n_low = pc.load_anage()
    _, _, esc_mam, esc_birds = pc.load_escala()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.8, 3.0), gridspec_kw=dict(width_ratios=[1.25, 1]))
    for cl, esc, col, lab in (('Mammalia', esc_mam, C_MAM, 'mammals'), ('Aves', esc_birds, C_AVES, 'birds')):
        _, j = pc.shared_species(base, esc, cl)
        x = np.log10(j['M_an'].values)
        r = np.log10(j['T_an'].values) - np.log10(j['T_es'].values)
        b, se, _, c0, _ = pc.slope(x, r)
        rec = get(chk, dataset='shared ' + lab, method='log T ratio on log M', quantity='slope')
        assert np.isclose(rec['estimate'], b, rtol=1e-5, atol=1e-7)  # table keeps 6 significant digits
        a1.scatter(x, r, s=16, color=col, edgecolor='white', linewidth=0.6, zorder=3,
                   label=f"{lab} (n = {len(j)})")
        xx = np.linspace(x.min(), x.max(), 50)
        a1.plot(xx, c0 + b * xx, color=col, lw=1.8, zorder=2)
        note(f"Fig2a {lab}: n={len(j)} slope {b:+.4f} +- {se:.4f}; mean ratio {r.mean():+.3f}")
    a1.axhline(0.0, color=INK2, lw=0.8, zorder=1)
    a1.set_xlabel(r'$\log_{10}$ body mass (g)')
    a1.set_ylabel(r'$\log_{10}(T_{\max}^{\mathrm{AnAge}}\,/\,T^{\mathrm{Escala}})$')
    a1.grid(color=GRID, lw=0.6)
    a1.legend(frameon=False, fontsize=7.5, loc='upper right')
    a1.set_title('(a) maximum recorded / compiled lifespan', loc='left')

    combos = (('T AnAge, P AnAge, M AnAge', 'T AnAge, P AnAge'),
              ('T AnAge, P Escala, M Escala', 'T AnAge, P Escala'),
              ('T Escala, P Escala, M Escala', 'T Escala, P Escala'),
              ('T Escala, P AnAge, M AnAge', 'T Escala, P AnAge'))
    y = 0
    yt, yl, heads = [], [], []
    for lab, col in (('mammals', C_MAM), ('birds', C_AVES)):
        heads.append((y, lab))
        y -= 1
        for key, text in combos:
            rr = get(chk, dataset='shared ' + lab, method=key, quantity='delta')
            est, se = float(rr['estimate']), float(rr['se'])
            filled = key.startswith('T AnAge')
            a2.plot([est - 1.96 * se, est + 1.96 * se], [y, y], color=col, lw=1.6, solid_capstyle='round')
            a2.plot([est], [y], marker='o', ms=6, color=col, mfc=col if filled else 'white', mec=col, mew=1.5)
            note(f"Fig2b {lab:8s} {text:22s} {est:+.4f} +- {se:.4f}")
            yt.append(y)
            yl.append(text)
            y -= 1
        y -= 0.4
    for yy, lab in heads:
        a2.text(-0.268, yy, lab, ha='left', va='center', fontweight='bold', fontsize=8,
                bbox=dict(facecolor='white', edgecolor='none', pad=1.0), zorder=5)
    a2.axvline(0.0, color=INK2, lw=0.9)
    a2.set_xlim(-0.27, 0.11)
    a2.set_ylim(min(yt) - 0.7, 0.7)
    a2.set_yticks(yt)
    a2.set_yticklabels(yl, fontsize=7.5)
    a2.tick_params(axis='y', length=0)
    a2.spines['left'].set_visible(False)
    a2.grid(axis='x', color=GRID, lw=0.6)
    a2.set_xlabel(r'$\delta = a + \chi - 1$')
    a2.set_title(r'(b) $\delta$ by source of $T$ and $P$', loc='left')
    fig.tight_layout(w_pad=1.2)
    fig.savefig(os.path.join(HERE, 'paper3_fig2.png'))
    plt.close(fig)


# ----------------------------------------------------------------------------
# Figure 3
# ----------------------------------------------------------------------------

def figure3(chk):
    sets = (('AnAge Mammalia excl. Chiroptera', 'Mammals excl. bats, AnAge', C_MAM, True),
            ('AnAge Aves', 'Birds, AnAge', C_AVES, True),
            ('Escala mammals excl. human', 'Mammals, Escala 2022', C_MAM, False),
            ('Escala birds', 'Birds, Escala 2022', C_AVES, False))
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    ax.axvline(-1.0, color=INK2, lw=0.9, ls='-', zorder=1)
    ax.text(-1.0, 0.62, '  value of the strict\n  rate-of-living form', fontsize=7, color=INK2, va='bottom')
    ax.axvline(0.0, color=GRID, lw=0.8, zorder=1)
    yt, yl = [], []
    for k, (ds, lab, col, filled) in enumerate(sets):
        y = -k
        g = lambda q: float(get(chk, dataset=ds, method='two predictors (OLS)', quantity=q)['estimate'])
        w, along, b1, bpm = g('w'), g('a/beta'), g('b1'), g('b_PM')
        ax.plot([along, b1], [y, y], color=col, lw=1.2, alpha=0.6, zorder=2)
        ax.plot([along], [y], marker='o', ms=8, color=col, mfc=col, mec='white', mew=1.2, zorder=3)
        ax.plot([b1], [y], marker='o', ms=8, color=col, mfc='white', mec=col, mew=1.6, zorder=3)
        ax.plot([bpm], [y], marker='D', ms=6, color=INK, zorder=4)
        ax.text(along, y + 0.22, f"w = {w:.2f}", ha='center', va='bottom', fontsize=7, color=INK2)
        ax.text(b1, y + 0.22, f"1 − w = {1 - w:.2f}", ha='center', va='bottom', fontsize=7, color=INK2)
        note(f"Fig3  {lab:26s} a/beta {along:+.3f} (w {w:.3f})  b1 {b1:+.3f} (1-w {1 - w:.3f})  b_PM {bpm:+.4f}")
        yt.append(y)
        yl.append(lab)
    ax.set_yticks(yt)
    ax.set_yticklabels(yl)
    ax.set_ylim(-len(sets) + 0.4, 1.05)
    ax.set_xlim(-1.35, 0.35)
    ax.tick_params(axis='y', length=0)
    ax.spines['left'].set_visible(False)
    ax.grid(axis='x', color=GRID, lw=0.6)
    ax.set_xlabel('slope')
    leg = [Line2D([], [], color=INK2, marker='o', lw=0, ms=7, label=r'$a/\beta$: along the mass axis'),
           Line2D([], [], color=INK2, marker='o', mfc='white', lw=0, ms=7, label=r'$b_1$: at fixed mass'),
           Line2D([], [], color=INK, marker='D', lw=0, ms=5.5, label=r'$b_{PM}$: slope on $P/M$')]
    ax.legend(handles=leg, loc='upper center', bbox_to_anchor=(0.45, -0.22), ncol=3, frameon=False, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, 'paper3_fig3.png'))
    plt.close(fig)


# ----------------------------------------------------------------------------
# Figure S1
# ----------------------------------------------------------------------------

def figureS1(chk):
    full, base, n_low = pc.load_anage()
    mam = base[base['Class'] == 'Mammalia']
    aves = base[base['Class'] == 'Aves']
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.9), sharey=True)
    panels = ((axes[0], mam, C_MAM, 'Mammalia', '(a) mammals (open: bats)', mam['Order'] == 'Chiroptera',
               'upper right'),
              (axes[1], aves, C_AVES, 'Aves', '(b) birds (open: Passeriformes)', aves['Order'] == 'Passeriformes',
               'lower left'))
    for ax, g, col, cl, title, openmask, legloc in panels:
        lM = np.log10(g['M'].values)
        EL = g['T'].values * SEC_PER_YEAR * g['P'].values / (g['M'].values / 1000.0) / 1e6  # MJ per kg
        lE = np.log10(EL)
        om = openmask.values
        ax.scatter(lM[~om], lE[~om], s=11, color=col, edgecolor='white', linewidth=0.4, zorder=3)
        ax.scatter(lM[om], lE[om], s=11, facecolor='white', edgecolor=col, linewidth=0.8, zorder=3)
        b, se, _, c0, _ = pc.slope(lM, lE)
        fe = pc.fe_slope(g, 'Order')['S'][0]
        xx = np.linspace(lM.min(), lM.max(), 50)
        ax.plot(xx, c0 + b * xx, color=INK, lw=1.6, zorder=4,
                label=f"all species: slope {b:+.3f}".replace('-', '−'))
        xm, ym = lM.mean(), lE.mean()
        ax.plot(xx, ym + fe * (xx - xm), color=INK2, lw=1.4, ls='--', zorder=4,
                label=f"within orders: slope {fe:+.3f}".replace('-', '−'))
        rec = get(chk, dataset='AnAge ' + cl, method='OLS', quantity='delta')
        assert np.isclose(rec['estimate'], b, rtol=1e-5, atol=1e-7)  # same slope, two routes
        note(f"FigS1 {cl}: n={len(g)} pooled slope {b:+.4f}, within-order slope {fe:+.4f}; "
             f"median lifetime energy {np.median(EL):.0f} MJ/kg")
        ax.set_title(title, loc='left')
        ax.set_xlabel(r'$\log_{10}$ body mass (g)')
        ax.grid(color=GRID, lw=0.6)
        ax.legend(frameon=False, fontsize=7.2, loc=legloc)
    axes[0].set_ylabel(r'$\log_{10}$ lifetime energy per mass (MJ kg$^{-1}$)')
    fig.tight_layout(w_pad=1.0)
    fig.savefig(os.path.join(HERE, 'paper3_figS1.png'))
    plt.close(fig)


def main():
    chk, trees, tax, upham = load_tables()
    figure1(chk, trees, tax, upham)
    figure2(chk)
    figure3(chk)
    figureS1(chk)
    with open(os.path.join(HERE, 'paper3_figures.out.txt'), 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(_out) + '\n')


if __name__ == '__main__':
    sys.exit(main())
