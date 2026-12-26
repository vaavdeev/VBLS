"""
=================================================================
  Paper 3 — provenance of the compiled mammal lifespans
  Author:     Vasiliy Avdeev (independent researcher)
=================================================================

  Copyright (c) 2026 Vasiliy Avdeev. Licensed under the MIT License -- see
  LICENSE in this folder.
  SPDX-License-Identifier: MIT
=================================================================
The second compilation of the paper (Atanasov 2012, as tabulated by Escala 2022) takes its mammal values from Atanasov (2007)
and from the longevity records of Carey and Judge (2000) without naming the source of each value. This script compares every
compiled mammal lifespan with all records of the species in Table 1 of Carey and Judge (2000), online edition
(https://www.demogr.mpg.de/longevityrecords/0203.htm), and repeats the paired lifespan test of paper3_checks.py within the
resulting classes.

Records: paper3_carey_judge_mammals.csv next to this script (species, wild and captive records, as printed). If the file is
missing, the script builds it from a saved copy of the table page given as the first argument, or downloads the page. If the
download fails, save the page in a browser and give the path of the file as the first argument.
Names of the compilation contain typing errors; binomials are matched exactly where possible and otherwise by string similarity
(difflib, cutoff 0.86); the fuzzy matches are printed. A compiled value equals a record when it lies within 0.05 yr or 2%.
Run:  python paper3_provenance.py [saved_0203.htm]
Out:  paper3_provenance.out.txt (next to this script)
"""
import difflib
import html
import os
import re
import sys
import urllib.request

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import paper3_checks as pc  # noqa: E402

URL = 'https://www.demogr.mpg.de/longevityrecords/0203.htm'
RECORDS = os.path.join(HERE, 'paper3_carey_judge_mammals.csv')
OUT = os.path.join(HERE, 'paper3_provenance.out.txt')
CUTOFF, TOL_YR, TOL_REL = 0.86, 0.05, 0.02
_lines = []


def say(s=''):
    print(s)
    _lines.append(s)


def num(s):
    m = re.match(r'^\s*([0-9]+(?:\.[0-9]+)?)', s)
    return float(m.group(1)) if m else np.nan


def build_records(src):
    if src and os.path.exists(src):
        page = open(src, encoding='latin-1').read()
    else:
        try:
            page = urllib.request.urlopen(URL, timeout=60).read().decode('latin-1')
        except OSError as err:
            sys.exit('The table page could not be downloaded (%s).\nSave %s in a browser and run:\n'
                     '  python paper3_provenance.py saved_0203.htm' % (err, URL))
    rows = []
    for r in re.findall(r'<tr.*?</tr>', page, re.S | re.I):
        cells = [html.unescape(re.sub(r'<[^>]+>', '', c)).replace('\xa0', ' ').strip()
                 for c in re.findall(r'<td.*?</td>', r, re.S | re.I)]
        if len(cells) >= 6 and cells[1]:
            rows.append({'species': cells[1], 'wild_yr': num(cells[3]), 'captive_yr': num(cells[4])})
    pd.DataFrame(rows).to_csv(RECORDS, index=False)


def main():
    if not os.path.exists(RECORDS):
        build_records(sys.argv[1] if len(sys.argv) > 1 else None)
    cj = pd.read_csv(RECORDS)
    cj['key'] = cj['species'].astype(str).str.lower().str.replace(r'[^a-z]', '', regex=True)
    keys = sorted(cj['key'].unique())
    say('Carey and Judge (2000), Table 1: %d records, %d species' % (len(cj), len(keys)))
    say('matching: binomials exactly, otherwise by string similarity (difflib, cutoff %.2f); a compiled value equals a record '
        'when it lies within %.2f yr or %.0f%% of it' % (CUTOFF, TOL_YR, 100 * TOL_REL))

    _, mam, mam_nh, birds = pc.load_escala()
    e = mam_nh.copy()
    e['key'] = e['Species'].astype(str).str.lower().str.replace(r'[^a-z]', '', regex=True)
    e = e.groupby('key', as_index=False).agg(T=('T', lambda s: 10 ** np.mean(np.log10(s))), M=('M', 'mean'))
    say('compiled mammals without the human: %d' % len(e))

    def best(k):
        if k in keys:
            return k, 1.0
        m = difflib.get_close_matches(k, keys, n=1, cutoff=CUTOFF)
        return (m[0], difflib.SequenceMatcher(None, k, m[0]).ratio()) if m else (None, 0.0)

    e[['cj_key', 'sim']] = e['key'].apply(lambda k: pd.Series(best(k)))
    for _, r in e[(e['sim'] < 1.0) & e['cj_key'].notna()].iterrows():
        say('  fuzzy match: %-28s -> %-30s %.3f' % (r['key'], r['cj_key'], r['sim']))

    def cls(r):
        if not isinstance(r['cj_key'], str):
            return 'not in the records', np.nan
        g = cj[cj['key'] == r['cj_key']]
        vals = sorted({v for v in list(g['wild_yr']) + list(g['captive_yr']) if not pd.isna(v)})
        if not vals:
            return 'not in the records', np.nan
        mx, tol = max(vals), max(TOL_YR, TOL_REL * r['T'])
        if abs(mx - r['T']) <= tol:
            return 'equals the maximum record', mx
        if any(abs(v - r['T']) <= tol for v in vals):
            return 'equals another record', mx
        if r['T'] < min(vals) - tol:
            return 'below every record', mx
        if r['T'] > mx + tol:
            return 'above every record', mx
        return 'between records', mx

    e[['cls', 'cj_max']] = e.apply(lambda r: pd.Series(cls(r)), axis=1)
    say('\ncompiled values by class (n, median body mass kg, median ratio maximum record / compiled):')
    for c in ('equals the maximum record', 'equals another record', 'between records', 'below every record',
              'above every record', 'not in the records'):
        g = e[e['cls'] == c]
        rr = (g['cj_max'] / g['T']).dropna()
        say('  %-27s %3d  %9.3f  %s' % (c, len(g), g['M'].median() if len(g) else np.nan,
                                        ('%.2f' % rr.median()) if len(rr) else '-'))
    b = e[e['cls'] == 'below every record']
    say('below every record: corr(log10(maximum record / compiled), log10 M) = %+.3f (n=%d)' % (
        np.corrcoef(np.log10(b['cj_max'] / b['T']), np.log10(b['M']))[0, 1], len(b)))

    full, base, _ = pc.load_anage()
    _, j = pc.shared_species(base, mam_nh, 'Mammalia')
    j = j.merge(e[['key', 'cls']], on='key', how='left')
    say('\nspecies shared with AnAge (without bats): %d' % len(j))

    def paired(g, label):
        lM = np.log10(g['M_an'].values)
        dT = np.log10(g['T_an'].values) - np.log10(g['T_es'].values)
        bb, se, df, _, _ = pc.slope(lM, dT)
        say('  %-58s n=%2d  slope of log(T_AnAge/T_compiled) on log10 M %+.4f +- %.4f (p=%.1e)' % (
            label, len(g), bb, se, pc.p_two(bb / se, df)))
    paired(j, 'all shared species')
    paired(j[j['cls'] == 'below every record'], 'compiled value below every record')
    paired(j[~j['cls'].isin(['equals the maximum record', 'equals another record', 'between records', 'above every record'])],
           'without species whose compiled value equals or exceeds a record')
    with open(OUT, 'w', encoding='utf-8') as f:
        f.write('\n'.join(_lines) + '\n')


if __name__ == '__main__':
    main()
