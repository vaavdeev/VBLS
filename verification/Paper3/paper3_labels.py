"""
=================================================================
  Paper 3 — label of the metabolic-rate field in the AnAge species entries
  Author:     Vasiliy Avdeev (independent researcher)
=================================================================

  Copyright (c) 2026 Vasiliy Avdeev. Licensed under the MIT License -- see
  LICENSE in this folder.
  SPDX-License-Identifier: MIT
=================================================================
The data file of AnAge Build 15 gives the metabolic rate of a species in one column, "Metabolic rate (W)", without saying
which rate it is. The online species entries label the field. This script reads the entry of every species of the paper's
sample (the 547 species with body mass, maximum longevity and metabolic rate, data quality other than "low"; the sample of
paper3_checks.py) and records the label of the metabolic-rate field ("Basal metabolic rate", "Resting metabolic rate", ...).

The labels are kept in paper3_labels.csv next to this script, with the date of access. Without arguments the script only
summarises that file; with --refresh it downloads the entries again (one request per species, about ten minutes) and rewrites
the file. Entry address: https://genomics.senescence.info/species/entry.php?species=Genus_species
Run:  python paper3_labels.py [--refresh]
Out:  paper3_labels.csv, paper3_labels.out.txt (next to this script)
"""
import collections
import csv
import os
import re
import sys
import time
import urllib.request

sys.stdout.reconfigure(encoding='utf-8')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import paper3_checks as pc  # noqa: E402

CSV = os.path.join(HERE, 'paper3_labels.csv')
OUT = os.path.join(HERE, 'paper3_labels.out.txt')
URL = 'https://genomics.senescence.info/species/entry.php?species='
LABEL = re.compile(r'([A-Za-z ]*metabolic rate)</dt>', re.I)


def fetch(name):
    for _ in range(3):
        try:
            page = urllib.request.urlopen(URL + name, timeout=60).read().decode('utf-8', 'replace')
            m = LABEL.search(page)
            return m.group(1).strip() if m else 'NO FIELD'
        except Exception as e:  # noqa: BLE001
            err = 'ERROR %s' % e
            time.sleep(3)
    return err


def refresh():
    _, base, _ = pc.load_anage()
    stamp = time.strftime('%Y-%m-%d %H:%M')
    rows = [(r['Class'], '%s_%s' % (r['Genus'], r['Species']), fetch('%s_%s' % (r['Genus'], r['Species'])), stamp)
            for _, r in base.iterrows()]
    with open(CSV, 'w', encoding='utf-8', newline='') as f:
        w = csv.writer(f)
        w.writerow(['class', 'species', 'label', 'accessed'])
        w.writerows(rows)


def main():
    if '--refresh' in sys.argv or not os.path.exists(CSV):
        refresh()
    with open(CSV, encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    count = collections.Counter((r['class'], r['label']) for r in rows)
    lines = ['Paper 3 - label of the metabolic-rate field in the AnAge species entries',
             'species: %d; accessed: %s' % (len(rows), ', '.join(sorted({r['accessed'] for r in rows}))), '']
    lines += ['  %-10s %-24s %4d' % (k[0], k[1], count[k]) for k in sorted(count)]
    text = '\n'.join(lines) + '\n'
    print(text, end='')
    with open(OUT, 'w', encoding='utf-8') as f:
        f.write(text)


if __name__ == '__main__':
    main()
