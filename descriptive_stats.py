# -*- coding: utf-8 -*-
"""
Descriptive statistics for the PritomBangla release.

"""

import sys
import os
import itertools
import pandas as pd

PATH = sys.argv[1] if len(sys.argv) > 1 else 'PritomBangla_v2.csv'
OUT = sys.argv[2] if len(sys.argv) > 2 else 'tables'
os.makedirs(OUT, exist_ok=True)

REGIONS = ['Barishal', 'Sylhet', 'Chattogram', 'Mymensingh', 'Noakhali']
TAGS = ['বিশেষ্য', 'সর্বনাম', 'ক্রিয়া', 'বিশেষণ', 'অব্যয়']
ENGLISH = {'বিশেষ্য': 'Noun', 'সর্বনাম': 'Pronoun', 'ক্রিয়া': 'Verb',
           'বিশেষণ': 'Adjective', 'অব্যয়': 'Indeclinable'}

df = pd.read_csv(PATH, dtype=str, keep_default_na=False)
n = len(df)
base = df['General']

print('%d entries, %d unique headwords\n' % (n, df['General'].nunique()))


def dump(frame, name, index=False):
    frame.to_csv(os.path.join(OUT, name), index=index)
    print(frame.to_markdown(index=index))
    print()


# ---------------------------------------------------------------------------
# 1. how much each region actually departs from standard Bangla
# ---------------------------------------------------------------------------
print('=' * 62)
print('Per-region coverage')
print('=' * 62)

rows = []
for r in REGIONS:
    differs = (df[r] != base)
    rows.append({
        'Region': r,
        'Distinct forms (n)': int(differs.sum()),
        'Identical to standard (n)': int((~differs).sum()),
        'Divergence rate (%)': round(100 * differs.mean(), 1),
        'Unique surface forms (n)': int(df[r].nunique()),
    })
coverage = pd.DataFrame(rows)
dump(coverage, 'coverage_by_region.csv')

# how many entries vary in every region, and how many in none
differs_all = pd.concat([(df[r] != base) for r in REGIONS], axis=1)
pairs = n * len(REGIONS)
distinct_pairs = int(differs_all.values.sum())
print('form-headword pairs         : %d' % pairs)
print('pairs that differ           : %d (%.1f %%)' % (distinct_pairs, 100 * distinct_pairs / pairs))
print('entries identical everywhere: %d' % int((~differs_all).all(axis=1).sum()))
print('entries differing everywhere: %d' % int(differs_all.all(axis=1).sum()))
print()

# ---------------------------------------------------------------------------
# 2. POS split, both layers
# ---------------------------------------------------------------------------
print('=' * 62)
print('POS composition')
print('=' * 62)

api = df['POS_Google_API'].value_counts()
hum = df['POS_Human'].value_counts()
pos = pd.DataFrame([{
    'POS': t,
    'English': ENGLISH[t],
    'Automatic (n)': int(api.get(t, 0)),
    'Automatic (%)': round(100 * api.get(t, 0) / n, 1),
    'Verified (n)': int(hum.get(t, 0)),
    'Verified (%)': round(100 * hum.get(t, 0) / n, 1),
} for t in TAGS])
dump(pos, 'pos_composition.csv')

# ---------------------------------------------------------------------------
# 3. agreement between the two annotation layers
# ---------------------------------------------------------------------------
print('=' * 62)
print('Automatic vs human POS agreement')
print('=' * 62)

conf = pd.crosstab(df['POS_Google_API'], df['POS_Human'])
conf = conf.reindex(index=TAGS, columns=TAGS, fill_value=0)

on_diagonal = sum(conf.loc[t, t] for t in TAGS)
observed = on_diagonal / n
expected = sum((df['POS_Google_API'] == t).mean() * (df['POS_Human'] == t).mean()
               for t in TAGS)
kappa = (observed - expected) / (1 - expected)

shown = conf.copy()
shown.index = ['%s (%s)' % (t, ENGLISH[t]) for t in TAGS]
shown['Total'] = shown.sum(axis=1)
shown.loc['Total'] = shown.sum(axis=0)
dump(shown, 'pos_agreement_matrix.csv', index=True)

print('raw agreement    : %.1f %% (%d of %d)' % (100 * observed, on_diagonal, n))
print('chance agreement : %.1f %%' % (100 * expected))
print("Cohen's kappa    : %.3f" % kappa)
print()

keep = pd.DataFrame([{
    'POS': t,
    'English': ENGLISH[t],
    'Assigned by API (n)': int(conf.loc[t].sum()),
    'Kept by annotator (n)': int(conf.loc[t, t]),
    'Retention (%)': round(100 * conf.loc[t, t] / conf.loc[t].sum(), 1),
} for t in TAGS])
print('How often each API tag survived review:')
dump(keep, 'pos_retention.csv')

# ---------------------------------------------------------------------------
# 4. how far each region sits from the standard word
# ---------------------------------------------------------------------------
def levenshtein(a, b):
    """Plain iterative edit distance, one row of the matrix at a time."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


print('=' * 62)
print('Distance from standard colloquial Bangla')
print('=' * 62)

rows = []
for r in REGIONS:
    dists = [levenshtein(x, y) for x, y in zip(base, df[r])]
    sims = [1 - d / max(len(x), len(y), 1)
            for d, x, y in zip(dists, base, df[r])]
    rows.append({
        'Region': r,
        'Mean edit distance': round(sum(dists) / n, 3),
        'Mean normalised similarity': round(sum(sims) / n, 4),
    })
to_std = pd.DataFrame(rows)
overall = to_std['Mean normalised similarity'].mean()
dump(to_std, 'distance_to_standard.csv')
print('mean normalised similarity across all five regions: %.4f' % overall)
print()

print('=' * 62)
print('Mean edit distance between regions')
print('=' * 62)

edit = pd.DataFrame(0.0, index=REGIONS, columns=REGIONS)
for a, b in itertools.combinations(REGIONS, 2):
    d = sum(levenshtein(x, y) for x, y in zip(df[a], df[b])) / n
    edit.loc[a, b] = edit.loc[b, a] = round(d, 3)
dump(edit, 'edit_distance_matrix.csv', index=True)

print('tables written to %s/' % OUT)
