# -*- coding: utf-8 -*-
import sys
import re
import unicodedata
import pandas as pd

PATH = sys.argv[1] if len(sys.argv) > 1 else 'PritomBangla_v2.csv'

REGIONS = ['Barishal', 'Sylhet', 'Chattogram', 'Mymensingh', 'Noakhali']
POS_COLS = ['POS_Google_API', 'POS_Human']
COLUMNS = ['Entry_ID', 'General', 'English_Translation'] + POS_COLS + REGIONS
TAGS = {'বিশেষ্য', 'সর্বনাম', 'ক্রিয়া', 'বিশেষণ', 'অব্যয়'}

# Bengali block, the two joiners, space and hyphen. Slash is deliberately out:
# one form per cell is the rule.
OK_CHARS = re.compile(r'^[\u0980-\u09FF\u200c\u200d\s\-]+$')

# A handful of headwords are common enough that every region keeps the standard
# form, and they make a cheap alignment probe: if a column has slipped, these
# stop matching.
ANCHORS = {
    'চিকিৎসক': ('Noakhali', 'ডাক্তর'),
    'চিংড়ী': ('Noakhali', 'ইচা'),
    'হোক': ('Noakhali', 'অক'),
    'আজকে': ('Noakhali', 'আইজ্জা'),
    'শিখুন': ('Noakhali', 'শিখেন'),
}

df = pd.read_csv(PATH, dtype=str, keep_default_na=False)
failures = []


def check(label, passed, detail=''):
    print(('  ok    ' if passed else '  FAIL  ') + label +
          ('   -> %s' % detail if detail and not passed else ''))
    if not passed:
        failures.append(label)


print('checking %s\n' % PATH)

check('header matches spec', list(df.columns) == COLUMNS, str(list(df.columns)))
check('no empty cells', not (df == '').any().any())
check('Entry_ID unique', df['Entry_ID'].is_unique)
check('Entry_ID formatted PB####', bool(df['Entry_ID'].str.fullmatch(r'PB\d{4}').all()))
check('Entry_ID runs 1..n with no gaps',
      list(df['Entry_ID']) == ['PB%04d' % (i + 1) for i in range(len(df))])
check('no repeated rows', int(df.drop(columns=['Entry_ID']).duplicated().sum()) == 0)

for col in POS_COLS:
    check('%s uses only the five tags' % col,
          set(df[col]) <= TAGS, str(sorted(set(df[col]) - TAGS)))
    check('%s has no blanks' % col, int((df[col] == '').sum()) == 0)

for col in ['General'] + REGIONS:
    bad = [(r['Entry_ID'], r[col]) for _, r in df.iterrows()
           if not OK_CHARS.fullmatch(r[col])]
    check('%s is Bangla script only' % col, not bad,
          '%d cell(s), first: %s' % (len(bad), bad[:2]))

check('everything is NFC',
      all(unicodedata.normalize('NFC', v) == v for c in df.columns for v in df[c]))
check('no stray whitespace',
      all(v == v.strip() and '  ' not in v for c in df.columns for v in df[c]))
check('sorted by headword', list(df['General']) == sorted(df['General']))

# alignment probe - catches a column that has slid up or down
missed = []
for head, (col, expected) in ANCHORS.items():
    got = df.loc[df['General'] == head, col].tolist()
    if expected not in got:
        missed.append('%s should give %s in %s, found %s' % (head, expected, col, got))
check('dialect columns line up with their headwords', not missed, '; '.join(missed))

print()
print('  rows                    %d' % len(df))
print('  unique headwords        %d' % df['General'].nunique())
print('  headwords with >1 entry %d' % int((df['General'].value_counts() > 1).sum()))
print()

if failures:
    print('FAILED: %s' % ', '.join(failures))
    sys.exit(1)
print('All checks passed.')
