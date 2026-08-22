# -*- coding: utf-8 -*-
import sys
import os
import matplotlib
matplotlib.use('Agg')
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

CSV = sys.argv[1] if len(sys.argv) > 1 else 'PritomBangla_v2.csv'
OUT = sys.argv[2] if len(sys.argv) > 2 else 'figures'
os.makedirs(OUT, exist_ok=True)

# order matters: keep it fixed so the two pies start at the same place and the
# slices sit in the same sequence
TAGS = ['বিশেষ্য', 'ক্রিয়া', 'বিশেষণ', 'অব্যয়', 'সর্বনাম']
ENGLISH = {
    'বিশেষ্য': 'Noun',
    'ক্রিয়া': 'Verb',
    'বিশেষণ': 'Adjective',
    'অব্যয়': 'Indeclinable',
    'সর্বনাম': 'Pronoun',
}
# light to dark, biggest category lightest so the labels on it stay readable
SHADES = {
    'বিশেষ্য': '#e8e8e8',
    'ক্রিয়া': '#bfbfbf',
    'বিশেষণ': '#949494',
    'অব্যয়': '#6b6b6b',
    'সর্বনাম': '#444444',
}
# white text on the two darkest wedges
LIGHT_TEXT = {'অব্যয়', 'সর্বনাম'}

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 10,
    'axes.linewidth': 0.8,
})

df = pd.read_csv(CSV, dtype=str, keep_default_na=False)
n = len(df)

layers = [
    ('POS_Human', '(a) Expert-verified layer'),
    ('POS_Google_API', '(b) Automatic layer'),
]

fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.6))

for ax, (column, panel_title) in zip(axes, layers):
    counts = df[column].value_counts()
    values = [counts.get(t, 0) for t in TAGS]

    wedges, _, autotexts = ax.pie(
        values,
        colors=[SHADES[t] for t in TAGS],
        startangle=90,
        counterclock=False,
        autopct=lambda pct: '%.1f%%' % pct,
        pctdistance=0.68,
        wedgeprops={'edgecolor': 'white', 'linewidth': 1.2},
        textprops={'fontsize': 9.5},
    )

    for tag, txt, wedge in zip(TAGS, autotexts, wedges):
        txt.set_color('white' if tag in LIGHT_TEXT else '#111111')
        txt.set_fontweight('bold')

        # a slice under about 8 per cent is too thin to hold its own label, so
        # move that one outside and run a short leader line back to the wedge
        if counts.get(tag, 0) / n >= 0.08:
            continue

        mid = np.deg2rad((wedge.theta1 + wedge.theta2) / 2)
        cos, sin = np.cos(mid), np.sin(mid)
        txt.set_position((1.24 * cos, 1.24 * sin))
        txt.set_color('#111111')
        txt.set_ha('center')
        ax.plot([1.02 * cos, 1.14 * cos], [1.02 * sin, 1.14 * sin],
                color='#777777', linewidth=0.8, clip_on=False)

    ax.set_title(panel_title, fontsize=11, pad=14)
    ax.axis('equal')

# one shared legend underneath, carrying the counts
handles = [plt.Rectangle((0, 0), 1, 1, facecolor=SHADES[t], edgecolor='white')
           for t in TAGS]
labels = ['%s  (%s / %s)' % (ENGLISH[t],
                             df['POS_Human'].value_counts().get(t, 0),
                             df['POS_Google_API'].value_counts().get(t, 0))
          for t in TAGS]

fig.legend(handles, labels, loc='lower center', ncol=5, frameon=False,
           fontsize=9, bbox_to_anchor=(0.5, 0.068), handlelength=1.3,
           columnspacing=1.4, handletextpad=0.5)
fig.text(0.5, 0.028, 'counts given as verified / automatic;  n = %s entries' % f'{n:,}',
         ha='center', fontsize=8.5, color='#555555')

fig.subplots_adjust(left=0.02, right=0.98, top=0.88, bottom=0.17, wspace=0.05)

for ext in ('png', 'pdf'):
    fig.savefig(os.path.join(OUT, 'Fig1_pos_distribution.%s' % ext),
                dpi=400, bbox_inches='tight', facecolor='white')

print('n = %d' % n)
for t in TAGS:
    h = df['POS_Human'].value_counts().get(t, 0)
    a = df['POS_Google_API'].value_counts().get(t, 0)
    print('  %-13s verified %5d (%4.1f%%)   automatic %5d (%4.1f%%)'
          % (ENGLISH[t], h, 100 * h / n, a, 100 * a / n))
print('written to %s/' % OUT)
