"""
Reviewer round-2 analysis pipeline for the memocrush experiment.
Run from the Scripts/ directory:

    /opt/anaconda3/envs/data_analysis/bin/python run_reviewer_round2.py

Outputs:
    round2/                     shape_distribution.png, *_shape_tags.csv
    round2/pattern_analysis/    rep3/rep4 hexagon maps, histograms, csv tables
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from itertools import permutations
from scipy.stats import linregress
from scipy import stats
from modules import *

# ── Paths ──────────────────────────────────────────────────────────────────────

ROOT = '/Users/elyestabbane/Documents/UNICOG/2-Experiments/memocrush'
DATA_EXP1 = os.path.join(
    ROOT, 'Data/processed/experiment-1/experiment1_processed_10h05_31032023_data.csv'
)
OUT_DIR = os.path.join(ROOT, 'Figures/review_response/round2')
PAT_DIR = os.path.join(OUT_DIR, 'pattern_analysis')
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(PAT_DIR, exist_ok=True)

# ── Canonical-pattern helpers ──────────────────────────────────────────────────
# For k unique tokens on a 6-vertex hexagon:
#   • Rotation-normalise  : shift so first token = vertex 0.
#   • Reflection-normalise: mirror is (0, n-a, n-b, …). Take lex-min of the
#                           two as canonical form.
#   • P(5, k-1) ordered patterns → P(5, k-1) / 2 canonical equivalence classes.
#     k=3 → 20/2 = 10,   k=4 → 60/2 = 30.

def _canonical_hexk(seq, k, n=6):
    unique, seen = [], set()
    for x in seq:
        if x not in seen:
            seen.add(x); unique.append(x)
        if len(unique) == k:
            break
    if len(unique) < k:
        return None
    rot = tuple((x - unique[0]) % n for x in unique)
    ref = tuple((n - x) % n for x in rot)
    return min(rot, ref)

def _build_hexk_table(k, n=6):
    patterns = set()
    for perm in permutations(range(1, n), k - 1):
        full = (0,) + perm
        ref  = tuple((n - x) % n for x in full)
        patterns.add(min(full, ref))
    return sorted(patterns)

_HEX3_TABLE = _build_hexk_table(3)   # 10 canonical forms, index+1 = pattern ID
_HEX4_TABLE = _build_hexk_table(4)   # 30 canonical forms

def _pattern_id(seq, table, k):
    canon = _canonical_hexk(seq, k)
    return None if canon is None else table.index(canon) + 1

# ── Hexagon drawing helper ─────────────────────────────────────────────────────
# Vertex 0 at the top, vertices numbered clockwise.

_HEX_X = np.cos(np.radians(90 - np.arange(6) * 60))
_HEX_Y = np.sin(np.radians(90 - np.arange(6) * 60))
_TOKEN_COLORS = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12']  # up to 4 tokens

def _draw_hex_path(ax, pattern):
    n = 6
    # Hexagon edges
    for i in range(n):
        j = (i + 1) % n
        ax.plot([_HEX_X[i], _HEX_X[j]], [_HEX_Y[i], _HEX_Y[j]],
                color='#cccccc', linewidth=0.8, zorder=1)
    # All vertices (gray)
    ax.scatter(_HEX_X, _HEX_Y, color='#eeeeee', s=55, zorder=2,
               edgecolors='#aaaaaa', linewidths=0.5)
    # Vertex index labels (small, outside the hexagon)
    for i in range(n):
        ax.text(_HEX_X[i] * 1.45, _HEX_Y[i] * 1.45, str(i),
                ha='center', va='center', fontsize=5, color='#999999')
    # Arrows along the path
    for i in range(len(pattern) - 1):
        p1, p2 = pattern[i], pattern[i + 1]
        ax.annotate('',
                    xy=(_HEX_X[p2], _HEX_Y[p2]),
                    xytext=(_HEX_X[p1], _HEX_Y[p1]),
                    arrowprops=dict(arrowstyle='->', color='#444444',
                                   lw=1.2, shrinkA=9, shrinkB=9),
                    zorder=3)
    # Active vertices: filled circles with visit-order number inside
    for idx, pos in enumerate(pattern):
        ax.scatter(_HEX_X[pos], _HEX_Y[pos],
                   color=_TOKEN_COLORS[idx], s=120, zorder=4,
                   edgecolors='black', linewidths=0.6)
        ax.text(_HEX_X[pos], _HEX_Y[pos], str(idx + 1),
                ha='center', va='center', fontsize=6,
                fontweight='bold', color='white', zorder=5)
    ax.set_xlim(-1.8, 1.8)
    ax.set_ylim(-1.8, 1.8)
    ax.set_aspect('equal')
    ax.axis('off')

# ── Load & format data ─────────────────────────────────────────────────────────

print('Loading data...')
_data_main1 = pd.read_csv(DATA_EXP1, index_col=False)
_data_main1 = _data_main1.drop(_data_main1[_data_main1['seq_name'] == 'Training'].index)
_data_main1.reset_index(inplace=True, drop=True)
_data_main1 = str2int_dataset(_data_main1, processed=True, label_int_col=label_int_col)

# exclude participants that did the experiment more than once
counts = _data_main1.groupby('participant_ID')['participant_ID'].transform('size')
data_main1 = _data_main1[counts==18].copy()

print(f'  Exp1: {len(data_main1)} trials, {data_main1["participant_ID"].nunique()} participants')

# ── Effect of shape: triangle (Rep-3) / rectangle (Rep-4) ─────────────────────

print('\n--- Effect of shape (triangle / rectangle) ---')

data_test_geom = data_main1[
    ['participant_ID', 'seq_name', 'seq', 'distance_dl', 'LoT Complexity', 'geom_dist_point']
].copy()
data_test_geom['geom_dist_point'] = data_test_geom['seq'].apply(array_point_dist)

mask_rep3 = "seq_name == 'Repetition-3'"
mask_rep4 = "seq_name == 'Repetition-4'"
data_test_rep3 = data_test_geom.query(mask_rep3).copy()
data_test_rep4 = data_test_geom.query(mask_rep4).copy()

rect_patterns = [[2, 1, 2], [1, 2, 1], [-1, -2, -1], [-2, -1, -2]]
tri_patterns  = [[2, 2], [-2, -2]]

def _tag_shape(geom_dist):
    d = list(geom_dist)
    if d in rect_patterns: return 'rectangle'
    if d in tri_patterns:  return 'triangle'
    return 'other'

data_test_rep3['shape'] = data_test_rep3['geom_dist_point'].apply(_tag_shape)
data_test_rep4['shape'] = data_test_rep4['geom_dist_point'].apply(_tag_shape)

n_rep3, n_rep4 = len(data_test_rep3), len(data_test_rep4)
n_tri  = (data_test_rep3['shape'] == 'triangle').sum()
n_rect = (data_test_rep4['shape'] == 'rectangle').sum()
p_tri_expected, p_rect_expected = 2 / 20, 4 / 60

print(f'  Rep-3: {n_tri} triangles  ({100*n_tri/n_rep3:.1f}% obs, {100*p_tri_expected:.1f}% expected)')
print(f'  Rep-4: {n_rect} rectangles ({100*n_rect/n_rep4:.1f}% obs, {100*p_rect_expected:.1f}% expected)')

data_test_rep3.to_csv(os.path.join(OUT_DIR, 'rep3_shape_tags.csv'), index=False)
data_test_rep4.to_csv(os.path.join(OUT_DIR, 'rep4_shape_tags.csv'), index=False)

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, data, shape_col, label, expected_p, color in [
    (axes[0], data_test_rep3, 'triangle',  'Repetition-3', p_tri_expected,  '#0f75bd'),
    (axes[1], data_test_rep4, 'rectangle', 'Repetition-4', p_rect_expected, '#25aae2'),
]:
    vc = data['shape'].value_counts()
    n_total = len(data)
    vals = [vc.get(shape_col, 0), vc.get('other', 0)]
    bars = ax.bar([shape_col.capitalize(), 'Other'], vals,
                  color=[color, '#cccccc'], edgecolor='black', linewidth=0.8)
    ax.axhline(expected_p * n_total, color='red', linestyle='--', linewidth=1.2,
               label=f'Expected ({100*expected_p:.1f}%)')
    ax.set_title(label)
    ax.set_ylabel('Count')
    ax.legend(fontsize=8)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f'{100*v/n_total:.1f}%', ha='center', va='bottom', fontsize=9)
plt.suptitle('Shape distribution by sequence type', fontsize=12)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'shape_distribution.png'), dpi=280)
plt.close()
print(f'  Saved: shape_distribution.png')

# ── Rep-4: 30-pattern analysis ─────────────────────────────────────────────────

print('\n--- Rep-4: 30-pattern distribution ---')

data_test_rep4['pattern_id'] = data_test_rep4['seq'].apply(
    lambda s: _pattern_id(s, _HEX4_TABLE, 4))

all_ids4  = range(1, 31)
counts_4  = (data_test_rep4['pattern_id']
             .value_counts().reindex(all_ids4, fill_value=0).sort_index())
stats_4   = (data_test_rep4.groupby('pattern_id')['distance_dl']
             .agg(['mean', 'sem', 'count'])
             .reindex(all_ids4)
             .rename(columns={'mean': 'mean_dl', 'sem': 'sem_dl', 'count': 'n'}))

print(f'  Patterns observed: {(counts_4 > 0).sum()} / 30')

out4 = stats_4.copy()
out4.insert(0, 'canonical_form', [str(p) for p in _HEX4_TABLE])
out4.insert(0, 'count', counts_4)
out4.to_csv(os.path.join(PAT_DIR, 'rep4_patterns.csv'))

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
x4 = list(all_ids4)

ax1.bar(x4, counts_4.values, color='steelblue', edgecolor='black', linewidth=0.5)
ax1.axhline(n_rep4 / 30, color='red', linestyle='--', linewidth=1.2,
            label=f'Expected uniform ({n_rep4 / 30:.1f})')
ax1.set_ylabel('Presentation count')
ax1.set_title(f'Rep-4: presentation count per pattern  (n = {n_rep4})')
ax1.legend(fontsize=8)

obs4 = stats_4.dropna(subset=['mean_dl'])
ax2.bar(obs4.index, obs4['mean_dl'], yerr=obs4['sem_dl'], capsize=3,
        color='#25aae2', edgecolor='black', linewidth=0.5,
        error_kw={'linewidth': 1, 'capthick': 1})
ax2.set_xlabel('Pattern ID (1–30, lexicographic order of canonical hex form)')
ax2.set_ylabel('Mean distance DL')
ax2.set_title('Rep-4: mean error per pattern  (error bars = ±1 SEM)')
ax2.set_xticks(x4)
ax2.set_xticklabels(x4, fontsize=7)

plt.tight_layout()
plt.savefig(os.path.join(PAT_DIR, 'rep4_patterns.png'), dpi=280)
plt.close()
print(f'  Saved: rep4_patterns.png / rep4_patterns.csv')

# ── Rep-3: 10-pattern analysis ─────────────────────────────────────────────────

print('\n--- Rep-3: 10-pattern distribution ---')

data_test_rep3['pattern_id'] = data_test_rep3['seq'].apply(
    lambda s: _pattern_id(s, _HEX3_TABLE, 3))

all_ids3  = range(1, 11)
counts_3  = (data_test_rep3['pattern_id']
             .value_counts().reindex(all_ids3, fill_value=0).sort_index())
stats_3   = (data_test_rep3.groupby('pattern_id')['distance_dl']
             .agg(['mean', 'sem', 'count'])
             .reindex(all_ids3)
             .rename(columns={'mean': 'mean_dl', 'sem': 'sem_dl', 'count': 'n'}))

tri_id = _HEX3_TABLE.index((0, 2, 4)) + 1
print(f'  Patterns observed : {(counts_3 > 0).sum()} / 10')
print(f'  Equilateral triangle = pattern ID {tri_id}')

out3 = stats_3.copy()
out3.insert(0, 'canonical_form', [str(p) for p in _HEX3_TABLE])
out3.insert(0, 'count', counts_3)
out3.to_csv(os.path.join(PAT_DIR, 'rep3_patterns.csv'))

# (a) Hexagon visual map — 10 patterns in 2 × 5 grid
fig, axes = plt.subplots(2, 5, figsize=(13, 5.5))
for pid, (pattern, ax) in enumerate(zip(_HEX3_TABLE, axes.flat), start=1):
    _draw_hex_path(ax, list(pattern))
    ax.set_title(f'Pattern {pid}  {pattern}', fontsize=7, pad=3)
plt.suptitle(
    'Rep-3 — all 10 canonical geometric patterns on the hexagon\n'
    '(rotation + reflection normalised · numbers = visit order · '
    'vertex indices shown outside)',
    fontsize=9, y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(PAT_DIR, 'rep3_hex_patterns_map.png'),
            dpi=280, bbox_inches='tight')
plt.close()
print('  Saved: rep3_hex_patterns_map.png')

# (b) Histogram — count + mean DL
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
x3 = list(all_ids3)

ax1.bar(x3, counts_3.values, color='#0f75bd', edgecolor='black', linewidth=0.5)
ax1.axhline(n_rep3 / 10, color='red', linestyle='--', linewidth=1.2,
            label=f'Expected uniform ({n_rep3 / 10:.1f})')
ax1.set_ylabel('Presentation count')
ax1.set_title(f'Rep-3: presentation count per pattern  (n = {n_rep3})')
ax1.legend(fontsize=8)

obs3 = stats_3.dropna(subset=['mean_dl'])
ax2.bar(obs3.index, obs3['mean_dl'], yerr=obs3['sem_dl'], capsize=3,
        color='#5bc0eb', edgecolor='black', linewidth=0.5,
        error_kw={'linewidth': 1, 'capthick': 1})
ax2.set_xlabel('Pattern ID (1–10)')
ax2.set_ylabel('Mean distance DL')
ax2.set_title('Rep-3: mean error per pattern  (error bars = ±1 SEM)')
ax2.set_xticks(x3)

plt.tight_layout()
plt.savefig(os.path.join(PAT_DIR, 'rep3_patterns.png'), dpi=280)
plt.close()
print('  Saved: rep3_patterns.png / rep3_patterns.csv')


# ── Rep-4 POOLED (Rep-4 + control Repetition-4) ───────────────────────────────

POOL4_NAMES = ['Repetition-4', 'control Repetition-4']
print(f'\n--- Rep-4 pooled ({" + ".join(POOL4_NAMES)}) ---')

rep4_pooled = data_test_geom[data_test_geom['seq_name'].isin(POOL4_NAMES)].copy()
rep4_pooled['pattern_id'] = rep4_pooled['seq'].apply(
    lambda s: _pattern_id(s, _HEX4_TABLE, 4))

n_rep4_pooled = len(rep4_pooled)
counts_4p = (rep4_pooled['pattern_id']
             .value_counts().reindex(all_ids4, fill_value=0).sort_index())
stats_4p  = (rep4_pooled.groupby('pattern_id')['distance_dl']
             .agg(['mean', 'sem', 'count'])
             .reindex(all_ids4)
             .rename(columns={'mean': 'mean_dl', 'sem': 'sem_dl', 'count': 'n'}))

out4p = stats_4p.copy()
out4p.insert(0, 'canonical_form', [str(p) for p in _HEX4_TABLE])
out4p.insert(0, 'count', counts_4p)
out4p.to_csv(os.path.join(PAT_DIR, 'rep4_pooled_patterns.csv'))

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
x4 = list(all_ids4)

ax1.bar(x4, counts_4p.values, color='steelblue', edgecolor='black', linewidth=0.5)
ax1.axhline(n_rep4_pooled / 30, color='red', linestyle='--', linewidth=1.2,
            label=f'Expected uniform ({n_rep4_pooled / 30:.1f})')
ax1.set_ylabel('Presentation count')
ax1.set_title(f'Rep-4 pooled: presentation count per pattern\n'
              f'({" + ".join(POOL4_NAMES)}, n = {n_rep4_pooled})')
ax1.legend(fontsize=8)

obs4p = stats_4p.dropna(subset=['mean_dl'])
ax2.bar(obs4p.index, obs4p['mean_dl'], yerr=obs4p['sem_dl'], capsize=3,
        color='#25aae2', edgecolor='black', linewidth=0.5,
        error_kw={'linewidth': 1, 'capthick': 1})
ax2.set_xlabel('Pattern ID (1–30)')
ax2.set_ylabel('Mean distance DL')
ax2.set_title('Rep-4 pooled: mean error per pattern  (error bars = ±1 SEM)')
ax2.set_xticks(x4)
ax2.set_xticklabels(x4, fontsize=7)

plt.tight_layout()
plt.savefig(os.path.join(PAT_DIR, 'rep4_pooled_patterns.png'), dpi=280)
plt.close()
print(f'  Patterns observed: {(counts_4p > 0).sum()} / 30')
print(f'  Saved: rep4_pooled_patterns.png / .csv')

# ── 3-token POOLED (Rep-3 + control Rep-3 + Nested + NoLocal + NoGlobal) ──────

POOL3_NAMES = [
    'Repetition-3', 'control Repetition-3',
    'Repetition-Nested', 'control NoLocal nested', 'control NoGlobal nested',
]
print(f'\n--- 3-token pooled (n={len(POOL3_NAMES)} conditions) ---')

rep3_pooled = data_test_geom[data_test_geom['seq_name'].isin(POOL3_NAMES)].copy()
rep3_pooled['pattern_id'] = rep3_pooled['seq'].apply(
    lambda s: _pattern_id(s, _HEX3_TABLE, 3))

n_rep3_pooled = len(rep3_pooled)
counts_3p = (rep3_pooled['pattern_id']
             .value_counts().reindex(all_ids3, fill_value=0).sort_index())
stats_3p  = (rep3_pooled.groupby('pattern_id')['distance_dl']
             .agg(['mean', 'sem', 'count'])
             .reindex(all_ids3)
             .rename(columns={'mean': 'mean_dl', 'sem': 'sem_dl', 'count': 'n'}))

out3p = stats_3p.copy()
out3p.insert(0, 'canonical_form', [str(p) for p in _HEX3_TABLE])
out3p.insert(0, 'count', counts_3p)
out3p.to_csv(os.path.join(PAT_DIR, 'rep3_pooled_patterns.csv'))

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
x3 = list(all_ids3)

ax1.bar(x3, counts_3p.values, color='#0f75bd', edgecolor='black', linewidth=0.5)
ax1.axhline(n_rep3_pooled / 10, color='red', linestyle='--', linewidth=1.2,
            label=f'Expected uniform ({n_rep3_pooled / 10:.1f})')
ax1.set_ylabel('Presentation count')
ax1.set_title(f'3-token pooled: presentation count per pattern  (n = {n_rep3_pooled})')
ax1.legend(fontsize=8)

obs3p = stats_3p.dropna(subset=['mean_dl'])
ax2.bar(obs3p.index, obs3p['mean_dl'], yerr=obs3p['sem_dl'], capsize=3,
        color='#5bc0eb', edgecolor='black', linewidth=0.5,
        error_kw={'linewidth': 1, 'capthick': 1})
ax2.set_xlabel('Pattern ID (1–10)')
ax2.set_ylabel('Mean distance DL')
ax2.set_title('3-token pooled: mean error per pattern  (error bars = ±1 SEM)')
ax2.set_xticks(x3)

plt.tight_layout()
plt.savefig(os.path.join(PAT_DIR, 'rep3_pooled_patterns.png'), dpi=280)
plt.close()
print(f'  Patterns observed: {(counts_3p > 0).sum()} / 10')
print(f'  Saved: rep3_pooled_patterns.png / .csv')

# ── Distance regression: mean DL vs total spatial span (all Exp-1 sequences) ──

print('\n--- Distance regression (all sequences, Exp-1) ---')

def _total_span(seq, n=6):
    """Sum of unsigned circular distances between consecutive unique tokens."""
    unique, seen = [], set()
    for x in seq:
        if x not in seen:
            seen.add(x); unique.append(x)
    return sum(min(abs(unique[i + 1] - unique[i]), n - abs(unique[i + 1] - unique[i]))
               for i in range(len(unique) - 1))

data_reg = data_main1[['participant_ID', 'seq_name', 'seq', 'distance_dl']].copy()
data_reg['total_span'] = data_reg['seq'].apply(_total_span)

# Mean DL per (seq_name, total_span) — one point per unique combination
grp = (data_reg.groupby(['seq_name', 'total_span'])['distance_dl']
       .agg(mean_dl='mean', sem_dl='sem', n='count')
       .reset_index())

slope, intercept, r, p, _ = linregress(grp['total_span'], grp['mean_dl'])
print(f'  Regression: slope={slope:.3f}, r²={r**2:.3f}, p={p:.4f}  '
      f'(n={len(grp)} points = unique seq_name × total_span combinations)')

# Short display labels
_LABELS = {
    'Repetition-2':           'Rep-2',
    'control Repetition-2':   'ctrl Rep-2',
    'Repetition-3':           'Rep-3',
    'control Repetition-3':   'ctrl Rep-3',
    'Repetition-4':           'Rep-4',
    'control Repetition-4':   'ctrl Rep-4',
    'Repetition-Nested':      'Rep-Nested',
    'control NoLocal nested':  'Global-Rep',
    'control NoGlobal nested': 'Local-Rep',
}

cmap   = plt.cm.tab10
names  = sorted(data_reg['seq_name'].unique())
colors = {n: cmap(i / len(names)) for i, n in enumerate(names)}

fig, ax = plt.subplots(figsize=(9, 6))

for _, row in grp.iterrows():
    ax.errorbar(row['total_span'], row['mean_dl'],
                yerr=row['sem_dl'], fmt='o',
                color=colors[row['seq_name']],
                capsize=3, markersize=6, linewidth=1, zorder=3)

x_line = np.linspace(grp['total_span'].min() - 0.3,
                     grp['total_span'].max() + 0.3, 200)
ax.plot(x_line, intercept + slope * x_line,
        'k--', linewidth=1.5, zorder=2)

ax.text(0.97, 0.05,
        f'r² = {r**2:.3f}\np = {p:.4f}',
        transform=ax.transAxes, ha='right', va='bottom',
        fontsize=9, bbox=dict(boxstyle='round,pad=0.3', fc='white', ec='gray'))

from matplotlib.patches import Patch
handles = [Patch(color=colors[n], label=_LABELS.get(n, n)) for n in names]
ax.legend(handles=handles, fontsize=7, loc='upper left',
          framealpha=0.9, ncol=2)

ax.set_xlabel('Total distance spanned  (Σ unsigned circular steps between unique tokens)')
ax.set_ylabel('Mean distance DL')
ax.set_title('Mean recall error as a function of total spatial span\n'
             'Experiment 1 — all sequence types  (one point per seq_name × span combination)')

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'dist_regression.png'), dpi=280)
plt.close()
print('  Saved: dist_regression.png')

# ── Within-structure shape comparison ─────────────────────────────────────────

print('\n--- Within-structure shape comparison ---')

# Step 1: Manuscript sample (exclude participants with > 18 trials)
trial_counts = data_main1.groupby('participant_ID').size()
excluded_ids = set(trial_counts[trial_counts > 18].index)
df_ms = data_main1[~data_main1['participant_ID'].isin(excluded_ids)].copy().reset_index(drop=True)
print(f'  Manuscript sample: {df_ms["participant_ID"].nunique()} participants '
      f'({len(excluded_ids)} excluded), {len(df_ms)} trials')

# Step 2: Shape flags
_EQ_TYPES    = ['Repetition-3', 'control Repetition-3', 'Repetition-Nested',
                'control NoLocal nested', 'control NoGlobal nested']
_RECT_TYPES  = ['Repetition-4', 'control Repetition-4']
_EQ_CANON    = (0, 2, 4)
_RECT_CANONS = {(0, 1, 3, 4), (0, 2, 3, 5)}

def _is_equilateral(seq):
    uniq = list(dict.fromkeys(seq))[:3]
    return _canonical_hexk(uniq, 3) == _EQ_CANON

def _is_rectangle(seq):
    uniq = list(dict.fromkeys(seq))[:4]
    assert len(uniq) == 4
    return tuple(_canonical_hexk(uniq, 4)) in _RECT_CANONS

df_ms['equilateral'] = df_ms.apply(
    lambda r: _is_equilateral(r['seq']) if r['seq_name'] in _EQ_TYPES else False, axis=1
)
df_ms['rectangle'] = df_ms.apply(
    lambda r: _is_rectangle(r['seq']) if r['seq_name'] in _RECT_TYPES else False, axis=1
)

# Step 3: Pairs construction
def _make_pairs(df, seq_names, shape_col):
    rows = []
    for sn in seq_names:
        sub = df[df['seq_name'] == sn]
        for pid, grp in sub.groupby('participant_ID'):
            shape_trials = grp[grp[shape_col]]
            other_trials = grp[~grp[shape_col]]
            if len(shape_trials) != 1 or len(other_trials) == 0:
                continue
            diff = shape_trials['distance_dl'].values[0] - other_trials['distance_dl'].mean()
            rows.append({'seq_name': sn, 'participant_ID': pid, 'diff': diff})
    return pd.DataFrame(rows)

pairs_eq   = _make_pairs(df_ms, _EQ_TYPES,   'equilateral')
pairs_rect = _make_pairs(df_ms, _RECT_TYPES, 'rectangle')
print(f'  Equilateral pairs: {len(pairs_eq)} (across {pairs_eq["participant_ID"].nunique()} participants)')
print(f'  Rectangle pairs:   {len(pairs_rect)} (across {pairs_rect["participant_ID"].nunique()} participants)')

# Step 4: Analysis 1 — equal-weight sampling (Wilcoxon)
_EQ_ORDER   = ['control Repetition-3', 'control NoLocal nested',
               'control NoGlobal nested', 'Repetition-3', 'Repetition-Nested']
_RECT_ORDER = ['control Repetition-4', 'Repetition-4']

def _analysis1(pairs_df, seq_order, rng):
    k = pairs_df.groupby('seq_name').size().min()
    sampled = []
    for sn in seq_order:
        sub = pairs_df[pairs_df['seq_name'] == sn].sort_values('participant_ID')
        idx = rng.choice(len(sub), size=k, replace=False)
        sampled.append(sub.iloc[idx])
    sampled_df = pd.concat(sampled, ignore_index=True)
    per_part = sampled_df.groupby('participant_ID')['diff'].mean()
    w_stat, w_p = stats.wilcoxon(per_part.values)
    return {'n_pairs': len(sampled_df), 'n_participants': len(per_part),
            'mean_diff': per_part.mean(), 'median_diff': per_part.median(),
            'W': w_stat, 'p': w_p, 'per_part': per_part.values}

rng = np.random.default_rng(2026)
res1_eq   = _analysis1(pairs_eq,   _EQ_ORDER,   rng)
res1_rect = _analysis1(pairs_rect, _RECT_ORDER, rng)

# Step 5: Analysis 2 — all pairs (t-test)
def _analysis2(pairs_df):
    per_part = pairs_df.groupby('participant_ID')['diff'].mean()
    t_stat, t_p = stats.ttest_1samp(per_part.values, 0)
    return {'n_pairs': len(pairs_df), 'n_participants': len(per_part),
            'mean_diff': per_part.mean(), 'median_diff': per_part.median(),
            't': t_stat, 'df': len(per_part) - 1, 'p': t_p}

res2_eq   = _analysis2(pairs_eq)
res2_rect = _analysis2(pairs_rect)

print(f'  Analysis 1 (Wilcoxon, equilateral): n_pairs={res1_eq["n_pairs"]}, '
      f'n_part={res1_eq["n_participants"]}, mean_diff={res1_eq["mean_diff"]:.2f}, '
      f'W={res1_eq["W"]:.1f}, p={res1_eq["p"]:.3f}')
print(f'  Analysis 1 (Wilcoxon, rectangle):   n_pairs={res1_rect["n_pairs"]}, '
      f'n_part={res1_rect["n_participants"]}, mean_diff={res1_rect["mean_diff"]:.2f}, '
      f'W={res1_rect["W"]:.1f}, p={res1_rect["p"]:.3f}')
print(f'  Analysis 2 (t-test, equilateral):   n_pairs={res2_eq["n_pairs"]}, '
      f'n_part={res2_eq["n_participants"]}, mean_diff={res2_eq["mean_diff"]:.2f}, '
      f't({res2_eq["df"]})={res2_eq["t"]:.2f}, p={res2_eq["p"]:.3f}')
print(f'  Analysis 2 (t-test, rectangle):     n_pairs={res2_rect["n_pairs"]}, '
      f'n_part={res2_rect["n_participants"]}, mean_diff={res2_rect["mean_diff"]:.2f}, '
      f't({res2_rect["df"]})={res2_rect["t"]:.2f}, p={res2_rect["p"]:.3f}')

# Step 6: Robustness (seeds 0–1999)
def _robustness(pairs_df, seq_order, n_seeds=2000):
    ps = []
    for seed in range(n_seeds):
        r = _analysis1(pairs_df, seq_order, np.random.default_rng(seed))
        ps.append(r['p'])
    return {'median_p': np.median(ps), 'pct_sig': np.mean(np.array(ps) < .05) * 100}

rob_eq   = _robustness(pairs_eq,   _EQ_ORDER)
rob_rect = _robustness(pairs_rect, _RECT_ORDER)
print(f'  Robustness (equilateral): median p={rob_eq["median_p"]:.3f}, '
      f'{rob_eq["pct_sig"]:.1f}% seeds p<.05')
print(f'  Robustness (rectangle):   median p={rob_rect["median_p"]:.3f}, '
      f'{rob_rect["pct_sig"]:.1f}% seeds p<.05')

# Step 7: Outputs
pairs_eq_out   = pairs_eq.copy();   pairs_eq_out['shape']   = 'equilateral'
pairs_rect_out = pairs_rect.copy(); pairs_rect_out['shape'] = 'rectangle'
all_pairs = pd.concat([pairs_eq_out, pairs_rect_out], ignore_index=True)
all_pairs[['seq_name', 'participant_ID', 'diff', 'shape']].to_csv(
    os.path.join(OUT_DIR, 'within_structure_pairs.csv'), index=False
)

stats_rows = []
for shape, r1, r2 in [('equilateral', res1_eq, res2_eq), ('rectangle', res1_rect, res2_rect)]:
    stats_rows.append({
        'shape': shape, 'analysis': 'Wilcoxon (equal-weight)',
        'n_pairs': r1['n_pairs'], 'n_participants': r1['n_participants'],
        'mean_diff': round(r1['mean_diff'], 3), 'median_diff': round(r1['median_diff'], 3),
        'statistic': r1['W'], 'p': round(r1['p'], 4),
    })
    stats_rows.append({
        'shape': shape, 'analysis': 't-test (all pairs)',
        'n_pairs': r2['n_pairs'], 'n_participants': r2['n_participants'],
        'mean_diff': round(r2['mean_diff'], 3), 'median_diff': round(r2['median_diff'], 3),
        'statistic': r2['t'], 'p': round(r2['p'], 4),
    })
pd.DataFrame(stats_rows).to_csv(os.path.join(OUT_DIR, 'within_structure_stats.csv'), index=False)

fig, axes = plt.subplots(2, 2, figsize=(10, 9))
rng_jitter = np.random.default_rng(42)

panels = [
    (axes[0, 0], res1_eq['per_part'],
     f'W={res1_eq["W"]:.1f}, p={res1_eq["p"]:.3f}',
     res1_eq['n_participants'],
     'Equilateral — Wilcoxon (equal-weight)', '#0f75bd'),
    (axes[0, 1], pairs_eq.groupby('participant_ID')['diff'].mean().values,
     f't({res2_eq["df"]})={res2_eq["t"]:.2f}, p={res2_eq["p"]:.3f}',
     res2_eq['n_participants'],
     'Equilateral — t-test (all pairs)', '#0f75bd'),
    (axes[1, 0], res1_rect['per_part'],
     f'W={res1_rect["W"]:.1f}, p={res1_rect["p"]:.3f}',
     res1_rect['n_participants'],
     'Rectangle — Wilcoxon (equal-weight)', '#25aae2'),
    (axes[1, 1], pairs_rect.groupby('participant_ID')['diff'].mean().values,
     f't({res2_rect["df"]})={res2_rect["t"]:.2f}, p={res2_rect["p"]:.3f}',
     res2_rect['n_participants'],
     'Rectangle — t-test (all pairs)', '#25aae2'),
]

for ax, per_part, stat_label, n_part, title, color in panels:
    ax.boxplot(per_part, widths=0.4, patch_artist=True,
               boxprops=dict(facecolor=color, alpha=0.4),
               medianprops=dict(color='black', linewidth=1.5),
               flierprops=dict(marker='o', markersize=4, alpha=0.4))
    jitter_x = 1 + rng_jitter.uniform(-0.15, 0.15, size=len(per_part))
    ax.scatter(jitter_x, per_part, color=color, alpha=0.6, s=25, zorder=3)
    ax.axhline(0, color='gray', linestyle='--', linewidth=1.0)
    ax.set_title(title, fontsize=9)
    ax.set_ylabel('DL distance (shape − other)')
    ax.set_xticks([])
    ax.text(0.97, 0.97,
            f'n={n_part}\n{stat_label}',
            transform=ax.transAxes, ha='right', va='top',
            fontsize=8, bbox=dict(boxstyle='round,pad=0.3', fc='white', ec='gray'))

plt.suptitle('Within-structure comparison\n'
             'Shape trial vs. other trials of the same type (per-participant mean diff)',
             fontsize=10)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'within_structure_differences.png'), dpi=280)
plt.close()
print('  Saved: within_structure_pairs.csv, within_structure_stats.csv, '
      'within_structure_differences.png')

print('\nDone.')
