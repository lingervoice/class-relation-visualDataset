"""Standalone. Run from the figures directory or point the first argument at the result directory."""
from pathlib import Path
import sys
import numpy as np, pandas as pd
import matplotlib as mpl

mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

mpl.rcParams.update({
    'font.size': 9,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'pdf.fonttype': 42,
    'axes.titlelocation': 'left',
    'axes.titlepad': 11,
    'axes.titleweight': 'bold'
})
F = Path(__file__).resolve().parent
output = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('work/figures')
output.mkdir(parents=True, exist_ok=True)
palette = ['#477da2', '#be552d', '#137f75']
g = ['Random', 'Hard', 'Semantic']
lab = ['Random', 'Low confidence', 'Cross-class']
models = ['R18', 'R50', 'ViT-B16']
ml = ['ResNet-18', 'ResNet-50', 'ViT-B/16']


def finish(n):
    for e in ['pdf', 'png']:
        f = output / (n + '.' + e)
        if f.exists(): raise FileExistsError(f)
        plt.savefig(f, dpi=320, bbox_inches='tight', facecolor='white')
    plt.close()


def lines(ax, key, factor=1):
    for j, l, c in zip(g, lab, palette):
        u = left[left.group == j].sort_values('m')
        ax.plot(u.m,
                u[key] * factor,
                marker='o',
                ms=5,
                lw=1.7,
                color=c,
                label=l)
    ax.set_xticks([1, 2, 4])
    ax.set_xlabel('Images replaced per 100')
    ax.grid(axis='y', alpha=.18)


def strip(ax, q, n):
    r = np.random.default_rng(320)
    for i, (m, col) in enumerate(zip(models, palette)):
        u = q[q.model == m]
        v = u[n].values * 100
        ax.boxplot(v,
                   positions=[i],
                   widths=.53,
                   patch_artist=True,
                   showfliers=False,
                   medianprops=dict(color='#142738', lw=2),
                   boxprops=dict(facecolor=col + '19', edgecolor=col),
                   whiskerprops=dict(color=col),
                   capprops=dict(color=col))
        ax.scatter(i + r.uniform(-.21, .21, len(v)),
                   v,
                   s=12,
                   alpha=.65,
                   color=col,
                   linewidth=0)
    ax.set_xticks(range(3), ml)
    ax.set_xlim(-.5, 2.5)
    ax.grid(axis='y', alpha=.15)


left = pd.read_csv(F / 'e1_source.csv')
right = pd.read_csv(F / 'e2_source.csv')
common = pd.read_csv(F / 'common_source.csv')
fig, axes = plt.subplots(1, 2, figsize=(10.1, 4.05), layout='constrained')
ax = axes[0]
lines(ax, 's_alarm', 100)
ax.axhline(left.clean.iat[0] * 100,
           ls=':',
           lw=1.4,
           color='#333b43',
           label='Original clean')
ax.set(title='a   ResNet-50 selection, ViT-B/16 evaluation',
       ylabel='Target semantic alarms (%)',
       ylim=(-3, 103))
ax.legend(frameon=False, loc='center right')
ax = axes[1]
strip(ax, right[right.split_id > 0], 'FAR')
for i, m in enumerate(models):
    h = right[(right.model == m) & (right.split_id == 0)].FAR.item() * 100
    ax.scatter(i,
               h,
               marker='D',
               color='#1f2836',
               s=38,
               zorder=5,
               label='Historical split' if i == 0 else None)
ax.axhline(5, color='#525b69', ls='--', lw=1.2, label='Nominal 5%')
ax.set(title='b   Batch alarms across 50 reallocations',
       ylabel='Clean batch FAR (%)',
       ylim=(-2, 102))
ax.legend(frameon=False, loc='upper left')
finish('explanation')
fig, axes = plt.subplots(2, 3, figsize=(11.4, 6.3), layout='constrained')
for ax, k, name in zip(axes.flat, ['s', 's_q', 'inc_cos', 'inc_max', 'obs_GS'],
                       [
                           'Semantic evidence s', 'Scaled evidence s/q',
                           'Cosine to assigned source',
                           'Maximum source cosine', 'Unique semantic coverage'
                       ]):
    lines(ax, k)
    ax.set_title(name)
axes[0, 0].legend(frameon=False, fontsize=8)
strip(axes[1, 2], common, 'cb')
axes[1, 2].axhline(0, ls=':', color='k')
axes[1, 2].set(title='Same queries, new calibration', ylabel='FAR change (pp)')
finish('evidence')
sc = pd.read_csv(F / 'scatter_source.csv')
fig, axes = plt.subplots(3,
                         1,
                         figsize=(10, 6.6),
                         sharex=True,
                         sharey=True,
                         layout='constrained')
for ax, j, c, l in zip(axes, g, palette, lab):
    u = sc[sc.group == j]
    ax.scatter(u.k + np.random.default_rng(29).uniform(-.25, .25, len(u)),
               u.s_q,
               color=c,
               s=7,
               alpha=.4,
               lw=0,
               rasterized=True)
    ax.axhline(u.t.iloc[0], ls=':', color='#313442')
    ax.set(yscale='symlog',
           ylim=(-.05, sc.s_q.max() * 1.2),
           ylabel='s/q',
           title=l)
axes[-1].set(xticks=range(20), xlabel='F20 target class index')
finish('class_scatter')
