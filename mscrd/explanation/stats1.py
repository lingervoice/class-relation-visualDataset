from .base import *

metrics = 's s_q s_alarm obs_GS inc_cos inc_max inc_M s_margin obs_M batch persistent onset resolved initial v_alarm'.split(
)
pairs = {'R50': (V, 'R18'), 'R18': (V, 'R50'), V: ('R18', 'R50')}
names = ['Hard', 'Random', 'Semantic']


def contrast(d, tag, folder):
    out = []
    rates = []
    cross = {}
    summ = []
    by = ['selector', 'model', 'm', 'base', 'k', 'cluster', 'group']
    a = d.groupby(by)[metrics].mean().reset_index()
    for (sel, m, n), x in a.groupby(['selector', 'model', 'm']):
        meta = dict(sample=tag, selector=sel, model=m, m=n)
        b = x.pivot(index=['base', 'cluster', 'k'],
                    columns='group',
                    values=metrics)
        if len(b) == 0: continue
        assert not b.isna().any().any()
        md = d[(d.selector == sel) & (d.model == m) & (d.m == n)]
        for name, v in x.groupby('group'):
            y = md[md.group == name]
            rates.append(
                dict(**meta,
                     group=name,
                     bases=len(v),
                     classes=v.k.nunique(),
                     instances=len(y),
                     alarms=y.s_alarm.sum(),
                     unique=len(np.unique(np.concatenate(y.donor.to_list()))),
                     **v[metrics].mean().to_dict()))
            if tag in ['main', 'first', 'reviewed']:
                for key in metrics:
                    summ.append(
                        dict(**meta,
                             group=name,
                             metric=key,
                             **dict(
                                 zip(['p25', 'p50', 'p75', 'p95'],
                                     np.percentile(v[key],
                                                   [25, 50, 75, 95])))))

        def add(delta, info):
            ids = delta.index.get_level_values('cluster')
            cls = delta.index.get_level_values('k')
            u, ci = np.unique(ids, return_inverse=True)
            w = np.random.default_rng(9109).multinomial(
                len(u),
                np.ones(len(u)) / len(u), 10000)
            M = np.eye(len(u))[ci]
            y = w @ (M.T @ delta.values) / (w @ M.sum(0))[:, None]
            bounds = np.quantile(y, [.025, .975], axis=0)
            for i, key in enumerate(metrics):
                out.append(
                    dict(**info,
                         metric=key,
                         bases=len(ids),
                         classes=len(set(cls)),
                         clusters=len(u),
                         valid=len(w),
                         estimate=delta.iloc[:, i].mean(),
                         lo=bounds[0, i],
                         hi=bounds[1, i],
                         class_equal=delta.iloc[:, i].groupby(
                             level='k').mean().mean()))

        for l, h in [('Hard', 'Random'), ('Semantic', 'Random'),
                     ('Hard', 'Semantic')]:
            delta = b.xs(l, axis=1, level=1)[metrics] - b.xs(
                h, axis=1, level=1)[metrics]
            add(delta, dict(**meta, contrast=l + '-' + h))
            cross[sel, n, m, l, h] = delta
    for (sel, n, m, l, h), delta in cross.items():
        first, second = pairs[sel]
        if m == first:
            add(
                delta - cross[sel, n, second, l, h],
                dict(sample=tag,
                     selector=sel,
                     model=first + ' minus ' + second,
                     m=n,
                     contrast=l + '-' + h))
    return out, rates, summ


def main(reviewed=None):
    folder = A if reviewed is None else A / 'confirmed'
    folder.mkdir(exist_ok=True)
    x = pd.read_parquet(A / 'paired_events.parquet')
    cl = x[x.m == 0]
    d = x[x.m > 0].copy()
    assert not d.duplicated(
        ['selector', 'model', 'base', 'repeat', 'group', 'm']).any()
    assert len(d) == 97200
    keys = ['selector', 'base', 'repeat', 'm']
    cut = d.historical.astype(bool)
    if reviewed is not None:
        cut = (d.group == 'Hard') & ~d.donor.map(lambda u: set(u) <= reviewed)
    keep = ~cut.groupby([d[k] for k in keys]).transform('any')
    sub = d[keep]
    items = []
    rates = []
    summ = []
    if reviewed is None:
        if not (A / "baseline.csv").exists():
            put(
                A / 'baseline.csv',
                cl.groupby('model')[[
                    's', 's_q', 's_alarm', 'obs_GS', 'v_alarm', 'batch'
                ]].agg(['mean',
                        'sum']).T.reset_index().rename(columns={
                            'level_0': 'metric',
                            'level_1': 'stat'
                        }))
        if not (A / 'exclusions.csv').exists():
            put(
                A / 'exclusions.csv',
                d[d.model == V].assign(excluded=~keep).groupby([
                    'selector', 'm', 'group'
                ]).agg(n=('base', 'size'),
                       affected=('historical', 'sum'),
                       excluded=('excluded', 'sum'),
                       random_hard_rate=('above_rate', 'mean')).reset_index())
        h = pd.read_parquet(A / 'donor_manifest.parquet')
        if not (A / 'four.csv').exists():
            put(
                A / 'four.csv',
                h[h.donor.isin([3159, 10505, 10407, 2290])].groupby(
                    ['donor', 'selector', 'group',
                     'slot']).size().reset_index(name='uses'))
        dist = []
        for key, v in d.groupby(['selector', 'model', 'm', 'group', 'k']):
            r = dict(zip(['selector', 'model', 'm', 'group', 'k'], key))
            r.update(n=len(v),
                     unique=len(np.unique(np.concatenate(v.donor.to_list()))))
            for z in ['s', 's_q', 'obs_GS', 'inc_cos', 'inc_max']:
                q = np.percentile(v[z], [25, 50, 75, 95])
                r.update({
                    z + '_' + l: t
                    for l, t in zip(['p25', 'p50', 'p75', 'p95'], q)
                })
                r[z + '_tail_unique'] = len(
                    np.unique(np.concatenate(
                        v[v[z] >= q[-1]].donor.to_list())))
            dist.append(r)
        if not (A / 'class_tail.csv').exists(): put(A / 'class_tail.csv', dist)
        cases = [(d, 'main'), (d[d.repeat == 0], 'first'), (sub, 'exclude4')]
    else:
        put(folder / 'retained.parquet', sub)
        if not len(sub):
            print('no complete matched sets')
            return
        cases = [(sub, 'reviewed')]
    for v, t in cases:
        row, rr, ss = contrast(v, t, folder)
        items.extend(row)
        rates.extend(rr)
        summ.extend(ss)
    put(folder / 'contrasts.csv', items)
    put(folder / 'rates.csv', rates)
    put(folder / 'direction.csv', summ)


if __name__ == '__main__': main()
