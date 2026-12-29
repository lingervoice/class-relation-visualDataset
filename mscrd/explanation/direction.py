from .base import *
from .e1 import add
from .stats1 import pairs


def plan():
    d = pd.read_parquet(
        A / 'donor_manifest.parquet').query("group=='Hard'").copy()
    _, ids = plans()
    rows = []
    for si, m in enumerate(models):
        h = d[d.selector == m].copy()
        a = load(cache(m, 'E'))
        p = a['P'][a['index'][:, 1] == 0, :20][h.donor].copy()
        p[np.arange(len(p)), h.k] = -np.inf
        h['matched_source'] = p.argmax(1)
        assert (h.matched_source != h.k).all()
        selected = []
        for (b, i), g in h.groupby(['base', 'repeat'], sort=False):
            ds = []
            for s, j in enumerate(g.matched_source):
                rg = rng(330, si, b, i, s)
                used = set(ids[b, j]) | set(ds)
                while True:
                    cand = 600 * j + rg.integers(600)
                    if cand not in used: break
                ds.append(cand)
            assert len(set(ds)) == 4
            selected += ds
        h['matched_id'] = selected
        rows.append(h)
    put(A / 'direction_plan.parquet', pd.concat(rows, ignore_index=True))


def main():
    if not (A / 'direction_plan.parquet').exists(): plan()
    d = pd.read_parquet(A / 'direction_plan.parquet')
    g, ids = plans()
    out = []
    sm = []
    ct = []
    hist = pd.read_parquet(A / 'paired_events.parquet')
    for m in models:
        x = features(m)
        cent = reference(panel(m))[2]
        a = clean(m)
        rc = cent[0][:, 0]
        origin = [y[ids[np.arange(120), g.k.values]].mean(1) for y in x]
        for sel in models:
            if m not in pairs[sel]: continue
            h = d[d.selector == sel]
            for n in [1, 2, 4]:
                v = h.iloc[::4, :7].copy().reset_index(drop=True)
                k = v.k.values
                b = v.base.values
                arr = lambda key: h[key].values.reshape(-1, 4)[:, :n]
                dirs = (rc[arr('matched_source')] - rc[k, None]).mean(1)
                norm = np.linalg.norm(dirs, axis=1)
                for typ, key in [('Hard', 'donor'), ('Matched', 'matched_id')]:
                    r = v.copy()
                    r['group'] = typ
                    r['m'] = n
                    r['model'] = m
                    inc = [(y[arr(key)] - y[arr('removed')]).sum(1) / 100
                           for y in x]
                    obs = [u[b] + w for u, w in zip(origin, inc)]
                    z, j = score(obs, k, cent)
                    r['obs_M'] = np.linalg.norm(obs[0] - rc[k], axis=1)
                    r['matched_cos'] = (inc[0] *
                                        dirs).sum(1) / norm / np.linalg.norm(
                                            inc[0], axis=1)
                    add(r, z, j, a)
                    if typ == 'Hard':
                        ref = hist[(hist.model == m) & (hist.selector == sel) &
                                   (hist.m == n) & (hist.group == 'Hard')]
                        np.testing.assert_allclose(r.s, ref.s, atol=1e-10)
                    out.append(r)
    f = pd.concat(out, ignore_index=True)
    put(A / 'matched_events.parquet', f)
    metrics = ['s', 's_q', 's_alarm', 'obs_GS', 'matched_cos']
    w = np.random.default_rng(9109).multinomial(40,
                                                np.ones(40) / 40, 10000) / 40
    for (sel, m, n), u in f.groupby(['selector', 'model', 'm']):
        r = u.groupby(['cluster', 'base',
                       'group'])[metrics].mean().groupby(['cluster',
                                                          'group']).mean()
        for l in metrics:
            z = r[l].unstack()
            x = z.Hard - z.Matched
            lo, hi = np.quantile(w @ x.values, [.025, .975])
            sm.append(
                dict(selector=sel,
                     model=m,
                     m=n,
                     metric=l,
                     Hard=z.Hard.mean(),
                     Matched=z.Matched.mean(),
                     difference=x.mean(),
                     lo=lo,
                     hi=hi,
                     clusters=len(x),
                     valid=len(w)))
    put(A / 'matched.csv', sm)


if __name__ == '__main__': main()
