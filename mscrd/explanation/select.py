from .base import *


def choose():
    assert (C / 'baseline.csv').exists()
    g, ids = plans()
    out = []
    stats = []
    counts = []
    hard = set()
    random = set()
    for i, m in enumerate(models):

        def prob(r):
            a = load(cache(m, r))
            p = a['P'][a['index'][:, 1] == 0, :20].reshape(20, -1, 20)
            return 1 - np.stack([v[:, k] for k, v in enumerate(p)])

        dp = prob('Dp')
        e = prob('E')
        assert dp.shape == (20, 75)
        th = np.sort(dp, axis=1)[:, 71]
        for k, x in enumerate(e):
            mask = x > th[k]
            stats.append(
                dict(selector=m,
                     k=k,
                     n_dp=75,
                     threshold=th[k],
                     ties_dp=(dp[k] == th[k]).sum(),
                     ties_E=(x == th[k]).sum(),
                     eligible=mask.sum(),
                     **{
                         'hard' + str(q):
                         np.percentile(x[mask], q) if mask.any() else np.nan
                         for q in [0, 25, 50, 75, 95, 100]
                     }))
        for b, row in g.iterrows():
            k, j = row.k, row.j
            outside = lambda l: np.setdiff1d(
                np.arange(600) + 600 * l, ids[b, l])
            same = outside(k)
            other = outside(j)
            cand = same[e[k, same % 600] > th[k]]
            counts.append(
                dict(selector=m,
                     base=b,
                     j=j,
                     k=k,
                     available=len(cand),
                     **{f'm{n}': len(cand) >= n
                        for n in (1, 2, 4)}))
            for h in range(10):
                pos = rng(1, b, h).permutation(100)[:4]
                for name, pool, key in [('Random', same, 2),
                                        ('Semantic', other, 3),
                                        ('Hard', cand, 4)]:
                    donors = rng(
                        key, b, h,
                        i if name == 'Hard' else 0).permutation(pool)[:4]
                    assert not np.isin(donors, ids[b]).any()
                    for l, id0 in enumerate(donors):
                        if l >= len(cand) and (l >= 2 or len(cand) == 0):
                            continue
                        if l >= 2 and len(cand) < 4: continue
                        if name == 'Hard': hard.add(id0)
                        if name == 'Random': random.add(id0)
                        out.append(
                            dict(selector=m,
                                 base=b,
                                 base_batch_id=row.event,
                                 cluster=row.cluster,
                                 j=j,
                                 k=k,
                                 repeat=h,
                                 group=name,
                                 slot=l,
                                 position=pos[l],
                                 donor=id0,
                                 removed=ids[b, k, pos[l]],
                                 difficulty=e[id0 // 600, id0 % 600],
                                 above=e[id0 // 600, id0 % 600] >
                                 th[id0 // 600]))
    d = pd.DataFrame(out)
    put(A / 'selector_manifest.csv', stats)
    put(A / 'availability.csv', counts)
    put(A / 'donor_manifest.parquet', d)
    put(A / 'lock.json', dict(sha=sha(A / 'donor_manifest.parquet'),
                              seed=seed))
    print(pd.DataFrame(stats).groupby('selector').eligible.describe())
    print(pd.DataFrame(counts).groupby('selector').min(numeric_only=True))
    print(len(hard), len(random))


if __name__ == '__main__': choose()
