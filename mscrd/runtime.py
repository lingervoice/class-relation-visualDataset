from .core import *


def single(i, x, r, ks):
    if i == 1: return shift(*[a - b[:, 0] for a, b in zip(x, r)])
    g = [
        np.concatenate([gram(a[:, k], b, k) for k in ks])
        for a, b in zip(x, r)
    ]
    if i == 6: return evidence(fit(sum(g))[:, -6:-3])
    f = list(map(fit, g))
    j = [a[:, -6:-3] for a in f]
    if i == 0: return np.stack([evidence(a)[:, b] for b, a in enumerate(j)], 1)
    if i in (3, 5): return evidence(sum(j))
    out = []
    for b, s in enumerate([slice(None, -2), slice(-2, None)]):
        k = 0 if i == 4 else b
        c = f[k][:, :-6][:, s]
        h = g[k][:, :-1, :-1][:, s, s]
        out.append(np.maximum(0, np.einsum('ni,nij,nj->n', c, h, c))**.5)
    return np.stack(out, 1)


def run(p):
    a = load(D / f'predictions/{p}.npz')
    R, A, _ = reference(p)
    K = len(R[0])
    ix = list(load(D / f'calibration/indices/{p}.npz').values())
    cal = load(D / f'calibration/{p}.npz')
    b = load(priv(p))
    data = load(W / f'{p}_E.npz')
    ids = np.full(b['need'].shape, -1)
    ids[tuple(data['index'].T)] = np.arange(len(data['P']))
    inputs = [data[k].astype(float) / s for k, s in zip('PL', scale(p))]
    sample = ids[b['original'], b['state']][a['graph'][:110]]
    rows = []
    raw = []
    for i, m in enumerate(methods):
        num = 1 if i in (3, 4) else 2
        t = now()
        cent = [r.mean(1) for r in R[:num]]
        ref = now() - t
        times = []
        for lo, hi in [(0, 500), (500, 1500)]:
            t = now()
            for st in range(lo, hi, 125):
                data = [
                    means(r, u, [v[st:st + 125] for v in ix], 3)
                    for r, u in zip(R[:num], A)
                ]
                if i == 1:
                    z = np.stack([
                        np.linalg.norm(x - y[:, :, 0], axis=-1)
                        for x, y in data
                    ], 2)
                else:
                    z = single(i, *zip(*data),
                               range(K)).reshape(K, 125, 2).transpose(1, 0, 2)
                np.testing.assert_allclose(z,
                                           cal['z'][st:st + 125, :, i],
                                           atol=1e-8)
            times.append(now() - t)
        tt = []
        for j, u in enumerate(sample):
            t = now()
            x = [v[u].mean(1) for v in inputs[:num]]
            s = now()
            z = single(i, x, cent, range(K)) if i == 1 else single(
                i, [v[None] for v in x], [v[None] for v in cent], range(K))
            w = now()
            flag = flags(z, a['q'][:, i], a['t'][i])
            risk = (z / a['q'][:, i]).max(1)
            order = risk.argsort()
            end = now()
            np.testing.assert_allclose(z, a['z'][a['graph'][j], i], atol=1e-8)
            if j >= 10:
                tt.append(np.array([s - t, w - s, end - w, end - t]) * 1000)
        names = ['aggregate', 'score_fit', 'decide', 'total']
        rows.append(
            dict(panel=p,
                 method=m,
                 K=K,
                 n=100,
                 ref_s=ref,
                 B1_s=times[0],
                 B2_s=times[1],
                 rss_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss /
                 1024,
                 **{
                     k + str(q) + '_ms': v
                     for q in [50, 95]
                     for k, v in zip(names, np.percentile(tt, q, axis=0))
                 }))
        raw.extend([
            dict(panel=p, method=m, batch=j + 10, **dict(zip(names, u)))
            for j, u in enumerate(tt)
        ])
        print(p, m, flush=True)
    for n, x in [('cost', rows), ('online', raw)]:
        save(D / f'extended/runtime/{p}_{n}.csv', x)


if __name__ == '__main__':
    for p in panels[:2]:
        run(p)
