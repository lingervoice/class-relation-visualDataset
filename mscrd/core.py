from .base import *
from .kernel import fit, gram, means, draw, evidence, fixed_gram

now = time.perf_counter
fields = 'M JSV JS JV normS normV activeS activeV violation retries incS incV'.split(
)


def shift(dp, dl):
    return np.column_stack([np.linalg.norm(v, axis=-1) for v in [dp, dl]])


def evaluate(g, shared=True):
    di = []
    for h in g:
        f = fit(h)
        k = h.shape[1] - 3
        J = f[:, -6:-3]
        co = f[:, :-6]

        def norm(z):
            return np.sqrt(
                np.maximum(
                    0, np.einsum('ni,nij,nj->n', co[:, z], h[:, z, z], co[:,
                                                                          z])))

        assert J.min() > -1e-8 and np.max(J[:, 0] - J[:, 1:].min(
            1)) < 1e-8 and (J[:, 1:].max(1) - h[:, -1, -1]).max() < 1e-8
        di.append(np.c_[np.sqrt(h[:, -1, -1]), J,
                        norm(slice(0, k)),
                        norm(slice(k, k + 2)), (co[:, :k] > 1e-10).sum(1),
                        (co[:, k:] > 1e-10).sum(1),
                        np.maximum(0, co[:, :k].sum(1) - 1), f[:, -1],
                        J[:, 2] - J[:, 0], J[:, 1] - J[:, 0]])
    p, l = di
    v = np.stack([
        np.c_[p[:, 10], l[:, 11]].clip(min=0)**.5, np.c_[p[:, 0], l[:, 0]],
        np.c_[p[:, 4], l[:, 5]],
        evidence(p[:, 1:4]), p[:, 4:6],
        evidence(p[:, 1:4] + l[:, 1:4]),
        evidence(fit(g[0] + g[1])[:, -6:-3]) if shared else np.zeros(
            (len(p), 2))
    ], 1)
    assert np.array_equal(v[:, 0, 0], v[:, 3, 0]) and np.array_equal(
        v[:, 2, 0], v[:, 4, 0])
    return v, np.stack(di, 1)


def pool(p, r):
    x = load(W / f'{p}_{r}.npz')
    K = 20 if p.startswith('F') else 10
    assert np.array_equal(x['index'],
                          np.argwhere(np.ones((len(x['P']) // 3, 3))))
    return [x[b].reshape(K, -1, 3, x[b].shape[-1]).astype(float) for b in 'PL']


def scale(p):
    return [load(params(p))['h' + b] for b in 'PL']


def reference(p):
    h = scale(p)
    R = pool(p, 'R')
    A = pool(p, 'A')
    for b, u in zip('PL', R):
        np.testing.assert_allclose(u.mean(1),
                                   load(params(p))[b].reshape(len(u), 3, -1),
                                   atol=1e-8,
                                   rtol=1e-6)
    return [v / s
            for v, s in zip(R, h)], [v / s for v, s in zip(A, h)
                                     ], [v.mean(1) / s for v, s in zip(R, h)]


def calibrate(R, A, ix, tag='', fix=False):
    K = len(R[0])
    n = len(ix[0])
    scores = np.empty((n, K, 7, 2))
    detail = np.empty((n, K, 2, len(fields)))
    mom = np.empty((n, K, 2))
    for start in list(range(0, min(n, 500), 250)) + list(range(500, n, 250)):
        t = now()
        sl = slice(start, start + 250)
        data = []
        for r, a in zip(R, A):
            if fix:
                q, _ = means(r, a, [x[sl] for x in ix], 2)
                y = np.broadcast_to(r.mean(1), (len(q), K, 3, r.shape[-1]))
            else:
                q, y = means(r, a, [x[sl] for x in ix], 3)
            data.append((q, y))
        for k in range(K):
            g = [gram(q[:, k], y, k) for q, y in data]
            scores[sl, k], detail[sl, k] = evaluate(g)
            np.testing.assert_allclose(
                shift(*[q[:, k] - y[:, k, 0] for q, y in data]),
                scores[sl, k, 1],
                atol=1e-12)
            mom[sl, k] = data[0][0][:, k, [k, k + K]]
        if tag: timer(tag, 'B1' if start < 500 else 'B2', t, rounds=len(q))
    return scores, detail, mom


def cutoff(z):
    raw = np.sort(z[:500], axis=0)[475]
    q = np.maximum(1e-7, raw)
    mx = (z[500:] / q).max((1, 3))
    t = np.sort(mx, axis=0)[950]
    return dict(raw=raw, q=q, t=t, mx=mx)


def packed(p, org, state, extra=False):
    a = load(W / f'{p}_E.npz')
    parts = [a]
    if extra: parts.append(load(W / f'{p}_extra.npz'))
    ix = np.full((12000 if p.startswith('F') else 24000, 3), -1)
    offset = 0
    for u in parts:
        ix[tuple(u['index'].T)] = np.arange(len(u['P'])) + offset
        offset += len(u['P'])
    ids = ix[org, state]
    assert ids.min() >= 0
    outs = []
    for b, s in zip('PL', scale(p)):
        x = np.concatenate([v[b] for v in parts])
        outs.append(
            np.concatenate([
                x[z].mean(1, dtype=float)
                for z in np.array_split(ids, 1 + len(ids) // 160)
            ]) / s)
    return outs


def score(x, obs, cent):
    z = np.empty((len(obs), 7, 2))
    d = np.empty((len(obs), 2, len(fields)))
    for k in np.unique(obs):
        i = np.where(obs == k)[0]
        z[i], d[i] = evaluate(
            [fixed_gram(u[i], r, k) for u, r in zip(x, cent)])
        np.testing.assert_allclose(
            shift(*[u[i] - r[k, 0] for u, r in zip(x, cent)]),
            z[i, 1],
            atol=1e-12)
    return z, d


def flags(z, q, t):
    return z > np.maximum(q * t, 1e-7) + 1e-10


def run(p):
    out = D / 'predictions' / f'{p}.npz'
    cal = D / 'calibration' / f'{p}.npz'
    if out.exists() and out.with_suffix('.json').exists():
        assert read(out.with_suffix('.json'))['sha'] == sha(out)
        return
    t0 = now()
    R, A, cent = reference(p)
    K, r = R[0].shape[:2]
    ix = draw(K, r, A[0].shape[1], 100, 3)
    assert (np.diff(np.sort(np.concatenate(ix, 2), axis=2), axis=2) > 0).all()
    save(D / 'calibration/indices' / f'{p}.npz',
         dict(query=ix[0], reference=ix[1]))
    timer(p, 'reference', t0)
    print(p, 'smoke', flush=True)
    calibrate(R, A, [x[:3] for x in ix])
    if not cal.exists():
        z, di, mom = calibrate(R, A, ix, p)
        cuts = cutoff(z)
        save(cal, dict(**cuts, z=z, detail=di, mom=mom))
    else:
        cuts = load(cal)
    print(p, 'frozen', flush=True)
    save(cal.with_suffix('.json'), dict(sha=sha(cal)))
    if not (W / f'{p}_E.npz').exists():
        raise FileNotFoundError('Run extraction first')
    a = load(priv(p))
    x = packed(p, a['original'], a['state'])
    obs = a['obs']
    graph = a['graph']
    ids = a['event'] if 'event' in a else np.array([
        dig((a['original'][g].astype('int64') * 32 + a['state'][g]).tobytes())
        for g in graph
    ])
    assert len(set(ids)) == len(graph) and (obs[graph] == np.arange(K)).all()
    t0 = now()
    z, di = score(x, obs, cent)
    timer(p, 'joint', t0, batches=len(graph))
    q = cuts['q']
    t = cuts['t']
    assert np.array_equal(q[:, 0, 0], q[:, 3, 0]) and np.array_equal(
        q[:, 2, 0], q[:, 4, 0])
    flag = flags(z, q[obs], t[None, :, None])
    save(
        out,
        dict(event=ids,
             z=z,
             detail=di,
             obs=obs,
             graph=graph,
             flag=flag,
             q=q,
             t=t))
    save(out.with_suffix('.json'), dict(sha=sha(out), cal=sha(cal)))
    print(p, 'sealed', flush=True)


if __name__ == '__main__':
    for p in sys.argv[1:] or panels:
        run(p)
