from .base import *


def calibrate(R, U, ix):
    z = np.empty((1500, 20, 2))
    for s in range(0, 1500, 125):
        sl = slice(s, s + 125)
        for j, (r, a) in enumerate(zip(R, U)):
            q, y = means(r, a, [v[sl] for v in ix], 3)
            for k in range(20):
                h = fit(gram(q[:, k], y, k))
                assert not h[:, -1].any()
                z[sl, k, j] = evidence(h[:, -6:-3])[:, j]
    return z


def replay(m):
    t0 = time.time()
    p = panel(m)
    g, ids = plans()
    R, U, cent = reference(p)
    ix = draw(20, 200, 150, 100, 3)
    prev = load(D / f'calibration/indices/{p}.npz')
    for v, k in zip(ix, ['query', 'reference']):
        assert (v == prev[k]).all()
    assert np.diff(np.sort(np.concatenate(ix, 2), 2), axis=2).min() > 0
    hist = load(D / f'calibration/{p}.npz')
    z = calibrate(R, U, ix)
    q, t, mx = calib(z)
    np.testing.assert_allclose(z, hist['z'][:, :, 0], atol=1e-9)
    np.testing.assert_allclose(q, hist['q'][:, 0], atol=1e-10)
    assert abs(t - hist['t'][0]) < 1e-10
    q, t = hist['q'][:, 0], hist['t'][0]
    x = features(m)
    mu = [np.stack([v[i].mean(1) for i in ids]) for v in x]
    s, j = score([v.reshape(2400, -1) for v in mu],
                 np.tile(np.arange(20), 120), cent)
    s = s.reshape(120, 20, 2)
    b = flags(s, q, t)
    old = load(D / f'predictions/{p}.npz')
    rows = old['graph'][truth(p).y == 0]
    assert np.array_equal(g.event,
                          old['event'][truth(p).y == 0]) and np.array_equal(
                              b, old['flag'][rows, 0])
    err = abs(old['z'][rows, 0] - s).max()
    assert err < 1e-9
    for k in range(20):
        a, _ = solve([v[ids[:, k, ::-1]].mean(1) for v in x], k, cent)
        np.testing.assert_allclose(a, s[:, k], atol=1e-9)
    if m == V:
        assert np.bincount((b @ [1, 2]).ravel(),
                           minlength=4).tolist() == [2282, 116, 2, 0]
        assert np.bincount(b.any(2).sum(1)).tolist() == [36, 57, 20, 7]
        assert b[:, [17, 5, 3]].any(2).sum() == 77 and b.any(1).sum(
            0).tolist() == [83, 2] and b.any(1).all(1).sum() == 1
    a = pd.read_csv(Path('results/main/main.csv')).query(
        "panel==@p and method=='Full' and point=='fixed'").iloc[0]
    n = b.any((1, 2)).sum()
    assert n == a.alarm_batches == {'R50': 14, 'R18': 10, V: 84}[m]
    f = C / f'{m}.npz'
    if not f.exists():
        put(f, dict(z=s, j=j.reshape(120, 20, 3), q=q, t=t, b=b))
    return dict(model=m,
                replayed_FPs=n,
                n=120,
                events=b.any(2).sum(),
                s=b[:, :, 0].sum(),
                v=b[:, :, 1].sum(),
                maxerr=err,
                t=t,
                calerr=abs(z - hist['z'][:, :, 0]).max(),
                historical_aucS=a.raw_s_auc,
                historical_aucV=a.raw_v_auc,
                historical_top1=a.top1,
                historical_VA=a.VtoA_count,
                historical_AA=a.AtoA_count,
                seconds=time.time() - t0)


if __name__ == '__main__':
    import multiprocessing as mp
    files = list(J.glob('*')) + list(Path('mscrd').rglob('*.py')) + [
        cache(m, r) for m in models for r in ('A', 'R', 'Dp', 'E')
    ]
    if not (C / 'source_hashes.csv').exists():
        put(C / 'source_hashes.csv',
            [dict(file=f.name, sha=sha(f)) for f in files])
    with mp.Pool(3) as pool:
        rows = pool.map(replay, models)
    put(C / 'baseline.csv', rows)
    print(rows)
