from .core import *
from .metrics import truth, weights, evaluate as measure, bounds


def design(p, n):
    f = p.startswith('F')
    K = 20 if f else 10
    N = 600 if f else 2400
    d = truth(p)
    histories = set(d.event)
    rows = {}
    graphs = []
    cases = []
    labels = np.arange(K * N) // N if f else pd.read_csv(
        J / "C10_identity.csv.gz").query("role=='E'").label.values
    for row in d[d.y == 0].itertuples():
        k, j = row.k, row.j
        gen = np.random.default_rng([row.seed, k, j])
        z = np.array([
            gen.permutation(np.flatnonzero(labels == l))[:120]
            for l in range(K)
        ])

        def emit(m, v, o, t):
            x = z[:, :n].copy()
            x[k, :m] = z[j, 100:100 + m]
            st = np.zeros_like(x)
            st[k, :o] = t
            st[k, m:m + v - o] = t
            assert np.unique(x).size == x.size and (labels[x[k]] != k).sum(
            ) == m and (st > 0).sum() == v and (st[k, :m] > 0).sum() == o
            code = x * 32 + st
            event = dig(code.tobytes())
            y = int(m > 0) + 2 * int(v > 0)
            scene = 'CSVA'[y]
            if y == 3: scene += str(int(100 * o / n))
            typ = ['-', 'jpeg', 'blur'][t]
            cases.append(
                dict(event=event,
                     base=row.base,
                     k=k,
                     j=j,
                     seed=row.seed,
                     cluster=row.cluster,
                     kind=scene,
                     scene=scene + ('_' + typ if t else ''),
                     type=typ,
                     y=y,
                     pi=m / n,
                     rho=v / n,
                     gamma=o / n,
                     reused=event in histories))
            graphs.append([
                rows.setdefault((l, u.tobytes()), len(rows))
                for l, u in enumerate(code)
            ])

        emit(0, 0, 0, 0)
        M = [5, 10, 20] if f else [n // 10]
        V = [10, 20, 40] if f else [n // 5]
        for m in M:
            emit(m, 0, 0, 0)
        for t in [1, 2]:
            for v in V:
                emit(0, v, 0, t)
                for m in M:
                    for o in ([0, min(m, v)] if f else [0, m // 2, m]):
                        emit(m, v, o, t)
    data = pd.DataFrame(cases)
    assert data.event.is_unique and len(data) == (5520 if f else 2700)
    if n == 100: assert data.reused.sum() == (960 if f else 2700)
    obs = np.array([k for k, _ in rows])
    u = np.stack([np.frombuffer(a, 'int64') for _, a in rows])
    return data, dict(graph=np.asarray(graphs),
                      obs=obs,
                      original=(u // 32).astype('i2'),
                      state=(u % 32).astype('i1'))


def run(p):
    f = p.startswith('F')
    fo = D / 'extended' / ('prevalence' if f else 'sample_size')
    out = []
    bootstrap = {}
    compare = []
    R, A, cent = reference(p)
    for n in ([100] if f else [40, 60, 100]):
        d, pr = design(p, n)
        w = weights(d)
        save(fo / f'plan{n}.npz', pr)
        x = packed(p, pr['original'], pr['state'], extra=True)
        for r in ([200] if f else [200, 500, 800]):
            if f: rr = R
            else:
                ix = np.stack([
                    np.random.default_rng([11001, k]).permutation(800)[:r]
                    for k in range(10)
                ])
                if r == 800: ix.sort(axis=1)
                rr = [v[np.arange(10)[:, None], ix] for v in R]
                save(fo / f'R{r}.npz', dict(index=ix))
            z, _ = score(x, pr['obs'],
                         cent if f or r == 800 else [v.mean(1) for v in rr])
            save(fo / f'z{r}_{n}.npz', dict(z=z))
            for mode in (['original'] if f else ['nested', 'fixed_pool']):
                key = f'{mode}_{r}_{n}'
                file = fo / (key + '.npz')
                if f:
                    cal = load(D / f'calibration/{p}.npz')
                    q, t = cal['q'], cal['t']
                elif file.exists():
                    c = load(file)
                    q, t = c['q'], c['t']
                else:
                    pool0 = R if mode == 'fixed_pool' else rr
                    ids = draw(10, r, 500 + pool0[0].shape[1] - r, n, 3)
                    assert (np.diff(np.sort(np.concatenate(ids, 2), axis=2),
                                    axis=2) > 0).all()
                    c = cutoff(calibrate(pool0, A, ids, key)[0])
                    q, t = c['q'], c['t']
                    save(file, dict(**c, query=ids[0], ref=ids[1]))
                for i in ([0, 1, 2, 5] if f else [0, 1, 2]):
                    v = z[pr['graph'], i]
                    s, c, pr0, *_ = measure(d, v, q[:, i], t[i], w)
                    label = dict(panel=p,
                                 method=methods[i],
                                 protocol=mode,
                                 R=r,
                                 n=n)
                    if not f:
                        bootstrap[mode, r, n, i] = s
                        out.append(
                            dict(
                                **label, **c,
                                **{k: x[0]
                                   for k, x in s.items()}, **{
                                       k + '_' + j: v
                                       for k in ['A', 'F1', 'FAR', 'S', 'V']
                                       for j, v in bounds(s[k]).items()
                                   }))
                    else:
                        for (pi, rho, g, typ), a in d.groupby(
                            ['pi', 'rho', 'gamma', 'type']):
                            hh = pr0[a.index]
                            y = a.y.iloc[0]
                            vals = {}
                            for name, b in [('hit', hh == y),
                                            ('semantic', hh % 2 == 1),
                                            ('visual', hh >= 2)]:
                                ci = bounds(
                                    w @ np.bincount(a.cluster, weights=b) /
                                    len(hh))
                                vals[name] = ci['estimate']
                                vals[name + '_lo'] = ci['lo']
                                vals[name + '_hi'] = ci['hi']
                            out.append(
                                dict(**label,
                                     pi=pi,
                                     rho=rho,
                                     gamma=g,
                                     type=typ,
                                     truth='CSVA'[y],
                                     reused=a.reused.sum(),
                                     count=len(hh),
                                     **dict(
                                         zip('CSVA',
                                             np.bincount(hh, minlength=4))),
                                     **vals))
                print(key, flush=True)
        save(fo / f'truth{n}.parquet', d)
    if not f:
        for (mode, r, n, i), s in bootstrap.items():
            for axis, x, y in [('n', r, 100), ('R', 800, n)]:
                if (x, y) == (r, n): continue
                for k in ['F1', 'S', 'V', 'A', 'FAR']:
                    compare.append(
                        dict(mode=mode,
                             R=r,
                             n=n,
                             axis=axis,
                             method=methods[i],
                             metric=k,
                             **bounds(bootstrap[mode, x, y, i][k] - s[k])))
        save(fo / 'large_minus_small.csv', compare)
    save(fo / 'summary.csv', out)


if __name__ == '__main__': run(sys.argv[1])
