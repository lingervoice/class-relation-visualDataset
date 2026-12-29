from .base import *


def records():
    f = A / 'donor_manifest.parquet'
    assert sha(f) == read(A / 'lock.json')['sha']
    h = pd.read_parquet(f)
    assert (h.slot.to_numpy().reshape(-1, 4) == np.arange(4)).all()
    parts = []
    for n in [1, 2, 4]:
        s = h.iloc[::4, :8].copy()
        s['m'] = n
        for col in ['position', 'removed', 'donor', 'above']:
            s[col] = list(h[col].values.reshape(-1, 4)[:, :n])
        parts.append(s)
    return pd.concat(parts, ignore_index=True)


def add(df, z, j, a):
    idx = df.k.to_numpy()
    base = df.base.to_numpy()
    q = a['q'][idx]
    t = a['t']
    b = flags(z, q, t)
    prev = a['b'][base, idx]
    batch = a['b'][base].copy()
    batch[np.arange(len(df)), idx] = b
    for h, l in enumerate('sv'):
        df[l] = z[:, h]
        df[l + '_q'] = z[:, h] / q[:, h]
        df[l + '_cut'] = np.maximum(q[:, h] * t, 1e-7) + 1e-10
        df[l + '_margin'] = df[l] - df[l + '_cut']
        df[l + '_alarm'] = b[:, h].astype(int)
        df['before_' + l] = a['z'][base, idx, h]
    df['state'] = b @ [1, 2]
    df['original'] = prev @ [1, 2]
    df['batch'] = batch.any((1, 2)).astype(int)
    df['batch_before'] = a['b'][base].any((1, 2)).astype(int)
    for l, v in [('persistent', b[:, 0] & prev[:, 0]),
                 ('onset', b[:, 0] & ~prev[:, 0]),
                 ('resolved', ~b[:, 0] & prev[:, 0]), ('initial', prev[:, 0])]:
        df[l] = v.astype(int)
    for i, h in enumerate(['SV', 'S', 'V']):
        df['obs_J' + h] = j[:, i]
        df['obs_C' + h] = 1 - j[:, i] / df.obs_M.pow(2).replace(0, np.nan)
    df['obs_GS'] = df.obs_CSV - df.obs_CV
    err = abs(df.s**2 - df.obs_M**2 * df.obs_GS.fillna(0))
    assert err.max() < 1e-10
    df['identity_err'] = err
    return df


def run(m):
    t0 = time.time()
    f = A / (m + '.parquet')
    if f.exists(): return
    g, ids = plans()
    x = features(m)
    cent = reference(panel(m))[2]
    a = clean(m)
    I = np.arange(120)
    k = g.k.values
    base = [np.stack([v[z].mean(0) for z in ids[I, k]]) for v in x]
    cl = g[['j', 'k', 'cluster']].copy()
    cl['base'] = I
    cl['group'] = 'Clean'
    cl['m'] = 0
    cl['base_batch_id'] = g.event
    cl['selector'] = 'shared'
    cl['repeat'] = -1
    cl['obs_M'] = np.linalg.norm(base[0] - cent[0][k, 0], axis=1)
    add(cl, a['z'][I, k], a['j'][I, k], a)
    d = records()
    parts = []
    checks = []
    for n in [1, 2, 4]:
        v = d[d.m == n].copy().reset_index(drop=True)
        b = v.base.values
        k = v.k.values
        j = v.j.values
        donor, removed, pos = [
            np.stack(v[h]) for h in ['donor', 'removed', 'position']
        ]
        assert (donor // 600 == np.where(v.group == 'Semantic', j,
                                         k)[:, None]).all()
        assert (ids[b[:, None], k[:, None], pos] == removed).all()
        for name, rows in v.groupby(['base', 'repeat']):
            assert (pos[rows.index] == pos[rows.index[0]]).all()
        assert (np.diff(np.sort(donor, 1), axis=1) > 0).all()
        inc = [(y[donor] - y[removed]).sum(1) / 100 for y in x]
        obs = [mu[b] + u for mu, u in zip(base, inc)]
        z, J0 = score(obs, k, cent)
        v['obs_M'] = np.linalg.norm(obs[0] - cent[0][k, 0], axis=1)
        directions = cent[0][:, 0]
        D0 = directions[None] - directions[:, None]
        den = np.linalg.norm(D0, axis=2)
        unit = D0 / np.where(den == 0, 1, den)[:, :, None]
        w = inc[0]
        norm = np.linalg.norm(w, axis=1)
        cos = np.einsum('nd,nkd->nk', w, unit[k]) / np.where(
            norm == 0, np.nan, norm)[:, None]
        ii = np.arange(len(k))
        cos[ii, k] = -np.inf
        v['inc_M'] = norm
        v['inc_cos'] = cos[ii, j]
        v['inc_max'] = cos.max(1)
        v['inc_class'] = np.where(norm > 0, cos.argmax(1), np.nan)
        add(v, z, J0, a)
        for group, h in v.groupby('group'):
            for i in rng(30, n, ord(group[0])).choice(h.index,
                                                      4,
                                                      replace=False):
                bs = ids[b[i]].copy()
                bs[k[i], pos[i]] = donor[i]
                assert len(np.unique(bs)) == 2000
                full = [y[bs].mean(1) for y in x]
                zz, _ = score(full, np.arange(20), cent)
                test = a['z'][b[i]].copy()
                test[k[i]] = z[i]
                err = abs(zz - test).max()
                assert err < 1e-9 and np.array_equal(
                    flags(zz, a['q'], a['t']), flags(test, a['q'], a['t']))
                checks.append(dict(model=m, m=n, group=group, row=i, err=err))
        v['historical'] = np.isin(donor, [3159, 10505, 10407, 2290]).any(1)
        v['above_rate'] = np.stack(v.above).mean(1)
        parts.append(v.drop(columns='above'))
    result = pd.concat([cl] + parts, ignore_index=True)
    result['model'] = m
    result['review'] = 'unreviewed'
    put(C / f'increment_{m}.csv', checks)
    put(f, result)
    print(m, len(result), time.time() - t0, flush=True)


if __name__ == '__main__':
    import multiprocessing as mp
    with mp.Pool(3) as pool:
        pool.map(run, models)
    put(
        A / 'paired_events.parquet',
        pd.concat([pd.read_parquet(A / (m + '.parquet')) for m in models],
                  ignore_index=True))
