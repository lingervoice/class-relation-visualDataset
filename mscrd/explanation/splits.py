from .base import *


def main():
    assert (A / 'paired_events.parquet').exists()
    sf = pd.read_csv(J / 'split.csv.gz')
    source = np.concatenate([
        sf.query('role==@r').path.str.split('/').str[0].values
        for r in ['E', 'A']
    ])
    assert len(source) == 15000
    g, ids = plans()
    o = ids % 600
    ext = []
    for z in g.itertuples():
        gen = np.random.default_rng([z.seed, z.k, z.j])
        ext.append([gen.permutation(600)[:120] for _ in range(20)])
    ext = np.array(ext)
    assert np.array_equal(ext[:, :, :100], o)
    parts = []
    out = []
    h = []
    for r in range(51):
        rows = []
        common = []
        for k in range(20):
            e = np.arange(k * 600, (k + 1) * 600)
            a = np.arange(k * 150, (k + 1) * 150) + 12000
            pool = np.r_[a, e]
            gen = rng(201, r, k)
            if r:
                sub = []
                rest = []
                for key in ['train', 'val']:
                    perm = gen.permutation(pool[source[pool] == key])
                    n = (source[a] == key).sum()
                    sub.extend(perm[:n])
                    rest.extend(perm[n:])
                aa = rng(202, r, k).permutation(sub)
                ee = rng(203, r, k).permutation(rest)
                assert not np.array_equal(np.sort(aa), a)
            else:
                aa, ee = a, e
            assert len(aa) == 150 and len(ee) == 600 and np.array_equal(
                np.sort(np.r_[aa, ee]), np.sort(pool))
            assert (source[aa] == 'val').sum() == (source[a] == 'val').sum()
            ii = np.intersect1d(ee, e)
            assert len(ii) >= 450
            common.append(
                np.stack([
                    rng(204, r, k, b).permutation(ii)[:100] for b in range(120)
                ]))
            rows.append(np.r_[aa, ee])
        q = np.array(rows, dtype='int16')
        ci = np.array(common, dtype='int16').transpose(1, 0, 2)
        parts.append(
            pd.DataFrame(
                dict(split_id=r,
                     k=np.repeat(np.arange(20), 750),
                     position=np.tile(np.arange(750), 20),
                     image_id=q.ravel(),
                     source=source[q.ravel()],
                     role=np.tile(['A'] * 150 + ['E'] * 600, 20))))
        out.append(q)
        h.append(ci)
    out = np.array(out)
    h = np.array(h)
    put(B / 'split_manifest.parquet', pd.concat(parts, ignore_index=True))
    put(
        B / 'templates.npz',
        dict(members=out,
             common=h,
             order=ext.astype('int16'),
             r0=np.stack([rng(205, k).permutation(600) for k in range(20)])))
    for i in range(4):
        ix = draw(20, 200, 150, 100, 3, 0 if not i else 202600 + i)
        assert (np.diff(np.sort(np.concatenate(ix, 2), 2), axis=2) > 0).all()
        put(B / f'ix{i}.npz', dict(query=ix[0], reference=ix[1]))
    put(B / 'lock.json', {x.name: sha(x) for x in B.iterdir() if x.is_file()})
    put(B / 'split_hashes.csv', [
        dict(split_id=i, members=digest(x), common=digest(h[i]))
        for i, x in enumerate(out)
    ])


if __name__ == '__main__': main()
