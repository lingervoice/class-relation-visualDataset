from .base import *
from .baseline import calibrate
import multiprocessing as mp


def bank(m):
    x = load(cache(m, 'A'))
    allv = [load(cache(m, s)) for s in ['E', 'extra']]
    idx = np.concatenate([b['index'] for b in allv])
    assert len(np.unique(idx[:, 0] * 3 + idx[:, 1])) == len(idx) == 36000
    vals = []
    for key, h in zip('PL', scale(panel(m))):
        u = np.empty((15000, 3, len(x[key][0])))
        u[tuple(idx.T)] = np.concatenate([v[key] for v in allv])
        u[12000:] = x[key].reshape(3000, 3, -1)
        u /= h
        vals.append(u)
    return vals


def query(v, cent, ids):
    assert ids.shape == (120, 20, 100)
    x = [
        np.concatenate([u[a, 0].mean(2) for a in np.array_split(ids, 12)])
        for u in v
    ]
    return np.stack(
        [solve([y[:, k] for y in x], k, cent)[0] for k in range(20)], axis=1)


def job(key):
    m, r, i = key
    f = B / 'parts' / f'{m}_{r}_{i}.npz'
    members = tpl['members'][r]
    sig = dig((keys[m] + digest(members) + str(i) + locks['ix%d.npz' % i] +
               locks['templates.npz']).encode())
    if f.exists():
        assert load(f)['key'] == sig
        return
    start = time.time()
    R, cent, v = banks[m]
    ids = members[:, 150:]
    ki = np.arange(20)[None, :, None]
    original = ids[ki, tpl['order'][:, :, :100]]
    data = {}
    if i or r:
        z = calibrate(R, [u[members[:, :150]] for u in v], indices[i])
        q, t, mx = calib(z)
        data.update(z=z, mx=mx)
    else:
        a = clean(m)
        q, t = a['q'], a['t']
    cal = time.time() - start
    if not i:
        scores = query(v, cent, original)
        data.update(scores=scores)
        if r:
            ic = tpl['common'][r]
            assert np.all(ic < 12000) and all(
                np.isin(ic[:, k], ids[k]).all() for k in range(20))
            data['common'] = query(v, cent, ic)
        else:
            np.testing.assert_allclose(scores, a['z'], atol=1e-9)
            data['template'] = query(
                v, cent, ids[ki, tpl['r0'][ki, tpl['order'][:, :, :100]]])
        if r in [0, 1, 11, 21, 31, 41]:
            for l in range(1, 4):
                perm = np.stack(
                    [rng(206, l, k).permutation(600) for k in range(20)])
                data[f'query{l}'] = query(
                    v, cent, ids[ki, perm[ki, tpl['order'][:, :, :100]]])
    elapsed = time.time() - start
    put(f, dict(key=sig, q=q, t=t, cal_seconds=cal, seconds=elapsed, **data))
    print(m, r, i, round(elapsed, 2), flush=True)


def main():
    global tpl, locks, banks, indices, keys
    locks = read(B / 'lock.json')
    for name, h in locks.items():
        assert sha(B / name) == h
    tpl = load(B / 'templates.npz')
    indices = [list(load(B / f'ix{i}.npz').values()) for i in range(4)]
    banks = {}
    keys = {}
    for m in models:
        R, _, cent = reference(panel(m))
        v = bank(m)
        banks[m] = R, cent, v
        keys[m] = dig(''.join(
            sha(x) for x in [
                params(panel(m)),
                head(panel(m)), J / 'protocol.json', X / 'baseline.py', X /
                'e2.py', *[cache(m, s) for s in ['R', 'A', 'E', 'extra']]
            ]).encode())
    print('banks ready', flush=True)
    with mp.get_context('fork').Pool(int(os.getenv('WORKERS', '9'))) as pool:
        for tasks in [[(m, r, 0) for r in range(3) for m in models],
                      [(m, r, 0) for r in range(3, 51) for m in models],
                      [(m, r, i) for r in [0, 1, 11, 21, 31, 41]
                       for i in range(1, 4) for m in models]]:
            pool.map(job, tasks, chunksize=1)
            print('completed', len(tasks), flush=True)


if __name__ == '__main__': main()
