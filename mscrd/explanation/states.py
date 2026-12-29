from .e2 import *
from mscrd.metrics import evaluate, ranking


def prepare():
    a = load(H / 'private.npz')
    ids = a['original']
    st = a['state']
    obs = a['obs']
    tpl = load(B / 'templates.npz')
    assert (obs[a['graph']] == np.arange(20)).all()
    d = truth(panel('R18'))
    g, _ = plans()
    for r in range(1, 51, 5):
        E = tpl['members'][r, :, 150:].ravel()
        assert len(np.unique(E)) == 12000
        assert (E[ids[a['graph'][d.y == 0]]] == E.reshape(
            20, 600)[np.arange(20)[None, :, None],
                     tpl['order'][:, :, :100]]).all()
    for m in models:
        v = bank(m)
        cent = reference(panel(m))[2]
        for r in [0, *range(1, 51, 5)]:
            f = B / 'parts' / f'all_{m}_{r}.npz'
            if f.exists(): continue
            t0 = time.time()
            mapping = tpl['members'][r, :, 150:].ravel()
            x = [
                np.concatenate([
                    y[mapping[ids[i]], st[i]].mean(1)
                    for i in np.array_split(np.arange(len(obs)), 60)
                ]) for y in v
            ]
            z, _ = score(x, obs, cent)
            if r == 0:
                np.testing.assert_allclose(
                    z,
                    load(D / f'predictions/{panel(m)}.npz')['z'][:, 0],
                    atol=1e-9)
            put(f, dict(z=z, seconds=time.time() - t0))
            print(m, r, flush=True)


def result():
    a = load(H / 'private.npz')
    d = truth(panel('R18'))
    w = np.ones((1, 40))
    out = []
    for m in models:
        for r in [0, *range(1, 51, 5)]:
            stored = load(B / 'parts' / f'all_{m}_{r}.npz')
            z = stored['z'][a['graph']]
            c = load(B / 'parts' / f'{m}_{r}_0.npz')
            np.testing.assert_allclose(z[d.y == 0], c['scores'], atol=1e-9)
            s, count, *_ = evaluate(d, z, c['q'], c['t'], w)
            out.append(
                dict(model=m,
                     split_id=r,
                     seconds=stored['seconds'],
                     **count,
                     **{k: v[0]
                        for k, v in s.items()},
                     **ranking(d, z, c['q'])))
    put(B / 'all_states.csv', out)


if __name__ == '__main__': prepare()

if __name__ == '__main__' and not (B / 'all_states.csv').exists(): result()
