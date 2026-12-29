from mscrd.base import *
from mscrd.core import scale, reference, flags, fields, draw, gram, means, fit, fixed_gram, evidence
from mscrd.metrics import truth
from functools import lru_cache
import platform

O = D / 'explanation'
X = Path('mscrd/explanation')
T = W
A = O / 'E1'
B = O / 'E2'
C = O / 'checks'
for f in [A, B, C, O / 'logs', O / 'figures', O / 'chapters', T, B / 'parts']:
    f.mkdir(parents=True, exist_ok=True)
models = ['R50', 'R18', 'ViT-B16']
V = models[-1]
seed = read(J / "protocol.json")["seed"]


def panel(m):
    return 'F20_' + m


def rng(*keys):
    return np.random.default_rng([seed, *keys])


def put(f, x):
    if f.exists(): raise FileExistsError(f)
    save(f, x)


def cache(m, r):
    f = W / f'F20_{m}_{r}.npz'
    return f if f.exists() else T / f.name


def features(m, r='E'):
    a = load(cache(m, r))
    i = a['index'][:, 1] == 0
    assert (a['index'][i, 0] == np.arange(i.sum())).all()
    assert np.allclose(a['P'][i, 20:], a['P'][i, :20]**2)
    return [a[h][i].astype(float) / s for h, s in zip('PL', scale(panel(m)))]


def plans():
    d = truth(panel('R18'))
    g = d[d.y == 0].copy().reset_index(drop=True)
    a = load(H / 'private.npz')
    ix = a['graph'][d.y == 0]
    assert not a['state'][ix].any()
    ids = a['original'][ix].astype(int)
    assert (ids // 600 == np.arange(20)[None, :, None]).all()
    return g, ids


def clean(m):
    return load(C / f'{m}.npz')


def solve(x, k, cent):
    out = []
    for a, b in zip(x, cent):
        g = fixed_gram(a, b, k)
        v = fit(g)
        assert (v[:, -1] == 0).all()
        out.append(v[:, -6:-3])
    return np.c_[evidence(out[0])[:, 0], evidence(out[1])[:, 1]], out[0]


def score(x, obs, cent):
    z = np.empty((len(obs), 2))
    j = np.empty((len(obs), 3))
    for k in np.unique(obs):
        ix = obs == k
        z[ix], j[ix] = solve([a[ix] for a in x], k, cent)
    return z, j


def digest(a):
    return dig(np.ascontiguousarray(a).tobytes())


def calib(z):
    q = np.maximum(1e-7,
                   np.sort(z[:500], axis=0)[475])
    mx = (z[500:] / q).max((1, 2))
    t = np.sort(mx)[950]
    return q, t, mx
