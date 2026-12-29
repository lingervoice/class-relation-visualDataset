import numpy as np
from pathlib import Path
import ctypes

fn = ctypes.CDLL(str((Path(__file__).with_name('batch.so')).absolute())).batch
fn.argtypes = [ctypes.c_int] * 2 + [
    np.ctypeslib.ndpointer(float, flags='C_CONTIGUOUS')
] * 2


def fit(G):
    if G.ndim != 3 or G.shape[1] != G.shape[2] or not 4 <= G.shape[1] <= 25:
        raise ValueError("Unsupported Gram shape")
    n, d = G.shape[:2]
    d -= 1
    out = np.zeros((n, d + 6))
    fn(n, d, np.ascontiguousarray(G, float), out)
    loss = out[:, d:d + 3]
    bad = (out[:, -1] < 0) | (loss[:, 0] > loss[:, 1:].min(1) + 1e-7) | (
        loss.min(1) < -1e-7)
    if np.any(out[:, -1]):
        print('ridge retries',
              np.count_nonzero(out[:, -1]),
              'fallback',
              bad.sum(),
              flush=True)
    for i in np.flatnonzero(bad):
        u, v = np.linalg.eigh(G[i])
        X = np.sqrt(np.maximum(u, 0))[:, None] * v.T
        from .fallback import fit as ref
        S = X[:, :d - 2]
        V = X[:, d - 2:d]
        y = X[:, d]
        a, J = ref(y, S, V, 0)
        b, Js = ref(y, S, V[:, :0], 0)
        _, Jv = ref(y, S[:, :0], V, 0)
        out[i, :d + 4] = np.r_[a, J, Js, Jv, b.sum()]
    assert np.isfinite(out).all(
    ) and out[:, :d].min() >= 0 and out[:, :d - 2].sum(1).max() <= 1 + 1e-7
    assert (loss[:, 0] <= loss[:, 1:].min(1) + 1e-7).all()
    return out


def evidence(loss):
    return np.sqrt(np.maximum(0, loss[:, [2, 1]] - loss[:, :1]))


def gram(q, r, k):
    # r is [runs,classes,states,features]. Row order is source, JPEG, blur, observation.
    mu = r[:, k, :1]
    x = np.concatenate(
        [np.delete(r[:, :, 0], k, 1) - mu, r[:, k, 1:] - mu, q[:, None] - mu],
        axis=1)
    return x @ x.transpose(0, 2, 1)


def fixed_gram(x, r, k):
    u = r[k, 0]
    a = np.concatenate([np.delete(r[:, 0], k, 0) - u, r[k, 1:] - u])
    b = x - u
    H = np.empty((len(x), len(a) + 1, len(a) + 1))
    H[:, :-1, :-1] = a @ a.T
    H[:, -1, :-1] = H[:, :-1, -1] = b @ a.T
    H[:, -1, -1] = (b * b).sum(1)
    return H


def draw(c, r, a, n, kind, stream=0):
    # 500 independent scale indices followed by 1000 cutoff indices.
    m = r + a if kind == 3 else a
    out = []
    for size, key in [(500, 61001), (1000, 61002)]:
        rng = np.random.default_rng(key + 2 * stream)
        if kind in (0, 3):
            t = np.stack([
                rng.random(
                    (size, m)).argsort(1)[:, :n + (r if kind == 3 else 0)]
                for _ in range(c)
            ],
                         axis=1)
            x = t[:, :, :n]
            y = t[:, :, n:]
        else:
            x = rng.integers(a, size=(size, c, n))
            y = rng.integers(r, size=(size, c, r)) if kind == 2 else np.empty(
                (size, c, 0), int)
        out.append((x, y))
    return [np.concatenate(z).astype('i2') for z in zip(*out)]


def means(R, A, index, kind):
    x, y = index
    n, c = x.shape[:2]
    a = np.concatenate([R, A], 1) if kind == 3 else A
    r = a if kind == 3 else R

    def pool(data, ix):
        b = np.zeros((n, len(data)))
        np.add.at(b, (np.arange(n)[:, None], ix), 1 / ix.shape[1])
        return (b @ data.reshape(len(data), -1)).reshape(n, *data.shape[1:])

    Q = np.stack([pool(a[k, :, 0], x[:, k]) for k in range(c)], 1)
    M = np.stack([pool(r[k], y[:, k])
                  for k in range(c)], 1) if y.shape[-1] else np.broadcast_to(
                      R.mean(1), (n, c, *R.shape[2:]))
    return Q, M
