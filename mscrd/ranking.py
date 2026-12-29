from .metrics import *


def weighted(w, c, y, x):
    idx = np.argsort(-x)
    u = np.flatnonzero(np.r_[np.diff(x[idx]) != 0, True])
    pos = y[idx]
    out = []
    for t in np.array_split(w, 80):
        z = t[:, c[idx]]
        P = (z * pos).cumsum(1)[:, u]
        N = z.cumsum(1)[:, u] - P
        dp = np.diff(P, axis=1, prepend=0) / P[:, [-1]]
        auc = 1 - (dp *
                   (N - .5 * np.diff(N, axis=1, prepend=0))).sum(1) / N[:, -1]
        ap = (dp * P / np.maximum(1, P + N)).sum(1)
        out.append(np.c_[auc, ap])
    return np.concatenate(out).T


def run(p):
    d, a = loadpred(p)
    w = weights(d)
    r = {}
    rows = []
    for i, m in enumerate(methods):
        z = a['z'][a['graph'], i]
        q = a['q'][:, i]
        b = ranking(d, z, q)
        r[m] = {}
        for j, k in enumerate('sv'):
            y = d.y.values % 2 if j == 0 else d.y.values >= 2
            for name, v in [('raw', z), ('ratio', z / q)]:
                for stat, x in zip(['auc', 'AP'],
                                   weighted(w, d.cluster.values, y,
                                            v[np.arange(len(d)), d.k, j])):
                    key = name + '_' + k + '_' + stat
                    assert abs(b[key] - x[0]) < 1e-10
                    r[m][key] = x
                    rows.append(
                        dict(panel=p,
                             method=m,
                             metric=key,
                             positive=y.sum(),
                             negative=len(y) - y.sum(),
                             **bounds(x)))
    for key in b:
        vals = []
        for l, h in [('Full', 'Shift-only'), ('Full', 'Multi-Norm'),
                     ('P-only', 'Norm'), ('Full', 'P-only'),
                     ('Multi-Norm', 'Norm'), ('Full', 'Pooled')]:
            delta = r[l][key] - r[h][key]
            vals.append(delta)
            rows.append(
                dict(panel=p,
                     contrast=l + ' minus ' + h,
                     metric=key,
                     **bounds(delta)))
        rows.append(
            dict(panel=p,
                 contrast='interaction',
                 metric=key,
                 **bounds(vals[1] - vals[2])))
    save(D / f'ablation/{p}_ranking.csv', rows)
    print(p, flush=True)


if __name__ == '__main__':
    for p in panels:
        run(p)
