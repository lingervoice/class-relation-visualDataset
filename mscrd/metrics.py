from .base import *
from sklearn.metrics import roc_auc_score, average_precision_score


def truth(p):
    f = p.startswith('F')
    d = pd.read_csv(H / 'truth.csv' if f else D / 'C10_truth.csv')
    if f:
        for k in ['j', 'k']:
            d[k] = d[k].map(read(H / 'plan.json')['classes'].index)
    d['y'] = d.scene.str[0].map('CSVA'.index)
    d['base'] = d.j.astype(str) + '_' + d.k.astype(str) + '_' + d.seed.astype(
        str)
    d['type'] = d.scene.str.split('_').str[1].fillna('-')
    d['kind'] = d.scene.str.split('_').str[0]
    d['cluster'] = np.unique(np.sort(d[['j', 'k']].values, 1),
                             axis=0,
                             return_inverse=True)[1]
    assert d.event.is_unique and (d.groupby('base').size() == 10).all()
    return d


def weights(d):
    n = d.cluster.nunique()
    assert n in (40, 45)
    return np.vstack([
        np.ones(n),
        np.random.default_rng(9109).multinomial(n,
                                                np.ones(n) / n, 10000)
    ])


def macro(a, eq=True):
    b = a / a.sum(-1, keepdims=True) if eq else a
    return (2 * b.diagonal(axis1=1, axis2=2) / (b.sum(1) + b.sum(2))).mean(1)


def evaluate(d, z, q, t, w, refit=False):
    y = d.y.values
    ix = (np.arange(len(y)), d.k.values)
    cid = d.cluster.values
    K = w.shape[1]
    C = y == 0
    risk = (z / q).max(2)
    b = risk[ix][:, None]
    top = 1. * (risk.max(1) == b[:, 0]) / (risk == b).sum(1)
    flag = z > np.maximum(q * t, 1e-7) + 1e-10
    target = flag[ix] @ [1, 2]
    fp = flag[C].any((1, 2))
    mult = np.full(len(w), t)
    if refit:
        scores = np.where(z > 1e-7 + 1e-10, (z - 1e-10) / q, 0)
        mx = scores[C].max((1, 2))
        order = np.argsort(-mx)
        pos = (w[:, cid[C][order]].cumsum(1) <= C.sum() // 20).sum(1)
        mult = mx[order[pos]]
        t = mult[0]
        target = (scores[ix] > t) @ [1, 2]
        fp = mx > t
        for _ in range(12):
            flag = z > np.maximum(q * t, 1e-7) + 1e-10
            if np.array_equal(flag, scores > mult[0]): break
            t = np.nextafter(t, np.inf)
        assert np.array_equal(flag,
                              scores > mult[0]) and fp.sum() <= C.sum() // 20
    mat = np.empty((len(w), 4, 4))
    aux = np.empty((len(w), 3))
    for scale in np.unique(mult):
        ind = np.flatnonzero(mult == scale)
        a = (scores[ix] > scale) @ [1, 2] if refit else target
        h = np.bincount(16 * cid + 4 * y + a, minlength=16 * K).reshape(K, 16)
        m = mx > scale if refit else fp
        mat[ind] = (w[ind] @ h).reshape(-1, 4, 4)
        aux[ind] = w[ind] @ np.stack([
            np.bincount(cid[C], weights=m, minlength=K) / C.sum(),
            np.bincount(cid, weights=top * (~C), minlength=K) / (~C).sum(),
            np.bincount(cid, weights=top * (~C) * (a == y), minlength=K) /
            (~C).sum()
        ], 1)
    assert (mat.sum(2) > 0).all()
    res = dict(F1=macro(mat),
               ordinary=macro(mat, False),
               FAR=aux[:, 0],
               top1=aux[:, 1],
               joint=aux[:, 2])
    for i, k in enumerate('CSVA'):
        for j, l in enumerate('CSVA'):
            res[k + 'to' + l] = mat[:, i, j] / mat[:, i].sum(1)
        res[k] = res[k + 'to' + k]
    res['precisionA'] = np.divide(mat[:, 3, 3],
                                  mat[:, :, 3].sum(1),
                                  out=np.full(len(w), np.nan),
                                  where=mat[:, :, 3].sum(1) > 0)
    cnt = {
        k + 'to' + l + '_count': mat[0, i, j]
        for i, k in enumerate('CSVA') for j, l in enumerate('CSVA')
    }
    cnt.update({k + '_n': mat[0, i].sum() for i, k in enumerate('CSVA')})
    cnt.update(precisionA_n=mat[0, :, 3].sum(),
               alarm_batches=int(fp.sum()),
               normal_batches=int(C.sum()),
               abnormal_batches=int((~C).sum()),
               top1_hits=aux[0, 1] * (~C).sum(),
               joint_hits=aux[0, 2] * (~C).sum(),
               threshold=t,
               meanqS=q[:, 0].mean(),
               meanqV=q[:, 1].mean())
    return res, cnt, target, flag, risk


def bounds(v):
    x = v[1:]
    x = x[np.isfinite(x)]
    return dict(estimate=v[0],
                lo=np.quantile(x, .025) if len(x) else np.nan,
                hi=np.quantile(x, .975) if len(x) else np.nan,
                valid=len(x),
                missing=len(v) - 1 - len(x))


def ranking(d, z, q):
    ix = (np.arange(len(d)), d.k)
    out = {}
    for i, k in enumerate('sv'):
        y = (d.y.values % 2 if i == 0 else d.y.values >= 2)
        for tag, x in [('raw', z[ix][:, i]), ('ratio', (z / q)[ix][:, i])]:
            out[tag + '_' + k + '_auc'] = roc_auc_score(y, x)
            out[tag + '_' + k + '_AP'] = average_precision_score(y, x)
    return out


def loadpred(p):
    f = D / 'predictions' / f'{p}.npz'
    assert sha(f) == read(f.with_suffix('.json'))['sha']
    a = load(f)
    d = truth(p)
    assert np.array_equal(d.event, a['event'])
    return d, a


def run(p):
    d, a = loadpred(p)
    w = weights(d)
    cal = load(D / f'calibration/{p}.npz')
    v = []
    ci = []
    trans = []
    tables = []
    ds = []
    zs = []
    preds = {}
    details = []
    caps = []
    for point, at in [('fixed', 950), ('nominal1', 990), ('nominal10', 900),
                      ('matched5', 950)]:
        r = {}
        for i, m in enumerate(methods):
            z = a['z'][a['graph'], i]
            q = a['q'][:, i]
            t = np.sort(cal['mx'][:, i])[at]
            meta = dict(panel=p,
                        method=m,
                        point=point,
                        clusters=w.shape[1],
                        seed=9109)
            s, c, pr, flag, risk = evaluate(d, z, q, t, w, point == 'matched5')
            r[m] = s
            v.append(
                dict(**meta, **c, **{k: x[0]
                                     for k, x in s.items()},
                     **ranking(d, z, q)))
            for k, x in s.items():
                ci.append(dict(**meta, metric=k, **bounds(x)))
            if point == 'fixed':
                preds[m] = pr
                z0 = risk.ravel()
                z1 = risk[:, None, :]
                row = dict(panel=p,
                           method=m,
                           event=np.repeat(d.event.values, z.shape[1]),
                           obs=np.tile(np.arange(z.shape[1]), len(d)),
                           t=t,
                           r=z0,
                           state=(flag @ [1, 2]).ravel(),
                           rank=(z1 > risk[:, :, None]).sum(2).ravel() + 1,
                           tied=(z1 == risk[:, :, None]).sum(2).ravel())
                for j, k in enumerate('SV'):
                    row['e' + k] = z[:, :, j].ravel()
                    row['q' + k] = np.tile(q[:, j], len(d))
                    row['threshold' +
                        k] = np.maximum(row['q' + k] * t, 1e-7) + 1e-10
                    row['flag' + k] = flag[:, :, j].ravel()
                tables.append(pd.DataFrame(row))
        for k in r['Full']:
            changes = []
            for l, h in [('Full', 'Shift-only'), ('Full', 'Multi-Norm'),
                         ('P-only', 'Norm'), ('Full', 'P-only'),
                         ('Multi-Norm', 'Norm'), ('Full', 'Pooled')]:
                delta = r[l][k] - r[h][k]
                changes.append(delta)
                ds.append(
                    dict(panel=p,
                         point=point,
                         metric=k,
                         contrast=l + ' minus ' + h,
                         **bounds(delta)))
            ds.append(
                dict(panel=p,
                     point=point,
                     metric=k,
                     contrast='interaction',
                     **bounds(changes[1] - changes[2])))
    for m in ['Shift-only', 'Multi-Norm', 'Pooled']:
        for u in ['all', 'jpeg', 'blur']:
            for g in ['all', 'A0', 'A5', 'A10']:
                sub = (d.y == 3) & ((d.type == u) |
                                    (u == 'all')) & ((d.kind == g) |
                                                     (g == 'all'))
                h = np.bincount(4 * preds[m][sub] + preds['Full'][sub],
                                minlength=16).reshape(4, 4)
                assert h[:,
                         3].sum() - h[3].sum() == h[:3,
                                                    3].sum() - h[3, :3].sum()
                if p == panels[0] and m == 'Pooled' and u == g == 'all':
                    assert (h[3, 3], h[:3, 3].sum(), h[3, :3].sum(),
                            h[:3, :3].sum()) == (203, 177, 2, 338)
                trans.append(
                    dict(panel=p,
                         control=m,
                         transform=u,
                         overlap=g,
                         n=sub.sum(),
                         gain=h[:3, 3].sum(),
                         loss=h[3, :3].sum(),
                         **{
                             l + 'to' + k: h[i, j]
                             for i, l in enumerate('CSVA')
                             for j, k in enumerate('CSVA')
                         }))
    for name, x in [('main', v), ('intervals', ci), ('paired_deltas', ds),
                    ('transitions', trans)]:
        save(D / f'ablation/{p}_{name}.csv', x)
    save(D / f'predictions/{p}_scores.parquet', pd.concat(tables))
    print(p, 'bootstrap completed', flush=True)


if __name__ == '__main__':
    for p in sys.argv[1:] or panels:
        run(p)
