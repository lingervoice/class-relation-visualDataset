from .core import *
from .metrics import loadpred, weights, evaluate as measure

F = D / 'far_audit'


def dist(v, prefix=''):
    return {
        prefix + k: x
        for k, x in
        zip(['med', 'p90', 'p95', 'p99', 'max', 'zero'],
            [*np.quantile(v, [.5, .9, .95, .99, 1]), (v == 0).mean()])
    }


def audit():
    p = panels[2]
    d, a = loadpred(p)
    private = load(priv(p))
    C = d.y.values == 0
    g = a['graph'][C]
    K = 20
    ids = private['original'][g]
    assert not private['state'][g].any() and (ids // 600
                                              == np.arange(20)[None, :,
                                                               None]).all()
    hashes = np.array([dig(np.sort(y, 1).tobytes()) for y in ids])
    unique = np.unique(hashes, return_index=True)[1]
    cls = read(H / 'plan.json')['classes']
    cal = load(D / f'calibration/{p}.npz')
    q, t = a['q'][:, 0], a['t'][0]
    z = a['z'][g, 0]
    b = flags(z, q, t)
    code = b @ [1, 2]
    cnt = (code > 0).sum(1)
    tot = (cnt > 0).sum()
    assert (tot, (code > 0).sum(), (code == 1).sum()) == (84, 118, 116)
    event = d.event[C].values
    save(
        F / 'alarm_matrix.csv',
        pd.DataFrame(code, columns=cls).assign(event=event,
                                               seed=d.seed[C].values,
                                               images=hashes,
                                               count=cnt))
    tab = []
    per = []
    pics = []
    freq = (code > 0).sum(0)
    for k in range(K):
        left = np.delete(code, k, 1).any(1).sum()
        per.append(
            dict(k=k,
                 wnid=cls[k],
                 n=120,
                 s_only=(code[:, k] == 1).sum(),
                 v_only=(code[:, k] == 2).sum(),
                 both=(code[:, k] == 3).sum(),
                 events=freq[k],
                 alone=tot - left,
                 without=left / 120,
                 drop=(tot - left) / 120,
                 margin=(z[:, k] - q[k] * t - 1e-10).max(),
                 **dist(z[:, k, 0] / q[k, 0], 's_'),
                 **dist(z[:, k, 1] / q[k, 1], 'v_')))
        use = np.bincount(ids[:, k].ravel(), minlength=12000)
        hit = np.bincount(ids[code[:, k] > 0, k].ravel(), minlength=12000)
        for i in np.flatnonzero(use):
            pics.append(
                dict(k=k,
                     id=i,
                     uses=use[i],
                     with_alarm=hit[i],
                     share=hit[i] / use[i]))
        for j, ch in enumerate('SV'):
            tab.append(
                pd.DataFrame(
                    dict(event=event,
                         k=k,
                         wnid=cls[k],
                         channel=ch,
                         e=z[:, k, j],
                         q=q[k, j],
                         ratio=z[:, k, j] / q[k, j],
                         t=t,
                         threshold=q[k, j] * t + 1e-10,
                         flag=b[:, k, j],
                         decision=code[:, k])))
    save(F / 'class_summary.csv', per)
    save(F / 'clean_events.parquet', pd.concat(tab))
    save(F / 'image_reuse.csv', pics)
    save(
        F / 'event_counts.json',
        dict(S=int(b[:, :, 0].any(1).sum()),
             V=int(b[:, :, 1].any(1).sum()),
             intersection=int((b[:, :, 0].any(1) & b[:, :, 1].any(1)).sum()),
             union=int(tot),
             batches_with_S_only_class=int((code == 1).any(1).sum()),
             classes=np.bincount(code.ravel(), minlength=4).tolist(),
             dist=np.bincount(cnt).tolist(),
             top=[int(np.sort(freq)[-n:].sum()) for n in [1, 3, 5]],
             unique=len(unique),
             alarm_unique=int((cnt[unique] > 0).sum()),
             images=len(np.unique(ids)),
             uses=ids.size))
    save(
        F / 'by_pair.csv', d[C].assign(events=cnt,
                                       alarm=cnt > 0).groupby(['j', 'k']).agg({
                                           'events':
                                           'sum',
                                           'alarm':
                                           'sum'
                                       }).reset_index())
    save(
        F / 'by_seed.csv', d[C].assign(events=cnt,
                                       alarm=cnt > 0).groupby('seed').agg({
                                           'events':
                                           'sum',
                                           'alarm':
                                           'sum'
                                       }).reset_index())
    R, A, cent = reference(p)
    ix = draw(20, 0, 150, 100, 3, 1201)
    fixed, fi, fmom = calibrate(R, A, ix, fix=True)
    save(F / 'fixed_cal.npz', dict(**cutoff(fixed), query=ix[0]))
    base0 = load(F / 'stream1200.npz')
    swaps = []
    maxima = []
    quan = []
    logs = []
    states = []

    def collect(name, s, di=None, mom=None, rep=0):
        for i in [0, 5]:
            qq = a['q'][:, i]
            tt = a['t'][i]
            ratio = s[:, :, i] / qq
            alarm = flags(s[:, :, i], qq, tt)
            mx = ratio.max((1, 2))
            fr = alarm.any((1, 2))
            ev = alarm.any(2).sum(0)
            swaps.append(
                dict(group=name,
                     method=methods[i],
                     rep=rep,
                     n=len(s),
                     alarms=fr.sum(),
                     FAR=fr.mean(),
                     top=ev.argmax(),
                     threshold=tt,
                     **dist(mx),
                     **{f'k{k}': ev[k]
                        for k in range(20)}))
            maxima.append(
                pd.DataFrame(
                    dict(group=name,
                         method=methods[i],
                         rep=rep,
                         M=mx,
                         flag=fr,
                         t=tt)))
        if di is None: return
        for k, j in np.ndindex(20, 2):
            col = s[:, k, 0, j]
            r = q[k, j]
            th = max(r * t, 1e-7) + 1e-10
            quan.append(
                dict(group=name,
                     k=k,
                     channel='sv'[j],
                     q=r,
                     threshold=th,
                     floor=r == 1e-7,
                     **dist(col, 'e_'),
                     **dist(col / r, 'ratio_'),
                     **dist(col - th, 'margin_')))
            if j == 0:
                row = pd.DataFrame(di[:, k, 0],
                                   columns=fields).assign(group=name,
                                                          k=k,
                                                          e=col,
                                                          first=mom[:, k, 0],
                                                          second=mom[:, k, 1])
                logs.append(row)

    collect('B1', cal['z'][:500], cal['detail'][:500],
            cal['mom'][:500] * scale(p)[0])
    collect('B2', cal['z'][500:], cal['detail'][500:],
            cal['mom'][500:] * scale(p)[0])
    collect('D0', base0['z'], base0['di'], base0['mom'] * scale(p)[0])
    collect('D1', fixed[500:], fi[500:], fmom[500:] * scale(p)[0])
    clean = load(W / f'{p}_E.npz')
    lookup = np.full(12000, -1)
    v0 = clean['index'][:, 1] == 0
    lookup[clean['index'][v0, 0]] = np.flatnonzero(v0)
    x = [
        np.stack(
            [clean[bname][lookup[y]].mean(1, dtype=float) / h for y in ids])
        for bname, h in zip('PL', scale(p))
    ]
    mom = np.stack(
        [np.diagonal(x[0][:, :, j:j + 20], axis1=1, axis2=2)
         for j in [0, 20]], 2) * scale(p)[0]
    collect('D2', a['z'][g], a['detail'][g], mom)
    ii = draw(20, 200, 150, 100, 3, 1202)[1][:20]
    save(F / 'D3_index.npz', dict(ref=ii))
    pools = [np.concatenate([r, h], 1) for r, h in zip(R, A)]
    for rep, tt in enumerate(ii):
        new = [
            np.stack([u[k, ix].mean(0) for k, ix in enumerate(tt)])
            for u in pools
        ]
        zz, _ = score([v.reshape(2400, -1) for v in x],
                      np.tile(np.arange(20), 120), new)
        collect('D3', zz.reshape(120, 20, 7, 2), rep=rep)
    save(F / 'reference_swap.csv', swaps)
    save(F / 'maxima.parquet', pd.concat(maxima))
    save(F / 'quantiles.csv', quan)
    save(F / 'trace.parquet', pd.concat(logs))
    save(F / 'trace.csv',
         pd.concat(logs).groupby(['group', 'k']).mean().reset_index())

    def trial(name, i, qq, tt):
        results, c, dec, flag, _ = measure(d, a['z'][a['graph'], i], qq, tt,
                                           weights(d)[:1])
        states.append(
            dict(trial=name,
                 method=methods[i],
                 t=tt,
                 **c,
                 **{k: v[0]
                    for k, v in results.items()}))

    for i, m in enumerate(methods):
        trial('original', i, a['q'][:, i], a['t'][i])
        fc = cutoff(fixed)
        trial('fixed_R', i, fc['q'][:, i], fc['t'][i])
    sens = []
    for j in range(1301, 1311):
        new = load(F / f'stream{j}.npz')
        v = new['q'][:, 0]
        cut = new['t'][0]
        fl = flags(z, v, cut)
        for k in range(20):
            sens.append(
                dict(stream=j,
                     k=k,
                     qS=v[k, 0],
                     qV=v[k, 1],
                     t=cut,
                     FAR=fl.any((1, 2)).mean(),
                     events=fl[:, k].any(1).sum(),
                     s=fl[:, k, 0].sum(),
                     v=fl[:, k, 1].sum()))
    save(F / 'seed_sensitivity.csv', sens)
    for lam in [0, .1, .25, .5]:
        qq = (1 - lam) * q + lam * np.median(q, axis=0)
        cut = np.sort((cal['z'][500:, :, 0] / qq).max((1, 2)))[950]
        trial(f'shrink_{lam}', 0, qq, cut)
    save(F / 'exploratory.csv', states)
    print(
        pd.DataFrame(swaps).groupby(['group',
                                     'method']).FAR.agg(['mean', 'min',
                                                         'max']))


def compare():
    rows = []
    summary = []
    conf = []
    aligned = []
    for p in panels:
        d, a = loadpred(p)
        u = load(priv(p))
        C = d.y.values == 0
        g = a['graph'][C]
        k = g.shape[1]
        s = a['z'][g, 0]
        q = a['q'][:, 0]
        flag = a['flag'][g, 0]
        r = s / q
        summary.append(
            pd.DataFrame(
                dict(panel=p,
                     event=d.event[C],
                     alarm=flag.any((1, 2)),
                     M=r.max((1, 2)),
                     t=a['t'][0],
                     classes=[
                         ' '.join(map(str, np.flatnonzero(t.any(1))))
                         for t in flag
                     ])))
        for j in range(k):
            rows.append(
                dict(panel=p,
                     k=j,
                     n=len(g),
                     s=flag[:, j, 0].sum(),
                     v=flag[:, j, 1].sum(),
                     alarm=flag[:, j].any(1).sum(),
                     qs=q[j, 0],
                     qv=q[j, 1],
                     **dist(r[:, j, 0], 'S_'),
                     **dist(r[:, j, 1], 'V_')))
        for role in ['R', 'A', 'Dp', 'E', 'Dc']:
            x = load(W / f'{p}_{role}.npz')
            take = x['index'][:, 1] == 0
            prob = x['P'][take, :k]
            y = pd.read_csv(J / 'C10_identity.csv.gz').query(
                "role=='E'"
            ).label.values if role == 'E' and k == 10 else np.repeat(
                np.arange(k),
                len(prob) // k)
            assert np.array_equal(x['index'][take, 0], np.arange(len(y)))
            if role == 'E':
                ids = u['original'][g]
                aligned.append(
                    pd.DataFrame(
                        dict(panel=p,
                             id=np.arange(len(y)),
                             label=y,
                             pred=prob.argmax(1),
                             confidence=prob.max(1),
                             own=prob[np.arange(len(y)), y],
                             entropy=-(prob * np.log(prob + 1e-30)).sum(1))))
                assert np.array_equal(
                    y[ids],
                    np.broadcast_to(np.arange(k)[None, :, None],
                                    ids.shape)) and not u['state'][g].any()
            if role == 'Dc':
                for b, h in zip('PL', scale(p)):
                    v = x[b][take].astype(float)
                    parts = [v] if b == 'P' else np.split(
                        v,
                        [1536 if 'ViT' in p else 512 if 'R50' in p else 128],
                        axis=1)
                    ref = np.concatenate([
                        np.repeat(
                            np.sqrt(
                                len(parts) * a.reshape(k, -1, a.shape[-1]).var(
                                    1, ddof=1).sum(1).mean()), a.shape[1])
                        for a in parts
                    ])
                    np.testing.assert_allclose(h + np.zeros_like(ref),
                                               ref,
                                               rtol=1e-9)
            for j in range(k):
                v = prob[y == j]
                pr = v.argmax(1)
                conf.append(
                    dict(panel=p,
                         role=role,
                         k=j,
                         n=len(v),
                         acc=(pr == j).mean(),
                         pmax=v.max(1).mean(),
                         entropy=-(v * np.log(v + 1e-30)).sum(1).mean(),
                         first=v[:, j].mean(),
                         second=(v[:, j]**2).mean(),
                         **{f'to{i}': int((pr == i).sum())
                            for i in range(k)}))
    save(F / 'encoders.csv', rows)
    save(F / 'batch_comparison.csv', pd.concat(summary))
    save(F / 'probe.csv', conf)
    save(F / 'same_image.parquet', pd.concat(aligned))


if __name__ == '__main__': globals()[sys.argv[1]]()
