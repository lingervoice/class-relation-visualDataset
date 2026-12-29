from .base import *


def part(m, r, i=0):
    return load(B / 'parts' / f'{m}_{r}_{i}.npz')


def union(b):
    u = b.any(1)
    alarm = b.any((1, 2))
    assert (u[:, 0].astype(int) + u[:, 1] - u.all(1) == alarm).all()
    return alarm


def desc(x):
    x = np.array(x)
    return dict(n=len(x),
                mean=x.mean(),
                sd=x.std(ddof=1),
                iqr=np.percentile(x, 75) - np.percentile(x, 25),
                **dict(
                    zip(['min', 'p05', 'p25', 'median', 'p75', 'p95', 'max'],
                        np.percentile(x, [0, 5, 25, 50, 75, 95, 100]))))


def events(z, theta, m, r, name, param):
    q, t = theta['q'], theta['t']
    b = flags(z, q, t)
    state = b @ [1, 2]
    fr = union(b)
    ratio = z / q
    u = b.any(1)
    v = b.any(2)
    n = v.sum(1)
    assert len(fr) == 120 and np.array_equal(n > 0, fr)
    meta = dict(model=m, split_id=r, query=name, theta=param)
    batch = pd.DataFrame(
        dict(**meta,
             base=np.arange(120),
             S=u[:, 0],
             V=u[:, 1],
             alarm=fr,
             count=n,
             top=ratio.max(2).argmax(1),
             mx=ratio.max((1, 2))))
    rows = pd.DataFrame(
        dict(**meta,
             base=np.repeat(np.arange(120), 20),
             k=np.tile(np.arange(20), 120),
             state=state.ravel(),
             s=z[:, :, 0].ravel(),
             v=z[:, :, 1].ravel(),
             s_q=ratio[:, :, 0].ravel(),
             v_q=ratio[:, :, 1].ravel()))
    stats = dict(**meta,
                 n=120,
                 alarms=fr.sum(),
                 FAR=fr.mean(),
                 S=u[:, 0].sum(),
                 V=u[:, 1].sum(),
                 both=u.all(1).sum(),
                 S_rate=u[:, 0].mean(),
                 V_rate=u[:, 1].mean(),
                 both_rate=u.all(1).mean(),
                 events=v.sum(),
                 total=2400,
                 event_rate=v.mean(),
                 avg_count=n.mean(),
                 top_class=v.sum(0).argmax(),
                 top_events=v.sum(0).max(),
                 t=t.item())
    return batch, rows, stats


def summarize(stop=50, write=True):
    tpl = load(B / 'templates.npz')
    locks = read(B / 'lock.json')
    g, _ = plans()
    summary = []
    batches = []
    records = []
    parts = []
    check = []
    per = []
    swaps = []
    seedrows = []
    paths = []
    ix = [load(B / f'ix{i}.npz') for i in range(4)]
    th = pd.read_csv(A / 'selector_manifest.csv', float_precision='round_trip')
    for m in models:
        p = []
        for role in ['E', 'A']:
            u = load(cache(m, role))
            p.append(u['P'][u['index'][:, 1] == 0, :20])
        prob = np.concatenate(p)
        z0 = part(m, 0)

        def collect(z, t, r, name, param):
            b, y, d = events(z, t, m, r, name, param)
            batches.append(b)
            records.append(y)
            parts.append(d)
            return b.alarm.values

        a = union(flags(z0['scores'], z0['q'], z0['t']))
        assert a.sum() == clean(m)['b'].any((1, 2)).sum()
        for r in range(stop + 1):
            cur = part(m, r)
            z = cur['scores']
            q = cur['q']
            t = cur['t']
            b = flags(z, q, t)
            end = collect(z, cur, r, 'main', r)
            if not r: collect(cur['template'], cur, r, 'r0-template', 0)
            else:
                y = cur['common']
                prev = collect(y, z0, r, 'common', 0)
                post = collect(y, cur, r, 'common', r)
                assert np.array_equal(
                    prev, union(flags(y, z0['q'].copy(), z0['t'].copy())))
                aa, bb, cc, dd = [int(v.sum()) for v in [a, prev, post, end]]
                assert dd - aa == (bb - aa) + (cc - bb) + (dd - cc)
                swaps.append(
                    dict(model=m,
                         split_id=r,
                         n=120,
                         score_sha=digest(y),
                         a=aa,
                         b=bb,
                         c=cc,
                         d=dd,
                         ba=(bb - aa) / 120,
                         cb=(cc - bb) / 120,
                         dc=(dd - cc) / 120,
                         da=(dd - aa) / 120,
                         abs_cb=abs(cc - bb) / 120,
                         off=(prev & ~post).sum(),
                         on=(~prev & post).sum()))
            members = tpl['members'][r]
            keys = members[:, :150]
            for i in ([0, 1, 2, 3]
                      if write and r in [0, 1, 11, 21, 31, 41] else [0]):
                cp = part(m, r, i) if i else cur
                if r or i:
                    q1, t1, _ = calib(cp['z'])
                    assert np.array_equal(q1, cp['q']) and t1 == cp['t']
                meta = dict(model=m,
                            split_id=r,
                            stream=i,
                            position_hash=locks[f'ix{i}.npz'],
                            member_hash=digest(keys),
                            cache_key=str(cp['key']),
                            query_seed=61001 + 2 * (202600 + i if i else 0),
                            cut_seed=61002 + 2 * (202600 + i if i else 0),
                            cal_seconds=cp['cal_seconds'].item(),
                            seconds=cp['seconds'].item())
                paths.append(meta)
                if i:
                    for kind, vv, par in [('calibration', z, cp),
                                          ('query', cur[f'query{i}'], cur)]:
                        al = union(flags(vv, par['q'], par['t']))
                        seedrows.append(
                            dict(model=m,
                                 split_id=r,
                                 stream=i,
                                 kind=kind,
                                 original=end.sum(),
                                 alarms=al.sum(),
                                 FAR=al.mean(),
                                 delta=al.mean() - end.mean(),
                                 changed=(al != end).sum()))
                for k in range(20):
                    sub = dict(model=m,
                               split_id=r,
                               stream=i,
                               k=k,
                               t=cp['t'].item())
                    for j, ch in enumerate('SV'):
                        val = cp['q'][k, j]
                        sub['q' + ch] = val
                        sub['cut' + ch] = max(val * cp['t'], 1e-7) + 1e-10
                    check.append(sub)
            for k, row in enumerate(members):
                v = dict(model=m,
                         split_id=r,
                         k=k,
                         n=120,
                         events=b[:, k].any(1).sum(),
                         S=b[:, k, 0].sum(),
                         V=b[:, k, 1].sum(),
                         both=b[:, k].all(1).sum(),
                         intersection_size=(row[150:] < 12000).sum(),
                         coverage=np.unique(tpl['order'][:, k, :100]).size,
                         historical=k in [17, 5, 3])
                cutoff = th[(th.selector == m) & (th.k == k)].threshold.item()
                for key, w in [('A', row[:150]), ('E', row[150:])]:
                    u = prob[w]
                    v.update({
                        key + '_n':
                        len(set(w)),
                        key + '_errors': (u.argmax(1) != k).sum(),
                        key + '_hard': (1 - u[:, k] > cutoff).sum(),
                        key + '_hard_rate': (1 - u[:, k] > cutoff).mean(),
                        key + '_four':
                        np.isin(w, [3159, 10505, 10407, 2290]).sum(),
                        **{
                            key + '_p' + str(h): np.percentile(u[:, k], h)
                            for h in [1, 5, 10]
                        }
                    })
                for j, ch in enumerate('sv'):
                    for tag, val in [(ch, z[:, k, j]),
                                     (ch + '_q', z[:, k, j] / q[k, j])]:
                        v.update({
                            tag + str(h): np.percentile(val, h)
                            for h in [50, 95, 99]
                        })
                per.append(v)
    rows = pd.DataFrame(parts)
    main = rows[rows['query'] == 'main']
    wide = main.pivot(index='split_id', columns='model', values='alarms')
    for m in models:
        a = wide[m].iloc[0]
        u = wide[m].iloc[1:]
        summary.append(
            dict(model=m,
                 historical=a / 120,
                 ge70=(u >= 84).sum(),
                 ge_original=(u >= a).sum(),
                 ties=(u == a).sum(),
                 position=100 * ((u < a).sum() + .5 * (u == a).sum()) / len(u),
                 **desc(u / 120)))
    diff = pd.DataFrame({'split_id': wide.index[1:]})
    for m in models[:2]:
        u = (wide[V] - wide[m]).iloc[1:]
        diff[m] = u.values / 120
        summary.append(
            dict(model=V + ' minus ' + m,
                 positive=(u > 0).sum(),
                 **desc(u / 120)))
    print(pd.DataFrame(summary).round(4).to_string(index=False), flush=True)
    sw = pd.DataFrame(swaps)
    print(sw.groupby('model')[['ba', 'cb', 'dc', 'da', 'abs_cb']].mean())
    if not write: return
    ev = pd.concat(records, ignore_index=True)
    ba = pd.concat(batches, ignore_index=True)
    assert len(ev[(ev['query'] == 'main') & (ev.split_id > 0)]) == 360000
    assert not ev.duplicated(
        ['model', 'split_id', 'query', 'theta', 'base', 'k']).any()
    assert ev[ev['query'] == 'common'].duplicated(
        ['model', 'split_id', 'base', 'k', 's', 'v']).sum() == 360000
    sa = pd.DataFrame(seedrows)
    ss = []
    for (m, r, key), h in sa.groupby(['model', 'split_id', 'kind']):
        ss.append(
            dict(model=m,
                 split_id=r,
                 kind=key,
                 **desc(np.r_[h.FAR, h.original.iloc[0] / 120])))
    for f, val in [
        ('summary.csv', summary), ('cross.csv', diff), ('rounds.csv', rows),
        ('batch_events.parquet', ba), ('class_events.parquet', ev),
        ('common_query.csv', sw), ('seed_checks.csv', sa), ('within.csv', ss),
        ('calibration.csv', check), ('cost.csv', paths),
        ('per_class.csv', per),
        ('common_distribution.csv', [
            dict(model=m,
                 metric=h,
                 positive=(u[h] > 0).sum(),
                 negative=(u[h] < 0).sum(),
                 **desc(u[h])) for m, u in sw.groupby('model')
            for h in ['ba', 'cb', 'dc', 'da', 'abs_cb', 'off', 'on']
        ])
    ]:
        if not (B / f).exists(): put(B / f, val)


if __name__ == '__main__':
    if len(sys.argv) > 1: summarize(int(sys.argv[1]), False)
    else: summarize()
