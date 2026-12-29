"""Generate fixed query graphs. Inference only sees class rows and features."""
from .base import *


def audit():
    plan = read(J / 'plan.json')
    config = read(J / 'protocol.json')
    assert sha(J / 'inventory.csv') == plan['inventory_sha256']
    inv = pd.read_csv(J / 'inventory.csv')
    candidates = inv[(inv.used == 0) & (inv.unique >= 1300)].wnid
    classes = sorted(candidates, key=lambda w: dig(
        ('8100|' + w).encode()))[:20]
    assert classes == plan['classes'] == pd.read_csv(
        J / 'F20.csv').wnid.tolist()
    order = sorted(classes, key=lambda w: dig(('8101|' + w).encode()))
    assert plan['pairs'] == [[order[i], order[(i + d) % 20]] for i in range(20)
                             for d in [1, 4]]
    for tag in ['F20', 'C10']:
        f = tag == 'F20'
        a = pd.read_csv(J / ('split.csv.gz' if f else 'C10_identity.csv.gz'))
        assert a['pixels' if f else 'pixel'].is_unique
        if f:
            assert a.groupby('k').wnid.first().tolist() == classes
            assert (a.key == [
                dig(f'8100|{w}|{h}'.encode())
                for w, h in zip(a.wnid, a.pixels)
            ]).all()
            assert a.equals(a.sort_values(['k', 'key']))
        else:
            assert a.id.is_unique
        for key, n in config[tag].items():
            assert (a[a.role == key].groupby('k' if f else 'label').size() == n
                    ).all()
    return plan, config


def generate(tag):
    plan, cfg = audit()
    f = tag == 'F20'
    K = 20 if f else 10
    labels = np.arange(12000) // 600 if f else pd.read_csv(
        J / 'C10_identity.csv.gz').query("role=='E'").label.values
    pairs = [tuple(map(plan['classes'].index, p))
             for p in plan['pairs']] if f else [
                 p for k in range(K) for j in range(k + 1, K)
                 for p in [(k, j), (j, k)]
             ]
    n = cfg['batch_per_class']
    rows = {}
    events = []
    graph = []
    for src, k in pairs:
        j = src if f else k
        target = k if f else src
        for seed in plan['seeds'] if f else cfg['cifar_seeds']:
            gen = np.random.default_rng([seed, target, j])
            z = np.array([
                gen.permutation(np.flatnonzero(labels == i))[:n + 20]
                for i in range(K)
            ])
            for scene in plan['scenes']:
                name, _, kind = scene.partition('_')
                t = ['', 'jpeg', 'blur'].index(kind)
                m = cfg['semantic'] if name[0] in 'SA' else 0
                v = cfg['visual'] if t else 0
                o = int(name[1:]) if name.startswith('A') else 0
                assert o in cfg['overlap']
                x = z[:, :n].copy()
                st = np.zeros_like(x)
                x[target, :m] = z[j, n:n + m]
                st[target, :o] = t
                st[target, m:m + v - o] = t
                mixed = labels[x] != np.arange(K)[:, None]
                assert np.unique(x).size == x.size and mixed.sum() == m and (
                    st > 0).sum() == v and (mixed & (st > 0)).sum() == o
                code = x * 32 + st
                key = lambda l: plan['classes'][l] if f else l
                events.append(
                    dict(event=dig(code.astype('<i8').tobytes()),
                         j=key(j),
                         k=key(target),
                         seed=seed,
                         scene=scene))
                graph.append([
                    rows.setdefault((l, u.tobytes()), len(rows))
                    for l, u in enumerate(code.astype('int64'))
                ])
    rng = np.random.default_rng(cfg['shuffle'])
    ri = rng.permutation(len(rows))
    gi = rng.permutation(len(events))
    g = np.argsort(ri)[np.array(graph)[gi]]
    obs = np.array([k for k, _ in rows])[ri]
    u = np.stack([np.frombuffer(a, 'int64') for _, a in rows])[ri]
    d = pd.DataFrame(events).iloc[gi]
    need = np.zeros((len(labels), 3), bool)
    need[u // 32, u % 32] = True
    assert d.event.is_unique and (obs[g] == np.arange(K)).all()
    save(H / 'plan.json', plan)
    save(H / 'truth.csv' if f else D / 'C10_truth.csv', d)
    save(
        priv(tag),
        dict(original=(u // 32).astype('int16'),
             state=(u % 32).astype('int8'),
             graph=g,
             obs=obs,
             event=d.event.to_numpy(dtype='U64'),
             need=need))
    print(tag, len(d), len(rows), dig(''.join(d.event).encode()))


if __name__ == '__main__':
    for tag in ['F20', 'C10']:
        generate(tag)
