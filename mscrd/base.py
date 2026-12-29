from pathlib import Path
import sys, os, time, json, hashlib, resource
import numpy as np, pandas as pd

D = Path(os.getenv('MS_RUN', 'work/run'))
W = Path(os.getenv('MS_CACHE', 'work/features'))
H = D / 'F20'
J = Path('configs')
for x in [
        'F20', 'logs', 'checks', 'predictions', 'calibration/indices',
        'ablation', 'far_audit', 'extended/prevalence', 'extended/sample_size',
        'extended/runtime'
]:
    (D / x).mkdir(parents=True, exist_ok=True)
W.mkdir(exist_ok=True, parents=True)
panels = ['F20_R18', 'C10_R18', 'F20_ViT-B16', 'F20_R50', 'C10_ViT-B16']
methods = [
    'Full', 'Shift-only', 'Multi-Norm', 'P-only', 'Norm', 'Pooled', 'Shared'
]
old = dict(
    zip(['Full', 'P-only', 'Norm', 'Pooled', 'Shared'],
        ['Split', 'M2', 'Norm', 'PLind', 'PL']))


def dig(x):
    return hashlib.sha256(x).hexdigest()


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for x in iter(lambda: f.read(2**22), b''):
            h.update(x)
    return h.hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def load(f):
    with np.load(f) as a:
        return dict(a)


def save(f, x):
    f = Path(f)
    t = f.with_name('.' + str(os.getpid()) + f.name)
    if f.suffix == '.npz': np.savez(t, **x)
    elif f.suffix == '.csv': pd.DataFrame(x).to_csv(t, index=False)
    elif f.suffix == '.parquet': pd.DataFrame(x).to_parquet(t, index=False)
    elif isinstance(x, str): t.write_text(x)
    else:
        t.write_text(json.dumps(x, ensure_ascii=False, indent=2, default=str))
    t.replace(f)


def priv(p):
    return H / 'private.npz' if p.startswith('F') else D / 'C10_private.npz'


def params(p):
    return W / (p + '_params.npz')


def head(p):
    return W / (p + '_head.npz')


def timer(p, job, t, **kw):
    with open(D / 'logs/time.jsonl', 'a') as f:
        print(json.dumps(
            dict(panel=p,
                 job=job,
                 seconds=time.perf_counter() - t,
                 peakMiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss /
                 1024,
                 **kw)),
              file=f)
