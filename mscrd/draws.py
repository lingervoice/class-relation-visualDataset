from .core import *
import multiprocessing as mp

folder = D / 'far_audit'
p = panels[2]


def compute(i):
    f = folder / f'stream{i}.npz'
    if f.exists(): return
    ix = draw(20, 200, 150, 100, 3, i)
    if i == 1200: ix = [a[500:] for a in ix]
    t = now()
    z, di, mom = calibrate(R, A, ix)
    if i == 1200: save(f, dict(z=z, di=di, mom=mom))
    else: save(f, cutoff(z))
    timer(p, 'stream_' + str(i), t)
    print(i, 'OK', now() - t, flush=True)


if __name__ == '__main__':
    R, A, cent = reference(p)
    with mp.get_context('fork').Pool(3) as pool:
        pool.map(compute, [1200, *range(1301, 1311)], chunksize=1)
