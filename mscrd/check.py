"""Compare all seven methods under four budget protocols against the release tables."""
from .base import *


def check():
    for name, keys in [
        ('main', ['panel', 'method', 'point']),
        ('paired_deltas', ['panel', 'point', 'metric', 'contrast']),
        ('transitions', ['panel', 'control', 'transform', 'overlap'])
    ]:
        ref = pd.read_csv(Path('results/main') /
                          (name + '.csv')).set_index(keys).sort_index()
        new = pd.concat([
            pd.read_csv(D / f'ablation/{p}_{name}.csv') for p in panels
        ]).set_index(keys).sort_index()
        pd.testing.assert_frame_equal(new, ref, atol=1e-8, rtol=1e-6)
        print(name, len(new), 'rows matched')


if __name__ == '__main__': check()
