"""Offline regression tests. No weights or image folders required."""
import unittest
import tempfile
import os

from pathlib import Path
import numpy as np

scratch = tempfile.TemporaryDirectory()
os.environ['MS_RUN'] = scratch.name
os.environ['MS_CACHE'] = scratch.name
from mscrd import core, scenes
from mscrd.base import load, priv, dig


class Protocol(unittest.TestCase):
    def test_graph(self):
        for tag, expected in [
            ('F20',
             '8338008aaea4a84412b9dc10939e7930686fd4400c30169fa1ad4d48a6550e36'
             ),
            ('C10',
             '83f191d4c61b75ff129fc942a4b0d65665ab9d0e4889c8aa534432d070bb6408'
             )
        ]:
            scenes.generate(tag)
            a = load(priv(tag))
            self.assertEqual(dig(''.join(a['event']).encode()), expected)
            self.assertEqual(a['graph'].size, 24000 if tag == 'F20' else 27000)

    def test_fit_and_routing(self):
        def gram(a, b):
            x = np.array([[1., 0], [0, 1], [0, 0], [a, b]])
            return (x @ x.T)[None]

        z, d = core.evaluate([gram(.3, .4), gram(.6, .8)])
        np.testing.assert_allclose(z[0, :3], [[.3, .8], [.5, 1], [.3, .8]],
                                   atol=1e-8)
        np.testing.assert_allclose(z[0, 3], [.3, .4], atol=1e-8)
        self.assertEqual(d[:, :, 8].max(), 0)

    def test_cut(self):
        z = np.arange(1500.)[:, None, None, None] + np.zeros((1500, 2, 1, 2))
        s = core.cutoff(z)
        self.assertEqual(s['q'][0, 0, 0], 475)
        self.assertAlmostEqual(s['t'][0], 1450 / 475)
        self.assertFalse(core.flags(1e-7 + 1e-10, 0, 0))
        self.assertTrue(core.flags(np.nextafter(.1 + 1e-10, 1), .1, 1))

    def test_indices(self):
        ix = core.draw(3, 200, 150, 100, 3)
        self.assertTrue((np.diff(np.sort(np.concatenate(ix, axis=2), axis=2),
                                 axis=2) > 0).all())
        self.assertFalse(np.array_equal(ix[0][:500], ix[0][500:1000]))


if __name__ == '__main__': unittest.main()
