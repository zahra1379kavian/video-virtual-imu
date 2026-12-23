"""Numerical checks for the spectral interval. No recordings needed."""

import itertools
import unittest

import numpy as np
from GPT.GEOMVT.geomvt.ambiguity import mean_frequency_range


class Bounds(unittest.TestCase):
    def test_vertices(self):
        rng = np.random.default_rng(5237)
        for n in range(1, 9):
            f = rng.uniform(0.1, 3.5, n)
            low = rng.random(n)
            high = low + rng.random(n)
            vertices = np.array(list(itertools.product(*zip(low, high, strict=True))))
            means = vertices @ f / vertices.sum(1)
            np.testing.assert_allclose(
                mean_frequency_range(f, low, high),
                [means.min(), means.max()],
                atol=1e-12,
                rtol=0,
            )

    def test_unknown_tail(self):
        np.testing.assert_allclose(
            mean_frequency_range([0.2, 3], [1, 0], [1, 1]), [0.2, 1.6]
        )
        np.testing.assert_allclose(
            mean_frequency_range([0.2, 3], [1, 0], [1, 0]), [0.2, 0.2]
        )

    def test_undefined(self):
        for low, high in [([0, 0], [1, 1]), ([1, 1], [0, 2]), ([1, 1], [np.nan, 2])]:
            with self.assertRaises(ValueError):
                mean_frequency_range([0.2, 3], low, high)
