import unittest
import numpy as np
import torch

from geometry import poincare_numpy as p
from model_hyperbolic_poincare.manifolds.poincare import PoincareBall


class PoincareNumpyTests(unittest.TestCase):
    def test_torch_logmap_and_transport_parity(self):
        x = p.expmap0(np.array([[.1, 0.], [.02, -.08]])); y = p.expmap0(np.array([[0., .12], [-.04, .07]]))
        manifold, c = PoincareBall(), torch.tensor(1., dtype=torch.float64)
        self.assertTrue(np.allclose(p.logmap(x, y), manifold.logmap(torch.tensor(x), torch.tensor(y), c).numpy(), atol=1e-11))
        u = p.logmap(x, y)
        self.assertTrue(np.allclose(p.parallel_transport(x, np.zeros_like(x), u), manifold.ptransp(torch.tensor(x), torch.zeros_like(torch.tensor(x)), torch.tensor(u), c).numpy(), atol=1e-11))

    def test_round_trip_distance_and_transport_norm(self):
        u = np.array([[.2, -.1]]); x = p.expmap0(u)
        self.assertTrue(np.allclose(p.logmap0(x), u, atol=1e-12)); self.assertAlmostEqual(float(p.distance(x, x)[0]), 0., places=12)
        y = p.expmap0(np.array([[.05, .1]])); v = p.logmap(x, y); transported = p.parallel_transport(x, y, v)
        self.assertAlmostEqual(float(p.norm(x, v)[0]), float(p.norm(y, transported)[0]), places=10)
        self.assertTrue(np.allclose(p.distance(x, y), p.distance(y, x), atol=1e-12))

    def test_membership_and_boundary_stability(self):
        point = p.expmap0(np.array([[8., 0.]])); p.validate_ball(point)
        self.assertTrue(np.isfinite(p.logmap0(point)).all())
        with self.assertRaises(ValueError): p.validate_ball(np.array([[1., 0.]]))
        for curvature in (True, False):
            with self.subTest(curvature=curvature), self.assertRaises(ValueError):
                p.expmap0(np.array([[.1, 0.]]), curvature)
