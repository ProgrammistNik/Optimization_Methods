import math
import unittest

import numpy as np
import sympy as sp

from broken_line import build_broken_line, piyavskii
from lipschitz import find_lipschitz, examples


class LipschitzTests(unittest.TestCase):
    def setUp(self):
        self.x = sp.Symbol("x", real=True)

    def test_constant_and_linear(self):
        for expression, expected in ((sp.Integer(7), 0), (3 * self.x + 5, 3), (-4 * self.x, 4)):
            with self.subTest(expression=expression):
                result = find_lipschitz(expression, self.x, -2, 3)
                self.assertEqual(result.exact, expected)

    def test_interior_maximum_of_derivative(self):
        result = find_lipschitz(self.x - self.x**3 / 3, self.x, -1, 1)
        self.assertEqual(result.exact, 1)
        self.assertIn(sp.Integer(0), result.candidates)
        self.assertEqual(result.values, [0, 1, 0])

    def test_no_second_derivative_roots(self):
        result = find_lipschitz(sp.exp(self.x), self.x, 0, 1)
        self.assertEqual(result.exact, sp.E)
        self.assertEqual(result.candidates, [0, 1])

    def test_rejects_unconfirmed_smoothness(self):
        for expression in (1 / self.x, sp.Abs(self.x), sp.sqrt(self.x)):
            with self.subTest(expression=expression), self.assertRaises(ValueError):
                find_lipschitz(expression, self.x, -1, 1)

    def test_rejects_invalid_input(self):
        for a, b in ((1, 1), (2, 1), (0, sp.oo)):
            with self.subTest(interval=(a, b)), self.assertRaises(ValueError):
                find_lipschitz(self.x**2, self.x, a, b)
        with self.assertRaises(ValueError):
            find_lipschitz(sp.Symbol("a") * self.x, self.x, 0, 1)

    def test_rejects_unresolved_roots(self):
        with self.assertRaises(ValueError):
            find_lipschitz(sp.exp(self.x) - self.x**3, self.x, 0, 2)

    def test_actual_examples_and_lower_bounds(self):
        x, cases = examples()
        for name, expression, a, b in cases:
            with self.subTest(name=name):
                result = find_lipschitz(expression, x, a, b)
                self.assertEqual(len(result.candidates), 22 if name == "rastrigin" else 5)
                expected = 8 + (sp.acos(-1 / (20 * sp.pi**2)) + sp.sqrt(400 * sp.pi**4 - 1)) / sp.pi if name == "rastrigin" else 1 + sp.pi
                self.assertEqual(sp.simplify(result.exact - expected), 0)
                function = sp.lambdify(x, expression, "math")
                used = math.nextafter(result.numeric * (1 + 1e-12), math.inf)
                solution = piyavskii(function, a, b, 0.01, L=used)
                self.assertEqual(solution.status, "converged")
                self.assertAlmostEqual(solution.f_best, 0, places=8)
                grid, lower = build_broken_line(solution.points_x, solution.points_y, used, a, b)
                values = np.array([function(p) for p in grid])
                self.assertTrue(np.all(lower <= values + 1e-9))
                bounds = [(solution.points_y[i] + solution.points_y[i + 1] - used * (solution.points_x[i + 1] - solution.points_x[i])) / 2 for i in range(len(solution.points_x) - 1)]
                self.assertLessEqual(solution.f_best - min(bounds), 0.01 + 1e-9)


if __name__ == "__main__":
    unittest.main()
