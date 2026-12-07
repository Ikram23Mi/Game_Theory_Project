import itertools
import unittest

import numpy as np

from problems import Knapsack, Rastrigin, Rosenbrock


class TestContinuousProblems(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)
        self.rastrigin = Rastrigin(dim=5)
        self.rosenbrock = Rosenbrock(dim=5)

    def test_known_optima(self):
        self.assertAlmostEqual(self.rastrigin.evaluate(np.zeros(5)), 0.0)
        self.assertAlmostEqual(self.rosenbrock.evaluate(np.ones(5)), 0.0)

    def test_batch_evaluation_matches_single(self):
        for problem in (self.rastrigin, self.rosenbrock):
            pop = problem.random_population(20, self.rng)
            values = problem.evaluate(pop)
            self.assertEqual(values.shape, (20,))
            self.assertAlmostEqual(values[3], problem.evaluate(pop[3]))

    def test_initial_population_inside_bounds(self):
        pop = self.rastrigin.random_population(50, self.rng)
        self.assertTrue(((pop >= self.rastrigin.lower) & (pop <= self.rastrigin.upper)).all())

    def test_repair_clips_to_bounds(self):
        fixed = self.rastrigin.repair(np.full((2, 5), 99.0))
        self.assertTrue((fixed <= self.rastrigin.upper).all())

    def test_success_threshold(self):
        problem = Rastrigin(dim=5, success_tol=0.5)
        self.assertTrue(problem.is_success(0.3))
        self.assertFalse(problem.is_success(0.7))


class TestKnapsack(unittest.TestCase):
    def setUp(self):
        self.problem = Knapsack(n_items=14, seed=3)
        self.all_x = np.array(list(itertools.product([0, 1], repeat=14)))

    def test_dynamic_programming_matches_brute_force(self):
        feasible = [x for x in self.all_x if self.problem.is_feasible(x)]
        best = max(int(x @ self.problem.values) for x in feasible)
        self.assertEqual(best, self.problem.optimum)

    def test_infeasible_always_worse_than_feasible(self):
        values = self.problem.evaluate(self.all_x)
        feasible = np.array([self.problem.is_feasible(x) for x in self.all_x])
        self.assertGreaterEqual(values[feasible].min(), 0)
        self.assertLess(values[~feasible].max(), 0)

    def test_phi_is_minus_value_for_a_maximisation(self):
        x = self.all_x[5]
        self.assertEqual(self.problem.phi(x), -self.problem.evaluate(x))
        self.assertEqual(self.problem.value_from_phi(self.problem.phi(x)), self.problem.evaluate(x))
        self.assertEqual(self.problem.phi_optimum, -self.problem.optimum)

    def test_success_ratio(self):
        problem = Knapsack(n_items=14, seed=3, success_ratio=0.1)
        self.assertTrue(problem.is_success(problem.optimum * 0.95))
        self.assertFalse(problem.is_success(problem.optimum * 0.5))


if __name__ == "__main__":
    unittest.main()
