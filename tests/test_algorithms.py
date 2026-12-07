import unittest

import numpy as np

from algorithms.genetic_algorithm import GeneticAlgorithm
from algorithms.hybrid_algorithm import HybridGA
from problems import Knapsack, Rastrigin

PARAMS = dict(pop_size=40, n_generations=30)          # petit budget : tests rapides


class TestClassicGA(unittest.TestCase):
    def setUp(self):
        self.problem = Rastrigin(dim=5)

    def test_same_seed_same_run(self):
        a = GeneticAlgorithm(self.problem, **PARAMS).run(seed=5)
        b = GeneticAlgorithm(self.problem, **PARAMS).run(seed=5)
        c = GeneticAlgorithm(self.problem, **PARAMS).run(seed=6)
        self.assertTrue(np.array_equal(a.history, b.history))
        self.assertFalse(np.array_equal(a.history, c.history))

    def test_budget_of_evaluations(self):
        result = GeneticAlgorithm(self.problem, **PARAMS).run(seed=1)
        self.assertEqual(result.evaluations, 40 + 30 * 40)
        self.assertEqual(len(result.history), 31)

    def test_elitism_never_loses_the_best(self):
        result = GeneticAlgorithm(self.problem, **PARAMS).run(seed=1)       # minimisation
        self.assertTrue(np.all(np.diff(result.history) <= 1e-12))

    def test_best_knapsack_solution_is_feasible(self):
        knapsack = Knapsack(n_items=40, seed=0)
        result = GeneticAlgorithm(knapsack, **PARAMS).run(seed=1)
        self.assertTrue(knapsack.is_feasible(result.best_solution))

    def test_classic_reference_uses_the_configured_crossover(self):
        import config
        from experiments.run_experiments import build_algorithms
        classic, hybrid = build_algorithms(self.problem)
        self.assertEqual(classic.name, f"AG classique ({config.CLASSIC_CROSSOVER})")
        self.assertEqual(hybrid.name, "AG + jeu")

    def test_crossover_can_be_chosen_by_name_or_index(self):
        self.assertEqual(GeneticAlgorithm(self.problem, crossover="uniforme").fixed, 2)
        self.assertEqual(GeneticAlgorithm(self.problem, crossover=1).fixed, 1)


class TestHybridGA(unittest.TestCase):
    def setUp(self):
        self.problem = Rastrigin(dim=5)

    def test_same_budget_and_same_initial_population_as_classic(self):
        classic = GeneticAlgorithm(self.problem, **PARAMS).run(seed=3)
        hybrid = HybridGA(self.problem, mode="game", **PARAMS).run(seed=3)
        self.assertEqual(hybrid.evaluations, classic.evaluations)
        self.assertEqual(hybrid.history[0], classic.history[0])

    def test_game_mode_records_valid_proportions(self):
        result = HybridGA(self.problem, mode="game", x_min=0.05, **PARAMS).run(seed=3)
        props = result.extras["proportions"]
        self.assertEqual(props.shape, (31, 3))
        self.assertTrue(np.allclose(props.sum(axis=1), 1.0))
        self.assertTrue((props >= 0.05 - 1e-12).all())
        self.assertTrue(np.allclose(props[0], 1 / 3))
        self.assertEqual(result.extras["usage"].shape, (30, 3))

    def test_each_run_restarts_from_uniform_frequencies(self):
        algorithm = HybridGA(self.problem, mode="game", **PARAMS)
        first = algorithm.run(seed=3)
        again = algorithm.run(seed=3)
        self.assertTrue(np.array_equal(first.history, again.history))
        self.assertTrue(np.allclose(again.extras["proportions"][0], 1 / 3))

    def test_random_mode_has_no_learning(self):
        result = HybridGA(self.problem, mode="random", **PARAMS).run(seed=3)
        self.assertNotIn("proportions", result.extras)
        self.assertEqual(result.evaluations, 40 + 30 * 40)

    def test_invalid_mode_is_rejected(self):
        with self.assertRaises(ValueError):
            HybridGA(self.problem, mode="inconnu")


if __name__ == "__main__":
    unittest.main()
