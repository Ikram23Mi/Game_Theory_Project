import unittest

import numpy as np
from scipy.stats import wilcoxon

from algorithms.genetic_algorithm import RunResult
from experiments import metrics
from problems import Knapsack, Rastrigin


def fake_run(value, history, seconds=0.1):
    return RunResult(np.zeros(1), value, np.array(history, dtype=float), 0, seconds)


class TestMetrics(unittest.TestCase):
    def setUp(self):
        self.problem = Rastrigin(dim=10, success_tol=0.5)
        self.counts = metrics.evaluation_counts(100, 4)

    def test_evaluation_counts(self):
        self.assertEqual(list(self.counts), [100, 200, 300, 400, 500])

    def test_summary_of_known_values(self):
        runs = [fake_run(1.0, [8, 4, 2, 1, 1]), fake_run(2.0, [8, 6, 4, 3, 2]), fake_run(3.0, [8, 7, 6, 5, 3])]
        s = metrics.summarize(runs, self.problem, self.counts)
        self.assertEqual((s["n_runs"], s["best"], s["mean"]), (3, 1.0, 2.0))
        self.assertAlmostEqual(s["std"], 1.0)
        self.assertEqual(s["success_rate"], 0.0)
        self.assertTrue(np.isnan(s["mean_evals_to_success"]))

    def test_best_is_the_maximum_for_a_maximisation(self):
        knapsack = Knapsack(n_items=30, seed=1)
        s = metrics.summarize([fake_run(10, [1, 10]), fake_run(20, [1, 20])], knapsack,
                              metrics.evaluation_counts(10, 1))
        self.assertEqual(s["best"], 20.0)

    def test_evaluations_to_success(self):
        run = fake_run(0.2, [8, 4, 1, 0.3, 0.2])
        self.assertEqual(metrics.evals_to_success(run.history, self.problem, self.counts), 400.0)

    def test_convergence_auc(self):
        self.assertAlmostEqual(metrics.convergence_auc([8, 4, 0, 0, 0], self.problem), 0.3)
        self.assertEqual(metrics.convergence_auc([0, 0, 0], self.problem), 0.0)


class TestStatisticalTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.a = rng.normal(1.0, 0.3, 30)
        self.b = self.a + rng.normal(0.8, 0.1, 30)       # A nettement plus petit que B

    def test_wilcoxon_matches_scipy_and_names_the_winner(self):
        result = metrics.compare(self.a, self.b, minimize=True)
        self.assertTrue(result["significant"])
        self.assertEqual(result["winner"], "A")
        self.assertAlmostEqual(result["p_value"], wilcoxon(self.a, self.b).pvalue)

    def test_winner_flips_for_a_maximisation(self):
        self.assertEqual(metrics.compare(self.a, self.b, minimize=False)["winner"], "B")

    def test_identical_series_give_no_winner(self):
        result = metrics.compare(self.a, self.a)
        self.assertEqual((result["p_value"], result["winner"]), (1.0, "aucun"))

    def test_series_must_have_the_same_length(self):
        with self.assertRaises(ValueError):
            metrics.compare([1, 2], [1])


if __name__ == "__main__":
    unittest.main()
