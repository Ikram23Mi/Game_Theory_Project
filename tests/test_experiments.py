import csv
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import config
from experiments.run_experiments import run_baseline_study, run_experiments, run_sensitivity


def read(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.reader(f))


class TestExperiments(unittest.TestCase):
    """Lancement complet sur un très petit budget (2 exécutions, 10 générations)."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        cls.data = run_experiments(n_runs=2, n_generations=10, results_dir=cls.dir, verbose=False)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_output_files_have_the_expected_size(self):
        self.assertEqual(len(read(self.dir / "results.csv")), 1 + 3 * 2)       # 3 problèmes x 2 algorithmes
        self.assertEqual(len(read(self.dir / "runs.csv")), 1 + 3 * 2 * 2)      # x 2 exécutions
        self.assertEqual(len(read(self.dir / "wilcoxon.csv")), 1 + 3)          # jeu contre l'AG classique
        for name in ("convergence.png", "proportions.png"):
            self.assertGreater((self.dir / name).stat().st_size, 5000)

    def test_all_algorithms_share_the_same_initial_population(self):
        for problem, per_algorithm in self.data.items():
            first_values = {name: tuple(r.history[0] for r in runs) for name, runs in per_algorithm.items()}
            self.assertEqual(len(set(first_values.values())), 1, problem)

    def test_proportions_file_has_one_row_per_generation_and_strategy(self):
        self.assertEqual(len(read(self.dir / "proportions.csv")), 1 + 3 * 3 * 11)     # 3 problèmes x 3 stratégies x 11 générations

    def test_baseline_study_writes_one_row_per_fixed_crossover(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_baseline_study(n_runs=2, n_generations=5, results_dir=Path(tmp), verbose=False)
            self.assertEqual(len(read(Path(tmp) / "baseline_choice.csv")), 1 + 3 * 3)

    def test_optional_control_adds_a_third_algorithm(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_experiments(n_runs=2, n_generations=5, results_dir=Path(tmp), verbose=False, with_control=True)
            self.assertEqual(len(read(Path(tmp) / "results.csv")), 1 + 3 * 3)

    def test_sensitivity_study_writes_one_row_per_combination(self):
        grid = dict(beta=[0.1, 0.5], x_min=[0.02, 0.1])
        with mock.patch.object(config, "SENSITIVITY", grid):
            run_sensitivity(n_runs=2, n_generations=5, results_dir=self.dir, verbose=False)
        self.assertEqual(len(read(self.dir / "sensitivity.csv")), 1 + 3 * 4)


if __name__ == "__main__":
    unittest.main()
