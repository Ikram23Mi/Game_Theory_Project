import unittest

import numpy as np

from game_theory import ReplicatorGame


class TestReplicatorGame(unittest.TestCase):
    def test_worked_example_of_the_report(self):
        """Exemple chiffré de la section B.6 : K=3, eps0=0.01, x_min=0.05."""
        game = ReplicatorGame(k=3, beta=0.3, x_min=0.05, eps0=0.01)
        game.g = np.array([0.10, 0.04, 0.02])
        game.replicator_step()
        self.assertTrue(np.allclose(game.x, [0.5421, 0.2737, 0.1842], atol=5e-4))

    def test_frequencies_sum_to_one_and_respect_the_floor(self):
        rng = np.random.default_rng(0)
        game = ReplicatorGame(k=3)
        for _ in range(300):
            game.g = rng.random(3)
            game.replicator_step()
            self.assertAlmostEqual(game.x.sum(), 1.0, places=12)
            self.assertTrue((game.x >= game.x_min - 1e-15).all())

    def test_equal_gains_leave_frequencies_unchanged(self):
        game = ReplicatorGame(k=3)
        game.g = np.array([0.2, 0.2, 0.2])
        game.replicator_step()
        self.assertTrue(np.allclose(game.x, 1 / 3))

    def test_much_better_operator_dominates_below_the_upper_bound(self):
        game = ReplicatorGame(k=3)
        game.g = np.array([0.5, 0.01, 0.01])
        for _ in range(300):
            game.replicator_step()
        self.assertGreater(game.x[0], 0.85)
        self.assertLessEqual(game.x[0], 1 - 2 * game.x_min)

    def test_event_gains_are_between_zero_and_one(self):
        game = ReplicatorGame()
        phi_pop = np.array([10.0, 20.0, 30.0, 40.0])
        parents = np.array([[30.0, 40.0], [10.0, 12.0], [20.0, 20.0]])
        children = np.array([[5.0, 90.0], [50.0, 60.0], [20.0, 25.0]])
        u = game.event_gains(parents, children, phi_pop)
        self.assertTrue(np.allclose(u, [1.0, 0.0, 0.0]))     # amélioration négative = 0, gain borné par 1
        self.assertTrue(np.isfinite(game.event_gains(parents, children, np.array([7.0, 7.0]))).all())

    def test_smoothing_and_unplayed_strategy(self):
        game = ReplicatorGame(k=3, beta=0.3)
        game.g = np.array([0.2, 0.2, 0.2])
        phi_pop = np.array([10.0, 20.0, 30.0, 40.0])
        parents = np.array([[30.0, 40.0]] * 4)
        children = np.array([[10.0, 90.0], [20.0, 90.0], [30.0, 90.0], [0.0, 0.0]])
        ops = np.array([0, 0, 1, -1])                          # -1 : pas de croisement
        u = game.event_gains(parents, children, phi_pop)
        game.update(ops, parents, children, phi_pop)
        self.assertAlmostEqual(game.g[0], 0.7 * 0.2 + 0.3 * u[[0, 1]].mean())
        self.assertAlmostEqual(game.g[1], 0.7 * 0.2 + 0.3 * u[2])
        self.assertEqual(game.g[2], 0.2)                       # stratégie non jouée : gain inchangé
        self.assertEqual(game.proportions().shape, (2, 3))

    def test_draw_follows_the_frequencies(self):
        game = ReplicatorGame(k=3)
        game.x = np.array([0.6, 0.3, 0.1])
        rng = np.random.default_rng(0)
        draws = np.array([game.draw(rng) for _ in range(20000)])
        self.assertTrue(np.allclose(np.bincount(draws) / len(draws), game.x, atol=0.02))

    def test_invalid_parameters_are_rejected(self):
        for kwargs in ({"k": 0}, {"beta": 0}, {"x_min": 0.4, "k": 3}):
            with self.assertRaises(ValueError):
                ReplicatorGame(**kwargs)


if __name__ == "__main__":
    unittest.main()
