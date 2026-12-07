import unittest

import numpy as np

from algorithms.operators import (arithmetic_crossover, blx_alpha_crossover, get_crossovers,
                                  mutate, next_generation, tournament_selection, uniform_crossover)
from problems import Knapsack, Rastrigin


class TestCrossovers(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)
        self.real = Rastrigin(dim=6)
        self.binary = Knapsack(n_items=30, seed=1)

    def test_real_crossovers_keep_shape(self):
        p1, p2 = self.real.random_population(2, self.rng)
        for _, crossover in get_crossovers("real"):
            c1, c2 = crossover(p1, p2, self.rng)
            self.assertEqual(c1.shape, p1.shape)
            self.assertEqual(c2.shape, p1.shape)

    def test_arithmetic_children_stay_between_parents(self):
        p1, p2 = self.real.random_population(2, self.rng)
        lo, hi = np.minimum(p1, p2), np.maximum(p1, p2)
        for _ in range(100):
            for child in arithmetic_crossover(p1, p2, self.rng):
                self.assertTrue(((child >= lo - 1e-12) & (child <= hi + 1e-12)).all())

    def test_blx_can_leave_the_parents_interval(self):
        p1, p2 = self.real.random_population(2, self.rng)
        lo, hi = np.minimum(p1, p2), np.maximum(p1, p2)
        outside = any(((c < lo) | (c > hi)).any()
                      for _ in range(100) for c in blx_alpha_crossover(p1, p2, self.rng))
        self.assertTrue(outside)

    def test_uniform_crossover_only_swaps_genes(self):
        p1, p2 = self.real.random_population(2, self.rng)
        c1, c2 = uniform_crossover(p1, p2, self.rng)
        self.assertTrue(((c1 == p1) | (c1 == p2)).all())
        self.assertTrue(np.allclose(c1 + c2, p1 + p2))

    def test_binary_crossovers_only_swap_bits(self):
        b1, b2 = self.binary.random_population(2, self.rng)
        for _, crossover in get_crossovers("binary"):
            for _ in range(50):
                c1, c2 = crossover(b1, b2, self.rng)
                self.assertTrue(set(np.unique(np.r_[c1, c2])) <= {0, 1})
                self.assertTrue((c1 + c2 == b1 + b2).all())

    def test_get_crossovers_rejects_bad_k(self):
        with self.assertRaises(ValueError):
            get_crossovers("real", 4)


class TestMutationSelectionReplacement(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)
        self.real = Rastrigin(dim=6)
        self.binary = Knapsack(n_items=30, seed=1)

    def test_mutation_rate_zero_changes_nothing(self):
        x = self.real.random_population(1, self.rng)[0]
        self.assertTrue(np.allclose(mutate(x, self.real, self.rng, rate=0.0), x))

    def test_real_mutation_stays_in_bounds(self):
        x = self.real.random_population(1, self.rng)[0]
        m = mutate(x, self.real, self.rng, rate=1.0)
        self.assertTrue(((m >= self.real.lower) & (m <= self.real.upper)).all())

    def test_binary_mutation_flips_bits(self):
        x = self.binary.random_population(1, self.rng)[0]
        self.assertTrue((mutate(x, self.binary, self.rng, rate=1.0) == 1 - x).all())
        self.assertTrue((mutate(x, self.binary, self.rng, rate=0.0) == x).all())

    def test_default_mutation_rate_is_one_bit_on_average(self):
        x = self.binary.random_population(1, self.rng)[0]
        flips = np.mean([np.sum(mutate(x, self.binary, self.rng) != x) for _ in range(3000)])
        self.assertAlmostEqual(flips, 1.0, delta=0.1)

    def test_tournament_favours_good_individuals(self):
        phi = np.arange(100.0)
        chosen = tournament_selection(phi, 5000, self.rng, k=3)
        self.assertLess(phi[chosen].mean(), 40)       # sans sélection, la moyenne serait 49.5

    def test_elitism_keeps_the_best_parent(self):
        pop = self.real.random_population(10, self.rng)
        off = self.real.random_population(10, self.rng)
        new_pop, new_phi = next_generation(pop, self.real.phi(pop), off, self.real.phi(off), n_elite=1)
        self.assertEqual(new_pop.shape, pop.shape)
        self.assertLessEqual(new_phi.min(), self.real.phi(pop).min() + 1e-12)
        self.assertTrue(np.allclose(self.real.phi(new_pop), new_phi))


if __name__ == "__main__":
    unittest.main()
