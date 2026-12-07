"""Problème du sac à dos 0/1 : binaire, à maximiser, sous contrainte de capacité.

Contrainte : une solution qui dépasse la capacité est toujours moins bonne que
n'importe quelle solution réalisable (valeur naturelle négative), et elle est
d'autant mieux classée que son dépassement est faible. Le meilleur individu
d'une population contenant une solution réalisable est donc réalisable.

L'optimum exact est calculé par programmation dynamique, ce qui permet de
mesurer le taux de succès.
"""

import numpy as np

from .base import Problem


def optimum_dp(values, weights, capacity):
    """Valeur optimale du sac à dos 0/1, par programmation dynamique."""
    dp = np.zeros(capacity + 1, dtype=np.int64)
    for v, w in zip(values, weights):
        if w <= capacity:
            dp[w:] = np.maximum(dp[w:], dp[: capacity + 1 - w] + v)
    return int(dp[capacity])


class Knapsack(Problem):
    name = "Sac à dos"
    kind = "binary"
    minimize = False

    def __init__(self, n_items=100, seed=0, capacity_ratio=0.5, success_ratio=0.0):
        rng = np.random.default_rng(seed)
        self.weights = rng.integers(1, 51, size=n_items)
        self.values = rng.integers(1, 101, size=n_items)
        self.total_weight = int(self.weights.sum())
        self.capacity = int(capacity_ratio * self.total_weight)
        optimum = optimum_dp(self.values, self.weights, self.capacity)
        # succès : valeur à moins de ``success_ratio`` x optimum de l'optimum (0 : optimum exact)
        super().__init__(n_items, optimum=optimum, success_tol=success_ratio * optimum)

    def evaluate(self, x):
        x = np.asarray(x)
        value = x @ self.values
        over = np.maximum(x @ self.weights - self.capacity, 0)
        result = np.where(over == 0, value, -over / self.total_weight).astype(float)
        return float(result) if result.ndim == 0 else result

    def is_feasible(self, x):
        return bool(np.asarray(x) @ self.weights <= self.capacity)
