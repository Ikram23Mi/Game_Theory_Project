"""Fonction de Rosenbrock : continue, vallée étroite et courbe. Minimum 0 en x = (1, ..., 1)."""

import numpy as np

from .base import Problem


class Rosenbrock(Problem):
    name = "Rosenbrock"
    kind = "real"
    minimize = True

    def __init__(self, dim=10, lower=-5.0, upper=10.0, success_tol=1e-2):
        super().__init__(dim, optimum=0.0, success_tol=success_tol)
        self.lower = np.full(self.dim, lower, dtype=float)
        self.upper = np.full(self.dim, upper, dtype=float)

    def evaluate(self, x):
        x = np.asarray(x, dtype=float)
        a, b = x[..., :-1], x[..., 1:]
        value = np.sum(100.0 * (b - a ** 2) ** 2 + (1.0 - a) ** 2, axis=-1)
        return float(value) if value.ndim == 0 else value
