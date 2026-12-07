"""Fonction de Rastrigin : continue, très multimodale. Minimum 0 en x = 0."""

import numpy as np

from .base import Problem


class Rastrigin(Problem):
    name = "Rastrigin"
    kind = "real"
    minimize = True

    def __init__(self, dim=10, lower=-5.12, upper=5.12, success_tol=1e-2):
        super().__init__(dim, optimum=0.0, success_tol=success_tol)
        self.lower = np.full(self.dim, lower, dtype=float)
        self.upper = np.full(self.dim, upper, dtype=float)

    def evaluate(self, x):
        x = np.asarray(x, dtype=float)
        value = 10.0 * self.dim + np.sum(x ** 2 - 10.0 * np.cos(2.0 * np.pi * x), axis=-1)
        return float(value) if value.ndim == 0 else value
