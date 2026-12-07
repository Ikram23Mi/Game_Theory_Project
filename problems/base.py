"""Interface commune des problèmes.

Tout problème fournit : une évaluation, des bornes (si représentation réelle),
une direction (minimiser ou maximiser) et son optimum connu. Les algorithmes
n'utilisent que cette interface : ajouter un problème ne demande donc aucune
modification de l'AG.

Convention : ``evaluate`` renvoie la valeur *naturelle* de l'objectif, et
``phi`` renvoie la valeur à *minimiser* (φ de la Partie B), c'est-à-dire
``evaluate`` si le problème est une minimisation, ``-evaluate`` sinon.
"""

from abc import ABC, abstractmethod

import numpy as np


class Problem(ABC):
    name = "problem"
    kind = "real"          # "real" (solutions réelles) ou "binary" (bits)
    minimize = True        # True : minimiser ; False : maximiser

    def __init__(self, dim, optimum, success_tol):
        self.dim = int(dim)
        self.optimum = float(optimum)        # meilleure valeur naturelle connue
        self.success_tol = float(success_tol)
        self.lower = None                    # bornes, pour kind == "real"
        self.upper = None

    # ---------- à définir dans chaque problème ----------
    @abstractmethod
    def evaluate(self, x):
        """Valeur naturelle de l'objectif.

        ``x`` de forme (dim,) -> float ; de forme (N, dim) -> tableau (N,).
        """

    # ---------- fournis par l'interface ----------
    def phi(self, x):
        """Valeur à minimiser (φ). Plus petit = meilleur, quel que soit le problème."""
        value = self.evaluate(x)
        return value if self.minimize else -value

    def value_from_phi(self, phi):
        """Opération inverse de ``phi`` : retrouve la valeur naturelle."""
        return phi if self.minimize else -phi

    @property
    def phi_optimum(self):
        return self.optimum if self.minimize else -self.optimum

    def is_success(self, value):
        """Vrai si la valeur naturelle ``value`` atteint l'optimum à ``success_tol`` près."""
        return abs(value - self.optimum) <= self.success_tol

    def random_population(self, n, rng):
        """Population initiale de ``n`` individus (``rng`` : numpy.random.Generator)."""
        if self.kind == "real":
            return rng.uniform(self.lower, self.upper, size=(n, self.dim))
        return rng.integers(0, 2, size=(n, self.dim))

    def repair(self, x):
        """Ramène les solutions réelles dans les bornes (sans effet pour le binaire)."""
        if self.kind == "real":
            return np.clip(x, self.lower, self.upper)
        return x
