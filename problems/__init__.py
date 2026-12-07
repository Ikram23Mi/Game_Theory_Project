"""Problèmes d'optimisation utilisés pour tester les algorithmes."""

from .base import Problem
from .rastrigin import Rastrigin
from .rosenbrock import Rosenbrock
from .knapsack import Knapsack

__all__ = ["Problem", "Rastrigin", "Rosenbrock", "Knapsack"]
