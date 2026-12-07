"""AG classique : un seul opérateur de croisement, fixé à l'avance.

Cette classe est aussi la base de l'AG avec jeu (``hybrid_algorithm.py``), qui
ne redéfinit que trois points d'extension :
- ``choose_operator`` : quel croisement utiliser pour ce croisement-ci ;
- ``update``          : ce que l'algorithme apprend à la fin de la génération ;
- ``extras``          : données supplémentaires à renvoyer (ex. fréquences des stratégies).

Tout le reste (sélection, mutation, remplacement, évaluations) est identique,
ce qui rend la comparaison équitable.
"""

import time
from dataclasses import dataclass, field

import numpy as np

from .operators import get_crossovers, mutate, next_generation, tournament_selection


@dataclass
class RunResult:
    """Résultat d'une exécution."""
    best_solution: np.ndarray
    best_value: float                 # valeur naturelle du meilleur individu final
    history: np.ndarray               # meilleure valeur naturelle à chaque génération (génération 0 incluse)
    evaluations: int                  # nombre d'évaluations de la fonction objectif
    time: float                       # temps de calcul (secondes)
    extras: dict = field(default_factory=dict)


class GeneticAlgorithm:
    def __init__(self, problem, crossover=0, k=3, pop_size=100, n_generations=200,
                 crossover_rate=0.9, mutation_rate=None, tournament_size=3, n_elite=1):
        self.problem = problem
        self.crossovers = get_crossovers(problem.kind, k)       # liste (nom, fonction)
        if isinstance(crossover, str):
            crossover = [name for name, _ in self.crossovers].index(crossover)
        self.fixed = int(crossover)
        self.pop_size = pop_size
        self.n_generations = n_generations
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate            # None : 1/dim
        self.tournament_size = tournament_size
        self.n_elite = n_elite

    @property
    def name(self):
        return f"AG classique ({self.crossovers[self.fixed][0]})"

    # ----------------------------------------------------- points d'extension
    def choose_operator(self, rng):
        """Indice du croisement à utiliser. Ici : toujours le même."""
        return self.fixed

    def update(self, ops, phi_parents, phi_children, phi_pop):
        """Appelé à la fin de chaque génération, après évaluation des enfants.

        ``ops[j]``         : indice du croisement joué par la paire j (-1 : pas de croisement) ;
        ``phi_parents[j]`` : φ des deux parents de la paire j, forme (n_paires, 2) ;
        ``phi_children[j]``: φ des deux enfants (après mutation), forme (n_paires, 2) ;
        ``phi_pop``        : φ de la population au début de la génération.
        L'AG classique n'apprend rien.
        """

    def extras(self):
        return {}

    # ------------------------------------------------------------ exécution
    def run(self, seed):
        problem = self.problem
        rng = np.random.default_rng(seed)
        start = time.perf_counter()

        pop = problem.random_population(self.pop_size, rng)
        phi = problem.phi(pop)
        evaluations = self.pop_size
        history = [problem.value_from_phi(phi.min())]
        n_pairs = (self.pop_size + 1) // 2

        for _ in range(self.n_generations):
            # sélection des parents
            parents = tournament_selection(phi, 2 * n_pairs, rng, self.tournament_size)
            # croisement (opérateur choisi pour chaque paire) puis mutation
            children = np.empty((2 * n_pairs, problem.dim), dtype=pop.dtype)
            ops = np.full(n_pairs, -1)
            for j in range(n_pairs):
                a, b = pop[parents[2 * j]], pop[parents[2 * j + 1]]
                if rng.random() < self.crossover_rate:
                    i = self.choose_operator(rng)
                    c1, c2 = self.crossovers[i][1](a, b, rng)
                    c1, c2 = problem.repair(c1), problem.repair(c2)
                    ops[j] = i
                else:
                    c1, c2 = a.copy(), b.copy()
                children[2 * j] = mutate(c1, problem, rng, self.mutation_rate)
                children[2 * j + 1] = mutate(c2, problem, rng, self.mutation_rate)
            # évaluation des enfants
            phi_children = problem.phi(children)
            evaluations += len(children)
            # apprentissage éventuel (AG avec jeu)
            self.update(ops, phi[parents].reshape(n_pairs, 2),
                        phi_children.reshape(n_pairs, 2), phi)
            # remplacement avec élitisme
            pop, phi = next_generation(pop, phi, children, phi_children, self.n_elite)
            history.append(problem.value_from_phi(phi.min()))

        best = int(np.argmin(phi))
        return RunResult(best_solution=pop[best].copy(),
                         best_value=float(problem.value_from_phi(phi[best])),
                         history=np.array(history, dtype=float),
                         evaluations=evaluations,
                         time=time.perf_counter() - start,
                         extras=self.extras())
