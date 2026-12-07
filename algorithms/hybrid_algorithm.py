"""AG avec théorie des jeux (et son témoin « opérateurs au hasard »).

Hérite de ``GeneticAlgorithm`` : seuls le choix du croisement, l'apprentissage en fin de
génération et les données renvoyées changent. Sélection, mutation, remplacement et
évaluations sont strictement identiques à ceux de l'AG classique.

Deux modes :
- ``"game"``   : le croisement est tiré selon les fréquences x(t) du jeu évolutionnaire,
                 mises à jour à chaque génération par le réplicateur (Partie B) ;
- ``"random"`` : témoin, le croisement est tiré uniformément parmi les K variantes,
                 sans aucun apprentissage. Il mesure l'effet réel de la décision stratégique.
"""

import numpy as np

from game_theory import ReplicatorGame

from .genetic_algorithm import GeneticAlgorithm


class HybridGA(GeneticAlgorithm):
    def __init__(self, problem, mode="game", beta=0.3, x_min=0.05, eps0=0.01, **ga_params):
        if mode not in ("game", "random"):
            raise ValueError("mode doit valoir 'game' ou 'random'")
        super().__init__(problem, **ga_params)
        self.mode = mode
        self.k_strategies = len(self.crossovers)
        self.game = ReplicatorGame(k=self.k_strategies, beta=beta, x_min=x_min, eps0=eps0)
        self._usage = []

    @property
    def name(self):
        return "AG + jeu" if self.mode == "game" else "AG + hasard"

    # ----------------------------------------------------- points d'extension
    def choose_operator(self, rng):
        if self.mode == "game":
            return self.game.draw(rng)
        return int(rng.integers(self.k_strategies))

    def update(self, ops, phi_parents, phi_children, phi_pop):
        played = ops[ops >= 0]
        counts = np.bincount(played, minlength=self.k_strategies)
        self._usage.append(counts / max(1, counts.sum()))      # usage réel de chaque croisement
        if self.mode == "game":
            self.game.update(ops, phi_parents, phi_children, phi_pop)

    def extras(self):
        out = {"usage": np.array(self._usage)}                  # (n_générations, K)
        if self.mode == "game":
            out["proportions"] = self.game.proportions()        # (n_générations + 1, K)
        return out

    # ------------------------------------------------------------ exécution
    def run(self, seed):
        self.game.reset()          # chaque exécution repart de fréquences uniformes
        self._usage = []
        return super().run(seed)
