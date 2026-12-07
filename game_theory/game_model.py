"""Jeu évolutionnaire sur le choix du croisement (Partie B du rapport).

Joueur   : la population de l'AG, vue comme un joueur collectif.
Stratégie: une variante d'opérateur de croisement (K stratégies).
État     : x(t), les fréquences d'usage = une stratégie mixte (somme 1).
Gain     : amélioration normalisée apportée par chaque stratégie, lissée dans le temps.
Mise à jour : dynamique du réplicateur, puis plancher x_min.

Ce module ne dépend ni de l'AG ni des problèmes : il reçoit seulement des valeurs
de φ (à minimiser) et des indices de stratégies.
"""

import numpy as np


class ReplicatorGame:
    def __init__(self, k=3, beta=0.3, x_min=0.05, eps0=0.01, eps=1e-12):
        if k < 1:
            raise ValueError("k doit être au moins 1")
        if not 0.0 < beta <= 1.0:
            raise ValueError("beta doit être dans ]0, 1]")
        if x_min < 0.0 or k * x_min >= 1.0:
            raise ValueError("x_min doit vérifier 0 <= x_min et k * x_min < 1")
        self.k = k
        self.beta = beta          # lissage des gains
        self.x_min = x_min        # plancher des fréquences
        self.eps0 = eps0          # gain minimal (garantit f_i > 0)
        self.eps = eps            # évite une division par zéro
        self.reset()

    def reset(self):
        """Fréquences uniformes x_i(0) = 1/K, gains lissés g_i(0) = 0."""
        self.x = np.full(self.k, 1.0 / self.k)
        self.g = np.zeros(self.k)
        self._history = [self.x.copy()]

    # ------------------------------------------------------------- décision
    def draw(self, rng):
        """Tire une stratégie avec la probabilité x_i(t)."""
        return int(rng.choice(self.k, p=self.x))

    # ---------------------------------------------------------------- gains
    def event_gains(self, phi_parents, phi_children, phi_pop):
        """Gain normalisé u_e de chaque croisement, dans [0, 1].

        delta_e = moyenne(φ parents) - min(φ enfants)
        u_e     = min(1, max(0, delta_e) / (R_t + eps)),  R_t = φ_max - φ_min de la population.

        ``phi_parents`` et ``phi_children`` : tableaux (n_croisements, 2).
        """
        delta = np.asarray(phi_parents).mean(axis=1) - np.asarray(phi_children).min(axis=1)
        r_t = np.max(phi_pop) - np.min(phi_pop)
        return np.minimum(1.0, np.maximum(0.0, delta) / (r_t + self.eps))

    # ------------------------------------------------------------ mise à jour
    def replicator_step(self):
        """Réplicateur sur f_i = g_i + eps0, puis plancher x_min."""
        f = self.g + self.eps0
        y = self.x * f / np.dot(self.x, f)
        self.x = self.x_min + (1.0 - self.k * self.x_min) * y
        self._history.append(self.x.copy())

    def update(self, ops, phi_parents, phi_children, phi_pop):
        """Fin de génération : met à jour les gains lissés g_i puis les fréquences x_i.

        ``ops[j]`` est l'indice de la stratégie jouée par le croisement j, ou -1
        s'il n'y a pas eu de croisement (ces paires sont ignorées).
        Une stratégie non jouée pendant la génération garde son gain g_i.
        """
        ops = np.asarray(ops)
        u = self.event_gains(phi_parents, phi_children, phi_pop)
        for i in range(self.k):
            played = ops == i
            if played.any():
                m_i = u[played].mean()
                self.g[i] = (1.0 - self.beta) * self.g[i] + self.beta * m_i
        self.replicator_step()

    # ----------------------------------------------------------- historique
    def proportions(self):
        """Fréquences x(t) à chaque génération, tableau (n_générations + 1, K)."""
        return np.array(self._history)
