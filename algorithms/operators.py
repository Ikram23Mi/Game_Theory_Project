"""Opérateurs de l'AG, partagés par l'AG classique et l'AG avec jeu.

Les deux algorithmes utilisent exactement ce code : ils ne diffèrent que par le
choix de l'opérateur de croisement. Cela rend la comparaison équitable.

Conventions :
- ``phi`` désigne la valeur à minimiser (plus petit = meilleur) ;
- ``rng`` est un ``numpy.random.Generator`` (reproductibilité) ;
- un croisement a la signature ``fonction(p1, p2, rng) -> (enfant1, enfant2)``.
"""

import numpy as np


# ---------------------------------------------------------------- sélection
def tournament_selection(phi, n_select, rng, k=3):
    """Sélection par tournoi de taille ``k`` : renvoie ``n_select`` indices de parents."""
    phi = np.asarray(phi)
    candidates = rng.integers(0, len(phi), size=(n_select, k))
    winners = np.argmin(phi[candidates], axis=1)
    return candidates[np.arange(n_select), winners]


# --------------------------------------------------------------- croisements
def uniform_crossover(p1, p2, rng):
    """Croisement uniforme : chaque gène vient de l'un ou l'autre parent (réel ou binaire)."""
    mask = rng.random(len(p1)) < 0.5
    return np.where(mask, p1, p2), np.where(mask, p2, p1)


def arithmetic_crossover(p1, p2, rng):
    """Croisement arithmétique (réel) : enfants situés entre les deux parents."""
    lam = rng.random()
    return lam * p1 + (1.0 - lam) * p2, (1.0 - lam) * p1 + lam * p2


def blx_alpha_crossover(p1, p2, rng, alpha=0.5):
    """BLX-α (réel) : chaque gène est tiré dans l'intervalle des parents, élargi de α de chaque côté.

    Il peut produire des valeurs hors des parents : c'est le croisement le plus exploratoire.
    """
    lo, hi = np.minimum(p1, p2), np.maximum(p1, p2)
    d = hi - lo
    return (rng.uniform(lo - alpha * d, hi + alpha * d),
            rng.uniform(lo - alpha * d, hi + alpha * d))


def one_point_crossover(p1, p2, rng):
    """Croisement à 1 point (binaire)."""
    cut = int(rng.integers(1, len(p1)))
    return (np.concatenate([p1[:cut], p2[cut:]]),
            np.concatenate([p2[:cut], p1[cut:]]))


def two_point_crossover(p1, p2, rng):
    """Croisement à 2 points (binaire)."""
    a, b = np.sort(rng.choice(np.arange(1, len(p1)), size=2, replace=False))
    return (np.concatenate([p1[:a], p2[a:b], p1[b:]]),
            np.concatenate([p2[:a], p1[a:b], p2[b:]]))


# Stratégies du jeu (Partie B) : variantes de croisement selon la représentation.
REAL_CROSSOVERS = [("arithmétique", arithmetic_crossover),
                   ("BLX-α", blx_alpha_crossover),
                   ("uniforme", uniform_crossover)]
BINARY_CROSSOVERS = [("1 point", one_point_crossover),
                     ("2 points", two_point_crossover),
                     ("uniforme", uniform_crossover)]


def get_crossovers(kind, k=3):
    """Liste ordonnée de ``k`` croisements (nom, fonction) pour la représentation ``kind``."""
    table = REAL_CROSSOVERS if kind == "real" else BINARY_CROSSOVERS
    if not 1 <= k <= len(table):
        raise ValueError(f"k doit être compris entre 1 et {len(table)}")
    return table[:k]


# ------------------------------------------------------------------ mutation
def mutate(x, problem, rng, rate=None, sigma_ratio=0.1):
    """Mutation, identique pour toutes les stratégies de croisement.

    Chaque gène mute avec la probabilité ``rate`` (1/dim par défaut).
    Réel : bruit gaussien d'écart-type ``sigma_ratio`` fois l'étendue du domaine, puis retour dans les bornes.
    Binaire : inversion du bit.
    """
    rate = 1.0 / problem.dim if rate is None else rate
    mask = rng.random(len(x)) < rate
    if problem.kind == "real":
        sigma = sigma_ratio * (problem.upper - problem.lower)
        return problem.repair(x + mask * rng.normal(0.0, sigma))
    return np.where(mask, 1 - x, x)


# --------------------------------------------------------------- remplacement
def next_generation(pop, phi, offspring, phi_off, n_elite=1):
    """Remplacement générationnel avec élitisme.

    La nouvelle population contient les ``n_elite`` meilleurs parents et les
    meilleurs enfants pour compléter. Renvoie (population, phi).
    """
    n = len(pop)
    elite = np.argsort(phi)[:n_elite]
    kids = np.argsort(phi_off)[: n - n_elite]
    new_pop = np.vstack([pop[elite], offspring[kids]])
    new_phi = np.concatenate([np.asarray(phi)[elite], np.asarray(phi_off)[kids]])
    return new_pop, new_phi
