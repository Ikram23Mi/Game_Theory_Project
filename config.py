"""Paramètres du projet, regroupés au même endroit.

Modifier une valeur ici suffit : les algorithmes, les problèmes et les expériences
la lisent depuis ce fichier. Les valeurs du jeu (beta, x_min, eps0) sont celles de la
Partie B du rapport.
"""

from pathlib import Path

# ----------------------------------------------------------------- AG (commun)
GA_PARAMS = dict(
    k=3,                    # nombre de croisements en concurrence (stratégies du jeu)
    pop_size=100,
    n_generations=200,
    crossover_rate=0.9,
    mutation_rate=None,     # None : 1/dim par gène
    tournament_size=3,
    n_elite=1,
)

# ------------------------------------------------------------------------ jeu
GAME_PARAMS = dict(
    beta=0.3,               # lissage des gains
    x_min=0.05,             # plancher des fréquences (k * x_min < 1)
    eps0=0.01,              # gain minimal (garantit f_i > 0)
)

# Valeurs testées pour l'étude de sensibilité (Partie E)
SENSITIVITY = dict(
    beta=[0.1, 0.3, 0.5],
    x_min=[0.02, 0.05, 0.10],
)

# ------------------------------------------------------------------- problèmes
# success_tol : un résultat est un « succès » s'il est à moins de success_tol de l'optimum.
#   Rastrigin  : le meilleur optimum local vaut environ 1 ; 0,5 signifie « dans le bassin de l'optimum global ».
#   Rosenbrock : en dimension 10, le meilleur optimum local vaut 3,99 ; 3,9 signifie « dans le bassin de l'optimum global ».
#   Sac à dos  : success_ratio = fraction de l'optimum (0,005 = à 0,5 % de l'optimum).
PROBLEMS = dict(
    rastrigin=dict(dim=10, lower=-5.12, upper=5.12, success_tol=0.5),
    rosenbrock=dict(dim=10, lower=-5.0, upper=10.0, success_tol=3.9),
    knapsack=dict(n_items=100, seed=0, capacity_ratio=0.5, success_ratio=0.005),
)

# ----------------------------------------------------------------- expériences
CLASSIC_CROSSOVER = "uniforme"   # croisement fixe de l'AG classique (même nom pour les représentations réelle et binaire)
N_RUNS = 30                 # exécutions indépendantes par configuration et par problème
BASE_SEED = 2000            # l'exécution r utilise la graine BASE_SEED + r, pour tous les algorithmes
BASELINE_STUDY_SEED = 1000  # graines (1000 + r) de l'essai préliminaire qui justifie le choix du croisement de l'AG classique
RESULTS_DIR = Path(__file__).resolve().parent / "results"
