# Genetic_Game_Theory_Project

Algorithme génétique (AG) classique contre AG dont le choix du croisement est piloté par un jeu
évolutionnaire (dynamique du réplicateur). Python 3.8 ou plus.

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows   (Linux / macOS : source .venv/bin/activate)
pip install -r requirements.txt
```

## Structure et rôle des fichiers

```
Genetic_Game_Theory_Project/
├── main.py                    Point d'entrée : lance les expériences
├── config.py                  TOUS les paramètres (AG, jeu, problèmes, expériences)
├── requirements.txt           numpy, matplotlib, scipy
├── problems/                  Les problèmes à optimiser
│   ├── base.py                  Interface commune : evaluate, phi, bornes, optimum, succès
│   ├── rastrigin.py             Continu, multimodal
│   ├── rosenbrock.py            Continu, vallée étroite
│   └── knapsack.py              Binaire, contrainte de capacité, optimum exact (prog. dynamique)
├── algorithms/                Les algorithmes
│   ├── operators.py             Sélection, croisements, mutation, remplacement (partagés)
│   ├── genetic_algorithm.py     AG classique (croisement fixe) + classe RunResult
│   └── hybrid_algorithm.py      AG avec jeu, et témoin « opérateurs au hasard »
├── game_theory/
│   └── game_model.py            Jeu évolutionnaire : tirage, gains, réplicateur, plancher
├── experiments/
│   ├── metrics.py               Mesures et test de Wilcoxon
│   └── run_experiments.py       30 exécutions par configuration, CSV et figures
├── tests/                     Tests automatiques (unittest)
└── results/                   Sorties : CSV (résultats, tests, sensibilité, proportions) et figures
```

Ordre de dépendance (chaque fichier n'utilise que ceux qui le précèdent) :
`problems` → `operators` → `genetic_algorithm` → `hybrid_algorithm` (avec `game_model`) →
`metrics` → `run_experiments` → `main`.

Fichiers produits dans `results/` : `results.csv` (mesures par problème et par algorithme), `runs.csv` (une ligne par
exécution), `wilcoxon.csv` (test de Wilcoxon), `proportions.csv` (fréquences moyennes des croisements),
`sensitivity.csv` (sensibilité à β et x_min), `baseline_choice.csv` (essai préliminaire sur le croisement de référence),
`convergence.png` et `proportions.png`.

## Lancer le projet

Toutes les commandes se lancent depuis le dossier du projet.

```bash
python main.py --quick          # essai rapide (5 exécutions, 40 générations) -> results_quick/
python main.py                  # expériences principales : AG classique contre AG avec jeu, 30 exécutions par problème (~1 min)
python main.py --baseline-study --sensitivity   # reproduit TOUS les résultats du rapport (~10 minutes)
python main.py --with-control   # option : ajoute le témoin « AG + hasard » (croisement tiré uniformément)
python main.py --help           # toutes les options
```

## Tester

```bash
python -m unittest              # lance les 55 tests (~5 secondes)
python -m unittest -v           # même chose, en listant chaque test
python -m unittest tests.test_game_model            # un seul fichier de tests
python -m unittest tests.test_game_model.TestReplicatorGame.test_worked_example_of_the_report   # un seul test
```

Un test qui passe affiche `ok`. À la fin : `OK` si tout passe, `FAILED (...)` sinon.

Pour vérifier que les tests détectent vraiment une erreur : dans `game_theory/game_model.py`, remplacer
`np.dot(self.x, f)` par `np.sum(f)` dans `replicator_step`, relancer `python -m unittest` (plusieurs tests
doivent échouer), puis remettre la ligne d'origine.

## Essayer à la main

```python
# python (depuis le dossier du projet)
import config
from problems import Rastrigin
from algorithms.genetic_algorithm import GeneticAlgorithm
from algorithms.hybrid_algorithm import HybridGA

problem = Rastrigin(**config.PROBLEMS["rastrigin"])

classic = GeneticAlgorithm(problem, crossover="uniforme", **config.GA_PARAMS).run(seed=1)
game = HybridGA(problem, mode="game", **config.GAME_PARAMS, **config.GA_PARAMS).run(seed=1)

print(classic.best_value, game.best_value)           # meilleures valeurs finales
print(game.extras["proportions"][[0, 50, 200]])      # fréquences des croisements aux générations 0, 50, 200
```

## Modifier les paramètres

Tout est dans `config.py` : taille de population, nombre de générations, taux de croisement, paramètres
du jeu (`beta`, `x_min`, `eps0`), dimension des problèmes, seuils de succès, nombre d'exécutions.

## Ajouter un problème

Créer un fichier dans `problems/` avec une classe qui hérite de `Problem` et définit `evaluate` (valeurs
naturelles ; `kind`, `minimize`, bornes et optimum connu comme dans `rastrigin.py`), l'exporter dans
`problems/__init__.py`, puis l'ajouter dans `build_problems()` de `experiments/run_experiments.py`.
Les algorithmes n'ont pas besoin d'être modifiés.
