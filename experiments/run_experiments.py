"""Exécution des expériences : 30 exécutions indépendantes par algorithme et par problème.

Pour chaque problème, on compare deux algorithmes (mêmes paramètres, même budget d'évaluations) :
- l'AG classique, avec un croisement fixe (config.CLASSIC_CROSSOVER) ;
- l'AG avec jeu (« AG + jeu »).
Option avancée ``with_control`` : ajoute le témoin « AG + hasard » (croisement tiré uniformément, sans apprentissage).

L'exécution r utilise la graine BASE_SEED + r pour tous les algorithmes : ils partent de la même
population initiale, ce qui permet un test de Wilcoxon apparié.

Sorties dans ``results/`` : results.csv (mesures), runs.csv (une ligne par exécution),
wilcoxon.csv (jeu contre l'AG classique), proportions.csv (fréquences moyennes des croisements),
convergence.png, proportions.png. Autres fonctions : run_sensitivity, run_baseline_study.
"""

import csv
import time

import numpy as np

import config
from algorithms.genetic_algorithm import GeneticAlgorithm
from algorithms.hybrid_algorithm import HybridGA
from algorithms.operators import get_crossovers
from experiments import metrics
from problems import Knapsack, Rastrigin, Rosenbrock

GAME_NAME = "AG + jeu"
RANDOM_NAME = "AG + hasard"


# ----------------------------------------------------------------- construction
def build_problems():
    p = config.PROBLEMS
    return [Rastrigin(**p["rastrigin"]), Rosenbrock(**p["rosenbrock"]), Knapsack(**p["knapsack"])]


def build_algorithms(problem, ga_params=None, game_params=None, with_control=False):
    """Les algorithmes comparés sur un problème donné : AG classique et AG avec jeu."""
    ga = dict(config.GA_PARAMS if ga_params is None else ga_params)
    game = dict(config.GAME_PARAMS if game_params is None else game_params)
    algorithms = [GeneticAlgorithm(problem, crossover=config.CLASSIC_CROSSOVER, **ga)]
    if with_control:
        algorithms.append(HybridGA(problem, mode="random", **game, **ga))
    algorithms.append(HybridGA(problem, mode="game", **game, **ga))
    return algorithms


def run_configuration(algorithm, seeds):
    return [algorithm.run(seed) for seed in seeds]


# --------------------------------------------------------------------- sorties
def _write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def _fmt(x):
    return "" if isinstance(x, float) and np.isnan(x) else x


def _plot_convergence(data, problems, eval_counts, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(problems), figsize=(5.2 * len(problems), 4.2))
    axes = np.atleast_1d(axes)
    for ax, problem in zip(axes, problems):
        for name, results in data[problem.name].items():
            mean = np.mean([r.history for r in results], axis=0)
            if name == GAME_NAME:
                style = dict(color="#1F3A5F", lw=2.4, zorder=5)
            elif name == RANDOM_NAME:
                style = dict(color="#E07B00", lw=1.8, ls="--", zorder=4)
            else:
                style = dict(lw=1.2, alpha=0.85)
            ax.plot(eval_counts, mean, label=name, **style)
        if problem.minimize:
            ax.set_yscale("log")
        ax.set_title(problem.name)
        ax.set_xlabel("Évaluations de la fonction objectif")
        ax.set_ylabel("Meilleure valeur (moyenne sur les exécutions)")
        ax.grid(alpha=0.3)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_proportions(data, problems, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(problems), figsize=(5.2 * len(problems), 4.2))
    axes = np.atleast_1d(axes)
    for ax, problem in zip(axes, problems):
        props = np.array([r.extras["proportions"] for r in data[problem.name][GAME_NAME]])
        names = [n for n, _ in get_crossovers(problem.kind, props.shape[2])]
        mean, std = props.mean(axis=0), props.std(axis=0)
        gens = np.arange(mean.shape[0])
        for i, name in enumerate(names):
            ax.plot(gens, mean[:, i], lw=2, label=name)
            ax.fill_between(gens, mean[:, i] - std[:, i], mean[:, i] + std[:, i], alpha=0.15)
        ax.set_ylim(0, 1)
        ax.set_title(problem.name)
        ax.set_xlabel("Génération")
        ax.set_ylabel("Fréquence x(t) du croisement")
        ax.grid(alpha=0.3)
        ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------- expériences principales
def run_experiments(n_runs=None, n_generations=None, results_dir=None, verbose=True, with_control=False):
    n_runs = config.N_RUNS if n_runs is None else n_runs
    results_dir = config.RESULTS_DIR if results_dir is None else results_dir
    results_dir.mkdir(parents=True, exist_ok=True)
    ga = dict(config.GA_PARAMS)
    if n_generations is not None:
        ga["n_generations"] = n_generations
    eval_counts = metrics.evaluation_counts(ga["pop_size"], ga["n_generations"])
    seeds = [config.BASE_SEED + r for r in range(n_runs)]
    problems = build_problems()

    data, summary_rows, run_rows, test_rows = {}, [], [], []
    for problem in problems:
        data[problem.name] = {}
        for algorithm in build_algorithms(problem, ga_params=ga, with_control=with_control):
            t0 = time.perf_counter()
            results = run_configuration(algorithm, seeds)
            data[problem.name][algorithm.name] = results
            s = metrics.summarize(results, problem, eval_counts)
            summary_rows.append([problem.name, algorithm.name, s["n_runs"], s["best"], s["mean"], s["std"],
                                 s["success_rate"], _fmt(s["mean_evals_to_success"]),
                                 s["convergence_auc"], s["time_mean"]])
            for seed, r in zip(seeds, results):
                run_rows.append([problem.name, algorithm.name, seed, r.best_value, r.time, r.evaluations])
            if verbose:
                print(f"{problem.name:11s} {algorithm.name:20s} moyenne {s['mean']:10.3f} ± {s['std']:8.3f} "
                      f"| succès {s['success_rate']:4.0%} | {time.perf_counter() - t0:5.1f}s", flush=True)

        # test de Wilcoxon : l'AG avec jeu contre l'AG classique (appariement par graine)
        game_values = [r.best_value for r in data[problem.name][GAME_NAME]]
        for name in [n for n in data[problem.name] if n != GAME_NAME]:
            c = metrics.compare(game_values, [r.best_value for r in data[problem.name][name]],
                                minimize=problem.minimize)
            winner = {"A": GAME_NAME, "B": name}.get(c["winner"], "aucun")
            test_rows.append([problem.name, GAME_NAME, name, c["median_a"], c["median_b"], c["p_value"], winner])

    _write_csv(results_dir / "results.csv",
               ["problem", "algorithm", "n_runs", "best", "mean", "std", "success_rate",
                "mean_evals_to_success", "convergence_auc", "time_mean"], summary_rows)
    _write_csv(results_dir / "runs.csv",
               ["problem", "algorithm", "seed", "best_value", "time", "evaluations"], run_rows)
    prop_rows = []
    for problem in problems:
        props = np.array([r.extras["proportions"] for r in data[problem.name][GAME_NAME]])
        names = [n for n, _ in get_crossovers(problem.kind, props.shape[2])]
        for g in range(props.shape[1]):
            for i, name in enumerate(names):
                prop_rows.append([problem.name, g, name, props[:, g, i].mean(), props[:, g, i].std()])
    _write_csv(results_dir / "proportions.csv", ["problem", "generation", "strategy", "mean", "std"], prop_rows)
    _write_csv(results_dir / "wilcoxon.csv",
               ["problem", "algorithm_a", "algorithm_b", "median_a", "median_b", "p_value", "winner"],
               test_rows)
    _plot_convergence(data, problems, eval_counts, results_dir / "convergence.png")
    _plot_proportions(data, problems, results_dir / "proportions.png")
    if verbose:
        print(f"Résultats écrits dans {results_dir}")
    return data


# ------------------------------------------------------ étude de sensibilité (jeu)
def run_sensitivity(n_runs=None, n_generations=None, results_dir=None, verbose=True):
    """AG avec jeu pour chaque couple (beta, x_min) de config.SENSITIVITY, sur chaque problème."""
    n_runs = config.N_RUNS if n_runs is None else n_runs
    results_dir = config.RESULTS_DIR if results_dir is None else results_dir
    results_dir.mkdir(parents=True, exist_ok=True)
    ga = dict(config.GA_PARAMS)
    if n_generations is not None:
        ga["n_generations"] = n_generations
    eval_counts = metrics.evaluation_counts(ga["pop_size"], ga["n_generations"])
    seeds = [config.BASE_SEED + r for r in range(n_runs)]
    rows = []
    for problem in build_problems():
        for beta in config.SENSITIVITY["beta"]:
            for x_min in config.SENSITIVITY["x_min"]:
                game = dict(config.GAME_PARAMS, beta=beta, x_min=x_min)
                algorithm = HybridGA(problem, mode="game", **game, **ga)
                s = metrics.summarize(run_configuration(algorithm, seeds), problem, eval_counts)
                rows.append([problem.name, beta, x_min, s["mean"], s["std"], s["success_rate"],
                             s["convergence_auc"]])
                if verbose:
                    print(f"{problem.name:11s} beta={beta:<4} x_min={x_min:<5} moyenne {s['mean']:10.3f}", flush=True)
    _write_csv(results_dir / "sensitivity.csv",
               ["problem", "beta", "x_min", "mean", "std", "success_rate", "convergence_auc"], rows)
    return rows


# ------------------------------------------- essai préliminaire : choix du croisement de l'AG classique
def run_baseline_study(n_runs=None, n_generations=None, results_dir=None, verbose=True):
    """AG classique avec chacun des croisements fixes, sur des graines distinctes du run final.

    Sert à justifier le choix du croisement de référence (config.CLASSIC_CROSSOVER).
    """
    n_runs = config.N_RUNS if n_runs is None else n_runs
    results_dir = config.RESULTS_DIR if results_dir is None else results_dir
    results_dir.mkdir(parents=True, exist_ok=True)
    ga = dict(config.GA_PARAMS)
    if n_generations is not None:
        ga["n_generations"] = n_generations
    seeds = [config.BASELINE_STUDY_SEED + r for r in range(n_runs)]
    rows = []
    for problem in build_problems():
        for i, (name, _) in enumerate(get_crossovers(problem.kind, ga["k"])):
            values = np.array([r.best_value for r in run_configuration(
                GeneticAlgorithm(problem, crossover=i, **ga), seeds)])
            rows.append([problem.name, name, values.mean(), values.std(ddof=1) if len(values) > 1 else 0.0])
            if verbose:
                print(f"{problem.name:11s} croisement {name:13s} moyenne {values.mean():10.3f}", flush=True)
    _write_csv(results_dir / "baseline_choice.csv", ["problem", "crossover", "mean", "std"], rows)
    return rows
