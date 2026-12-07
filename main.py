"""Point d'entrée du projet : AG classique contre AG avec théorie des jeux.

Exemples (à lancer depuis le dossier du projet) :
    python main.py                      # expériences complètes : 30 exécutions par configuration
    python main.py --sensitivity        # ajoute l'étude de sensibilité sur beta et x_min
    python main.py --baseline-study     # ajoute l'essai préliminaire sur le choix du croisement de référence
    python main.py --quick              # essai rapide (5 exécutions, 40 générations), dossier results_quick/
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config
from experiments.run_experiments import run_baseline_study, run_experiments, run_sensitivity


def parse_args():
    parser = argparse.ArgumentParser(description="AG classique contre AG avec théorie des jeux.")
    parser.add_argument("--quick", action="store_true",
                        help="essai rapide (5 exécutions, 40 générations), écrit dans results_quick/")
    parser.add_argument("--sensitivity", action="store_true",
                        help="lance aussi l'étude de sensibilité sur beta et x_min")
    parser.add_argument("--baseline-study", action="store_true",
                        help="essai préliminaire : AG classique avec chaque croisement fixe (justifie la référence)")
    parser.add_argument("--with-control", action="store_true",
                        help="ajoute le témoin « AG + hasard » (croisement tiré uniformément, sans apprentissage)")
    parser.add_argument("--runs", type=int, default=None,
                        help=f"nombre d'exécutions par configuration (défaut : {config.N_RUNS})")
    parser.add_argument("--generations", type=int, default=None,
                        help=f"nombre de générations (défaut : {config.GA_PARAMS['n_generations']})")
    parser.add_argument("--results-dir", type=Path, default=None,
                        help="dossier de sortie (défaut : results/)")
    return parser.parse_args()


def main():
    args = parse_args()
    runs, generations, results_dir = args.runs, args.generations, args.results_dir
    if args.quick:
        runs = runs or 5
        generations = generations or 40
        results_dir = results_dir or config.RESULTS_DIR.parent / "results_quick"

    run_experiments(n_runs=runs, n_generations=generations, results_dir=results_dir,
                    with_control=args.with_control)
    if args.baseline_study:
        print("\nChoix du croisement de référence :")
        run_baseline_study(n_runs=runs, n_generations=generations, results_dir=results_dir)
    if args.sensitivity:
        print("\nÉtude de sensibilité :")
        run_sensitivity(n_runs=runs, n_generations=generations, results_dir=results_dir)
        print("Sensibilité écrite dans sensitivity.csv")


if __name__ == "__main__":
    main()
