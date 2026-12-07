"""Mesures et test statistique (Partie E du rapport).

Pour une configuration (un algorithme sur un problème), ``summarize`` calcule :
meilleure valeur, moyenne, écart-type, taux de succès, vitesse de convergence et temps.
``compare`` applique le test de Wilcoxon (échantillons appariés par graine) entre deux algorithmes.

Toutes les valeurs sont des valeurs *naturelles* de l'objectif (celles de ``problem.evaluate``).
"""

import numpy as np
from scipy.stats import wilcoxon


# ------------------------------------------------------ vitesse de convergence
def evaluation_counts(pop_size, n_generations):
    """Nombre cumulé d'évaluations de la fonction objectif à chaque génération (0 incluse)."""
    children = 2 * ((pop_size + 1) // 2)
    return pop_size + children * np.arange(n_generations + 1)


def evals_to_success(history, problem, eval_counts):
    """Nombre d'évaluations nécessaires pour atteindre le seuil de succès (NaN si jamais atteint)."""
    for t, value in enumerate(history):
        if problem.is_success(value):
            return float(eval_counts[t])
    return float("nan")


def convergence_auc(history, problem):
    """Aire normalisée sous la courbe de convergence : plus c'est petit, plus la convergence est rapide.

    On suit l'écart à l'optimum, ramené à sa valeur initiale (1 au départ, 0 si l'optimum est atteint),
    puis on en prend la moyenne sur toutes les générations. Cette mesure existe même quand le seuil
    de succès n'est jamais atteint.
    """
    gap = np.abs(np.asarray(history, dtype=float) - problem.optimum)
    if gap[0] == 0.0:
        return 0.0
    return float(np.mean(gap / gap[0]))


# ----------------------------------------------------------------- résumé
def summarize(results, problem, eval_counts):
    """Mesures d'une configuration à partir de la liste de ses ``RunResult``."""
    values = np.array([r.best_value for r in results], dtype=float)
    n = len(values)
    successes = np.array([problem.is_success(v) for v in values])
    evals = np.array([evals_to_success(r.history, problem, eval_counts) for r in results])
    return {
        "n_runs": n,
        "best": float(values.min() if problem.minimize else values.max()),
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)) if n > 1 else 0.0,
        "success_rate": float(successes.mean()),
        "mean_evals_to_success": float(np.nanmean(evals)) if np.isfinite(evals).any() else float("nan"),
        "convergence_auc": float(np.mean([convergence_auc(r.history, problem) for r in results])),
        "time_mean": float(np.mean([r.time for r in results])),
    }


# ----------------------------------------------------------- test de Wilcoxon
def compare(values_a, values_b, minimize=True, alpha=0.05):
    """Test de Wilcoxon bilatéral entre deux algorithmes, sur les meilleures valeurs finales.

    Les deux séries doivent être appariées : même graine, donc même population initiale.
    Renvoie p, le vainqueur ("A", "B" ou "aucun") et si l'écart est significatif au seuil alpha.
    Le vainqueur n'est désigné que si le test est significatif.
    """
    a = np.asarray(values_a, dtype=float)
    b = np.asarray(values_b, dtype=float)
    if len(a) != len(b):
        raise ValueError("les deux séries doivent avoir la même longueur (appariement par graine)")
    diff = a - b
    if np.all(diff == 0):
        p, stat = 1.0, 0.0                      # aucune différence : le test n'est pas défini
    else:
        res = wilcoxon(a, b, alternative="two-sided")
        p, stat = float(res.pvalue), float(res.statistic)
    significant = bool(p < alpha)
    winner = "aucun"
    if significant:
        a_lower = np.median(diff) < 0 if np.median(diff) != 0 else a.mean() < b.mean()
        winner = "A" if a_lower == minimize else "B"
    return {"p_value": p, "statistic": stat, "significant": significant, "winner": winner,
            "median_a": float(np.median(a)), "median_b": float(np.median(b))}

