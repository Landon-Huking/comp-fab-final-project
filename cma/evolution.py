"""
Differential evolution (Storn and Price 1997), DE/rand/1/bin with greedy selection.
"""

import numpy as np


def keep_in_bounds(member, lower, upper, is_periodic):
    """Wrap periodic parameters (angles) and clip the others to their bounds."""
    span = upper - lower
    wrapped = lower + np.mod(member - lower, span)

    return np.where(is_periodic, wrapped, np.clip(member, lower, upper))


def differential_evolution(fitness, population, bounds, rng, generations,
                           mutation=0.6, crossover=0.9, tolerance=1e-6, target_count=None,
                           patience=None, callback=None):
    """
    Evolve `population` (members as rows) to minimize `fitness`.

    For each member x, three other members a, b, c are combined into a mutant
    a + F (b - c), crossed over with x into a trial u, and u replaces x if it is no worse.
    Fitness values are cached alongside the population.

    Stops early once `target_count` members reach fitness <= tolerance, or once the best
    fitness has not improved for `patience` generations.
    callback(generation, scores), if given, is called before every generation; it may raise
    to abort the run.
    Returns the final population and its fitness values.
    """
    lower, upper, is_periodic = bounds
    population = population.copy()
    population_size, dimension = population.shape
    scores = np.array([fitness(member) for member in population])
    best_score, stagnant_generations = scores.min(), 0

    for generation in range(generations):
        if callback:
            callback(generation, scores)

        if target_count and np.count_nonzero(scores <= tolerance) >= target_count:
            break

        if patience and stagnant_generations >= patience:
            break

        for index in range(population_size):
            others = np.delete(np.arange(population_size), index)
            a, b, c = population[rng.choice(others, 3, replace=False)]
            mutant = a + mutation * (b - c)

            take_mutant = rng.random(dimension) < crossover
            take_mutant[rng.integers(dimension)] = True
            trial = keep_in_bounds(np.where(take_mutant, mutant, population[index]),
                                   lower, upper, is_periodic)

            trial_score = fitness(trial)
            if trial_score <= scores[index]:
                population[index] = trial
                scores[index] = trial_score

        if scores.min() < best_score - tolerance:
            best_score, stagnant_generations = scores.min(), 0
        else:
            stagnant_generations += 1

    return population, scores
