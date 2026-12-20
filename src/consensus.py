"""Self-consistency: sample several formulations, solve each, and keep the majority outcome.

A small model's algebra slips (a reversed inequality, a dropped term) vary between
samples, while a faithful formulation tends to recur, so agreement on the solved
outcome is evidence the compiler and reviewer cannot give on their own. The vote is
over solver outcomes, not over formulation text: equivalent formulations agree.
"""

from .solver import solve_model

SAMPLE_TEMPERATURE = 0.7


def outcome_key(solution):
    """Solutions agree when they share a status and, if optimal, the objective to 6 significant digits."""
    if solution["status"] == "optimal" and solution["objective"] is not None:
        return f"optimal:{solution['objective']:.6g}"
    return solution["status"]


def formulate_by_vote(generate, *, samples, time_limit=None, solve=solve_model, escalate=None):
    """Call generate(temperature=..., seed=...) up to `samples` times and vote on solved outcomes.

    The first sample is greedy (temperature 0), so samples=1 is the ordinary pipeline.
    Sampling stops once one outcome holds a strict majority of all planned samples.
    If none does and `escalate` is given, escalate() (for example a draft from a model
    that reasons first) decides: its outcome is returned when it produces one. Otherwise
    ties go to the outcome reached first. Returns (problem, model, solution, votes); if
    no sample produced a formulation, the first sample's error is raised.
    """
    if samples < 1:
        raise ValueError("At least one sample is required.")
    groups, votes, first_error = {}, [], None
    for index in range(samples):
        temperature = 0 if index == 0 else SAMPLE_TEMPERATURE
        try:
            problem, model = generate(temperature=temperature, seed=index)
        except Exception as error:  # noqa: BLE001 - a failed sample is one lost vote, not a failed run
            first_error = first_error or error
            votes.append({"sample": index, "outcome": None, "error": f"{type(error).__name__}: {error}"[:300]})
            continue
        solution = solve(model) if time_limit is None else solve(model, time_limit=time_limit)
        key = outcome_key(solution)
        votes.append({"sample": index, "outcome": key})
        groups.setdefault(key, []).append((problem, model, solution))
        if len(groups[key]) * 2 > samples:
            break
    majority = any(len(members) * 2 > samples for members in groups.values())
    if not majority and escalate is not None:
        try:
            problem, model = escalate()
        except Exception as error:  # noqa: BLE001 - fall back to the plurality of the samples
            first_error = first_error or error
            votes.append({"sample": "escalated", "outcome": None, "error": f"{type(error).__name__}: {error}"[:300]})
        else:
            solution = solve(model) if time_limit is None else solve(model, time_limit=time_limit)
            votes.append({"sample": "escalated", "outcome": outcome_key(solution)})
            return problem, model, solution, votes
    if not groups:
        raise first_error
    # dict order is first-reached order, so max() keeps the earliest outcome on ties.
    winner = max(groups, key=lambda key: len(groups[key]))
    problem, model, solution = groups[winner][0]
    return problem, model, solution, votes
