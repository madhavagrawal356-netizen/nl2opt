from math import isfinite

from pyomo import environ as pyo
from pyomo.contrib.appsi.solvers import Highs


def solve_model(model, *, time_limit=None):
    """Solve a compiled model and only report values when a primal solution exists."""
    if time_limit is not None and (not isfinite(time_limit) or time_limit <= 0):
        raise ValueError("Time limit must be a positive finite number.")

    constraints = list(model.component_data_objects(pyo.Constraint, active=True))
    if pyo.is_fixed(model.objective.expr) and all(pyo.is_fixed(row.body) for row in constraints):
        # HiGHS treats an LP with no columns as empty. Evaluate it directly instead.
        for row in constraints:
            body = pyo.value(row.body)
            if (row.has_lb() and body < pyo.value(row.lower)) or (row.has_ub() and body > pyo.value(row.upper)):
                return _result(model, "infeasible", False)
        return _result(model, "optimal", True)

    solver = Highs()
    if not solver.available():
        raise RuntimeError("HiGHS is unavailable; install the highspy package.")
    solver.config.load_solution = False
    solver.config.time_limit = time_limit
    result = solver.solve(model)
    has_solution = result.best_feasible_objective is not None
    if has_solution:
        solver.load_vars()
    return _result(model, result.termination_condition.name, has_solution)


def _result(model, status, has_solution):
    variables = {}
    if has_solution:
        original_names = getattr(model, "_nl2opt_names", {})
        for component in model.component_objects(pyo.Var, active=True):
            entries = []
            for index, variable in component.items():
                indices = [] if index is None else list(index) if isinstance(index, tuple) else [index]
                # Every supported domain includes zero; choose it for unused variables.
                entries.append({"indices": indices, "value": 0.0 if variable.value is None else variable.value})
            variables[original_names.get(component.local_name, component.local_name)] = entries
    return {
        "status": status,
        "objective": pyo.value(model.objective) if has_solution else None,
        "variables": variables,
    }
