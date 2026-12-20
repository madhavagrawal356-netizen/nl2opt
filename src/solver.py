from math import isfinite

from pyomo import environ as pyo
from pyomo.contrib.appsi.solvers import Highs
from pyomo.repn import generate_standard_repn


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
        # highspy may be missing or blocked from loading (for example by Windows
        # Smart App Control); SciPy ships its own build of HiGHS.
        return _solve_with_scipy(model, constraints, time_limit)
    solver.config.load_solution = False
    solver.config.time_limit = time_limit
    result = solver.solve(model)
    has_solution = result.best_feasible_objective is not None
    if has_solution:
        solver.load_vars()
    return _result(model, result.termination_condition.name, has_solution)


def _solve_with_scipy(model, constraints, time_limit):
    """Solve the same linear model with scipy.optimize.milp, which runs HiGHS."""
    try:
        import numpy as np
        from scipy.optimize import Bounds, LinearConstraint, milp
        from scipy.sparse import csr_array
    except ImportError as error:
        raise RuntimeError("HiGHS is unavailable; install the highspy package or SciPy.") from error

    variables = list(model.component_data_objects(pyo.Var, active=True))
    column = {id(variable): position for position, variable in enumerate(variables)}

    def linear(expression, label):
        repn = generate_standard_repn(expression, compute_values=True)
        if not repn.is_linear():
            raise ValueError(f"{label} is not linear.")
        return pyo.value(repn.constant), [(column[id(v)], float(c)) for v, c in zip(repn.linear_vars, repn.linear_coefs)]

    sense = model.objective.sense
    # The objective constant needs no column; pyo.value(model.objective) includes it.
    _, terms = linear(model.objective.expr, "The objective")
    cost = np.zeros(len(variables))
    for position, coefficient in terms:
        cost[position] += coefficient if sense == pyo.minimize else -coefficient

    rows, columns, values, lower, upper = [], [], [], [], []
    for row_number, row in enumerate(constraints):
        constant, terms = linear(row.body, f"Constraint {row.name}")
        for position, coefficient in terms:
            rows.append(row_number)
            columns.append(position)
            values.append(coefficient)
        lower.append(pyo.value(row.lower) - constant if row.has_lb() else -np.inf)
        upper.append(pyo.value(row.upper) - constant if row.has_ub() else np.inf)

    def bound(value, default):
        return default if value is None else float(value)

    low = np.array([bound(v.value if v.fixed else v.lb, -np.inf) for v in variables])
    high = np.array([bound(v.value if v.fixed else v.ub, np.inf) for v in variables])
    integrality = np.array([1 if v.is_integer() or v.is_binary() else 0 for v in variables])
    options = {"disp": False, **({"time_limit": float(time_limit)} if time_limit is not None else {})}
    matrix = csr_array((values, (rows, columns)), shape=(len(constraints), len(variables)))
    result = milp(cost, integrality=integrality, bounds=Bounds(low, high),
                  constraints=[LinearConstraint(matrix, lower, upper)] if constraints else None, options=options)

    message = str(result.message).casefold()
    if result.status == 0:
        status = "optimal"
    elif result.status == 1:
        status = "maxTimeLimit" if "time" in message else "iterationLimit"
    elif result.status == 2:
        status = "infeasibleOrUnbounded" if "unbounded" in message else "infeasible"
    elif result.status == 3:
        status = "unbounded"
    else:
        status = "error"
    has_solution = result.x is not None and status not in {"infeasible", "unbounded", "infeasibleOrUnbounded"}
    if has_solution:
        for variable, value in zip(variables, result.x):
            if not variable.fixed:
                variable.set_value(float(value), skip_validation=True)
    return _result(model, status, has_solution)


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
