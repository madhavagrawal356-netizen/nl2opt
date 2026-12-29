import unittest
from unittest.mock import patch

import pandas as pd
from pyomo import environ as pyo

from src import evals
from src.miplib_nl import compare_result
from src.solver import solve_model


def _model(variables, objective, constraints, sense=pyo.minimize):
    model = pyo.ConcreteModel()
    for name, domain in variables.items():
        model.add_component(name, pyo.Var(domain=domain))
    model.objective = pyo.Objective(expr=objective(model), sense=sense)
    model.rows = pyo.ConstraintList()
    for row in constraints(model):
        model.rows.add(row)
    return model


def _transport():
    plants = pd.read_csv(evals.DATA_DIR / "plants.csv").set_index("plant")["supply"]
    markets = pd.read_csv(evals.DATA_DIR / "markets.csv").set_index("market")["demand"]
    cost = pd.read_csv(evals.DATA_DIR / "shipping_costs.csv").set_index(["plant", "market"])["cost"]
    model = pyo.ConcreteModel()
    model.x = pyo.Var(list(cost.index), domain=pyo.NonNegativeReals)
    model.objective = pyo.Objective(expr=sum(cost[k] * model.x[k] for k in cost.index))
    model.rows = pyo.ConstraintList()
    for p in plants.index:
        model.rows.add(sum(model.x[p, m] for m in markets.index) <= plants[p])
    for m in markets.index:
        model.rows.add(sum(model.x[p, m] for p in plants.index) >= markets[m])
    return model


def _assignment():
    cost = pd.read_csv(evals.DATA_DIR / "assignment_costs.csv").set_index(["worker", "task"])["cost"]
    workers, tasks = sorted({w for w, _ in cost.index}), sorted({t for _, t in cost.index})
    model = pyo.ConcreteModel()
    model.x = pyo.Var(list(cost.index), domain=pyo.Binary)
    model.objective = pyo.Objective(expr=sum(cost[k] * model.x[k] for k in cost.index))
    model.rows = pyo.ConstraintList()
    for w in workers:
        model.rows.add(sum(model.x[w, t] for t in tasks) == 1)
    for t in tasks:
        model.rows.add(sum(model.x[w, t] for w in workers) == 1)
    return model


R, I, B = pyo.NonNegativeReals, pyo.NonNegativeIntegers, pyo.Binary
# Independent formulations of every case, written from the case text.
REFERENCES = {
    "production-lp": lambda: _model(
        {"d": R, "w": R}, lambda m: 3 * m.d + 5 * m.w,
        lambda m: [m.d <= 4, 2 * m.w <= 12, 3 * m.d + 2 * m.w <= 18], pyo.maximize),
    "project-selection": lambda: _model(
        {"a": B, "b": B, "c": B}, lambda m: 5 * m.a + 4 * m.b + 3 * m.c,
        lambda m: [2 * m.a + 3 * m.b + m.c <= 5], pyo.maximize),
    "diet": lambda: _model(
        {"o": R, "b": R}, lambda m: 0.5 * m.o + 0.8 * m.b,
        lambda m: [4 * m.o + 7 * m.b >= 28, 2 * m.o + 6 * m.b >= 18]),
    "staffing-integer": lambda: _model(
        {"f": I, "p": I}, lambda m: 100 * m.f + 55 * m.p,
        lambda m: [8 * m.f + 4 * m.p >= 30, m.f >= 1]),
    "soft-target": lambda: _model(
        {"x": I, "s": R}, lambda m: m.s, lambda m: [m.x <= 3, m.x + m.s >= 5]),
    "infeasible-oven": lambda: _model(
        {"n": R}, lambda m: m.n, lambda m: [m.n >= 50, m.n <= 40]),
    "transport-csv": _transport,
    "assignment-csv": _assignment,
}


class EvalSetTest(unittest.TestCase):
    def test_every_expected_answer_matches_an_independent_model(self):
        self.assertEqual({case["id"] for case in evals.EVAL_CASES}, set(REFERENCES))
        for case in evals.EVAL_CASES:
            with self.subTest(case["id"]):
                solution = solve_model(REFERENCES[case["id"]](), time_limit=30)
                score, _ = compare_result(case["expected"], solution)
                self.assertIn(score, evals.MATCH, solution)

    def test_the_integer_case_differs_from_its_relaxation(self):
        relaxed = REFERENCES["staffing-integer"]()
        pyo.TransformationFactory("core.relax_integer_vars").apply_to(relaxed)
        self.assertAlmostEqual(solve_model(relaxed)["objective"], 375)

    def test_case_tables_exist_and_a_failure_is_scored(self):
        for case in evals.EVAL_CASES:
            for file in case.get("tables", {}).values():
                self.assertTrue((evals.DATA_DIR / file).is_file(), file)
        with patch.object(evals, "generate_with_model", side_effect=RuntimeError("no model")):
            report = evals.run_evals(cases=evals.EVAL_CASES[:1], model_name="local")
        self.assertEqual((report["passed"], report["records"][0]["result"]), (0, "error"))


if __name__ == "__main__":
    unittest.main()
