import io
import json
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from src.__main__ import main
from src.compiler import PyomoCompiler
from src.objective_review import (
    OBJECTIVE_REPAIR_PROMPT,
    OBJECTIVE_REVIEW_PROMPT,
    ObjectiveReviewError,
    review_and_repair_objective,
)
from src.schema import OptimizationProblem


def draft():
    x = {"type": "variable", "name": "x"}
    return {
        "name": "Capacity", "problem_type": "MILP", "sets": [], "parameters": [],
        "variables": [{"name": "x", "domain": "nonnegative_integer"}],
        "objective": {"sense": "minimize", "expression": x},
        "constraints": [{"name": "capacity", "expression": {
            "type": "comparison", "operator": "<=", "left": x,
            "right": {"type": "constant", "value": 5},
        }}],
    }


class ObjectiveReviewTest(unittest.TestCase):
    def test_cli_reviews_repairs_only_objective_and_solves(self):
        initial = draft()
        objective = {**initial["objective"], "sense": "maximize"}
        with patch("src.parser._request_ollama") as request, redirect_stdout(io.StringIO()) as stdout:
            request.side_effect = map(json.dumps, [
                {"variables": ["x: nonnegative integer"], "objective": "Maximize x", "constraints": ["x <= 5"]},
                initial,
                {"verdict": "blocked", "reason": "The problem says maximize, not minimize."},
                objective,
                {"verdict": "accept", "reason": "The direction now matches the request."},
            ])
            status = main(["formulate", "--text", "Maximize nonnegative integer x up to 5.",
                           "--review-objective", "--solve"])

        self.assertEqual(status, 0)
        result = json.loads(stdout.getvalue())
        self.assertEqual(result["solution"]["objective"], 5.0)
        expected = OptimizationProblem.model_validate({**initial, "objective": objective})
        self.assertEqual(OptimizationProblem.model_validate(result["formulation"]), expected)
        review, repair, recheck = request.call_args_list[2:]
        self.assertEqual(review.kwargs["system_prompt"], OBJECTIVE_REVIEW_PROMPT)
        self.assertEqual(repair.kwargs["system_prompt"], OBJECTIVE_REPAIR_PROMPT)
        self.assertEqual(recheck.kwargs["system_prompt"], OBJECTIVE_REVIEW_PROMPT)
        self.assertNotIn("data_sources", json.loads(review.args[0])["formulation"])
        self.assertEqual(json.loads(recheck.args[0])["formulation"]["objective"]["sense"], "maximize")

    def test_replacement_with_undeclared_variable_is_rejected_before_recheck(self):
        problem = OptimizationProblem.model_validate(draft())
        model = PyomoCompiler(problem).compile()
        replies = iter([
            {"verdict": "revise", "reason": "The objective uses the wrong measure."},
            {"sense": "minimize", "expression": {"type": "variable", "name": "undeclared"}},
        ])

        def request(_, *, system_prompt):
            return json.dumps(next(replies))

        with self.assertRaisesRegex(ObjectiveReviewError, "did not compile.*Unknown variable"):
            review_and_repair_objective(problem, model, inputs={"problem": "Minimize x."}, request=request)

    def test_review_does_not_apply_edits_outside_objective(self):
        problem = OptimizationProblem.model_validate(draft())
        model = PyomoCompiler(problem).compile()
        replies = iter([
            {"verdict": "revise", "reason": "Need a shortfall variable."},
            {"blocked": "A new variable and constraint are required to model nonnegative shortfall."},
        ])

        def request(_, *, system_prompt):
            return json.dumps(next(replies))

        with self.assertRaisesRegex(ObjectiveReviewError, "Objective-only repair is insufficient"):
            review_and_repair_objective(problem, model, inputs={"problem": "Minimize shortfall."}, request=request)

    def test_second_rejection_ends_the_review(self):
        problem = OptimizationProblem.model_validate(draft())
        model = PyomoCompiler(problem).compile()
        finding = {"verdict": "revise", "reason": "Still not the requested objective."}
        replies = iter([finding, draft()["objective"], finding])
        with self.assertRaisesRegex(ObjectiveReviewError, "did not pass review"):
            review_and_repair_objective(
                problem, model, inputs={"problem": "Maximize x."},
                request=lambda *args, **kwargs: json.dumps(next(replies)),
            )
