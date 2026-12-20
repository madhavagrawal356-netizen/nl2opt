import json
import unittest

from src.compact_expressions import CompactExpressionError
from src.compiler import ExpressionReferenceError
from src.expression_repair import EXPRESSION_REPAIR_PROMPT, locate_expression, rewrite_expression
from src.parser import generate_formulation

ACCEPT = json.dumps({"verdict": "accept", "findings": []})


def vehicles(capacity_rule):
    return {
        "name": "Vehicles", "problem_type": "MILP",
        "sets": [{"name": "Vehicles", "elements": ["boat", "canoe"]}],
        "parameters": [{"name": "cap", "index_sets": ["Vehicles"], "values": [
            {"indices": ["boat"], "value": 10}, {"indices": ["canoe"], "value": 8}]}],
        "variables": [{"name": "n", "domain": "nonnegative_integer", "index_sets": ["Vehicles"]}],
        "objective": {"sense": "minimize", "expression": "sum(n[v] for v in Vehicles)"},
        "constraints": [{"name": "canoes", "expression": "n['canoe'] >= 2"},
                        {"name": "demand", "expression": capacity_rule}],
    }


class ExpressionRepairTest(unittest.TestCase):
    def _generate(self, draft, rewrites):
        drafts, helper_calls = [], []

        def request(prompt):
            drafts.append(prompt)
            return json.dumps(draft)

        def review_request(prompt, system_prompt=None):
            helper_calls.append((json.loads(prompt), system_prompt))
            if system_prompt == EXPRESSION_REPAIR_PROMPT:
                return json.dumps(rewrites.pop(0)) if rewrites else "{}"
            return ACCEPT

        problem, model = generate_formulation(
            "Carry 36 people with boats (10 seats) and canoes (8 seats), at least 2 canoes; "
            "minimize vehicles. Each passenger pays a fee of 3.",
            data_sources={}, catalog=[], request=request, review_request=review_request)
        return problem, model, drafts, helper_calls

    def test_only_the_failing_constraint_is_rewritten(self):
        problem, model, drafts, calls = self._generate(
            vehicles("sum(cap[v] * n[v] for v in Vehicles) >= people"),
            [{"expression": "sum(cap[v] * n[v] for v in Vehicles) >= people", "indices": [], "index_sets": [],
              "new_scalars": [{"name": "people", "value": 36}]}])
        self.assertEqual(len(drafts), 1)
        repair = [payload for payload, prompt in calls if prompt == EXPRESSION_REPAIR_PROMPT]
        self.assertEqual(len(repair), 1)
        self.assertEqual(repair[0]["expression_to_rewrite"]["location"], "constraints[1]")
        self.assertIn("unknown variable or parameter 'people'", repair[0]["error"])
        # The valid constraint and objective are context, unchanged.
        self.assertIn("canoes: n['canoe'] >= 2", repair[0]["other_expressions"])
        self.assertEqual([item.name for item in problem.parameters], ["cap", "people"])
        self.assertEqual(problem.parameters[1].values[0].value, 36)
        self.assertEqual(problem.constraints[1].expression.right.name, "people")
        self.assertIsNotNone(model)

    def test_an_unusable_rewrite_falls_back_to_a_full_retry(self):
        broken = vehicles("sum(cap[v] * n[v] for v in Vehicles) >= people")
        with self.assertRaisesRegex(ValueError, "No valid formulation after 3 attempts"):
            self._generate(broken, [])
        # A rewrite that repeats the failing expression is not applied either.
        same = {"expression": "sum(cap[v] * n[v] for v in Vehicles) >= people"}
        with self.assertRaisesRegex(ValueError, "No valid formulation"):
            self._generate(broken, [same, same, same])
        # A constraint rewrite with no comparison is rejected before it is applied.
        def reply(expression):
            return lambda prompt, system_prompt=None: json.dumps({"expression": expression})
        sides = rewrite_expression({}, broken, 1, "error", reply("sum(cap[v] * n[v] for v in Vehicles)"))
        self.assertIsNone(sides)
        fixed = rewrite_expression({}, broken, 1, "error", reply("sum(cap[v] * n[v] for v in Vehicles) >= 36"))
        self.assertEqual(fixed["constraints"][1]["expression"], "sum(cap[v] * n[v] for v in Vehicles) >= 36")

    def test_errors_are_located_in_the_submitted_draft(self):
        submitted = vehicles("x >= 1")
        candidate = {**submitted, "constraints": [*submitted["constraints"], {"name": "demand_upper"}]}
        cases = [
            (CompactExpressionError("constraints[1].expression: unknown variable or parameter 'x'"), 1),
            (CompactExpressionError("objective.expression: invalid syntax"), "objective"),
            (ValueError("Constraint 'demand' requires one distinct index per index set."), 1),
            (ValueError("Cannot compile constraint 'canoes' at ('boat',): bad"), 0),
            (ExpressionReferenceError("Constraint 'demand_upper': ...", path=("constraints", 2, "left"),
                                      scope={}, kind="variable", name="x", indices=[]), 1),
            (ValueError("Summation uses unknown set 'files_2'."), None),
        ]
        for error, expected in cases:
            with self.subTest(str(error)):
                self.assertEqual(locate_expression(error, submitted, candidate), expected)


if __name__ == "__main__":
    unittest.main()
