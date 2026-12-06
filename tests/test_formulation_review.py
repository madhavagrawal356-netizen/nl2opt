import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

from src.__main__ import main
from src.formulation_review import FORMULATION_DIAGNOSIS_PROMPT, FORMULATION_REVIEW_PROMPT


DESCRIPTION = (
    "Let integer coverage x be between 0 and 3. Target coverage is 5, but allow falling "
    "short and minimize the nonnegative shortfall."
)
PLAN = {"variables": ["x"], "objective": "Minimize shortfall below 5", "constraints": ["x <= 3"]}
ACCEPT = {"verdict": "accept", "findings": []}
REVISE = {"verdict": "revise", "findings": [{
    "location": "objective and target constraint",
    "evidence": "The hard target forbids shortfalls even though the request allows them.",
    "change": "Add nonnegative slack s, replace the hard target with x + s >= 5, and minimize s.",
}]}


def draft(*, corrected=False):
    x = {"type": "variable", "name": "x"}
    s = {"type": "variable", "name": "s"}
    variables = [{"name": "x", "domain": "nonnegative_integer"}]
    if corrected:
        variables.append({"name": "s", "domain": "nonnegative_real"})
    coverage = {"type": "binary", "operator": "+", "left": x, "right": s} if corrected else x

    return {
        "name": "Soft target", "problem_type": "MILP", "sets": [], "parameters": [],
        "variables": variables, "objective": {"sense": "minimize", "expression": s if corrected else x},
        "constraints": [
            {"name": "limit", "expression": {"type": "comparison", "operator": "<=", "left": x,
                                               "right": {"type": "constant", "value": 3}}},
            {"name": "target", "expression": {"type": "comparison", "operator": ">=", "left": coverage,
                                                "right": {"type": "constant", "value": 5}}},
        ],
    }


class FormulationReviewTest(unittest.TestCase):
    argv = ["formulate", "--text", DESCRIPTION, "--review-formulation", "--solve"]

    def test_schema_diagnosis_then_joint_semantic_repair(self):
        invalid = draft()
        del invalid["objective"]["sense"]
        diagnosis = {"instruction": "Set objective.sense to minimize, as requested."}
        with patch("src.parser._request_ollama") as request, redirect_stdout(io.StringIO()) as stdout, \
             redirect_stderr(io.StringIO()) as stderr:
            request.side_effect = map(json.dumps, [PLAN, invalid, diagnosis, draft(), REVISE,
                                                    draft(corrected=True), ACCEPT])
            status = main(self.argv)

        self.assertEqual(status, 0)
        self.assertEqual(json.loads(stdout.getvalue())["solution"]["objective"], 2)
        self.assertIn("hard target forbids shortfalls", stderr.getvalue())
        calls = request.call_args_list
        self.assertEqual(calls[2].kwargs["system_prompt"], FORMULATION_DIAGNOSIS_PROMPT)
        error = json.loads(calls[2].args[0])["validation_error"]
        self.assertEqual(error[0]["path"], "objective.sense")
        retry = json.loads(calls[3].args[0].splitlines()[-1])
        self.assertEqual(retry["validation_repair_instruction"], diagnosis["instruction"])
        self.assertEqual(retry["validation_error"], error)
        self.assertEqual(calls[4].kwargs["system_prompt"], FORMULATION_REVIEW_PROMPT)
        self.assertEqual(json.loads(calls[5].args[0].splitlines()[-1])["formulation_discrepancies"], REVISE["findings"])
        self.assertEqual(json.loads(calls[6].args[0])["prior_findings"], REVISE["findings"])

    def test_unresolved_review_is_reported_without_solving(self):
        with patch("src.parser._request_ollama") as request, patch("src.__main__.solve_model") as solve, \
             redirect_stderr(io.StringIO()) as stderr:
            request.side_effect = map(json.dumps, [PLAN, draft(), REVISE, draft(), REVISE])
            status = main(self.argv)

        self.assertEqual(status, 1)
        self.assertIn("hard target forbids shortfalls", stderr.getvalue())
        solve.assert_not_called()

    def test_invalid_diagnosis_falls_back_to_compiler_error(self):
        invalid = draft(corrected=True)
        invalid["objective"]["expression"]["name"] = "missing"
        with patch("src.parser._request_ollama") as request, redirect_stdout(io.StringIO()):
            request.side_effect = map(json.dumps, [PLAN, invalid, {}, draft(corrected=True), ACCEPT])
            status = main(self.argv)

        self.assertEqual(status, 0)
        retry = json.loads(request.call_args_list[3].args[0].splitlines()[-1])
        self.assertIn("Unknown variable 'missing'", retry["validation_error"])
        self.assertNotIn("validation_repair_instruction", retry)

    def test_invalid_revisions_never_reach_review_or_solver(self):
        invalid = draft(corrected=True)
        del invalid["objective"]["sense"]
        with patch("src.parser._request_ollama") as request, patch("src.__main__.solve_model") as solve, \
             redirect_stderr(io.StringIO()) as stderr:
            request.side_effect = map(json.dumps, [PLAN, draft(), REVISE, invalid, {}, invalid])
            status = main(self.argv)

        self.assertEqual(status, 1)
        self.assertIn("revised draft did not pass validation", stderr.getvalue())
        retry = json.loads(request.call_args_list[-1].args[0].splitlines()[-1])
        self.assertEqual(retry["formulation_discrepancies"], REVISE["findings"])
        self.assertEqual(retry["validation_error"][0]["path"], "objective.sense")
        solve.assert_not_called()
