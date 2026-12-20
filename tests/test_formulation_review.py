import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

from src.__main__ import main
from src.expression_repair import EXPRESSION_REPAIR_PROMPT
from src.formulation_review import (
    FORMULATION_DIAGNOSIS_PROMPT, FORMULATION_REVIEW_PROMPT, OBJECTIVE_WEIGHTS_PROMPT,
    REVIEW_CLARIFICATION_PROMPT, FormulationReviewError, diagnose_structure, review_draft,
)
from src.parser import generate_with_model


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

    def test_question_answered_in_original_request_goes_back_to_review(self):
        inputs = {"problem": "Minimize x. It is nonnegative and continuous."}
        prompts = []
        responses = iter([
            {"verdict": "clarify", "question": "What is the domain?"},
            {"answer": "nonnegative_real", "evidence": "nonnegative and continuous"},
            ACCEPT,
        ])

        def request(prompt, *, system_prompt):
            prompts.append((json.loads(prompt), system_prompt))
            return json.dumps(next(responses))

        self.assertEqual(review_draft(inputs, draft(corrected=True), [], request).verdict, "accept")
        self.assertEqual(prompts[1][1], REVIEW_CLARIFICATION_PROMPT)
        self.assertEqual(prompts[2][0]["answered_question"]["evidence"], "nonnegative and continuous")

    def test_independent_weight_check_catches_a_matching_but_wrong_objective(self):
        description = "Profit is 3 per desk and 5 per chair. Choose at most one item and maximize profit."
        wrong = {"name": "Production", "problem_type": "MILP", "sets": [], "parameters": [],
                 "variables": [{"name": name, "domain": "binary"} for name in ("desk", "chair")],
                 "objective": {"sense": "maximize", "expression": "desk + chair"},
                 "constraints": [{"name": "limit", "expression": "desk + chair <= 1"}]}
        fixed = {**wrong, "objective": {"sense": "maximize", "expression": "3*desk + 5*chair"}}
        weights = {"weights": [{"weight": 3, "evidence": "3 per desk"}, {"weight": 5, "evidence": "5 per chair"}]}
        with patch("src.parser._request_ollama") as request, redirect_stdout(io.StringIO()) as stdout, \
             redirect_stderr(io.StringIO()) as stderr:
            request.side_effect = map(json.dumps, [PLAN, wrong, weights, fixed, weights, ACCEPT])
            status = main(["formulate", "--text", description, "--review-formulation", "--solve"])

        self.assertEqual(status, 0)
        self.assertIn("objective coefficients", stderr.getvalue())
        self.assertEqual(json.loads(stdout.getvalue())["solution"]["objective"], 5)
        self.assertEqual(request.call_args_list[2].kwargs["system_prompt"], OBJECTIVE_WEIGHTS_PROMPT)
        self.assertEqual(request.call_args_list[2].args[0], description)
        recheck = json.loads(request.call_args_list[-1].args[0])
        self.assertEqual(recheck["coefficient_audit"]["verified_expression_coefficients"], {"desk": 3, "chair": 5})
        self.assertNotIn("prior_findings", recheck)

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

    def test_unresolved_review_is_a_warning_and_the_draft_is_solved(self):
        # A local reviewer's lasting finding is a judgment, not proof: solve and warn.
        with patch("src.parser._request_ollama") as request, redirect_stdout(io.StringIO()) as stdout, \
             redirect_stderr(io.StringIO()) as stderr:
            request.side_effect = map(json.dumps, [PLAN, draft(), REVISE, draft(), REVISE])
            status = main(self.argv)

        self.assertEqual(status, 0)
        self.assertIn("Warning: solving the last compiled draft despite review findings", stderr.getvalue())
        self.assertIn("hard target forbids shortfalls", stderr.getvalue())
        self.assertEqual(json.loads(stdout.getvalue())["solution"]["status"], "infeasible")

    def test_unresolved_findings_return_the_last_compiled_draft(self):
        warnings = []
        with patch("src.parser._request_ollama") as request:
            request.side_effect = map(json.dumps, [PLAN, draft(), REVISE, draft(), REVISE])
            problem, model = generate_with_model(DESCRIPTION, paths={}, review_formulation=True,
                                                 on_unresolved=warnings.append)
        self.assertEqual([item.name for item in problem.variables], ["x"])
        self.assertIsNotNone(model)
        self.assertEqual(len(warnings), 1)
        self.assertTrue(warnings[0].startswith("Unresolved formulation discrepancies"))

    def test_a_deterministic_finding_still_stops_the_run(self):
        # x + y <= 0 forces both to zero: computed, not judged, so it is not waved through.
        x, y = ({"type": "variable", "name": name} for name in "xy")
        forced = {"name": "Forced", "problem_type": "LP", "sets": [], "parameters": [],
                  "variables": [{"name": name, "domain": "nonnegative_real"} for name in "xy"],
                  "objective": {"sense": "maximize", "expression": {"type": "binary", "operator": "+",
                                                                    "left": x, "right": y}},
                  "constraints": [{"name": "share", "expression": {
                      "type": "comparison", "operator": "<=", "left": {"type": "binary", "operator": "+",
                                                                       "left": x, "right": y},
                      "right": {"type": "constant", "value": 0}}}]}
        with patch("src.parser._request_ollama") as request:
            request.side_effect = map(json.dumps, [PLAN, forced, forced])
            with self.assertRaisesRegex(FormulationReviewError, "Unresolved formulation discrepancies") as raised:
                generate_with_model("Maximize x + y.", paths={}, review_formulation=True,
                                    on_unresolved=self.fail)
        problem, _ = raised.exception.unreviewed
        self.assertEqual([item.name for item in problem.variables], ["x", "y"])

    def test_finding_copied_verbatim_onto_a_changed_draft_is_not_evidence(self):
        with patch("src.parser._request_ollama") as request, redirect_stdout(io.StringIO()) as stdout, \
             redirect_stderr(io.StringIO()):
            request.side_effect = map(json.dumps, [PLAN, draft(), REVISE, draft(corrected=True), REVISE])
            status = main(self.argv)

        self.assertEqual(status, 0)
        self.assertEqual(json.loads(stdout.getvalue())["solution"]["objective"], 2)

    def test_invalid_diagnosis_falls_back_to_compiler_error(self):
        invalid = draft(corrected=True)
        invalid["objective"]["expression"]["name"] = "missing"
        with patch("src.parser._request_ollama") as request, redirect_stdout(io.StringIO()):
            # The local rewrite of the objective and the diagnosis both return nothing usable.
            request.side_effect = map(json.dumps, [PLAN, invalid, {}, {}, draft(corrected=True), ACCEPT])
            status = main(self.argv)

        self.assertEqual(status, 0)
        self.assertEqual(request.call_args_list[2].kwargs["system_prompt"], EXPRESSION_REPAIR_PROMPT)
        retry = json.loads(request.call_args_list[4].args[0].splitlines()[-1])
        self.assertIn("Unknown variable 'missing'", retry["validation_error"])
        self.assertNotIn("validation_repair_instruction", retry)

    def test_invalid_revisions_fall_back_to_the_reviewed_draft(self):
        invalid = draft(corrected=True)
        del invalid["objective"]["sense"]
        with patch("src.parser._request_ollama") as request, redirect_stdout(io.StringIO()) as stdout, \
             redirect_stderr(io.StringIO()) as stderr:
            request.side_effect = map(json.dumps, [PLAN, draft(), REVISE, invalid, {}, invalid])
            status = main(self.argv)

        # Invalid revisions are never reviewed or solved; the reviewed draft is, with a warning.
        self.assertEqual(status, 0)
        self.assertIn("revised draft did not pass validation", stderr.getvalue())
        retry = json.loads(request.call_args_list[-1].args[0].splitlines()[-1])
        self.assertEqual(retry["formulation_discrepancies"], REVISE["findings"])
        self.assertEqual(retry["validation_error"][0]["path"], "objective.sense")
        solved = json.loads(stdout.getvalue())
        self.assertEqual([item["name"] for item in solved["formulation"]["variables"]], ["x"])


class UnusedNumbersTest(unittest.TestCase):
    def test_dropped_coefficients_are_listed_with_their_excerpt(self):
        from src.formulation_review import unused_stated_numbers
        text = ("Each serving of apple has 2 units of fat and 5 units of folate. Each serving of carrot has "
                "4 units of fat and 3 units of folate. Machine 1 and machine 1 again. At most 40% are carrot, "
                "and at most 100 units of folate.")
        draft = {"objective": {"type": "binary", "operator": "*", "left": {"type": "constant", "value": 2},
                               "right": {"type": "variable", "name": "a"}},
                 "constraints": [{"expression": {"type": "constant", "value": 5}},
                                 {"expression": {"type": "constant", "value": 3}},
                                 {"expression": {"type": "constant", "value": 0.4}}],
                 "parameters": [{"name": "cap", "values": [{"indices": [], "value": 100}]}]}
        unused = unused_stated_numbers(text, draft)
        self.assertEqual([item["number"] for item in unused], ["4"])
        self.assertIn("carrot has 4 units of fat", unused[0]["excerpt"])


class ForcedZeroTest(unittest.TestCase):
    def test_share_written_as_total_against_itself_is_found(self):
        from src.compact_expressions import expand_compact_expressions
        from src.compiler import PyomoCompiler
        from src.formulation_review import forced_zero_constraints
        from src.schema import OptimizationProblem

        def model(*constraints):
            draft = {"name": "Meals", "problem_type": "LP", "sets": [], "parameters": [],
                     "variables": [{"name": name, "domain": "nonnegative_real"} for name in ("x", "y")],
                     "objective": {"sense": "minimize", "expression": "4*x + 6*y"},
                     "constraints": [{"name": f"c{n}", "expression": text} for n, text in enumerate(constraints)]}
            return PyomoCompiler(OptimizationProblem.model_validate(expand_compact_expressions(draft))).compile()

        self.assertEqual(forced_zero_constraints(model("5*x + 8*y >= 80", "x + y <= 0.4*(x + y)")),
                         [("c1", ["x", "y"])])
        # The intended share, a redundant nonnegativity row and a single-variable bound are fine.
        self.assertEqual(forced_zero_constraints(model("y <= 0.4*(x + y)", "x + y >= 0", "x <= 0")), [])


class StructuralDiagnosisTest(unittest.TestCase):
    INPUTS = {"draft": {"parameters": [{"name": "balance"}], "constraints": [{"name": "initial_fleet"}]}}
    ERROR = {"validation_error": "Constraint 'initial_fleet': Parameter 'balance' needs indices over ['period']"}

    def _diagnose(self, instruction):
        reply = json.dumps({"instruction": instruction})
        return diagnose_structure(self.INPUTS, self.ERROR, lambda *args, **kwargs: reply)

    def test_an_echoed_format_description_is_discarded(self):
        self.assertIsNone(self._diagnose("specific change for the formulation model"))
        self.assertIsNone(self._diagnose("fix it"))

    def test_an_instruction_naming_the_draft_is_kept(self):
        text = "In initial_fleet, write balance[1] instead of balance."
        self.assertEqual(self._diagnose(text), text)
