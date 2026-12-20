import json
import tempfile
import unittest
from pathlib import Path

from src.nl4opt import _other_domains, compare_objective, load_problems
from src.schema import OptimizationProblem


class NL4OptTest(unittest.TestCase):
    def test_problems_are_numbered_by_line_and_blank_lines_skipped(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nl4opt.json"
            rows = [{"en_question": "Maximize x.", "en_answer": "4.0"},
                    {"en_question": "Minimize y.", "en_answer": "No Best Solution"}]
            path.write_text("\n".join(json.dumps(row) for row in rows) + "\n\n", encoding="utf-8")
            self.assertEqual(load_problems(path), {"nl4opt-0001": ("Maximize x.", "4.0"),
                                                   "nl4opt-0002": ("Minimize y.", "No Best Solution")})

    def test_scoring_allows_the_published_precision(self):
        optimal = {"status": "optimal"}
        self.assertEqual(compare_objective("1160.0", {**optimal, "objective": 1160.0})[0], "objective_match")
        self.assertEqual(compare_objective("4.67", {**optimal, "objective": 14 / 3})[0], "objective_match")
        self.assertEqual(compare_objective("4.67", {**optimal, "objective": 4.6})[0], "objective_mismatch")
        self.assertEqual(compare_objective("12", {**optimal, "objective": 12.4})[0], "objective_mismatch")
        self.assertEqual(compare_objective("12", {"status": "infeasible", "objective": None})[0], "status_mismatch")

    def test_mismatch_diagnostic_resolves_with_integrality_flipped(self):
        problem = OptimizationProblem.model_validate({
            "name": "Pills", "problem_type": "LP", "sets": [], "parameters": [],
            "variables": [{"name": "x", "domain": "nonnegative_real"}],
            "objective": {"sense": "minimize", "expression": {"type": "variable", "name": "x"}},
            "constraints": [{"name": "need", "expression": {
                "type": "comparison", "operator": ">=", "left": {"type": "binary", "operator": "*",
                                                                 "left": {"type": "constant", "value": 2},
                                                                 "right": {"type": "variable", "name": "x"}},
                "right": {"type": "constant", "value": 3}}}],
        })
        self.assertEqual(_other_domains(problem, "2.0", 10),
                         {"change": "integer", "objective": 2.0, "result": "objective_match"})
        self.assertEqual(problem.variables[0].domain, "nonnegative_real")

    def test_unlabelled_answers_only_match_a_non_optimal_status(self):
        self.assertEqual(compare_objective("No Best Solution", {"status": "infeasible", "objective": None})[0],
                         "status_match")
        self.assertEqual(compare_objective("No Best Solution", {"status": "optimal", "objective": 3})[0],
                         "unlabelled_reference")


if __name__ == "__main__":
    unittest.main()
