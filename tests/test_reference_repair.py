import json
import tempfile
import unittest
from pathlib import Path

from pyomo import environ as pyo

from src.compiler import ExpressionReferenceError, PyomoCompiler
from src.formulation_review import FORMULATION_REVIEW_PROMPT
from src.parser import _canonicalize_ollama_draft, _source_catalog, generate_formulation
from src.reference_repair import INDEX_REPAIR_PROMPT
from src.schema import OptimizationProblem


def sum_over(index_set, index, expression, **fields):
    return {"type": "sum", "index_set": index_set, "index": index, "expression": expression, **fields}


def allocation(term):
    return {
        "name": "Allocation", "problem_type": "MILP",
        "sets": [{"name": "jobs", "elements": ["J1", "J2"]},
                 {"name": "staff", "elements": ["S1", "S2"]}],
        "parameters": [], "variables": [{"name": "x", "domain": "binary", "index_sets": ["jobs", "staff"]}],
        "objective": {"sense": "minimize", "expression": term}, "constraints": [],
    }


class ReferenceRepairTest(unittest.TestCase):
    def test_duplicate_constraint_labels_are_renamed_without_dropping_bounds(self):
        x = {"type": "variable", "name": "x"}
        draft = allocation(x)
        draft["variables"] = [{"name": "x", "domain": "nonnegative_real"}]
        draft["constraints"] = [
            {"name": "limit", "expression": {"type": "comparison", "operator": operator, "left": x,
                                               "right": {"type": "constant", "value": bound}}}
            for operator, bound in ((">=", 2), ("<=", 3))
        ]
        candidate = OptimizationProblem.model_validate_json(_canonicalize_ollama_draft(json.dumps(draft), []))
        model = PyomoCompiler(candidate).compile()
        self.assertEqual([item.name for item in candidate.constraints], ["limit", "limit_2"])
        self.assertEqual(pyo.value(model.limit.lower), 2)
        self.assertEqual(pyo.value(model.limit_2.upper), 3)

    def test_patch_binds_missing_index_and_keeps_unrelated_objective_term(self):
        term = sum_over("jobs", "i", {"type": "variable", "name": "x", "indices": ["i", "j"]})
        original = {"type": "binary", "operator": "+", "left": term,
                    "right": {"type": "constant", "value": 7}}
        draft = allocation(original)
        problem = OptimizationProblem.model_validate(draft)
        with self.assertRaises(ExpressionReferenceError) as caught:
            PyomoCompiler(problem).compile()
        self.assertEqual(caught.exception.path, ("objective", "expression", "left", "expression"))
        self.assertEqual(caught.exception.scope, {"i": "jobs"})

        calls = []

        def review(prompt, *, system_prompt):
            payload = json.loads(prompt)
            calls.append(system_prompt)
            if system_prompt == INDEX_REPAIR_PROMPT:
                self.assertEqual(payload["replacement_path"], ["objective", "expression", "left"])
                self.assertEqual(payload["external_aliases"], {})
                return json.dumps({"replacement": sum_over("staff", "j", payload["expression"])})
            self.assertTrue(payload["algebra"]["objective"].endswith(" + 7)"))
            return '{"verdict":"accept","findings":[]}'

        _, model = generate_formulation(
            "Add a fixed cost of 7 to the sum over all job and staff assignments.",
            data_sources={}, catalog=[], request=lambda _: json.dumps(draft), review_request=review, attempts=1,
        )
        for variable in model.x.values():
            variable.set_value(1)
        self.assertEqual(pyo.value(model.objective), 11)
        self.assertEqual(calls, [INDEX_REPAIR_PROMPT, FORMULATION_REVIEW_PROMPT])

    def test_grounded_filter_uses_sparse_table_keys_without_enlarging_eligibility(self):
        variable = {"type": "variable", "name": "x", "indices": ["i", "j"]}
        coefficient = {"type": "parameter", "name": "effort", "indices": ["i", "j"]}
        product = {"type": "binary", "operator": "*", "left": coefficient, "right": variable}
        inner = sum_over("staff", "j", product, relation_filter={"relation": "effort", "indices": ["i", "j"]})
        draft = allocation(sum_over("jobs", "i", inner))
        draft["parameters"] = [{"name": "effort", "index_sets": ["jobs", "staff"],
                                "data_source": "measures", "data_columns": ["job", "person", "hours"]}]
        draft["data_sources"] = [{"name": "measures", "path": "measures.csv", "format": "csv"}]

        def review(prompt, *, system_prompt):
            self.assertEqual(system_prompt, FORMULATION_REVIEW_PROMPT)
            self.assertEqual(json.loads(prompt)["formulation"]["data_sources"][0]["path"], "measures.csv")
            return '{"verdict":"accept","findings":[]}'

        with tempfile.TemporaryDirectory() as directory:
            table = Path(directory) / "times.csv"
            table.write_text("job,person,hours\nJ1,S1,4\nJ2,S2,9\n", encoding="utf-8")
            sources, catalog = _source_catalog({"measures": table})
            problem, model = generate_formulation(
                "Minimize the hours over assignments listed in the effort table.", data_sources=sources,
                catalog=catalog, request=lambda _: json.dumps(draft), review_request=review, attempts=1,
            )
        self.assertEqual(problem.relations[0].data_columns, ["job", "person"])
        self.assertEqual(set(model.effort_keys), {("J1", "S1"), ("J2", "S2")})
        model.x["J1", "S1"].set_value(1)
        model.x["J2", "S2"].set_value(1)
        self.assertEqual(pyo.value(model.objective), 13)

    def test_index_patch_cannot_replace_arithmetic(self):
        draft = allocation({"type": "variable", "name": "x", "indices": ["i", "j"]})
        with self.assertRaisesRegex(ValueError, "needs indices over"):
            generate_formulation(
                "Minimize assignment counts.", data_sources={}, catalog=[], attempts=1,
                request=lambda _: json.dumps(draft),
                review_request=lambda *args, **kwargs: '{"replacement":{"type":"constant","value":0}}',
            )

    def test_grounded_filter_can_register_an_exact_catalog_alias(self):
        x = {"type": "variable", "name": "x", "indices": ["i", "j"]}
        inner = sum_over("staff", "j", x, relation_filter={"relation": "eligibility", "indices": ["i", "j"]})
        draft = allocation(sum_over("jobs", "i", inner))
        draft["sets"] = [{"name": "jobs", "data_source": "jobs", "data_column": "job"},
                         {"name": "staff", "data_source": "staff", "data_column": "person"}]
        draft["data_sources"] = [{"name": name, "path": f"{name}.csv", "format": "csv"}
                                 for name in ("jobs", "staff")]

        with tempfile.TemporaryDirectory() as directory:
            paths = {}
            for name, contents in (("jobs", "job\nJ1\nJ2\n"), ("staff", "person\nS1\nS2\n"),
                                   ("eligibility", "person,job,description\nS2,J1,eligible\n")):
                paths[name] = Path(directory) / f"actual-{name}.csv"
                paths[name].write_text(contents, encoding="utf-8")
            sources, catalog = _source_catalog(paths)

            def review(prompt, *, system_prompt):
                self.assertEqual(system_prompt, FORMULATION_REVIEW_PROMPT)
                self.assertNotIn("actual-eligibility.csv", prompt)
                return '{"verdict":"accept","findings":[]}'

            problem, model = generate_formulation(
                "Sum the variables for the pairs listed in eligibility.", data_sources=sources, catalog=catalog,
                request=lambda _: json.dumps(draft), review_request=review, attempts=1,
            )
        self.assertEqual(problem.relations[0].data_columns, ["job", "person"])
        self.assertEqual(set(model.eligibility), {("J1", "S2")})

    def test_repeated_failure_changes_retry_and_preserves_compact_draft(self):
        invalid = allocation({"type": "variable", "name": "undeclared"})
        valid = allocation({"type": "constant", "value": 7})
        formatted = json.dumps(invalid, indent=250)
        self.assertGreater(len(formatted), 6000)
        responses = iter([formatted, formatted, json.dumps(valid)])
        prompts = []

        def request(prompt):
            prompts.append(prompt)
            return next(responses)

        generate_formulation(
            "Minimize a fixed fee of 7.", data_sources={}, catalog=[], request=request,
            review_request=lambda *args, **kwargs: '{"verdict":"accept","findings":[]}',
        )
        first_retry, second_retry = [json.loads(prompt.splitlines()[-1]) for prompt in prompts[1:]]
        self.assertEqual(first_retry["previous_output"], invalid)
        self.assertEqual(second_retry["reference_error"]["name"], "undeclared")
        self.assertNotIn("repeat_warning", first_retry)
        self.assertIn("different correction", second_retry["repeat_warning"])
