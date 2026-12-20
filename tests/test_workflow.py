import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.compiler import PyomoCompiler
from src.data_symbols import DATA_SYMBOLS_NOTE
from src.formulation_examples import FORMULATION_EXAMPLES
from src.parser import (
    MODELING_PLAN_PROMPT,
    SYSTEM_PROMPT,
    ClarificationRequired,
    OLLAMA_REQUEST_TIMEOUT,
    _canonicalize_ollama_draft,
    draft_response_format,
    draft_schema,
    generate_formulation,
    generate_with_model,
)
from src.schema import DataSource, OptimizationProblem
from src.solver import solve_model


ROOT = Path(__file__).resolve().parents[1]


def load_example(name):
    path = ROOT / "data" / f"{name}.json"
    problem = OptimizationProblem.model_validate_json(path.read_text(encoding="utf-8"))
    return PyomoCompiler(problem, base_dir=path.parent).compile()


def scalar_problem():
    return {
        "name": "Scalar test",
        "problem_type": "MILP",
        "sets": [],
        "parameters": [],
        "variables": [{"name": "x", "domain": "nonnegative_integer"}],
        "objective": {"sense": "maximize", "expression": {"type": "variable", "name": "x"}},
        "constraints": [{
            "name": "capacity",
            "expression": {
                "type": "comparison",
                "operator": "<=",
                "left": {"type": "variable", "name": "x"},
                "right": {"type": "constant", "value": 2.5},
            },
        }],
    }


class OptimizationWorkflowTest(unittest.TestCase):
    def test_transportation(self):
        solution = solve_model(load_example("transportation"))
        self.assertEqual(solution["status"], "optimal")
        self.assertAlmostEqual(solution["objective"], 3400.0)
        shipments = {tuple(row["indices"]): row["value"] for row in solution["variables"]["shipment"]}
        self.assertEqual(shipments, {("P1", "W1"): 400, ("P1", "W2"): 0,
                                     ("P2", "W1"): 0, ("P2", "W2"): 600})

    def test_crew_scheduling_enforces_every_flight(self):
        model = load_example("crew_scheduling")
        self.assertEqual(len(model.flight_coverage), 124)
        solution = solve_model(model)
        self.assertEqual(solution["status"], "optimal")
        self.assertAlmostEqual(solution["objective"], 340160.0)
        selected = {row["indices"][0] for row in solution["variables"]["selected"] if row["value"] > 0.5}
        coverage = dict.fromkeys(model.flights, 0)
        with (ROOT / "src" / "pairing_flights.csv").open(newline="", encoding="utf-8") as source:
            pairs = {(row["pairing_id"], row["flight_id"]) for row in csv.DictReader(source)}
        for pairing, flight in pairs:
            if pairing in selected:
                coverage[flight] += 1
        self.assertTrue(all(count == 1 for count in coverage.values()))

    def test_parser_retries_malformed_and_nonlinear_candidates(self):
        draft = scalar_problem()
        draft["objective"]["expression"] = {
            "type": "binary", "operator": "*",
            "left": {"type": "variable", "name": "x"},
            "right": {"type": "variable", "name": "x"},
        }
        responses = iter(["not JSON", json.dumps(draft), json.dumps(scalar_problem())])
        prompts = []

        def request(prompt):
            prompts.append(prompt)
            return next(responses)

        _, model = generate_formulation(
            "Maximize integer x, with 0 <= x <= 2.5.",
            data_sources={}, catalog=[], request=request,
        )
        self.assertIn("Nonlinear multiplication", prompts[2])
        self.assertEqual(solve_model(model)["objective"], 2.0)

    def test_prompt_examples_compile_and_solve(self):
        scalar, indexed = [
            OptimizationProblem.model_validate(example["formulation"]) for example in FORMULATION_EXAMPLES
        ]
        self.assertEqual(solve_model(PyomoCompiler(scalar).compile())["objective"], 35.0)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            (path / "stock.csv").write_text("item,appeal\na,1\nb,2\nc,3\nd,4\n", encoding="utf-8")
            (path / "themes.csv").write_text("item,theme\na,classic\nb,classic\nc,classic\nd,classic\n", encoding="utf-8")
            self.assertEqual(solve_model(PyomoCompiler(indexed, base_dir=path).compile())["objective"], 9.0)

    def test_retry_identifies_bad_fields_without_repeating_each_invalid_label(self):
        invalid = scalar_problem()
        invalid["sets"] = [{"name": "labels", "elements": [1, 2, 3]}]
        invalid["constraints"][0]["expression"]["type"] = "binary"
        del invalid["variables"]
        replies = iter([json.dumps(invalid), json.dumps(scalar_problem())])
        prompts = []

        def request(prompt):
            prompts.append(prompt)
            return next(replies)

        generate_formulation("Maximize integer x with x <= 2.5.", data_sources={}, catalog=[], request=request)
        feedback = json.loads(prompts[1].split("\n")[-1])["validation_error"]
        fields = {issue["path"]: issue for issue in feedback}
        self.assertEqual(fields["sets[0].elements[0]"]["count"], 3)
        self.assertIn("comparison", fields["constraints[0].expression.type"]["issue"])
        self.assertIn("variables", fields)
        self.assertTrue(prompts[1].startswith(prompts[0]))

    def test_retry_reports_structural_file_binding_error_without_a_local_path(self):
        draft = scalar_problem()
        draft["data_sources"] = [{"name": "limits", "path": "limits.csv", "format": "csv"}]
        draft["parameters"] = [{
            "name": "cap", "data_source": "limits", "data_columns": ["unused_key", "capacity"],
        }]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "private-filename.csv"
            path.write_text("capacity\n2.5\n", encoding="utf-8")
            sources = {"limits": DataSource(name="limits", path=str(path), format="csv")}
            catalog = [{"name": "limits", "path": "limits.csv", "format": "csv", "columns": ["capacity"]}]
            prompts = []

            def request(prompt):
                prompts.append(prompt)
                if len(prompts) == 2:
                    draft["parameters"][0]["data_columns"] = ["capacity"]
                return json.dumps(draft)

            generate_formulation(
                "Maximize integer x with x <= 2.5.", data_sources=sources, catalog=catalog, request=request,
            )
        feedback = json.loads(prompts[1].split("\n")[-1])["validation_error"]
        self.assertIn("Parameter 'cap' requires index columns", feedback)
        self.assertNotIn(path.name, prompts[1])

    def test_parser_requests_clarification(self):
        with self.assertRaisesRegex(ClarificationRequired, "What is the budget"):
            generate_formulation(
                "Choose items to maximize profit.",
                data_sources={}, catalog=[],
                request=lambda _: '{"clarification": "What is the budget?"}',
            )

    def test_local_provider_compiles_json_after_inline_thinking(self):
        description = "Maximize nonnegative integer x subject to the capacity in the limits table."
        context = "Capacity is a scalar limit on x."
        draft = scalar_problem()
        draft["parameters"] = [{"name": "cap", "data_source": "limits", "data_columns": ["capacity"]}]
        draft["variables"][0]["index_sets"] = [""]
        draft["objective"]["expression"]["indices"] = [""]
        constraint = draft["constraints"][0]
        constraint.update(index_sets=[""], indices=[""])
        constraint["expression"]["left"]["indices"] = [""]
        constraint["expression"]["right"] = {"type": "parameter", "name": "cap", "indices": [""]}
        with tempfile.TemporaryDirectory() as temp, patch("src.parser.HTTPConnection") as http:
            path = Path(temp) / "actual-data.csv"
            path.write_text("capacity,note\n2.5,private-row-value\n", encoding="utf-8")
            connection = http.return_value
            response = connection.getresponse.return_value
            response.status = 200
            scalar_file = Path(temp) / "scalar-inputs.csv"
            scalar_file.write_text("limit,2.5\n", encoding="utf-8")
            plan = {"variables": ["x: scalar nonnegative integer"], "objective": "Maximize x",
                    "constraints": ["x <= capacity"]}
            response.read.side_effect = [
                json.dumps({"message": {"content": "<think>Scratch work.</think>\n" + json.dumps(item)}}).encode()
                for item in (plan, draft)
            ]
            _, model = generate_with_model(
                description, paths={"limits": path}, context=context, model_name="deepseek-r1:7b",
                key_value_paths={"settings": scalar_file},
            )

            self.assertEqual(http.call_count, 2)
            self.assertEqual(http.call_args.args, ("127.0.0.1", 11434))
            self.assertEqual(http.call_args.kwargs, {"timeout": OLLAMA_REQUEST_TIMEOUT})
            planning = json.loads(connection.request.call_args_list[0].args[2])["messages"]
            self.assertEqual(planning[0], {"role": "system", "content": MODELING_PLAN_PROMPT})
            self.assertEqual(json.loads(planning[1]["content"])["scalar_inputs"], {"settings": {"limit": 2.5}})
            self.assertEqual(json.loads(connection.request.call_args_list[0].args[2])["format"], "json")
            method, route, body, headers = connection.request.call_args.args
            self.assertEqual((method, route), ("POST", "/api/chat"))
            self.assertNotIn("Authorization", headers)
            payload = json.loads(body)
            self.assertEqual(payload["format"], draft_response_format(compact=False, declared_data=True))
            instructions, user = payload["messages"]
            self.assertEqual(instructions, {"role": "system", "content": SYSTEM_PROMPT})
            self.assertEqual(user["role"], "user")
            self.assertEqual(json.loads(user["content"]), {
                "problem": description,
                "reference_context": context,
                "data_catalog": [{
                    "name": "limits", "path": "limits.csv", "format": "csv", "columns": ["capacity", "note"],
                }],
                # File-binding examples contradict generated declarations.
                "formulation_examples": FORMULATION_EXAMPLES[:1],
                "formulation_schema": draft_schema(declared_data=True),
                "modeling_plan": plan,
                "scalar_inputs": {"settings": {"limit": 2.5}},
                "data_symbols": {
                    "note": DATA_SYMBOLS_NOTE,
                    "parameters": {"capacity": {"index_sets": [], "source": "limits.capacity"},
                                   "limit": {"index_sets": [], "value": 2.5}},
                },
            })
            self.assertNotIn("private-row-value", user["content"])
            self.assertNotIn(path.name, user["content"])
            self.assertEqual(connection.close.call_count, 2)
        self.assertEqual(solve_model(model)["objective"], 2.0)

    def test_parser_resolves_only_catalogued_data_and_preserves_csv_labels(self):
        draft = scalar_problem()
        draft["sets"] = [{"name": "items", "data_source": "inventory", "data_column": "id"}]
        draft["data_sources"] = [{"name": "inventory", "path": "inventory.csv", "format": "csv"}]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "inventory.csv"
            path.write_text("id\n01\n1\nNA\n", encoding="utf-8")
            mapping = {"inventory": DataSource(name="inventory", path=str(path), format="csv")}
            catalog = [{"name": "inventory", "path": "inventory.csv", "format": "csv", "columns": ["id"]}]
            _, model = generate_formulation(
                "Use the inventory IDs and maximize x.", data_sources=mapping, catalog=catalog,
                request=lambda _: json.dumps(draft),
            )
            item_set = next(name for name, original in model._nl2opt_names.items() if original == "items")
            self.assertEqual(list(model.component(item_set)), ["01", "1", "NA"])
            draft["data_sources"][0]["path"] = str(path)
            with self.assertRaisesRegex(ValueError, "does not match the supplied catalog") as rejected:
                generate_formulation(
                    "Use the inventory IDs and maximize x.", data_sources=mapping, catalog=catalog,
                    request=lambda _: json.dumps(draft), attempts=1,
                )
            self.assertIn("Set path to 'inventory.csv' and format to 'csv'", str(rejected.exception))

    def test_local_draft_completes_only_unambiguous_catalog_bindings(self):
        draft = json.loads((ROOT / "data" / "crew_scheduling.json").read_text(encoding="utf-8"))
        catalog = [
            {**source, "columns": ["pairing_id", "cost" if source["name"] == "pairing_costs" else "flight_id"]}
            for source in draft.pop("data_sources")
        ]
        relation = draft.pop("relations")[0]
        draft["parameters"][0]["data_columns"] = ["cost"]
        filtered_sum = draft["constraints"][0]["expression"]["left"]
        filtered_sum["relation_filter"]["relation"] = relation["data_source"]
        term = draft["objective"]["expression"]["expression"]
        term["left"]["type"] = "parameter_ref"

        raw = json.dumps(draft)
        completed = OptimizationProblem.model_validate_json(_canonicalize_ollama_draft(raw, catalog))
        self.assertEqual(completed.parameters[0].data_columns, ["pairing_id", "cost"])
        self.assertEqual(completed.relations[0].data_columns, ["pairing_id", "flight_id"])
        self.assertEqual({source.name for source in completed.data_sources}, {"pairing_costs", "pairing_flights"})

        catalog[1]["columns"].append("other_flight_id")
        ambiguous = json.loads(_canonicalize_ollama_draft(raw, catalog))
        self.assertNotIn("relations", ambiguous)

    def test_failed_solves_do_not_report_variable_values(self):
        draft = scalar_problem()
        draft["problem_type"] = "LP"
        draft["variables"][0]["domain"] = "nonnegative_real"
        for status in ("unbounded", "infeasible"):
            with self.subTest(status=status):
                draft["constraints"] = [] if status == "unbounded" else [{
                    "name": "contradiction",
                    "expression": {
                        "type": "comparison",
                        "operator": "=",
                        "left": {"type": "constant", "value": 0},
                        "right": {"type": "constant", "value": 1},
                    },
                }]
                model = PyomoCompiler(OptimizationProblem.model_validate(draft)).compile()
                self.assertEqual(solve_model(model), {"status": status, "objective": None, "variables": {}})


if __name__ == "__main__":
    unittest.main()
