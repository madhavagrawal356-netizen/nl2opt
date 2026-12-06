import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.parser import MODELING_PLAN_PROMPT, SYSTEM_PROMPT, generate_with_model
from src.solver import solve_model
from src.wide_tables import WIDE_TABLE_PROMPT, prepare_wide_tables


MAPPING = {
    "source": "matrix", "row_columns": ["item_id"], "value_columns": ["M1", "M2"],
    "column_index": "market_id", "value_column": "contribution",
}


class WideTableTest(unittest.TestCase):
    def test_planned_matrix_is_persisted_and_compiles_with_original_schema(self):
        expression = {
            "type": "sum", "index_set": "markets", "index": "m",
            "expression": {
                "type": "sum", "index_set": "items", "index": "i",
                "expression": {"type": "parameter", "name": "score", "indices": ["i", "m"]},
            },
        }
        formulation = {
            "name": "Matrix total", "problem_type": "LP",
            "sets": [
                {"name": "items", "data_source": "matrix", "data_column": "item_id"},
                {"name": "markets", "data_source": "matrix", "data_column": "market_id"},
            ],
            "parameters": [{
                "name": "score", "index_sets": ["items", "markets"], "data_source": "matrix",
                "data_columns": ["item_id", "market_id", "contribution"],
            }],
            "variables": [],
            "data_sources": [{"name": "matrix", "path": "matrix.csv", "format": "csv"}],
            "objective": {"sense": "maximize", "expression": expression},
            "constraints": [],
        }
        with tempfile.TemporaryDirectory() as temp, patch("src.parser.HTTPConnection") as http:
            directory = Path(temp)
            original = directory / "input.csv"
            original_text = "item_id,M1,M2\n01,2,3\nNA,7,11\n"
            original.write_text(original_text, encoding="utf-8")
            connection = http.return_value
            response = connection.getresponse.return_value
            response.status = 200
            response.read.side_effect = [
                json.dumps({"message": {"content": json.dumps(draft)}}).encode()
                for draft in (
                    {"unpivot": [MAPPING], "unchanged": []},
                    {"variables": [], "objective": "Sum scores over every market and item", "constraints": []},
                    formulation,
                )
            ]

            problem, model = generate_with_model(
                "Find the total of all item-market contributions.",
                paths={"matrix": original}, prepared_dir=directory / "prepared",
            )
            self.assertEqual(solve_model(model)["objective"], 23.0)
            self.assertEqual(original.read_text(encoding="utf-8"), original_text)
            with Path(problem.data_sources[0].path).open(encoding="utf-8", newline="") as source:
                rows = list(csv.reader(source))
            self.assertEqual(rows, [
                ["item_id", "market_id", "contribution"], ["01", "M1", "2"],
                ["NA", "M1", "7"], ["01", "M2", "3"], ["NA", "M2", "11"],
            ])

            planning, modeling, generation = [
                json.loads(call.args[2])["messages"] for call in connection.request.call_args_list
            ]
            self.assertEqual(planning[0]["content"], WIDE_TABLE_PROMPT)
            self.assertEqual(modeling[0]["content"], MODELING_PLAN_PROMPT)
            self.assertEqual(generation[0]["content"], SYSTEM_PROMPT)
            prompt = json.loads(generation[1]["content"])
            self.assertEqual(prompt["data_catalog"][0]["columns"], ["item_id", "market_id", "contribution"])
            self.assertNotIn("01,2,3", planning[1]["content"])
            self.assertIn("Prepared tables", prompt["reference_context"])

    def test_invalid_plan_retries_and_leaves_original_inputs_untouched(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            paths = {"matrix": directory / "untouched.csv"}
            catalog = [{"name": "matrix", "columns": ["item_id", "M1", "M2"]}]
            bad = {"unpivot": [{**MAPPING, "value_columns": ["M1", "NOT_A_HEADER"]}], "unchanged": []}
            prompts = []

            def request(prompt):
                prompts.append(json.loads(prompt))
                return json.dumps(bad)

            prepared, note = prepare_wide_tables(
                "Use the matrix.", paths, catalog, "", request=request, directory=directory,
            )
            self.assertEqual(prepared, paths)
            self.assertEqual(note, "")
            self.assertIn("assign each existing column exactly once", prompts[1]["mapping_error"])
            self.assertEqual(list(directory.iterdir()), [])

    def test_planner_retries_when_it_skips_another_matrix_with_the_same_headers(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            paths = {name: directory / f"{name}.csv" for name in ("matrix", "other")}
            for path in paths.values():
                path.write_text("item_id,M1,M2\nx,2,3\n", encoding="utf-8")
            catalog = [{"name": name, "columns": ["item_id", "M1", "M2"]} for name in paths]
            prompts = []
            replies = iter([
                {"unpivot": [MAPPING], "unchanged": []},
                {"unpivot": [MAPPING, {**MAPPING, "source": "other", "value_column": "charge"}], "unchanged": []},
            ])

            def request(prompt):
                prompts.append(json.loads(prompt))
                return json.dumps(next(replies))

            prepared, _ = prepare_wide_tables(
                "Use both matrices.", paths, catalog, "", request=request, directory=directory,
            )
            self.assertEqual(prompts[0]["sources_with_matching_headers"], [["matrix", "other"]])
            self.assertIn("Missing: ['other']", prompts[1]["mapping_error"])
            self.assertIn("item_id,market_id,charge", prepared["other"].read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
