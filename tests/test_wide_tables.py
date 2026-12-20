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
    def test_headers_matching_a_companion_dimension_need_no_model_call(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            matrix = directory / "matrix.csv"
            markets = directory / "markets.csv"
            matrix.write_text("item,M1,M2\n01,2,3\n02,4,5\n", encoding="utf-8")
            markets.write_text("market_id,target\nM1,3\nM2,5\n", encoding="utf-8")
            paths = {"matrix": matrix, "markets": markets}
            catalog = [{"name": "matrix", "columns": ["item", "M1", "M2"]},
                       {"name": "markets", "columns": ["market_id", "target"]}]

            def request(_):
                self.fail("An exactly matched matrix should not need a model call.")

            prepared, notes = prepare_wide_tables(
                "Use the market matrix.", paths, catalog, "", request=request, directory=directory / "prepared",
                infer_from_tables=True,
            )
            self.assertEqual(prepared["markets"], markets)
            self.assertEqual(json.loads(notes)[0]["parameter_data_columns"], ["item", "market_id", "matrix"])
            self.assertEqual(prepared["matrix"].read_text(encoding="utf-8"),
                             "item,market_id,matrix\n01,M1,2\n02,M1,4\n01,M2,3\n02,M2,5\n")

            attributes = directory / "attributes.csv"
            attributes.write_text("item,stock,priority\n01,2,3\n02,4,5\n", encoding="utf-8")
            paths["attributes"] = attributes
            catalog.append({"name": "attributes", "columns": ["item", "stock", "priority"]})
            calls = []

            def redundant_mapping(prompt):
                calls.append(json.loads(prompt))
                return json.dumps({"unpivot": [MAPPING], "unchanged": ["attributes"]})

            again, _ = prepare_wide_tables(
                "Use the market matrix.", paths, catalog, "", request=redundant_mapping,
                directory=directory / "prepared", infer_from_tables=True,
            )
            self.assertEqual(again["matrix"], prepared["matrix"])
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0]["eligible_sources"], ["attributes"])

    def test_missing_cells_are_not_assumed_to_be_dense_coefficients(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            matrix = directory / "matrix.csv"
            markets = directory / "markets.csv"
            matrix.write_text("item,M1,M2\n01,2,\n02,4,5\n", encoding="utf-8")
            markets.write_text("market_id,target\nM1,3\nM2,5\n", encoding="utf-8")
            paths = {"matrix": matrix, "markets": markets}
            catalog = [{"name": "matrix", "columns": ["item", "M1", "M2"]},
                       {"name": "markets", "columns": ["market_id", "target"]}]

            def request(prompt):
                self.assertEqual(json.loads(prompt)["eligible_sources"], ["matrix"])
                return '{"unpivot": [], "unchanged": ["matrix"]}'

            prepared, notes = prepare_wide_tables(
                "Use only available entries.", paths, catalog, "", request=request,
                directory=directory / "prepared", infer_from_tables=True,
            )
            self.assertEqual(prepared, paths)
            self.assertEqual(notes, "")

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
