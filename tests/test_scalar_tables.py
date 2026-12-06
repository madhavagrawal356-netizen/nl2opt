import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from src.__main__ import main
from src.scalar_tables import benchmark_scalar_sources, read_scalar_table


class ScalarTableTest(unittest.TestCase):
    def test_cli_solves_with_a_scalar_from_the_first_row(self):
        with tempfile.TemporaryDirectory() as temp, patch("src.parser._request_ollama") as request:
            root = Path(temp)
            settings = root / "settings.csv"
            settings.write_text("budget,13\n", encoding="utf-8")
            output = root / "formulation.json"
            x = {"type": "variable", "name": "x"}
            plan = {"variables": ["x: nonnegative integer, scalar"], "objective": "Maximize x",
                    "constraints": ["x is at most the scalar budget"]}
            draft = {
                "name": "Budget", "problem_type": "MILP", "sets": [],
                "parameters": [{"name": "budget", "values": [{"indices": [], "value": 13}]}],
                "variables": [{"name": "x", "domain": "nonnegative_integer"}],
                "objective": {"sense": "maximize", "expression": x},
                "constraints": [{"name": "limit", "expression": {
                    "type": "comparison", "operator": "<=", "left": x,
                    "right": {"type": "parameter", "name": "budget"},
                }}],
            }
            request.side_effect = [json.dumps(plan), json.dumps(draft)]
            with redirect_stdout(io.StringIO()) as stdout:
                status = main(["formulate", "--text", "Maximize integer x up to the budget.",
                               "--key-value", f"settings={settings}", "--output", str(output), "--solve"])
            self.assertEqual(status, 0)
            self.assertEqual(json.loads(stdout.getvalue())["solution"]["objective"], 13.0)
            generation = json.loads(request.call_args.args[0])
            self.assertEqual(generation["scalar_inputs"], {"settings": {"budget": 13.0}})
            self.assertEqual(generation["modeling_plan"], plan)
            self.assertEqual(json.loads(output.read_text(encoding="utf-8"))["data_sources"], [])

    def test_metadata_match_does_not_treat_the_first_scalar_as_a_header(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            scalars = root / "parameters.csv"
            scalars.write_text("count,26\n\nlimit,3.5\n", encoding="utf-8")
            ordinary = root / "table.csv"
            ordinary.write_text("count,26\nlimit,4.5\n", encoding="utf-8")
            self.assertEqual(read_scalar_table(scalars), {"count": 26.0, "limit": 3.5})
            paths = {"settings": scalars, "lookup": ordinary}
            self.assertEqual(
                benchmark_scalar_sources(paths, {"count": "26", "limit": 3.5, "names": "not numeric"}),
                {"settings": scalars},
            )

    def test_explicit_key_value_file_rejects_duplicate_and_nonfinite_inputs(self):
        with tempfile.TemporaryDirectory() as temp:
            table = Path(temp) / "settings.csv"
            for content, message in (
                ("count,26\ncount,27\n", "Duplicate key"),
                ("cap,NaN\n", "finite number"),
                ("cap,1,2\n", "one value"),
                ('cap,"2\n', "Invalid key-value CSV"),
            ):
                with self.subTest(content=content):
                    table.write_text(content, encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, message):
                        read_scalar_table(table)
