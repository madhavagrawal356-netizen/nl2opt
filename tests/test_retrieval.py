import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from src.__main__ import main
from src.retrieval import retrieve_context


class RetrievalWorkflowTest(unittest.TestCase):
    def test_cli_keeps_dataset_separate_and_shares_retrieved_context(self):
        description = "Maximize margin for whole kits, using the reference and the rotor supply."
        excerpts = 'Retrieved reference passages: [{"source":"policy.pdf","page":2,"excerpt":"Margin is 9 per kit."}]'
        plan = {"variables": ["kits: nonnegative integer"], "objective": "Maximize 9 times kits",
                "constraints": ["One rotor per kit, limited by the available supply."]}
        draft = {
            "name": "Kits", "problem_type": "MILP", "sets": [],
            "parameters": [{"name": "available", "data_source": "parts", "data_columns": ["available"]}],
            "variables": [{"name": "kits", "domain": "nonnegative_integer"}],
            "objective": {"sense": "maximize", "expression": "9 * kits"},
            "constraints": [{"name": "rotor_supply", "expression": "kits <= available"}],
        }
        with tempfile.TemporaryDirectory() as directory, \
                patch("src.retrieval.retrieve_context", return_value=excerpts) as retrieve, \
                patch("src.parser._request_ollama") as request, redirect_stdout(io.StringIO()) as stdout:
            root = Path(directory)
            table = root / "parts.csv"
            table.write_text("available\n4\n", encoding="utf-8")
            notes = root / "notes.txt"
            notes.write_text("All values are in credits.", encoding="utf-8")
            refs = [root / "policy.pdf", root / "manual.md"]
            request.side_effect = map(json.dumps, [plan, draft, {"verdict": "accept", "findings": []}])
            status = main(["formulate", "--text", description, "--data", f"parts={table}",
                           "--context", str(notes), "--rag", str(refs[0]), "--rag", str(refs[1]),
                           "--review-formulation", "--solve", "--request-timeout", "30"])

        self.assertEqual(status, 0)
        self.assertEqual(json.loads(stdout.getvalue())["solution"]["objective"], 36)
        retrieve.assert_called_once_with(description, refs, timeout=30)
        for call in request.call_args_list:
            payload = json.loads(call.args[0])
            self.assertEqual(payload["reference_context"], f"All values are in credits.\n\n{excerpts}")
            self.assertEqual(payload["data_catalog"], [
                {"name": "parts", "path": "parts.csv", "format": "csv", "columns": ["available"]},
            ])

    def test_datasets_are_not_implicitly_retrieval_documents(self):
        with self.assertRaisesRegex(ValueError, "Unsupported reference document"):
            retrieve_context("Read the rules", [Path("dataset.csv")], timeout=1)
