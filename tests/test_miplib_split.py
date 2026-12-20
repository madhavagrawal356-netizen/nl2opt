import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from src import miplib_nl
from src.compiler import PyomoCompiler
from src.formulation_review import FormulationReviewError
from src.schema import OptimizationProblem


class MiplibSplitTest(unittest.TestCase):
    def test_committed_split_is_disjoint_and_keeps_development_instances_in_dev(self):
        split = json.loads(miplib_nl.DEFAULT_SPLIT_FILE.read_text(encoding="utf-8"))
        dev, test = set(split["dev"]), set(split["test"])
        self.assertEqual((len(dev), len(test)), (len(split["dev"]), len(split["test"])))
        self.assertFalse(dev & test)
        self.assertLessEqual({"air03", "assign1-5-8", "enlight4", "flugpl", "markshare_4_0", "p0201"}, dev)
        self.assertEqual(len(split["revision"]), 40)

    def test_runner_evaluates_only_the_named_split(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name in ("a", "b", "c"):
                (root / "dataset" / name).mkdir(parents=True)
                (root / "dataset" / name / "instance.json").write_text("{}", encoding="utf-8")
            split_file = root / "split.json"
            split_file.write_text(json.dumps({"revision": "abc", "dev": ["c", "a"], "test": ["b"]}),
                                  encoding="utf-8")
            output = root / "reports" / "dev.json"
            with patch.object(miplib_nl, "evaluate", side_effect=lambda path, **_: {
                    "instance": path.parent.name, "result": "objective_match"}) as evaluate, \
                    redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                miplib_nl.main([str(root / "dataset"), "--split", "dev", "--split-file", str(split_file),
                                "--output", str(output)])
            report = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual([call.args[0].parent.name for call in evaluate.call_args_list], ["c", "a"])
        self.assertEqual((report["split"], report["dataset_revision"], report["selected"]), ("dev", "abc", ["c", "a"]))

    def _evaluate(self, reference, outcome):
        """Evaluate one instance whose formulation is: maximize x + y, 2x + 2y <= 3, x and y binary."""
        problem = OptimizationProblem.model_validate({
            "name": "Pick", "problem_type": "MILP", "sets": [], "parameters": [],
            "variables": [{"name": name, "domain": "binary"} for name in ("x", "y")],
            "objective": {"sense": "maximize", "expression": {"type": "binary", "operator": "+",
                          "left": {"type": "variable", "name": "x"}, "right": {"type": "variable", "name": "y"}}},
            "constraints": [{"name": "cap", "expression": {"type": "comparison", "operator": "<=",
                             "left": {"type": "binary", "operator": "*", "left": {"type": "constant", "value": 2},
                                      "right": {"type": "binary", "operator": "+",
                                                "left": {"type": "variable", "name": "x"},
                                                "right": {"type": "variable", "name": "y"}}},
                             "right": {"type": "constant", "value": 3}}}],
        })
        built = (problem, PyomoCompiler(problem).compile())
        if outcome == "rejected":
            error = FormulationReviewError("Unresolved formulation discrepancies: ...")
            error.unreviewed = built
            generate = {"side_effect": error}
        elif outcome == "warned":
            def warned(*args, on_unresolved, **kwargs):
                on_unresolved("Unresolved formulation discrepancies: ...")
                return built
            generate = {"side_effect": warned}
        else:
            generate = {"return_value": built}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "pick" / "instance.json"
            path.parent.mkdir()
            path.write_text(json.dumps({"abstract_problem": "Pick items.", "optimal_value": reference}),
                            encoding="utf-8")
            with patch.object(miplib_nl, "generate_with_model", **generate):
                return miplib_nl.evaluate(path, model_name="local", time_limit=10, request_timeout=1,
                                          output_dir=Path(temp))

    def test_diagnostics_record_relaxed_and_rejected_drafts_without_changing_the_score(self):
        # The integer optimum is 1; a reference of 1.5 is the LP relaxation.
        record = self._evaluate(1.5, "solved")
        self.assertEqual((record["result"], record["relaxed_result"]), ("objective_mismatch", "objective_match"))
        self.assertNotIn("relaxed_result", self._evaluate(1, "solved"))
        record = self._evaluate(1, "rejected")
        self.assertEqual((record["result"], record["unreviewed_result"]),
                         ("formulation_review_rejected", "objective_match"))
        # A judgment the review could not settle is solved and scored, and kept as a warning.
        record = self._evaluate(1, "warned")
        self.assertEqual((record["result"], record["review_warning"]),
                         ("objective_match", "Unresolved formulation discrepancies: ..."))


if __name__ == "__main__":
    unittest.main()
