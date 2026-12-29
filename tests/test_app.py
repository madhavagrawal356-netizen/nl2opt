import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from src.compact_expressions import expand_compact_expressions
from src.compiler import PyomoCompiler
from src.parser import ClarificationRequired
from src.schema import OptimizationProblem

KEY = "sk-test-0123456789"
ROOT = Path(__file__).resolve().parent.parent


def _public(host, *args, **kwargs):
    return [(None, None, None, "", ("93.184.216.34", 443))]


def _built(*args, **kwargs):
    problem = OptimizationProblem.model_validate(expand_compact_expressions({
        "name": "Pick", "problem_type": "LP", "sets": [], "parameters": [],
        "variables": [{"name": "x", "domain": "nonnegative_real"}],
        "objective": {"sense": "maximize", "expression": "3 * x"},
        "constraints": [{"name": "cap", "expression": "x <= 4"}],
    }))
    kwargs["on_unresolved"]("Unresolved formulation discrepancies: example finding")
    return problem, PyomoCompiler(problem).compile()


class AppTestCase(unittest.TestCase):
    def setUp(self):
        self.listed = patch("src.app_ui.list_models", return_value=[])
        patches = [patch("src.app_ui.local_models", return_value=None), patch("socket.getaddrinfo", _public),
                   patch("src.guardrails.MIN_SECONDS_BETWEEN_RUNS", 0.0), self.listed]
        for item in patches:
            item.start()
            self.addCleanup(item.stop)

    def _app(self, generate):
        app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=30)
        with patch("src.parser.generate_with_model", side_effect=generate) as mocked:
            app.run()
            self.assertFalse(app.exception)
            self.assertTrue(app.button[0].disabled)  # no model chosen yet
            app.text_input(key="hosted_model").input("some/model")
            app.text_input(key="api_key").input(KEY)
            app.text_area[0].input("Maximize 3x with x at most 4.")
            app.run()
            self.assertFalse(app.button[0].disabled)
            app.button[0].click().run()
        return app, mocked

    def test_a_run_shows_the_solution_and_the_review_warning(self):
        app, mocked = self._app(_built)
        self.assertFalse(app.exception)
        self.assertEqual([metric.value for metric in app.metric][:2], ["optimal", "12"])
        self.assertIn("example finding", app.warning[0].value)
        settings = mocked.call_args.kwargs
        self.assertEqual((settings["model_name"], settings["endpoint"].base_url),
                         ("some/model", "https://openrouter.ai/api/v1"))
        self.assertTrue(settings["review_formulation"])

    def test_errors_never_show_the_key(self):
        app, _ = self._app(RuntimeError(f"host said: invalid key {KEY}"))
        self.assertIn("invalid key ***", app.error[0].value)
        self.assertNotIn(KEY, app.error[0].value)

    def test_a_clarification_is_shown_as_a_question(self):
        app, _ = self._app(ClarificationRequired("What is the budget?"))
        self.assertIn("What is the budget?", app.info[0].value)

    def test_the_host_model_list_offers_open_qwen_models_first(self):
        self.listed.stop()
        listed = ["meta-llama/llama-4", "qwen/qwen-plus", "qwen/qwen3-32b", "qwen/qwen3.5-35b-a3b"]
        with patch("src.app_ui.list_models", return_value=listed), \
                patch("src.parser.generate_with_model", side_effect=_built) as mocked:
            app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=30).run()
            app.text_input(key="api_key").input(KEY).run()
            pick = app.sidebar.selectbox(key="hosted_pick")
            self.assertEqual(pick.value, "qwen/qwen3.5-35b-a3b")
            self.assertNotIn("meta-llama/llama-4", pick.options)
            app.sidebar.checkbox(key="qwen_only").uncheck().run()
            self.assertIn("meta-llama/llama-4", app.sidebar.selectbox(key="hosted_pick").options)
            app.text_area[0].input("Maximize 3x with x at most 4.")
            app.button[0].click().run()
        self.assertEqual(mocked.call_args.kwargs["model_name"], "qwen/qwen3.5-35b-a3b")
        self.listed.start()

    def test_the_evals_page_lists_recorded_results(self):
        app = AppTest.from_file(str(ROOT / "pages" / "1_Evals.py"), default_timeout=30).run()
        self.assertFalse(app.exception)
        self.assertIn("MIPLIB-NL", app.dataframe[0].value["benchmark"].tolist())
        self.assertTrue(app.button[0].disabled)


if __name__ == "__main__":
    unittest.main()
