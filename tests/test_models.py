import json
import unittest
from unittest.mock import MagicMock, patch

from src.parser import DEFAULT_MODEL, _request_ollama, default_think


class ModelDefaultsTest(unittest.TestCase):
    def test_reasoning_models_answer_directly_unless_asked_to_think(self):
        self.assertTrue(DEFAULT_MODEL.startswith("qwen3"))
        self.assertIs(default_think("qwen3:8b"), False)
        self.assertIs(default_think("deepseek-r1:7b"), False)
        self.assertIs(default_think("qwen3:8b", True), True)
        self.assertIsNone(default_think("qwen2.5-coder:7b"))

    def test_think_is_sent_only_when_set(self):
        for think, expected in ((None, None), (False, False), (True, True)):
            with patch("src.parser.HTTPConnection") as connection:
                response = MagicMock(status=200)
                response.read.return_value = json.dumps({"message": {"content": "{}"}}).encode()
                connection.return_value.getresponse.return_value = response
                _request_ollama("{}", model_name="m", timeout=5, system_prompt="other", think=think)
                payload = json.loads(connection.return_value.request.call_args.args[2])
                with self.subTest(think=think):
                    self.assertEqual(payload.get("think"), expected)
                    self.assertEqual(payload["options"]["num_ctx"], 8192)


if __name__ == "__main__":
    unittest.main()
