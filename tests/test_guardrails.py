import io
import json
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from src import guardrails, providers
from src.guardrails import GuardrailError, RateLimiter
from src.parser import FORMULATION_REVIEW_PROMPT, _request_hosted
from src.providers import HostedEndpoint, HostedRequestError, chat_completion

KEY = "sk-test-0123456789"


def _public(host, *args, **kwargs):
    return [(None, None, None, "", ("93.184.216.34", 443))]


def _reply(content):
    class Response(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    return Response(json.dumps({"choices": [{"message": {"content": content}}]}).encode())


def _http_error(code, message):
    return HTTPError("https://api.example.com/v1/chat/completions", code, "error", {},
                     io.BytesIO(json.dumps({"error": {"message": message}}).encode()))


class EndpointTest(unittest.TestCase):
    def test_hosted_endpoints_must_be_public_https(self):
        with patch("socket.getaddrinfo", _public):
            HostedEndpoint("https://api.example.com/v1/", KEY)
            for url, message in (
                ("http://api.example.com/v1", "HTTPS"),
                ("https://user:pw@api.example.com/v1", "own field"),
                ("ftp://api.example.com", "base URL"),
            ):
                with self.subTest(url), self.assertRaisesRegex(ValueError, message):
                    HostedEndpoint(url, KEY)
        # The server must not be turned into a proxy for its own network.
        for address in ("127.0.0.1", "10.0.0.5", "169.254.169.254", "::1"):
            with self.subTest(address), patch("socket.getaddrinfo",
                                              return_value=[(None, None, None, "", (address, 443))]):
                with self.assertRaisesRegex(ValueError, "private or local"):
                    HostedEndpoint("https://internal.example/v1", KEY)
        with patch.dict("os.environ", {"NL2OPT_ALLOW_LOCAL_ENDPOINTS": "1"}):
            HostedEndpoint("http://localhost:8000/v1", KEY)
        with patch("socket.getaddrinfo", _public), self.assertRaisesRegex(ValueError, "API key"):
            HostedEndpoint("https://api.example.com/v1", " ")

    def test_the_key_is_never_shown(self):
        with patch("socket.getaddrinfo", _public):
            endpoint = HostedEndpoint("https://api.example.com/v1", KEY)
        self.assertNotIn(KEY, repr(endpoint))
        with patch("src.providers.urlopen", side_effect=_http_error(401, f"bad key {KEY}")):
            with self.assertRaises(HostedRequestError) as raised:
                chat_completion(endpoint, model="m", system_prompt="s", prompt="p", timeout=5)
        self.assertNotIn(KEY, str(raised.exception))
        self.assertIn("401", str(raised.exception))
        with patch("src.providers.urlopen", side_effect=_http_error(403, f"key {KEY} has no credit")):
            with self.assertRaises(HostedRequestError) as raised:
                chat_completion(endpoint, model="m", system_prompt="s", prompt="p", timeout=5)
        self.assertIn("key *** has no credit", str(raised.exception))
        self.assertEqual(guardrails.redact(f"error near {KEY}", KEY), "error near ***")


class HostedRequestTest(unittest.TestCase):
    def setUp(self):
        providers._ACCEPTED_FORMAT.clear()
        with patch("socket.getaddrinfo", _public):
            self.endpoint = HostedEndpoint("https://api.example.com/v1", KEY)

    def test_review_requests_carry_the_reply_schema_and_a_token_cap(self):
        with patch("src.providers.urlopen", return_value=_reply('```json\n{"verdict":"accept","findings":[]}\n```')) \
                as urlopen:
            reply = _request_hosted("{}", endpoint=self.endpoint, model_name="m", timeout=5,
                                    system_prompt=FORMULATION_REVIEW_PROMPT)
        self.assertEqual(json.loads(reply)["verdict"], "accept")  # the code fence is removed
        request = urlopen.call_args.args[0]
        payload = json.loads(request.data)
        self.assertEqual(request.full_url, "https://api.example.com/v1/chat/completions")
        self.assertEqual(request.get_header("Authorization"), f"Bearer {KEY}")
        self.assertEqual(payload["response_format"]["type"], "json_schema")
        self.assertIn("verdict", payload["response_format"]["json_schema"]["schema"]["properties"])
        self.assertLessEqual(payload["max_tokens"], providers.HOSTED_MAX_TOKENS)

    def test_a_host_without_schema_support_falls_back_to_json_mode_once(self):
        rejected = _http_error(400, "response_format json_schema is not supported for this model")
        with patch("src.providers.urlopen", side_effect=[rejected, _reply("{}"), _reply("{}")]) as urlopen:
            for _ in range(2):
                chat_completion(self.endpoint, model="m", system_prompt="s", prompt="p", timeout=5,
                                response_format={"type": "object"})
        formats = [json.loads(call.args[0].data).get("response_format") for call in urlopen.call_args_list]
        # The second request starts with the format the host accepted.
        self.assertEqual([item["type"] for item in formats], ["json_schema", "json_object", "json_object"])

    def test_the_model_list_is_read_with_the_key(self):
        listing = {"data": [{"id": "qwen/qwen3-32b"}, {"id": "a/b"}, {"name": "no id"}]}
        with patch("src.providers.urlopen", return_value=_reply("")) as urlopen:
            urlopen.return_value = type(urlopen.return_value)(json.dumps(listing).encode())
            self.assertEqual(providers.list_models(self.endpoint), ["a/b", "qwen/qwen3-32b"])
        request = urlopen.call_args.args[0]
        self.assertEqual((request.full_url, request.get_header("Authorization")),
                         ("https://api.example.com/v1/models", f"Bearer {KEY}"))
        with patch("src.providers.urlopen", side_effect=_http_error(401, "no")), \
                self.assertRaisesRegex(HostedRequestError, "did not list"):
            providers.list_models(self.endpoint)

    def test_other_errors_are_reported(self):
        with patch("src.providers.urlopen", side_effect=_http_error(429, "slow down")):
            with self.assertRaisesRegex(HostedRequestError, "rate limit"):
                chat_completion(self.endpoint, model="m", system_prompt="s", prompt="p", timeout=5)
        with patch("src.providers.urlopen", side_effect=[_http_error(503, "busy"), _reply("ok")]):
            self.assertEqual(chat_completion(self.endpoint, model="m", system_prompt="s", prompt="p",
                                             timeout=5), "ok")


class InputLimitTest(unittest.TestCase):
    def test_text_is_cleaned_and_limited(self):
        self.assertEqual(guardrails.clean_text(" Max\x00 x ", limit=20, what="problem"), "Max x")
        with self.assertRaisesRegex(GuardrailError, "limit is 5"):
            guardrails.clean_text("too long", limit=5, what="problem")
        with self.assertRaisesRegex(GuardrailError, "Enter the problem"):
            guardrails.clean_text("  ", limit=5, what="problem")

    def test_uploads_are_checked_and_named(self):
        tables = guardrails.check_uploads([("Costs 2024.csv", b"a,b\n1,2\n"), ("costs-2024.csv", b"a\n1\n"),
                                           ("9.json", b'[{"a": 1}]')])
        self.assertEqual([(name, suffix) for name, suffix, _ in tables],
                         [("costs_2024", ".csv"), ("costs_2024_2", ".csv"), ("t_9", ".json")])
        for filename, data, message in (
            ("model.py", b"print(1)", "CSV or JSON"),
            ("empty.csv", b"a,b\n", "no rows"),
            ("broken.json", b"{", "could not be read"),
        ):
            with self.subTest(filename), self.assertRaisesRegex(GuardrailError, message):
                guardrails.check_table(filename, data)
        with patch.object(guardrails, "MAX_TABLE_CELLS", 3), self.assertRaisesRegex(GuardrailError, "cells"):
            guardrails.check_table("big.csv", b"a,b\n1,2\n3,4\n")
        with patch.object(guardrails, "MAX_FILES", 1), self.assertRaisesRegex(GuardrailError, "at most 1"):
            guardrails.check_uploads([("a.csv", b"a\n1\n"), ("b.csv", b"a\n1\n")])

    def test_resource_limits(self):
        from pyomo import environ as pyo

        model = pyo.ConcreteModel()
        model.x = pyo.Var(range(5))
        model.c = pyo.Constraint(expr=sum(model.x[i] for i in range(5)) >= 1)
        self.assertEqual(guardrails.check_model_size(model), {"variables": 5, "constraints": 1})
        with patch.object(guardrails, "MAX_VARIABLES", 4), self.assertRaisesRegex(GuardrailError, "5 variables"):
            guardrails.check_model_size(model)
        self.assertEqual(guardrails.clamp_time_limit(10_000), guardrails.MAX_TIME_LIMIT)
        self.assertEqual(guardrails.clamp_time_limit(0), 1.0)

    def test_rate_limit_paces_a_session(self):
        now = [0.0]
        limiter = RateLimiter(min_gap=10, per_hour=2, clock=lambda: now[0])
        limiter.check()
        with self.assertRaisesRegex(GuardrailError, "Wait 10 s"):
            limiter.check()
        now[0] = 11
        limiter.check()
        now[0] = 30
        with self.assertRaisesRegex(GuardrailError, "2 runs in an hour"):
            limiter.check()
        now[0] = 3700
        limiter.check()


if __name__ == "__main__":
    unittest.main()
