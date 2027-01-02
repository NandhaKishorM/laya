import copy
import json
import unittest
from unittest.mock import patch

from laya_client import LayaAPIError, LayaClient, LayaResponseError, LayaTimeoutError, LayaValidationError
from _support import Server


SNAPSHOT = {"model": "support", "repo": "acme/support", "reason": "registered task"}


class RouteTests(unittest.TestCase):
    def test_defaults_ask_the_deployed_router(self):
        with Server(SNAPSHOT) as server:
            result = LayaClient(base_url=server.url + "/proxy/", api_key="secret").route("hello")
        self.assertEqual(result, SNAPSHOT)
        self.assertEqual(len(server.requests), 1)
        method, path, headers, raw = server.requests[0]
        self.assertEqual((method, path), ("POST", "/proxy/v1/route"))
        self.assertEqual(headers["Authorization"], "Bearer secret")
        self.assertEqual(json.loads(raw), {"state": "hello", "questions": {}})

    def test_partial_questions_and_attached_model(self):
        state = {"message": "退款"}
        questions = {"intent": {}, "team": {"type": "choice", "criteria": ["sales", "support"]}}
        original = copy.deepcopy(questions)
        options = dict(model="resident", task="helpdesk", lang="de", lang_guess="de-AT")
        snapshot = dict(SNAPSHOT, model="resident", repo=None, extra={"source": "hook"})
        with Server(snapshot) as server:
            result = LayaClient(base_url=server.url).route(state, questions, **options, timeout=2)
        self.assertEqual(result, snapshot)
        self.assertEqual(json.loads(server.requests[0][3]), {"state": state, "questions": original, **options})
        self.assertEqual(questions, original)

    def test_explain_preserves_the_final_hook_diagnostic(self):
        for diagnostic in (None, False, "custom", {"source": None, "signals": [0, "de"]}):
            snapshot = dict(SNAPSHOT, diagnostic=diagnostic)
            with self.subTest(diagnostic=diagnostic), Server(snapshot) as server:
                result = LayaClient(base_url=server.url).route("hello", explain=True)
                self.assertEqual(result, snapshot)
                self.assertEqual(json.loads(server.requests[0][3]),
                                 {"state": "hello", "questions": {}, "explain": True})

    def test_explain_requires_a_diagnostic_even_when_null_is_valid(self):
        with Server(SNAPSHOT) as server, self.assertRaisesRegex(LayaResponseError, "diagnostic"):
            LayaClient(base_url=server.url).route("hello", explain=True)

    def test_nonfinite_nested_diagnostic_is_a_response_error(self):
        # json.loads accepts a finite-looking exponent that overflows to infinity.
        raw = b'{"model":"support","repo":null,"reason":"hook","diagnostic":{"scores":[1e999]}}'
        with Server(raw=raw) as server, self.assertRaisesRegex(LayaResponseError, "diagnostic"):
            LayaClient(base_url=server.url).route("hello", explain=True)

    def test_invalid_requests_never_send(self):
        client = LayaClient()
        with patch("urllib.request.build_opener", side_effect=AssertionError("unexpected connection")):
            for kwargs in ({"state": None}, {"state": 1}, {"state": {"x": float("nan")}},
                           {"questions": []}, {"questions": {1: {}}}, {"model": " "}, {"task": []},
                           {"lang": True}, {"lang_guess": 1}, {"timeout": 0},
                           {"explain": 1}, {"explain": "true"}, {"explain": None}):
                with self.subTest(kwargs=kwargs), self.assertRaises(LayaValidationError):
                    client.route(**{"state": "hello", **kwargs})
            for key in ("max_len", "head_max_len", "min_confidence", "batch_size", "sort_by_length"):
                with self.subTest(key=key), self.assertRaises(TypeError):
                    client.route("hello", **{key: 1})

    def test_required_fields_including_nullable_repo(self):
        for key in SNAPSHOT:
            missing = SNAPSHOT.copy()
            del missing[key]
            for invalid in (missing, {**SNAPSHOT, key: False}):
                with self.subTest(payload=invalid), Server(invalid) as server:
                    with self.assertRaises(LayaResponseError):
                        LayaClient(base_url=server.url).route("hello")
        with Server([SNAPSHOT]) as server, self.assertRaises(LayaResponseError):
            LayaClient(base_url=server.url).route("hello")

    def test_http_errors_do_not_fall_back_to_inference(self):
        for status in (401, 404, 422, 503):
            with self.subTest(status=status), Server({"detail": "unavailable"}, status=status) as server:
                with self.assertRaises(LayaAPIError) as raised:
                    LayaClient(base_url=server.url).route("hello")
                self.assertEqual(raised.exception.status_code, status)
                self.assertEqual(raised.exception.detail, "unavailable")
                self.assertEqual([req[1] for req in server.requests], ["/v1/route"])

    def test_timeout_does_not_repeat_the_route(self):
        with Server(SNAPSHOT, slow=True) as server:
            with self.assertRaises(LayaTimeoutError):
                LayaClient(base_url=server.url).route("hello", timeout=0.1)
        self.assertEqual(len(server.requests), 1)
