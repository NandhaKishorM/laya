"""Regression tests for fixes found during the cross-runtime audit."""
import copy
import io
import json
from contextlib import redirect_stdout

from laya.cli import show_answers
from laya.integrations.langchain import _SameOriginRedirectHandler
from laya.onnx_agent import ONNXAgent
from laya.serve import MAX_BODY_BYTES, create_app


class FakeRouter:
    loaded = ["english"]

    def predict(self, state, questions, model=None):
        return {
            "model": "test",
            "answers": {},
            "usage": {"input_tokens": 0, "output_tokens": 0},
        }


def test_serve_rejects_large_answer_option_map_before_inference():
    from fastapi.testclient import TestClient

    class RecordingRouter(FakeRouter):
        def __init__(self):
            self.calls = []

        def predict(self, state, questions, model=None):
            self.calls.append((state, questions))
            return super().predict(state, questions, model=model)

    router = RecordingRouter()
    client = TestClient(create_app(router=router))
    response = client.post("/v1/systemone", json={
        "state": "hello",
        "questions": {
            "q": {
                "type": "choice",
                "instructions": "pick one",
                "criteria": {str(i): None for i in range(101)},
            }
        },
    })
    assert response.status_code == 413
    assert router.calls == []


def test_serve_rejects_total_answer_option_amplification():
    from fastapi.testclient import TestClient

    client = TestClient(create_app(router=FakeRouter()))
    questions = {
        "q%d" % i: {
            "type": "choice",
            "instructions": "pick one",
            "criteria": {str(j): None for j in range(100)},
        }
        for i in range(6)
    }
    response = client.post("/v1/systemone", json={"state": "hello", "questions": questions})
    assert response.status_code == 413
    assert "across questions" in response.json()["detail"]


def test_serve_rejects_oversized_stream_without_content_length():
    from fastapi.testclient import TestClient

    app = create_app(router=FakeRouter())
    client = TestClient(app)
    payload = {
        "state": "hello",
        "questions": {"q": {"type": "noul", "instructions": "?"}},
        "padding": "x" * (MAX_BODY_BYTES + 1024),
    }
    encoded = json.dumps(payload).encode()
    # An iterator makes httpx use a streaming body, so this exercises the
    # Content-Length-independent path rather than the existing header guard.
    response = client.post(
        "/v1/systemone",
        content=iter([encoded[:32], encoded[32:]]),
        headers={"content-type": "application/json"},
    )
    assert response.status_code == 413


def test_serve_lifespan_shuts_down_inference_executor():
    from fastapi.testclient import TestClient
    from unittest.mock import patch

    with patch("concurrent.futures.ThreadPoolExecutor.shutdown") as shutdown:
        with TestClient(create_app(router=FakeRouter())):
            pass
    shutdown.assert_called_once_with(wait=True, cancel_futures=True)


def test_serve_non_ascii_auth_is_401_not_500(monkeypatch):
    from fastapi.testclient import TestClient

    monkeypatch.setenv("LAYA_API_KEY", "s3cret")
    app = create_app(router=FakeRouter())
    client = TestClient(app)
    response = client.post(
        "/v1/systemone",
        content=b'{"state":"hello","questions":{}}',
        headers=[
            ("content-type", "application/json"),
            (b"authorization", b"Bearer caf\xe9"),
        ],
    )
    assert response.status_code == 401


def test_onnx_empty_questions_matches_agent_contract():
    agent = ONNXAgent.__new__(ONNXAgent)
    result = ONNXAgent._infer(agent, "hello", {})
    assert result == {
        "model": "laya-rl-agent-onnx",
        "answers": {},
        "usage": {"input_tokens": 0, "output_tokens": 0},
    }


def test_onnx_long_list_state_keeps_newest_turn(monkeypatch):
    import laya.onnx_agent as module

    seen = []
    original = module.build_sequence

    def fake_build(*args, **kwargs):
        seen.append(kwargs.get("truncate_left"))
        raise RuntimeError("stop after encoding")

    monkeypatch.setattr(module, "build_sequence", fake_build)
    agent = ONNXAgent.__new__(ONNXAgent)
    agent.cfg = {"max_len": 32, "head_max_len": 16}
    agent.temperature = [1.0, 1.0, 1.0]
    agent.temperature_by_options = {}
    class _StubTokenizer:
        # _infer tokenizes the shared state once before build_sequence (#343), so the stub
        # needs the two things that step reads; build_sequence itself is patched out above.
        mask_token = "<mask>"

        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": []}

    agent.tok = _StubTokenizer()
    try:
        ONNXAgent._infer(agent, [{"text": "old"}, {"text": "new"}], {
            "q": {"type": "noul", "instructions": "?"}
        })
    except RuntimeError as exc:
        assert str(exc) == "stop after encoding"
    else:
        raise AssertionError("encoding should have been reached")
    assert seen == [True]


def test_cli_renders_choice_probability_from_probabilities_map():
    output = io.StringIO()
    with redirect_stdout(output):
        show_answers({
            "answers": {
                "q": {"type": "choice", "choice": "yes", "probabilities": {"yes": 0.91, "no": 0.09}}
            }
        })
    assert "yes (p=0.910)" in output.getvalue()


def test_default_langchain_router_initialization_is_singleton(monkeypatch):
    import threading

    import laya.integrations.langchain as module
    import laya.router as router_module

    created = []
    lock = threading.Lock()

    class FakeRouter:
        def __init__(self):
            with lock:
                created.append(self)

    monkeypatch.setattr(router_module, "Router", FakeRouter)
    monkeypatch.setattr(module, "_DEFAULT_ROUTER", None)
    barrier = threading.Barrier(2)
    results = []

    def get_router():
        barrier.wait()
        results.append(module._get_default_router())

    threads = [threading.Thread(target=get_router) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(created) == 1
    assert results[0] is results[1]


def test_remote_redirect_handler_rejects_cross_origin_credentials():
    import urllib.error
    import urllib.request

    request = urllib.request.Request(
        "https://laya.example/v1/systemone",
        headers={"Authorization": "Bearer secret"},
    )
    handler = _SameOriginRedirectHandler()
    same_origin = handler.redirect_request(
        request, None, 302, "Found", {}, "https://laya.example/v1/systemone?retry=1"
    )
    assert same_origin.get_header("Authorization") == "Bearer secret"
    try:
        handler.redirect_request(
            request, None, 302, "Found", {}, "http://attacker.example/collect"
        )
    except urllib.error.URLError as exc:
        assert "cross-origin" in str(exc)
    else:
        raise AssertionError("cross-origin redirect was accepted")


def test_fast_path_rejects_sequences_over_its_capacity():
    from types import SimpleNamespace

    import torch

    from laya.agent import Agent

    agent = Agent.__new__(Agent)
    agent._fast = SimpleNamespace(max_len=16)
    agent.device = torch.device("cpu")
    agent.dtype = torch.float32
    agent.amp_enabled = False
    agent.mps_amp_min_rows = 5
    batch = {
        "input_ids": torch.zeros((1, 17), dtype=torch.long),
        "attention_mask": torch.ones((1, 17), dtype=torch.long),
        "marker_pos": torch.zeros((1, 2), dtype=torch.long),
        "marker_mask": torch.ones((1, 2), dtype=torch.bool),
        "qtype": torch.zeros((1,), dtype=torch.long),
    }
    try:
        agent._infer(batch)
    except ValueError as exc:
        assert "max_len=16" in str(exc)
    else:
        raise AssertionError("oversized fast-path request was accepted")


def test_fast_top_two_handles_one_option():
    import pytest
    pytest.importorskip("tilelang")
    from laya.fast import _top_two
    import torch

    values = _top_two(torch.tensor([[0.75]]))
    assert values.shape == (1, 2)
    assert torch.allclose(values, torch.tensor([[0.75, 0.0]]))


def test_a_temperature_bucket_no_question_can_ask_for_is_reported():
    """#1622: inference builds its lookup key with `common.temp_bucket`, so a
    `temperature_by_options` entry under any other name is never read -- and no path that
    fills the table said so."""
    import warnings
    from types import SimpleNamespace

    import pytest

    from laya import common
    from laya.calibrate import apply_calibration_payload

    reachable = {common.temp_bucket(qtype, k)
                 for qtype in common.QTYPES.values() for k in (1, 2, 3, 5, 6, 10, 11, 20)}
    assert len(reachable) == 12

    typo = {"en": {"temperature_by_options": {"choise:3-5": 2.5, "choice:3-5": 1.75}}}
    with pytest.warns(RuntimeWarning, match="choise:3-5"):
        resolved = common.resolve_lang_temperatures(typo, [1.0, 1.0, 1.0])
    # The table still loads unchanged; the warning is about the name that cannot be looked up,
    # and the reachable entry beside it still applies.
    assert resolved["en"]["temperature_by_options"] == {"choise:3-5": 2.5, "choice:3-5": 1.75}

    payload = {"temperature": [1.0, 1.0, 1.0],
               "temperature_by_options": {"score:3_5": 2.0, "score:3-5": 1.5}}
    with pytest.warns(RuntimeWarning, match="score:3_5"):
        apply_calibration_payload(
            SimpleNamespace(model_id_or_path=None, subfolder=None, cfg=None), payload)

    # A table that names only reachable buckets stays silent, so the warning is not new noise
    # on every load.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        common.resolve_lang_temperatures(
            {"en": {"temperature_by_options": {"choice:3-5": 1.75}}}, [1.0, 1.0, 1.0])
    assert not [w for w in caught if w.category is RuntimeWarning]


def test_fitted_head_matches_option_labels_with_case_and_spacing_changed():
    """laya.fitted promises case- and spacing-insensitive options; a restyled choice must
    still route to its shipped head and keep the head columns in the caller's order."""
    import pytest

    from laya import fitted as lf

    name = qid = None
    for candidate in lf.names():
        for question_id, question in lf.questions(candidate).items():
            if (question.get("type") == "choice"
                    and question_id in lf._index()["policies"][candidate]["heads"]):
                name, qid = candidate, question_id
                break
        if name:
            break
    if not name:
        pytest.skip("this build ships no fitted choice head")

    original = lf.questions(name)[qid]
    restyled = copy.deepcopy(original)
    restyled["criteria"] = {"  %s  " % k.upper(): v for k, v in original["criteria"].items()}

    assert lf.fingerprint(restyled) == lf.fingerprint(original)
    assert lf.match({qid: restyled}) == {qid: {"policy": name, "question": qid}}

    want = lf.FittedQuestion(name, qid, list(original["criteria"]))
    got = lf.FittedQuestion(name, qid, list(restyled["criteria"]))
    assert got.labels == list(restyled["criteria"])
    assert got.A.tolist() == want.A.tolist()
    assert got.a0.tolist() == want.a0.tolist()


def test_restyled_choice_labels_survive_fitted_calibration_and_fold():
    """A head answer arrives in the caller's spelling, and vegaml's calibration matches its
    probability keys against the calibration's own labels. A restyled option must therefore be
    re-keyed there too, or applying the shipped calibration raises, and the folded answer must
    come back in the caller's spelling."""
    import pytest

    from laya import fitted as lf
    from laya.vega import _apply_fitted, _fold

    name = qid = None
    for candidate in lf.names():
        heads = lf._index()["policies"][candidate]["heads"]
        for question_id, question in lf.questions(candidate).items():
            if (question.get("type") == "choice"
                    and (heads.get(question_id) or {}).get("calibration")):
                name, qid = candidate, question_id
                break
        if name:
            break
    if not name:
        pytest.skip("this build ships no fitted, calibrated choice head")

    original = lf.questions(name)[qid]
    labels = list(original["criteria"])
    restyled = ["  %s  " % k.upper() for k in labels]
    question = copy.deepcopy(original)
    question["criteria"] = dict(zip(restyled, original["criteria"].values()))

    fq = lf.FittedQuestion(name, qid, restyled)

    probs = {lab: (0.8 if i == 0 else 0.2 / (len(restyled) - 1)) for i, lab in enumerate(restyled)}
    result = {"answers": {qid: {"readout": "head", "probs": probs}}}
    done, read = _apply_fitted(result, {qid: fq})
    assert fq.calibration["labels"] == restyled
    assert read == {qid}
    answer = done["answers"][qid]
    assert answer["calibrated"] is True
    assert set(answer["probs"]) == set(restyled)

    folded = _fold(answer, question)
    assert folded["choice"] == restyled[0]
    assert set(folded["probabilities"]) == set(restyled)
    assert folded["prediction_set"] and set(folded["prediction_set"]) <= set(restyled)
