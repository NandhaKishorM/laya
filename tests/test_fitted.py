"""The heads that ship in `laya.fitted`, and the per-question routing that sends a question to one.

Weight-free: the routing runs on vegaml's real `Vega` (its `auto` readout, `_head_worth_using`,
the head answer path and the calibration), with only the engine and the features faked, so the
suite needs no model download. The model-backed check that the shipped heads answer like the
policies they were folded from lives in research, not here.

Run: python -m pytest tests/test_fitted.py -q
"""
import copy
import os
import sys
import threading

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import laya  # noqa: E402
from laya import fitted as lf  # noqa: E402
from laya import vega as lv  # noqa: E402

vegaml = pytest.importorskip("vegaml")

NAMES = lf.names()
pytestmark = pytest.mark.skipif(not NAMES, reason="this build ships no fitted heads")
IDX = lf._index()
READER = IDX.get("reader")
SHA = IDX.get("engine_sha256")


def _a_policy_with(kind):
    """A shipped policy and one of its questions of this type, for tests that need one."""
    for name in NAMES:
        p = IDX["policies"][name]
        for qid, q in p["questions"].items():
            if q["type"] == kind and qid in p["heads"]:
                return name, qid
    pytest.skip("no shipped %s question" % kind)


class FakeEngine:
    """The engine's surface `Vega` and the agent read: decide, cfg, base_sha256."""

    def __init__(self, reader=READER, sha=SHA):
        self.cfg = {"backbone_name": reader, "max_len": 4096}
        self._sha = sha
        self.device = "cpu"
        self.calls = []

    def base_sha256(self):
        return self._sha

    def decide(self, state, questions, alpha="0.1", views=1):
        self.calls.append(sorted(questions))
        out = {"answers": {}, "n_tokens": 5}
        for qid, q in questions.items():
            labels = vegaml.label_ids(q)
            probs = {lab: 1.0 / len(labels) for lab in labels}
            ans = {"probs": probs, "confidence": 1.0 / len(labels), "prediction_set": list(labels),
                   "abstain": False, "unbound": False}
            if q["type"] == "boolean":
                ans["boolean"] = probs["true"]
            elif q["type"] == "score":
                ans["score"] = 0
            else:
                ans["choice"] = labels[0]
            out["answers"][qid] = ans
        return out


X = np.random.default_rng(7).normal(size=6144).astype(np.float32)


def _agent(monkeypatch, reader=READER, sha=SHA, fitted=True, x=X):
    engine = FakeEngine(reader, sha)
    v = vegaml.Vega(engine, mode="auto")
    monkeypatch.setattr(vegaml.Vega, "features", lambda self, state, q: x)
    a = object.__new__(lv.VegaAgent)
    a.vega, a.model_id, a.alpha, a.risk = v, "fake", "0.1", "0.1"
    a.calibration, a._novelty, a.fit_report = None, None, {}
    a.fitted, a._fitted_ok = fitted, None
    a._lock = threading.RLock()
    a.hooks, a.hooks_raise, a.hooks_timeout, a._hooks_lock = [], True, None, None
    a.max_len, a.device = 4096, "cpu"
    return a, engine


# ----------------------------------------------------------------------------- the catalogue
def test_every_shipped_policy_has_its_sheet_heads_and_numbers():
    for name in NAMES:
        p = IDX["policies"][name]
        qs = lf.questions(name)
        assert qs and set(p["heads"]) <= set(qs), name
        for qid, q in qs.items():
            assert q["type"] in ("noul", "choice", "score"), "laya spelling, ready for predict"
        d = lf.describe(name)
        assert d["reader"] == READER and d["measured"], "every head ships with what it scored"
        v = d["versus_encoder"]
        assert v["answers"] > 0 and 0 <= v["encoder_correct"] <= v["answers"] >= v["vega_correct"] >= 0
        assert isinstance(d["router_sends_to_vega"], bool)
        z = lf._arrays(name)
        for qid, h in p["heads"].items():
            A, a0 = z["%s::A" % qid], z["%s::a0" % qid]
            assert A.shape == (6144, len(h["labels"])) and a0.shape == (len(h["labels"]),)
            assert h["calibration"] and h["calibration"]["labels"], "%s.%s is calibrated" % (name, qid)


def test_questions_returns_a_copy():
    name = NAMES[0]
    qs = lf.questions(name)
    qid = next(iter(qs))
    qs[qid]["instructions"] = "changed"
    assert lf.questions(name)[qid]["instructions"] != "changed"


def test_unknown_policy_names_what_ships():
    with pytest.raises(KeyError, match="no fitted policy named 'nope'"):
        lf.questions("nope")


# ----------------------------------------------------------------------------- matching
def test_match_is_by_content_not_by_id_case_spacing_or_option_order():
    name, qid = _a_policy_with("choice")
    q = lf.questions(name)[qid]
    renamed = copy.deepcopy(q)
    renamed["instructions"] = "  " + q["instructions"].upper().replace(" ", "   ") + " "
    renamed["criteria"] = dict(reversed(list(q["criteria"].items())))
    hits = lf.match({"my_own_id": renamed})
    assert hits == {"my_own_id": {"policy": name, "question": qid}}


def test_one_changed_word_or_option_is_not_matched():
    name, qid = _a_policy_with("choice")
    q = lf.questions(name)[qid]
    worded = copy.deepcopy(q)
    worded["instructions"] = q["instructions"] + " Answer carefully."
    fewer = copy.deepcopy(q)
    fewer["criteria"].pop(next(iter(fewer["criteria"])))
    described = copy.deepcopy(q)
    k = next(iter(described["criteria"]))
    described["criteria"][k] = "something else entirely"
    assert lf.match({"a": worded, "b": fewer, "c": described}) == {}


def test_a_yes_no_question_matches_in_either_spelling_and_with_default_labels():
    name, qid = _a_policy_with("boolean")
    q = lf.questions(name)[qid]                       # laya spelling: noul
    vq = lv._to_vega_questions({qid: q})[qid]         # vegaml spelling: boolean
    labelled = dict(q, labels={"false": "no", "true": "yes"})
    for form in (q, vq, labelled):
        assert lf.match({"x": form}) == {"x": {"policy": name, "question": qid}}
    flipped = dict(q, labels={"false": "attack", "true": "safe"})
    assert lf.match({"x": flipped}) == {}, "named sides that differ are a different question"


# ----------------------------------------------------------------------------- the fold
def test_a_built_head_is_the_folded_matrix_in_the_callers_option_order():
    name, qid = _a_policy_with("choice")
    q = lf.questions(name)[qid]
    order = list(reversed(list(q["criteria"])))
    fq = lf.FittedQuestion(name, qid, order)
    head = fq.head()
    z = lf._arrays(name)
    logits = X @ z["%s::A" % qid] + z["%s::a0" % qid]
    p = np.exp(logits - logits.max())
    p /= p.sum()
    want = dict(zip(IDX["policies"][name]["heads"][qid]["labels"], p))
    got = head.predict(X)
    assert list(got) == order
    for lab in order:
        assert got[lab] == pytest.approx(want[lab], abs=1e-6)


# ----------------------------------------------------------------------------- the agent
def test_a_shipped_question_is_answered_by_its_head_and_calibrated(monkeypatch):
    name = NAMES[0]
    a, engine = _agent(monkeypatch)
    out = a.predict("refund order 99120 in full to the original card", lf.questions(name))
    for qid, ans in out["answers"].items():
        if qid not in IDX["policies"][name]["heads"]:
            continue
        assert ans["readout"] == "ttt"
        assert ans["fitted"] == {"policy": name, "question": qid}
        assert ans["calibrated"] is True
        assert ans["route"] in ("auto", "review") and ans["route_reason"]
    asked = [q for call in engine.calls for q in call]
    assert not set(asked) & set(IDX["policies"][name]["heads"]), "the engine was not asked them"
    assert not a.vega.heads, "the shipped heads are installed for the call only"


def test_other_questions_in_the_same_call_stay_on_the_engine(monkeypatch):
    name, qid = _a_policy_with("choice")
    a, engine = _agent(monkeypatch)
    mine = {"dept": {"type": "choice", "instructions": "Which department?",
                     "criteria": {"billing": "money", "technical": "bugs"}}}
    out = a.predict("we were billed twice", dict(mine, renamed=lf.questions(name)[qid]))
    assert out["answers"]["renamed"]["readout"] == "ttt"
    assert out["answers"]["renamed"]["fitted"]["policy"] == name
    assert out["answers"]["dept"]["readout"] == "engine" and "fitted" not in out["answers"]["dept"]
    assert engine.calls == [["dept"]]


def test_routing_off_another_reader_or_the_engine_mode_answer_zero_shot(monkeypatch):
    name = NAMES[0]
    sheet = lf.questions(name)
    for kw, call in (({"fitted": False}, {}), ({"reader": "Qwen3.5-4B"}, {}),
                     ({"sha": "0" * 64}, {}), ({}, {"mode": "engine"})):
        a, engine = _agent(monkeypatch, **kw)
        out = a.predict("hello", sheet, **call)
        assert all(ans["readout"] == "engine" for ans in out["answers"].values()), (kw, call)
        assert all("fitted" not in ans for ans in out["answers"].values())
        assert a.fitted_routes(sheet) == {} or call, (kw, call)


def test_a_head_you_fitted_yourself_keeps_the_question(monkeypatch):
    name, qid = _a_policy_with("choice")
    a, engine = _agent(monkeypatch)
    q = lf.questions(name)[qid]
    labels = list(q["criteria"])
    mine = vegaml.TTTHead(labels)
    mine.predict = lambda x, allowed=None: {lab: (1.0 if i == 0 else 0.0) for i, lab in enumerate(labels)}
    mine.ready, mine.engine_accuracy = True, 0.0
    a.vega.heads[qid] = (mine, 0.99)
    out = a.predict("text", {qid: q})
    assert "fitted" not in out["answers"][qid]
    assert out["answers"][qid]["probabilities"][labels[0]] == pytest.approx(1.0)
    assert a.vega.heads[qid][0] is mine, "the caller's head is left in place"


def test_fitted_routes_says_what_predict_would_do(monkeypatch):
    name = NAMES[0]
    a, _ = _agent(monkeypatch)
    sheet = lf.questions(name)
    routes = a.fitted_routes(dict(sheet, other={"type": "noul", "instructions": "Is it raining?"}))
    assert set(routes) == set(IDX["policies"][name]["heads"])
    assert all(r["policy"] == name for r in routes.values())


def test_inflight_shipped_head_is_invisible_to_routing_and_export(monkeypatch, tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    a, _ = _agent(monkeypatch)
    a.target_precision = 0.95
    router = laya.Router(vega=a, vega_default=False)
    sheet = {"q": lf.questions("tool-calling")["tool"]}
    entered, resume = threading.Event(), threading.Event()

    def features(self, state, question):
        entered.set()
        assert resume.wait(10)
        return X

    monkeypatch.setattr(vegaml.Vega, "features", features)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(a.predict, "refund order 99120", sheet)
        try:
            assert entered.wait(10)
            # Another request reuses the id for an unrelated question.
            route = router.route("Where is my refund?", PLAIN, lang="en")
            routes = a.fitted_routes(sheet)
            saved = a.save_calibration(str(tmp_path))
        finally:
            resume.set()
        answer = pending.result()["answers"]["q"]
    assert answer["fitted"]["policy"] == "tool-calling"
    assert route.model == "english"
    assert routes == lf.match(sheet)
    assert saved["heads"] == []


def test_building_a_second_shipped_head_can_fail_without_leaving_the_first(monkeypatch):
    a, _ = _agent(monkeypatch)
    q = lf.questions("tool-calling")["tool"]
    build = lf.FittedQuestion.head
    calls = []

    def fail_second(fq):
        calls.append(fq)
        if len(calls) == 2:
            raise RuntimeError("second head failed")
        return build(fq)

    monkeypatch.setattr(lf.FittedQuestion, "head", fail_second)
    with pytest.raises(RuntimeError, match="second head failed"):
        a.predict("refund order 99120", {"first": q, "second": q})
    assert not a.vega.heads
    assert a.predict("retry", {"first": q})["answers"]["first"]["fitted"]["policy"] == "tool-calling"


# ----------------------------------------------------------------------------- the routers
SENT = ("ai-ops-triage", "model-routing", "tool-calling")   # vega with heads beat the encoder by 10+ points
PLAIN = {"q": {"type": "noul", "instructions": "Is this about money?"}}


def test_the_router_flag_is_the_ten_point_rule():
    for name in NAMES:
        v = lf.describe(name)["versus_encoder"]
        assert lf.sends_to_vega(name) == (v["vega_correct"] - v["encoder_correct"] >= 0.10 * v["answers"]), name
    assert tuple(n for n in NAMES if lf.sends_to_vega(n)) == SENT


def test_router_match_is_the_part_of_match_whose_workflow_goes_to_vega():
    for name in NAMES:
        qs = lf.questions(name)
        hit = lf.router_match(qs)
        assert set(hit) <= set(lf.match(qs))
        assert bool(hit) == (name in SENT), name
    mixed = dict(lf.questions("email-triage"), **{"tool": lf.questions("tool-calling")["tool"]})
    assert set(lf.router_match(mixed)) == {"tool"}


def _router(monkeypatch, **kw):
    monkeypatch.delenv("LAYA_VEGA_DEFAULT", raising=False)
    r = laya.Router(**kw)
    if not r.vega_enabled:
        pytest.skip("no vega lane without vegaml")
    return r


def test_the_router_reads_text_with_the_encoders_and_three_workflows_with_vega(monkeypatch):
    r = _router(monkeypatch)
    assert r.route("Where is my refund?", PLAIN).model in ("english", "multilingual")
    for name in NAMES:
        d = r.route("Where is my refund?", lf.questions(name))
        if name in SENT:
            assert d.model == "vega" and "fitted heads" in d.reason, name
        else:
            assert d.model in ("english", "multilingual"), name
    # one question of a sent workflow is enough to send the call
    mixed = dict(lf.questions("email-triage"), **{"tool": lf.questions("tool-calling")["tool"]})
    assert r.route("Where is my refund?", mixed).model == "vega"
    assert r.route("hello", lf.questions("tool-calling"), model="english").model == "english", \
        "a named encoder still answers"


def test_vega_default_false_keeps_the_three_workflows_on_the_encoders_and_true_sends_all(monkeypatch):
    off = _router(monkeypatch, vega_default=False)
    assert off.route("Where is my refund?", lf.questions("tool-calling")).model in ("english", "multilingual")
    on = _router(monkeypatch, vega_default=True)
    assert on.route("Where is my refund?", PLAIN).model == "vega"
    assert on.route("Where is my refund?", lf.questions("email-triage")).model == "vega"


def test_another_reader_or_an_attached_agent_answers_for_itself(monkeypatch):
    # the shipped heads were fitted on the default reader, so a lane on another one routes nothing
    r = _router(monkeypatch, vega="4b")
    assert r.route("Where is my refund?", lf.questions("tool-calling")).model in ("english", "multilingual")

    class Attached:
        model_id = "attached"

        def __init__(self, routes):
            self.vega = type("E", (), {"heads": {}})()
            self._routes = routes

        def predict(self, *a, **k):
            raise AssertionError("not reached")

        def fitted_routes(self, questions):
            return {q: hit for q, hit in self._routes.items() if q in questions}

    sent = Attached({"tool": {"policy": "tool-calling", "question": "tool"}})
    kept = Attached({"bucket": {"policy": "email-triage", "question": "bucket"}})
    assert laya.Router(vega=sent).route("x", {"tool": {}}).model == "vega"
    assert laya.Router(vega=kept).route("x", {"bucket": {}}).model in ("english", "multilingual")


def test_the_router_batch_sends_a_request_where_it_would_go_alone(monkeypatch):
    r = _router(monkeypatch)
    tc, et = lf.questions("tool-calling"), lf.questions("email-triage")
    state = "Please refund the duplicate charge on invoice 4411 today."
    reqs = [{"state": state, "questions": tc},
            {"state": state, "questions": PLAIN},
            {"state": state, "questions": et},
            {"state": state, "questions": tc, "model": "english"}]
    batched = [d["model"] for d in r.route_batch(reqs)]
    alone = [r.route(q["state"], q["questions"], model=q.get("model")).model for q in reqs]
    assert batched == alone, "a request goes to the same place batched as alone"
    assert batched[0] == "vega" and "vega" not in batched[1:] and batched[3] == "english"
    off = _router(monkeypatch, vega_default=False)
    assert "vega" not in [d["model"] for d in off.route_batch(reqs)]
    on = _router(monkeypatch, vega_default=True)
    assert [d["model"] for d in on.route_batch(reqs)] == ["vega", "vega", "vega", "english"]


def test_the_two_lane_router_prefers_vega_for_the_three_workflows():
    class Fast:
        def predict(self, *a, **k):
            raise AssertionError("not reached")

    router = lv.Router(fast=Fast())
    model, why = router.choose("refund order 99120", lf.questions("tool-calling"))
    assert model == "vega" and "fitted heads" in why
    model, _ = router.choose("refund order 99120", lf.questions("email-triage"))
    assert model == "fast", "a workflow where the encoder did as well stays on the fast model"
    model, _ = router.choose("refund order 99120", {"q": {"type": "noul", "instructions": "Is it urgent?"}})
    assert model == "fast"
