"""`laya.Agent(vegaml=True)`: vega's engine behind laya's surface (laya/vega.py).

Two layers, so the suite is useful on every machine that runs it:

* **Weight-free**, always on: the question translation, the gold-label mapping, the answer
  fold (the "False"/"True" key folding that once scored every yes/no task at 0.000), the
  calibration padding, the automatic route policy, the Router's switching rule, and the
  dispatch in `Agent.__new__` / `laya.load`, including the error a 3.9 interpreter gets.
  These run without vegaml, torch weights, or the network.
* **Model-backed**, only when `LAYA_VEGA_TESTS=1` and vegaml is importable: the real 0.8B
  universal reader answering text, the fitted path end to end (fit, calibrate, save, reload,
  identical answers and routes), and the band taking over the route. `LAYA_VEGA_MEDIA_TESTS=1`
  adds the image path, which pulls the vision tower.

Run: python -m pytest tests/test_vega.py -q
"""
import os
import sys
import tempfile
import threading

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import laya  # noqa: E402
from laya import OptionStabilityHook, vega as lv  # noqa: E402

VEGA = lv.is_available()
MODEL_TESTS = VEGA and os.environ.get("LAYA_VEGA_TESTS") == "1"
MEDIA_TESTS = MODEL_TESTS and os.environ.get("LAYA_VEGA_MEDIA_TESTS") == "1"

Q = {
    "dept": {"type": "choice", "instructions": "Which department should handle this?",
             "criteria": {"billing": "invoices, payments, refunds", "technical": "bugs, outages",
                          "other": "everything else"}},
    "urgency": {"type": "score", "instructions": "How urgent is this?",
                "criteria": ["not urgent", "soon", "blocking"]},
    "churn": {"type": "noul", "instructions": "Does the user threaten to cancel or leave?",
              "labels": {"false": "stays", "true": "threatens to leave"}},
}
STATE = "We were billed twice for March. Refund the duplicate today or we cancel our plan."


# ----------------------------------------------------------------------------- translation
def test_questions_translate_into_vegaml_vocabulary():
    vq = lv._to_vega_questions(Q)
    assert vq["churn"]["type"] == "boolean"
    assert vq["churn"]["criteria"] == {"false": "stays", "true": "threatens to leave"}
    assert vq["urgency"] == {"instructions": Q["urgency"]["instructions"], "type": "score",
                             "criteria": ["not urgent", "soon", "blocking"]}
    assert vq["dept"]["type"] == "choice" and vq["dept"]["criteria"] == Q["dept"]["criteria"]


def test_list_form_choice_and_unknown_type():
    vq = lv._to_vega_questions({"k": {"type": "choice", "instructions": "x", "criteria": ["a", "b"]}})
    assert vq["k"]["criteria"] == {"a": None, "b": None}
    with pytest.raises(ValueError):
        lv._to_vega_questions({"k": {"type": "ranking", "instructions": "x"}})


def test_a_malformed_question_is_refused_by_layas_own_check():
    # the translation reads `q["type"]` and `q["instructions"]` directly: a missing key used to
    # surface as a bare `KeyError: 'type'` and a non-dict as `TypeError: string indices must be
    # integers`, naming neither the question nor what to fix, on fit as well as predict.
    # vega's own unknown-type message already names the question; the check changes only the wording
    with pytest.raises(ValueError):
        lv._to_vega_questions({"dept": {"type": "ranking", "instructions": "x"}})
    with pytest.raises(ValueError, match=r"question 'dept': definition must be a dict"):
        lv._to_vega_questions({"dept": "the billing team"})
    with pytest.raises(ValueError, match="question 'dept': no 'instructions'"):
        lv._to_vega_questions({"dept": {"type": "choice", "criteria": Q["dept"]["criteria"]}})
    with pytest.raises(ValueError, match="question 'urgency': a score question takes 'criteria'"):
        lv._to_vega_questions({"urgency": {"type": "score", "instructions": "x"}})
    with pytest.raises(ValueError, match=r"question 'dept': a choice question takes 'criteria'"):
        lv._to_vega_questions({"dept": {"type": "choice", "instructions": "x"}})


def test_the_question_check_keeps_every_shape_the_translation_supports():
    vq = lv._to_vega_questions(Q)
    assert vq["churn"]["criteria"] == {"false": "stays", "true": "threatens to leave"}, "noul labels"
    assert vq["urgency"]["criteria"] == ["not urgent", "soon", "blocking"], "score levels"
    assert vq["dept"]["type"] == "choice" and vq["dept"]["criteria"] == Q["dept"]["criteria"]
    bare = {"type": "noul", "instructions": "x"}
    assert lv._to_vega_questions({"k": bare})["k"] == {"instructions": "x", "type": "boolean"}
    ints = {"type": "choice", "instructions": "x", "criteria": [1, 2]}
    assert lv._to_vega_questions({"k": ints})["k"]["criteria"] == {"1": None, "2": None}, \
        "laya allows number labels; vega stringifies them into answer keys"


def test_labels_for_each_type():
    assert lv._labels_for(Q["churn"]) == ["false", "true"]
    assert lv._labels_for(Q["urgency"]) == ["0", "1", "2"]
    assert lv._labels_for(Q["dept"]) == ["billing", "technical", "other"]


def test_gold_label_accepts_every_laya_answer_shape():
    assert lv._gold_label(Q["churn"], True) == "true"
    assert lv._gold_label(Q["churn"], {"label": "yes"}) == "true"
    assert lv._gold_label(Q["churn"], {"noul": 0.2}) == "false"
    assert lv._gold_label(Q["urgency"], 2) == "2"
    assert lv._gold_label(Q["urgency"], "blocking") == "2"
    assert lv._gold_label(Q["dept"], {"probabilities": {"billing": 0.1, "technical": 0.9}}) == "technical"
    assert lv._gold_label(Q["dept"], {"label": "other"}) == "other"


def test_gold_label_reads_a_yes_no_number_the_way_the_fine_tune_does():
    # `str(1.0)` is "1.0", which is not one of the true-words, so a float yes/no used to train the
    # head on the false side of its own label. `target_from_expected` takes 1 and 1.0 as true.
    assert lv._gold_label(Q["churn"], 1.0) == "true"
    assert lv._gold_label(Q["churn"], 0.0) == "false"
    assert lv._gold_label(Q["churn"], "YES") == "true"
    assert lv._gold_label(Q["churn"], {"label": 1}) == "true"
    for unreadable in ("maybe", "", None, 0.5, 2, "11", {"probabilities": {}}):
        with pytest.raises(ValueError, match="noul gold"):
            lv._gold_label(Q["churn"], unreadable)


def test_gold_label_refuses_a_score_level_the_question_does_not_have():
    assert lv._gold_label(Q["urgency"], "2") == "2"
    assert lv._gold_label(Q["urgency"], 2.0) == "2"
    for outside in (9, "9", -1):
        with pytest.raises(ValueError, match=r"level index in \[0, 2\]"):
            lv._gold_label(Q["urgency"], outside)
    with pytest.raises(ValueError, match="one whole level"):
        lv._gold_label(Q["urgency"], 1.5)           # used to truncate to level 1
    with pytest.raises(ValueError, match="one of \\['not urgent', 'soon', 'blocking'\\]"):
        lv._gold_label(Q["urgency"], "urgent")      # used to raise list.index(x): x not in list
    with pytest.raises(ValueError, match="not True"):
        lv._gold_label(Q["urgency"], True)          # used to read as level 1


def test_gold_label_refuses_a_choice_label_the_question_never_offered():
    assert lv._gold_label(Q["dept"], "other") == "other"
    assert lv._gold_label(Q["dept"], {"probabilities": {"billing": 1.0}}) == "billing"
    for unknown in ("nope", "Billing", None, True, 1):
        with pytest.raises(ValueError, match="choice gold"):
            lv._gold_label(Q["dept"], unknown)


# ----------------------------------------------------------------------------- the fold
def _engine_answer(**kw):
    base = {"confidence": 0.9, "prediction_set": None, "abstain": False, "unbound": False,
            "readout": "engine"}
    base.update(kw)
    return base


def test_fold_lowercases_the_engines_boolean_keys():
    # the engine keys a boolean's probabilities "False"/"True"; laya spells them lower case
    a = lv._fold(_engine_answer(probs={"False": 0.94, "True": 0.06}, boolean=0.06,
                                prediction_set=[False]), Q["churn"])
    assert set(a["probabilities"]) == {"false", "true"}
    assert a["noul"] == pytest.approx(0.06)
    assert a["prediction_set"] == ["false"]
    assert a["answer_confidence"] == pytest.approx(0.9)
    assert a["type"] == "noul"


def test_fold_score_is_the_expected_level_like_the_encoders():
    # README.md and docs/questions-and-answers.md document score as the expected ordinal level
    # on every lane; the vega lane returned the argmax int under score and kept the expectation
    # in expected_score, so a rule like score >= 1.5 routed differently for the same
    # distribution depending on which lane answered it.
    s = lv._fold(_engine_answer(probs={"0": 0.2, "1": 0.5, "2": 0.3}, score=1,
                                expected_score=1.1), Q["urgency"])
    assert s["score"] == 1.1
    assert s["level"] == 1
    # Without expected_score, derive the expectation from the probabilities the way the encoder
    # lanes do (float((np.arange(k) * p).sum())).
    s2 = lv._fold(_engine_answer(probs={"0": 0.2, "1": 0.5, "2": 0.3}, score=1), Q["urgency"])
    assert s2["score"] == 1.1
    assert s2["level"] == 1


def test_fold_choice_and_score_carry_laya_fields():
    c = lv._fold(_engine_answer(probs={"billing": 0.7, "technical": 0.2, "other": 0.1},
                                choice="billing", prediction_set=["billing"]), Q["dept"])
    assert c["choice"] == "billing" and c["prediction_set"] == ["billing"]
    s = lv._fold(_engine_answer(probs={"0": 0.1, "1": 0.8, "2": 0.1}, score=1,
                                expected_score=1.0), Q["urgency"])
    assert s["score"] == 1.0 and s["level"] == 1
    assert s["legend"] == {"0": "not urgent", "1": "soon", "2": "blocking"}
    assert s["expected_score"] == 1.0


def test_fold_returns_a_choice_label_as_the_caller_wrote_it():
    # `_to_vega_questions` hands vega a string-keyed criteria map, and the engine answers in that
    # vocabulary. laya documents that a label comes back exactly as written
    # (docs/questions-and-answers.md), so an int label must not return as "1": its probability
    # key would name a label the question never offered, and predict_tournament feeds the winner
    # back into the criteria map, where the string form raised KeyError on the next round.
    ints = {"type": "choice", "instructions": "x", "criteria": {1: "one", 2: "two"}}
    a = lv._fold(_engine_answer(probs={"1": 0.7, "2": 0.3}, choice="1",
                                prediction_set=["1", "2"]), ints)
    assert a["choice"] == 1
    assert a["probabilities"] == {1: 0.7, 2: 0.3}
    assert a["prediction_set"] == [1, 2]
    # the fallback for an answer that named no choice picks the caller's label too
    assert lv._fold(_engine_answer(probs={"1": 0.2, "2": 0.8}), ints)["choice"] == 2

    # a label the question does not offer is left as the engine spelled it
    assert lv._fold(_engine_answer(probs={"other": 1.0}, choice="other"), ints)["choice"] == "other"

    # a string label that spells a number stays the caller's string, not the number
    spelled = {"type": "choice", "instructions": "x", "criteria": {"1": None, "2": None}}
    assert lv._fold(_engine_answer(probs={"1": 0.8, "2": 0.2}, choice="1"), spelled)["choice"] == "1"

    # booleans and floats, the other scalar labels laya allows
    flags = {"type": "choice", "instructions": "x", "criteria": {True: None, False: None}}
    assert lv._fold(_engine_answer(probs={"True": 0.8, "False": 0.2}, choice="True"),
                    flags)["choice"] is True
    levels = {"type": "choice", "instructions": "x", "criteria": {1.5: None, 2.5: None}}
    assert lv._fold(_engine_answer(probs={"1.5": 0.4, "2.5": 0.6}, choice="2.5"),
                    levels)["choice"] == 2.5


def test_tournament_elimination_keeps_a_non_string_label():
    # The elimination round feeds the engine's winner back into the criteria map. Before the fold
    # translated the engine's string-keyed vocabulary back to the caller's labels, an int label
    # came back as "1" and the next round raised KeyError: '1'.
    from laya.shortlist import predict_tournament

    class Engine:
        def predict(self, state, questions, **kw):
            answers = {}
            for qid, q in questions.items():
                labels = list(q["criteria"])
                answers[qid] = lv._fold(
                    _engine_answer(probs={str(k): 1.0 / len(labels) for k in labels},
                                   choice=str(labels[0])),
                    q)
            return {"answers": answers}

    q = {"pick": {"type": "choice", "instructions": "Pick one",
                  "criteria": {i: "option %d" % i for i in range(1, 6)}}}
    out = predict_tournament(Engine(), "state", q, group_size=2)
    assert out["tournament"]["pick"]["labels"] == [1, 2]
    assert out["tournament"]["pick"]["rounds"] == 2


def test_fold_confidence_is_entropy_and_answer_confidence_is_max_p():
    a = lv._fold(_engine_answer(probs={"a": 0.5, "b": 0.5}, choice="a"),
                 {"type": "choice", "instructions": "x", "criteria": {"a": None, "b": None}})
    assert a["confidence"] == pytest.approx(0.0, abs=1e-6)        # an even split has no information
    assert a["answer_confidence"] == pytest.approx(0.9)            # what the engine reported


def test_fold_refuses_an_answer_number_that_is_not_a_finite_number():
    # `float()` reads True as 1.0 and lets nan/inf through, and every comparison against a NaN
    # answers False: the answer used to clear a min_confidence gate of 0.9 and leave as route
    # "auto", which is the one field this module tells callers to gate on.
    for unreadable in (float("nan"), float("inf"), float("-inf"), True, "high", None, 10 ** 400):
        with pytest.raises(ValueError, match="the probability of 'billing'"):
            lv._fold(_engine_answer(probs={"billing": unreadable, "technical": 0.0}), Q["dept"])
    for unreadable in (float("nan"), float("inf"), True, "high"):
        with pytest.raises(ValueError, match="the engine's confidence"):
            lv._fold(_engine_answer(probs={"billing": 0.5, "technical": 0.5}, confidence=unreadable),
                     Q["dept"])
    # a numeric string is a number here, as `float()` has always read it on every laya path
    readable = lv._fold(_engine_answer(probs={"billing": 0.5, "technical": 0.5}, confidence="0.9"),
                        Q["dept"])
    assert readable["answer_confidence"] == pytest.approx(0.9)
    with pytest.raises(ValueError, match="the engine's score"):
        lv._fold(_engine_answer(probs={"0": 0.5, "1": 0.5}, score=float("nan")), Q["urgency"])
    with pytest.raises(ValueError, match="the engine's expected score"):
        lv._fold(_engine_answer(probs={"0": 0.5, "1": 0.5}, expected_score=float("nan")), Q["urgency"])
    # the engine answers in numpy float32, which is a real number and must keep working
    import numpy as np

    ok = lv._fold(_engine_answer(probs={"billing": np.float32(0.7), "technical": np.float32(0.3),
                                        "other": np.float32(0.0)}, choice="billing"), Q["dept"])
    assert ok["probabilities"] == {"billing": 0.7, "technical": 0.3, "other": 0.0}
    assert ok["confidence"] == pytest.approx(0.444, abs=1e-4)
    assert lv._entropy_confidence({"a": 1.0, "b": 0.0}) == 1.0


# ----------------------------------------------------------------------------- padding
class _FakeCalibration:
    def __init__(self, labels):
        self.questions = {"q": {"labels": labels, "temperature": 1.0, "qhat": 0.4}}


def test_padding_fills_fitted_options_the_answer_never_mentioned():
    cal = _FakeCalibration(list("ABCDEFGHI"))
    narrow = {"answers": {"q": {"probs": {"A": 0.7, "B": 0.2, "C": 0.1}}}}
    out = lv._pad_for_calibration(narrow, cal)
    assert set(out["answers"]["q"]["probs"]) == set("ABCDEFGHI")
    assert out["answers"]["q"]["probs"]["G"] == 0.0
    assert out["answers"]["q"]["probs"]["A"] == 0.7
    assert narrow["answers"]["q"]["probs"].keys() == {"A", "B", "C"}       # input untouched
    wide = {"answers": {"q": {"probs": {k: 1 / 9 for k in "ABCDEFGHI"}}}}
    assert lv._pad_for_calibration(wide, cal)["answers"]["q"] is wide["answers"]["q"]


# ----------------------------------------------------------------------------- the route
def _bare_agent():
    """A VegaAgent with no engine, enough to exercise `_route`."""
    a = object.__new__(lv.VegaAgent)
    a.alpha, a.risk = "0.1", "0.1"
    return a


def test_route_is_auto_only_when_everything_agrees():
    a = _bare_agent()
    folded = {"abstain": False, "unbound": False, "prediction_set": ["x"], "answer_confidence": 0.8}
    r = a._route({}, folded, None)
    assert r["route"] == "auto" and "singleton" in r["route_reason"]


@pytest.mark.parametrize("field, value, word", [
    ("abstain", True, "abstains"),
    ("prediction_set", ["x", "y"], "holds 2 options"),
])
def test_route_reviews_on_each_engine_signal(field, value, word):
    a = _bare_agent()
    folded = {"abstain": False, "unbound": False, "prediction_set": ["x"], "answer_confidence": 0.8}
    folded[field] = value
    r = a._route({}, folded, None)
    assert r["route"] == "review" and word in r["route_reason"]


def test_unbound_is_reported_but_does_not_route():
    """It fired on 71% of in-domain banking77 rows with the published threshold."""
    a = _bare_agent()
    folded = {"abstain": False, "unbound": True, "prediction_set": ["x"], "answer_confidence": 0.8}
    assert a._route({}, folded, None)["route"] == "auto"


def test_route_prefers_a_fitted_band_and_reviews_unvouched_heads():
    a = _bare_agent()
    banded = a._route({"route": "review", "route_reason": "below the line"},
                      {"abstain": False, "unbound": False, "prediction_set": ["x"]}, None)
    assert banded["route"] == "review" and banded["route_reason"].startswith("band:")
    # a head answer carries no abstain and no set; with no band nothing can vouch for it
    head = a._route({}, {"abstain": None, "unbound": None, "prediction_set": None,
                         "answer_confidence": 0.99}, None)
    assert head["route"] == "review" and "no fitted band" in head["route_reason"]


def test_min_confidence_is_applied_on_top_only_when_given():
    a = _bare_agent()
    folded = {"abstain": False, "unbound": False, "prediction_set": ["x"], "answer_confidence": 0.8}
    assert a._route({}, folded, 0.7)["route"] == "auto"
    r = a._route({}, folded, 0.9)
    assert r["route"] == "review" and "min_confidence" in r["route_reason"]


@pytest.mark.parametrize("bad", [True, False, float("nan"), float("inf"), -0.1, 1.1, "0.9",
                                 10 ** 400, {"noul:2": True}, {"bogus": 0.9}])
def test_predict_refuses_an_invalid_min_confidence_before_inference(monkeypatch, bad):
    answer = {"answers": {}, "usage": {"input_tokens": 0, "output_tokens": 0}}
    calls = []
    a = _hook_agent(monkeypatch, answer, calls)
    with pytest.raises(ValueError, match="min_confidence"):
        a.predict("s", {"flag": {"type": "noul", "instructions": "?"}}, min_confidence=bad)
    assert calls == []


def test_predict_honours_a_per_bucket_min_confidence_map():
    a = _bare_agent()
    a.model_id, a.hooks, a.hooks_raise, a.hooks_timeout, a._hooks_lock = "vega-test", [], True, None, None
    a.fitted, a.calibration, a._novelty = False, None, None
    a._lock = threading.RLock()
    a.vega = type("V", (), {
        "mode": "auto",
        "heads": {},
        "decide": lambda self, state, vq, **kw: {
            "mode": "auto",
            "n_tokens": 4,
            "answers": {
                qid: {"probs": {"false": 0.2, "true": 0.8}, "confidence": 0.8,
                      "prediction_set": ["true"], "abstain": False, "unbound": False,
                      "choice": "true", "boolean": 0.8}
                for qid in vq
            },
        },
    })()
    q = {"flag": {"type": "noul", "instructions": "Is it urgent?"}}
    assert a.predict("s", q, min_confidence={"noul:2": 0.7})["answers"]["flag"]["route"] == "auto"
    gated = a.predict("s", q, min_confidence={"noul:2": 0.9, "default": 0.1})["answers"]["flag"]
    assert gated["route"] == "review" and "min_confidence 0.900 not met" in gated["route_reason"]
    assert a.predict("s", q, min_confidence=0.7)["answers"]["flag"]["route"] == "auto"
    assert a.predict("s", q, min_confidence=0.9)["answers"]["flag"]["route"] == "review"


# ----------------------------------------------------------------------------- switching
class _StubAgent:
    def __init__(self, name):
        self.name = name
        self.vega = type("V", (), {"heads": {}})()

    def predict(self, state=None, questions=None, **kw):
        return {"answers": {q: {"choice": self.name} for q in (questions or {})}}


def test_router_rule_in_order():
    fast, slow = _StubAgent("fast"), _StubAgent("vega")
    r = lv.Router(fast=fast, vega=slow, fast_context_tokens=8)
    q = {"dept": Q["dept"]}
    assert r.choose("I was charged twice", q)[0] == "fast"
    assert r.choose("I was charged twice", q, image=object())[0] == "vega"
    assert r.choose("x " * 100, q)[0] == "vega"                        # longer than 8 tokens
    assert r.choose("मुझे दो बार चार्ज किया गया", q)[0] == "vega"      # non-Latin script
    assert r.choose("I was charged twice", q, lang="de")[0] == "vega"
    slow.vega.heads["dept"] = (None, 0.9)
    assert r.choose("I was charged twice", q)[0] == "vega"             # a fitted head wins
    out = r.predict("I was charged twice", q, model="fast")
    assert out["routing"] == {"model": "fast", "reason": "explicit model=fast"}
    assert out["answers"]["dept"]["choice"] == "fast"
    with pytest.raises(ValueError):
        r.predict(questions=q, image=object(), model="fast")


def test_router_reads_the_language_of_a_structured_state_from_its_values():
    # Joined into one JSON string, the English keys and notes outvote the customer's message.
    r = lv.Router(fast=_StubAgent("fast"), vega=_StubAgent("vega"))
    q = {"dept": Q["dept"]}
    note = ("The customer was contacted by our team twice this week and is still waiting for the refund to be "
            "processed. The last agent said that it would be handled by billing before the end of the month.")
    for message in ("Quero cancelar a minha conta", "Ich wurde zweimal belastet und möchte mein Geld zurück",
                    "결제가 두 번 됐어요. 환불해 주세요", "मुझे दो बार चार्ज किया गया"):
        for state in ({"message": message, "note": note},
                      [{"role": "agent", "content": note}, {"role": "user", "content": message}]):
            assert r.choose(state, q)[0] == "vega", state
    assert r.choose({"message": "I was charged twice", "note": note}, q)[0] == "fast"
    # The per-value read stops at a fixed depth; the JSON text still shows a deeper message.
    assert r.choose([[[[[[["Quero cancelar a minha conta"]]]]]]], q)[0] == "vega"


def test_router_without_a_fast_model_always_picks_vega():
    r = lv.Router(fast=None, vega=_StubAgent("vega"))
    assert r.choose("hello", {"dept": Q["dept"]})[0] == "vega"


# ----------------------------------------------------------------------------- dispatch
def test_agent_new_does_not_divert_without_the_argument():
    for value in (None, False):
        obj = laya.Agent.__new__(laya.Agent, vegaml=value)
        assert type(obj) is laya.Agent


@pytest.mark.skipif(VEGA, reason="vegaml is installed here; the ImportError path needs it absent")
def test_without_vegaml_the_argument_fails_with_the_install_hint():
    with pytest.raises(ImportError, match=r"pip install -U laya"):
        laya.Agent(vegaml=True)
    with pytest.raises(ImportError, match=r"pip install -U laya"):
        laya.load(vegaml=True)


def test_vega_agent_is_exported_and_is_an_agent_subclass():
    assert laya.VegaAgent is lv.VegaAgent
    assert issubclass(lv.VegaAgent, laya.Agent)
    assert "VegaAgent" in laya.__all__


def _vegaml_that_must_not_load(monkeypatch):
    # A refusal has to come before vegaml is even imported (it must not need vegaml installed, let alone a
    # reader loaded), so the import fails here; getting past the refusal surfaces as the install hint.
    monkeypatch.setitem(sys.modules, "vegaml", None)


@pytest.mark.parametrize("option", [{"expected_sha256": {"model.safetensors": "0" * 64}}, {"fast": True}])
def test_vega_refuses_a_classic_only_option_instead_of_dropping_it(monkeypatch, option):
    # expected_sha256 dropped in silence would leave the caller believing a download was verified.
    _vegaml_that_must_not_load(monkeypatch)
    (name,) = option
    with pytest.raises(ValueError, match=name):
        laya.Agent(vegaml=True, **option)
    with pytest.raises(ValueError, match=name):
        laya.load(vegaml=True, **option)


@pytest.mark.parametrize("name", laya.agent._CLASSIC_ONLY)
def test_vega_refuses_each_classic_only_option_on_both_paths(monkeypatch, name):
    # Driven by _CLASSIC_ONLY, so a name added there is held to the refusal without touching this test.
    _vegaml_that_must_not_load(monkeypatch)
    for build in (laya.Agent, laya.load):
        with pytest.raises(ValueError, match=r"\(got %s\)" % name):
            build(vegaml=True, **{name: object()})


def test_vega_names_every_classic_only_option_it_refuses(monkeypatch):
    _vegaml_that_must_not_load(monkeypatch)
    for build in (laya.Agent, laya.load):
        with pytest.raises(ValueError) as err:
            build(vegaml=True, fast=True, expected_sha256={"model.safetensors": "0" * 64})
        assert "fast" in str(err.value) and "expected_sha256" in str(err.value)


def test_vega_takes_a_classic_option_left_at_its_default(monkeypatch):
    _vegaml_that_must_not_load(monkeypatch)
    defaults = {"fast": False, "expected_sha256": None, "compile_warmup": True, "compile_mode": "default"}
    for build in (laya.Agent, laya.load):
        with pytest.raises(ImportError, match=r"pip install -U laya"):
            build(vegaml=True, **defaults)


def test_without_the_argument_a_classic_only_option_still_picks_the_classic_encoder():
    from laya.agent import wants_vega

    assert not wants_vega((), {"expected_sha256": {"model.safetensors": "0" * 64}})


# ----------------------------------------------------------------- the hook lifecycle
def _hook_agent(monkeypatch, answer, calls):
    a = object.__new__(lv.VegaAgent)
    a.model_id = "vega-test"
    a.hooks = []
    a.hooks_raise = True
    a.hooks_timeout = None

    def fake_decide(self, state, questions, **kw):
        calls.append((state, questions))
        return answer

    monkeypatch.setattr(lv.VegaAgent, "_decide", fake_decide)
    return a


def test_predict_runs_the_hook_lifecycle(monkeypatch):
    answer = {"answers": {}, "usage": {"input_tokens": 3, "output_tokens": 0}, "modality": "text"}
    calls, events = [], []
    a = _hook_agent(monkeypatch, answer, calls)

    class Probe:
        def on_predict_start(self, ctx):
            events.append(("start", ctx.states, dict(ctx.questions)))

        def on_predict_end(self, ctx):
            events.append(("end", ctx.results))

        def on_error(self, ctx):
            events.append(("error", ctx.error))

    q = {"dept": {"type": "choice", "instructions": "x", "criteria": ["a", "b"]}}
    out = a.predict("s", q, hooks=Probe())
    assert out is answer
    assert [e[0] for e in events] == ["start", "end"]
    assert events[0][1] == "s" and events[0][2] == q, "the hook sees the call's state and questions"
    assert events[1][1] is answer, "the end hook sees the finished answer"
    assert calls == [("s", q)]


def test_option_stability_hook_reads_vegas_single_answer(monkeypatch):
    a = _hook_agent(monkeypatch, None, [])

    def fake_decide(self, state, questions, **kw):
        answers = {}
        for qid, q in questions.items():
            labels = list(q["criteria"])
            # the same option wins in every order
            probs = {lab: 0.9 if lab == "billing" else 0.1 for lab in labels}
            answers[qid] = {"type": "choice", "choice": "billing", "probabilities": probs}
        return {"answers": answers, "usage": {"input_tokens": 3, "output_tokens": 0}}

    monkeypatch.setattr(lv.VegaAgent, "_decide", fake_decide)
    q = {"dept": {"type": "choice", "instructions": "x", "criteria": ["billing", "technical"]}}
    out = a.predict("s", q, hooks=OptionStabilityHook(
        accept=0.85, escalate=0.60, n_shuffles=0, relabel=False))
    assert list(out["answers"]) == ["dept"], "the probe answers must not reach the caller"
    reliability = out["answers"]["dept"]["reliability"]
    assert reliability["n_variants"] == 2
    assert reliability["distinct_choices"] == ["billing"]


def test_a_start_hook_can_short_circuit_and_rewrite_questions(monkeypatch):
    answer = {"answers": {}, "usage": {"input_tokens": 3, "output_tokens": 0}, "modality": "text"}
    calls = []
    a = _hook_agent(monkeypatch, answer, calls)
    other = {"dept": {"type": "noul", "instructions": "will they churn?"}}
    given = {"dept": {"type": "noul", "instructions": "x"}}

    class Skipper:
        def on_predict_start(self, ctx):
            ctx.questions = other
            ctx.skip({"answers": {}, "cached": True})

    assert a.predict("s", given, hooks=Skipper()) == {"answers": {}, "cached": True}
    assert calls == [], "skip() short-circuits the decision"

    class Rewriter:
        def on_predict_start(self, ctx):
            ctx.questions = other

    a.predict("s", given, hooks=Rewriter())
    assert calls and calls[0][1] is other, "the rewritten questions are what decide on"



@pytest.mark.parametrize("method", ["predict", "system_one", "predict_long"])
@pytest.mark.parametrize("cache_shape", ["dict", "list", "tuple"])
def test_cached_single_result_hook_contract(monkeypatch, method, cache_shape):
    cached = {"answers": {}, "cached": True}
    payload = {"dict": cached, "list": [cached], "tuple": (cached,)}[cache_shape]
    calls, events = [], []
    a = _hook_agent(monkeypatch, {}, calls)
    a.max_len = 2048

    def start(ctx):
        events.append("start")
        ctx.skip(payload)

    def end(ctx):
        events.append("end")
        assert ctx.results is payload

    result = getattr(a, method)("s", {}, on_predict_start=start, on_predict_end=end)
    assert result["cached"] is True
    assert calls == []
    assert events == ["start", "end"]
    if method == "predict_long":
        assert result["usage"] == {"windows": 0, "context_tokens": 2048, "truncated": False}
        assert result["long"]["why"] == "answered by a start hook"
        assert "usage" not in cached
    else:
        assert result is cached


def test_predict_long_preserves_end_hook_replacement_and_copies_usage(monkeypatch):
    original = {"answers": {}, "cached": True}
    replacement = {"answers": {}, "usage": {"input_tokens": 15, "truncated": True}}
    calls = []
    a = _hook_agent(monkeypatch, {}, calls)
    a.max_len = 2048

    def replace(ctx):
        ctx.results = [replacement]

    out = a.predict_long("s", {}, on_predict_start=lambda ctx: ctx.skip([original]),
                         on_predict_end=replace)
    assert out["usage"] == {"input_tokens": 15, "truncated": True, "windows": 0,
                            "context_tokens": 2048}
    assert replacement["usage"] == {"input_tokens": 15, "truncated": True}
    assert "long" not in replacement
    assert calls == []


def test_predict_long_counts_an_uncached_read(monkeypatch):
    answer = {"answers": {}, "usage": {"input_tokens": 5, "output_tokens": 0}}
    calls = []
    a = _hook_agent(monkeypatch, answer, calls)
    a.max_len = 5

    out = a.predict_long("s", {})
    assert calls == [("s", {})]
    assert out["usage"] == {"input_tokens": 5, "output_tokens": 0, "windows": 1,
                            "context_tokens": 5, "truncated": True}
    assert answer["usage"] == {"input_tokens": 5, "output_tokens": 0}



def test_predict_long_with_timeout_does_not_dispatch_an_internal_hook(monkeypatch):
    from laya import hooks

    def no_hook_thread(*args, **kwargs):
        raise AssertionError("there is no user hook to dispatch")

    monkeypatch.setattr(hooks.threading.Thread, "start", no_hook_thread)
    answer = {"answers": {}, "usage": {"input_tokens": 5}}
    calls = []
    a = _hook_agent(monkeypatch, answer, calls)
    a.max_len = 10

    assert a.predict_long("s", {}, hooks_timeout=1)["usage"]["windows"] == 1
    assert calls == [("s", {})]


def test_a_failing_hook_follows_the_raise_policy(monkeypatch):
    answer = {"answers": {}, "usage": {"input_tokens": 3, "output_tokens": 0}, "modality": "text"}
    calls, events = [], []
    a = _hook_agent(monkeypatch, answer, calls)

    class Boom:
        def on_predict_start(self, ctx):
            raise RuntimeError("boom")

        def on_error(self, ctx):
            events.append("error")

        def on_predict_end(self, ctx):
            events.append("end")

    q = {"dept": {"type": "noul", "instructions": "x"}}
    with pytest.raises(RuntimeError, match="boom"):
        a.predict("s", q, hooks=Boom())
    assert events == ["error", "end"], "on_error fired, then on_predict_end on the failure path"
    events.clear()
    with pytest.raises(RuntimeError, match="boom"):
        a.predict("s", q, hooks=Boom(), hooks_raise=True)
    assert a.predict("s", q, hooks=Boom(), hooks_raise=False) is answer, \
        "hooks_raise=False warns and continues"


# ----------------------------------------------------------------------------- with weights
needs_model = pytest.mark.skipif(
    not MODEL_TESTS, reason="set LAYA_VEGA_TESTS=1 with vegaml installed (downloads the 0.8B reader)")


@pytest.fixture(scope="module")
def agent():
    if not MODEL_TESTS:
        pytest.skip("model tests off")
    return laya.Agent(vegaml=True)


@needs_model
def test_dispatch_builds_a_vega_agent(agent):
    assert type(agent) is lv.VegaAgent and isinstance(agent, laya.Agent)
    assert type(laya.load(vegaml=True)) is lv.VegaAgent
    assert agent.context_tokens >= 8192


@needs_model
def test_text_answers_carry_laya_and_vega_fields(agent):
    out = agent.predict(STATE, Q)
    for qid, q in Q.items():
        a = out["answers"][qid]
        assert set(lv._labels_for(q)) == set(a["probabilities"])
        assert a["route"] in ("auto", "review") and a["route_reason"]
        assert a["abstain"] in (True, False) and a["unbound"] in (True, False)
        assert a["prediction_set"] is None or isinstance(a["prediction_set"], list)
        assert 0.0 <= a["answer_confidence"] <= 1.0
    assert "choice" in out["answers"]["dept"] and "score" in out["answers"]["urgency"]
    assert "noul" in out["answers"]["churn"]
    assert out["usage"]["input_tokens"] > 0 and out["modality"] == "text"
    assert agent.predict(STATE, {}) == {"answers": {}, "usage": {"input_tokens": 0, "output_tokens": 0},
                                        "latency_ms": 0.0, "modality": "text"}
    with pytest.raises(ValueError):
        agent.predict(STATE, Q, image="x.png")


@needs_model
def test_batch_long_and_thresholds(agent):
    assert len(agent.predict_batch([STATE, "The app crashes on login."], Q)) == 2
    lg = agent.predict_long(STATE * 20, Q)
    assert lg["usage"]["windows"] == 1 and lg["long"]["applied"] is False
    assert lg["usage"]["input_tokens"] > 500
    assert agent.thresholds()["policy"] == "conformal set + abstain"


def _synthetic_rows(n=28):
    """Labelled rows a head can learn: two departments, two kinds of complaint."""
    rows = []
    bills = ["Charged twice for %s, refund the duplicate." % m for m in
             ("March", "April", "May", "June", "July", "August", "September", "October",
              "November", "December", "January", "February", "the first quarter", "the renewal")]
    bugs = ["The app crashes when I open %s." % s for s in
            ("settings", "the inbox", "a report", "the dashboard", "search", "billing history",
             "my profile", "notifications", "the export page", "the login screen", "the map",
             "attachments", "the calendar", "the archive")]
    for i in range(n // 2):
        rows.append({"state": bills[i], "questions": {"dept": Q["dept"]}, "gold": {"dept": "billing"}})
        rows.append({"state": bugs[i], "questions": {"dept": Q["dept"]}, "expected": {"dept": "technical"}})
    return rows


@needs_model
def test_fit_calibrate_save_reload_roundtrip():
    a = laya.Agent(vegaml=True)
    rows = _synthetic_rows()
    rep = a.fit(rows)
    assert rep["n_rows"] == len(rows) and "dept" in rep["heads"]
    assert "calibration" in rep and rep["calibration"]["target_precision"] == 0.95
    assert a.calibration is not None and a.thresholds()["policy"] == "band"
    out = a.predict(rows[0]["state"], {"dept": Q["dept"]})
    assert out["calibrated"] is True
    # "band: ..." when the ten calibration rows could certify the line, "band could not hold ..."
    # with the conformal rule deciding when they could not; either way the band is what spoke
    assert out["answers"]["dept"]["route_reason"].startswith("band")
    with tempfile.TemporaryDirectory() as d:
        saved = a.save_calibration(d)
        assert saved["calibrated"] and os.path.exists(os.path.join(d, "heads.npz"))
        b = laya.Agent(vegaml=True)
        loaded = b.load_calibration(d)
        assert loaded["calibrated"] and set(loaded["heads"]) == set(saved["heads"])
        again = b.predict(rows[0]["state"], {"dept": Q["dept"]})
    assert again["answers"]["dept"]["probabilities"] == out["answers"]["dept"]["probabilities"]
    assert again["answers"]["dept"]["route"] == out["answers"]["dept"]["route"]


def _fake_vegaml(monkeypatch, calibration_cls=None):
    # load_calibration imports vegaml's own types; the reset is testable without the package
    # by putting stand-ins where the import looks.
    import types

    class FakeHead:
        def __init__(self, labels, k=2, l2=1.0):
            self.labels, self.k, self.l2 = labels, k, l2

    # The 0.4.28 rewrite imports Calibration unconditionally at the top of load_calibration,
    # so the stand-in is always needed; when calibration_cls is None use a dummy.
    if calibration_cls is None:
        calibration_cls = type("FakeCal", (), {})

    ttt = types.ModuleType("vegaml.ttt")
    ttt.TTTHead = FakeHead
    cal = types.ModuleType("vegaml.calibrate")
    cal.Calibration = calibration_cls
    pkg = types.ModuleType("vegaml")
    pkg.ttt = ttt
    pkg.calibrate = cal
    monkeypatch.setitem(sys.modules, "vegaml", pkg)
    monkeypatch.setitem(sys.modules, "vegaml.ttt", ttt)
    monkeypatch.setitem(sys.modules, "vegaml.calibrate", cal)


def _heads_dir(tmp_path, qid="dept"):
    import json

    import numpy as np

    meta = {"heads": {qid: {"labels": ["billing", "hr"], "k": 2, "l2": 1.0, "cv": 0.8,
                            "engine_accuracy": 0.9}},
            "model": "vegaml-0.8b", "alpha": 0.1, "risk": "0.1", "target_precision": 0.95}
    arrays = {"meta": np.array(json.dumps(meta))}
    for name in lv.HEAD_ARRAYS:
        arrays["%s::%s" % (qid, name)] = np.zeros(2)
    np.savez(os.path.join(str(tmp_path), "heads.npz"), **arrays)
    return str(tmp_path)


def test_saving_heads_only_over_a_calibrated_policy_drops_the_old_band(tmp_path, monkeypatch):
    import json
    import types

    class Calibration:
        def save(self, path):
            with open(path, "w", encoding="utf-8") as f:
                json.dump({"band": {"questions": {"dept": {"threshold": 0.55}}}}, f)

        @classmethod
        def from_payload(cls, payload):
            return cls()

    _fake_vegaml(monkeypatch, Calibration)
    a = object.__new__(lv.VegaAgent)
    a._lock = threading.RLock()
    a.vega = types.SimpleNamespace(heads={})
    a.model_id, a.alpha, a.risk, a.target_precision = "test", "0.1", "0.1", 0.95
    path = _heads_dir(tmp_path)
    a.load_calibration(path)
    (tmp_path / "questions.json").write_text(json.dumps(Q), encoding="utf-8")
    (tmp_path / "notes.txt").write_text("keep", encoding="utf-8")
    a.calibration = Calibration()
    a.save_calibration(path)
    assert a.load_calibration(path)["calibrated"] is True

    a.calibration = None
    assert a.save_calibration(path)["calibrated"] is False
    loaded = a.load_calibration(path)
    assert loaded["verified"]["status"] == "integrity"
    assert loaded["calibrated"] is False
    assert not (tmp_path / "calibration.json").exists()
    assert loaded["heads"] == ["dept"] and loaded["questions"] == Q
    assert (tmp_path / "notes.txt").read_text(encoding="utf-8") == "keep"


def test_load_calibration_resets_a_calibration_the_directory_does_not_hold(tmp_path, monkeypatch):
    # `save_calibration` writes calibration.json only when the agent was calibrated, so a
    # heads-only directory is a valid artefact. Loading one onto an agent that still carried a
    # previous fit used to keep that fit's calibration and report `calibrated: True`.
    a = object.__new__(lv.VegaAgent)
    a._lock = threading.RLock()
    a.calibration = object()
    import types
    a.vega = types.SimpleNamespace(heads={})
    _fake_vegaml(monkeypatch)
    out = a.load_calibration(_heads_dir(tmp_path), verify=False)
    assert out["heads"] == ["dept"]
    assert out["calibrated"] is False
    assert a.calibration is None, "a heads-only directory does not vouch for a band"
    assert set(a.vega.heads) == {"dept"}


def test_load_calibration_loads_the_calibration_the_directory_holds(tmp_path, monkeypatch):
    import json as _json

    class FakeCal:
        payload = None

        @classmethod
        def from_payload(cls, payload):
            cls.payload = payload
            return cls()

    _fake_vegaml(monkeypatch, FakeCal)
    a = object.__new__(lv.VegaAgent)
    a._lock = threading.RLock()
    a.calibration = None
    import types
    a.vega = types.SimpleNamespace(heads={})
    d = _heads_dir(tmp_path)
    cal_data = {"band": [0.1, 0.9]}
    with open(os.path.join(d, "calibration.json"), "w", encoding="utf-8") as f:
        _json.dump(cal_data, f)
    out = a.load_calibration(d, verify=False)
    assert out["heads"] == ["dept"]
    assert out["calibrated"] is True
    assert isinstance(a.calibration, FakeCal)
    assert FakeCal.payload == cal_data


@pytest.mark.parametrize("broken", ["heads.npz", "calibration.json", "questions.json"])
def test_failed_policy_load_leaves_the_serving_policy_intact(tmp_path, monkeypatch, broken):
    import json
    import types

    import numpy as np

    from laya import policy

    _fake_vegaml(monkeypatch, types.SimpleNamespace(from_payload=dict))
    a = object.__new__(lv.VegaAgent)
    a._lock = threading.RLock()
    old_head, old_calibration = object(), object()
    a.vega = types.SimpleNamespace(heads={"dept": (old_head, 0.91)})
    a.calibration = old_calibration
    a.policy_questions = Q
    a._novelty = ("dept", 0.8)

    path = _heads_dir(tmp_path)
    # A valid manifest checks the bytes, but decoding a later file can still fail.
    if broken == "heads.npz":
        with np.load(tmp_path / broken) as z:
            arrays = dict(z)
        meta = json.loads(str(arrays["meta"]))
        meta["heads"]["second"] = meta["heads"]["dept"]  # no arrays for this head
        arrays["meta"] = np.array(json.dumps(meta))
        np.savez(tmp_path / broken, **arrays)
    else:
        (tmp_path / broken).write_bytes(b"{")
    files = policy.read(path)
    (tmp_path / "manifest.json").write_bytes(policy.manifest_for(files))
    with pytest.raises(KeyError if broken == "heads.npz" else json.JSONDecodeError):
        a.load_calibration(path)
    assert a.vega.heads == {"dept": (old_head, 0.91)}
    assert a.calibration is old_calibration
    assert a.policy_questions is Q
    assert a._novelty == ("dept", 0.8)


@pytest.mark.skipif(not MEDIA_TESTS, reason="set LAYA_VEGA_MEDIA_TESTS=1 (pulls the vision tower)")
def test_image_path(agent):
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (320, 200), "white")
    d = ImageDraw.Draw(img)
    d.rectangle([20, 20, 300, 180], outline="black", width=4)
    d.text((40, 80), "INVOICE  TOTAL DUE  $1,240.00", fill="black")
    q = {"kind": {"type": "choice", "instructions": "What kind of document is this?",
                  "criteria": {"invoice": "an invoice or bill", "photo": "a photograph",
                               "form": "a blank form"}}}
    out = agent.predict(image=img, questions=q)
    assert out["modality"] == "image" and out["answers"]["kind"]["readout"] == "engine"
    assert out["answers"]["kind"]["choice"] in q["kind"]["criteria"]
    assert agent.predict_image_text(img, q)["modality"] == "image_withheld"


# ----------------------------------------------------------------------------- video
# The clip is split into what the engine can read (laya/video.py) and the path is chosen by
# content. The helpers need the ffmpeg binary and nothing else, so they are tested on synthetic
# clips ffmpeg itself generates; the model-backed tests ride the LAYA_VEGA_MEDIA_TESTS gate.

needs_ffmpeg = pytest.mark.skipif(
    __import__("shutil").which("ffmpeg") is None, reason="ffmpeg is not on the PATH")


def _clip(tmp_path, name, audio_src, video_src="color=c=orange:s=160x120:d=3"):
    import subprocess
    out = str(tmp_path / ("%s.mp4" % name))
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", video_src,
                    "-f", "lavfi", "-i", audio_src, "-t", "3", "-shortest", "-pix_fmt", "yuv420p", out],
                   check=True)
    return out


def test_probe_survives_a_banner_that_reports_no_duration(monkeypatch):
    # an elementary .h264 has no container duration, so ffmpeg banners "Duration: N/A" and the
    # fallback used to crash the three-way unpack. 0.0 is what an absent `format.duration`
    # already gets on the ffprobe path. Weight-free: ffprobe is hidden and the banner is fed in.
    import types

    from laya import video as v

    banner = (b"Input #0, h264, from 'clip.h264':\n"
              b"  Duration: N/A, bitrate: N/A\n"
              b"  Stream #0:0: Video: h264 (High), yuv420p, 64x64, 10 fps\n")
    monkeypatch.setattr(v.shutil, "which", lambda name: "/usr/bin/true" if name == "ffmpeg" else None)
    monkeypatch.setattr(v.subprocess, "run",
                        lambda args, **kw: types.SimpleNamespace(returncode=1, stdout=b"", stderr=banner))
    assert v.probe("clip.h264") == {"duration_s": 0.0, "has_audio": False, "has_video": True}
    timed = banner.replace(b"Duration: N/A", b"Duration: 00:01:02.50")
    monkeypatch.setattr(v.subprocess, "run",
                        lambda args, **kw: types.SimpleNamespace(returncode=1, stdout=b"", stderr=timed))
    assert v.probe("clip.h264")["duration_s"] == 62.5


@needs_ffmpeg
def test_video_helpers_on_synthetic_clips(tmp_path):
    import numpy as np
    from laya import video as v

    silent = _clip(tmp_path, "silent", "anullsrc=r=16000:cl=mono")
    tone = _clip(tmp_path, "tone", "sine=f=440:r=16000", "testsrc=s=160x120:d=3")
    for path in (silent, tone):
        info = v.probe(path)
        assert info["has_video"] and info["has_audio"] and 2.5 < info["duration_s"] < 3.5
    quiet = v.extract_audio(silent)
    loud = v.extract_audio(tone)
    assert quiet.dtype == np.float32 and loud.dtype == np.float32
    assert abs(len(loud) - 3 * v.TARGET_SR) < v.TARGET_SR // 10, "resampled to 16 kHz, 3 s"
    assert not v.has_speech(quiet), "silence never reaches the transcriber"
    assert v.has_speech(loud), "a loud track is worth transcribing"
    # the word gate: a tone comes back from whisper as rows of dots, which are not words
    assert not v.has_speech(loud, ". . . . . . . . . . . .")
    assert not v.has_speech(loud, "thank you")
    assert v.has_speech(loud, "refund the duplicate today")
    frames, times = v.sample_frames(tone, 4)
    assert len(frames) == 4 and [round(t, 2) for t in times] == [0.38, 1.12, 1.88, 2.62]
    assert frames[0].size == (160, 120)
    sheet = v.contact_sheet(frames, cell=128)
    assert sheet.size == (256, 256), "four frames tile 2x2"


def test_a_sentence_written_without_spaces_is_speech():
    import numpy as np
    from laya import video as v

    loud = np.full(v.TARGET_SR, 0.1, dtype=np.float32)
    for said in ("我被重复扣款了请退款",            # I was charged twice, please refund me
                 "你好，我想取消我的订单",          # hello, I want to cancel my order
                 "注文をキャンセルしてください",     # please cancel the order
                 "このアプリはぜんぜんうごかない"):  # this app does not work at all
        assert v.has_speech(loud, said), said
    # the word gate still holds: "thank you" in both, and the dots and marks of a tone
    for noise in ("谢谢", "ありがとうございました", "。。。。。。", "・ ・ ・ ・ ・"):
        assert not v.has_speech(loud, noise), noise


@needs_ffmpeg
def test_video_bytes_go_through_a_temporary_file(tmp_path):
    from laya import video as v

    path = _clip(tmp_path, "silent", "anullsrc=r=16000:cl=mono")
    raw = open(path, "rb").read()
    got, tmp = v.as_path(raw)
    try:
        assert tmp is not None and got == tmp and os.path.getsize(got) == len(raw)
    finally:
        os.unlink(tmp)
    assert v.as_path(path) == (path, None)
    with pytest.raises(TypeError, match="path or raw video-file bytes"):
        v.as_path(3.5)
    with pytest.raises(FileNotFoundError):
        v.as_path(str(tmp_path / "missing.mp4"))


def test_video_is_one_of_the_exclusive_inputs():
    a = object.__new__(lv.VegaAgent)
    with pytest.raises(ValueError, match="exactly one of state=, image=, audio=, video="):
        a.predict("text", {"q": {"type": "noul", "instructions": "x"}}, video="clip.mp4")


def test_router_sends_video_to_vega():
    r = lv.Router(fast=_StubAgent("fast"), vega=None)
    assert r.choose(video="clip.mp4")[0] == "vega"
    with pytest.raises(ValueError, match="text only"):
        r.predict(video="clip.mp4", questions={"q": {"type": "noul", "instructions": "x"}}, model="fast")


@needs_ffmpeg
@pytest.mark.skipif(not MEDIA_TESTS, reason="set LAYA_VEGA_MEDIA_TESTS=1 (pulls the vision tower)")
def test_video_silent_clip_goes_to_frames(agent, tmp_path):
    q = {"q": {"type": "noul", "instructions": "Is the picture mostly one flat colour?"}}
    out = agent.predict(video=_clip(tmp_path, "silent", "anullsrc=r=16000:cl=mono"), questions=q)
    assert out["modality"] == "video" and out["video"]["path"] == "frames"
    assert len(out["video"]["frame_times"]) == 4 and "transcript" not in out
    assert set(out["answers"]["q"]) >= {"noul", "route", "prediction_set"}


@needs_ffmpeg
@pytest.mark.skipif(not MEDIA_TESTS or __import__("shutil").which("say") is None,
                    reason="needs LAYA_VEGA_MEDIA_TESTS=1 and macOS `say` to make a speech clip")
def test_video_with_speech_decides_on_the_transcript(agent, tmp_path):
    import subprocess
    aiff = str(tmp_path / "speech.aiff")
    subprocess.run(["say", "-o", aiff, "We were billed twice for March. Please refund the "
                    "duplicate today or we will cancel our plan."], check=True)
    clip = str(tmp_path / "speech.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=white:s=160x120",
                    "-i", aiff, "-shortest", "-pix_fmt", "yuv420p", "-c:a", "aac", clip], check=True)
    q = {"dept": {"type": "choice", "instructions": "Which department should handle this?",
                  "criteria": {"billing": "invoices, payments, refunds",
                               "technical": "bugs, outages", "other": "everything else"}}}
    out = agent.predict(video=clip, questions=q)
    assert out["modality"] == "video" and out["video"]["path"] == "speech"
    assert "billed" in out["video"]["transcript"].lower()
    assert out["answers"]["dept"]["choice"] == "billing"


# ----------------------------------------------------------------------------- rows from a file
ROUTING_CSV = os.path.join(os.path.dirname(__file__), "..", "examples", "data", "routing_labels.csv")
ROUTING_Q = {
    "team": {"type": "choice", "instructions": "Which team should handle this message?",
             "criteria": {"billing": "invoices, payments, refunds", "hr": "jobs, payroll, leave, policy",
                          "pr": "press, media, public statements", "sales": "pricing, demos, quotes, trials",
                          "technical": "bugs, outages, API and product questions"}},
    "urgency": {"type": "score", "instructions": "How soon does this need a reply?",
                "criteria": ["can wait", "this week", "today"]},
}


def test_the_example_csv_loads_as_fit_rows():
    rows = lv.VegaAgent.load_rows(ROUTING_CSV, ROUTING_Q)
    assert len(rows) == 60 and all(set(r) == {"state", "gold"} for r in rows)
    teams = {r["gold"]["team"] for r in rows}
    assert teams == set(ROUTING_Q["team"]["criteria"]), "every team in the sheet has rows"
    assert {r["gold"]["urgency"] for r in rows} == {"0", "1", "2"}
    # the rows become vegaml examples with the labels in the engine's own spelling
    a = object.__new__(lv.VegaAgent)
    examples, sheet = a._examples(ROUTING_CSV, ROUTING_Q)
    assert len(examples) == 60 and set(sheet) == {"team", "urgency"}
    state, labels, _ = examples[0]
    assert labels == {"team": "billing", "urgency": "2"} and "charged twice" in state


def test_csv_columns_must_be_question_ids(tmp_path):
    p = tmp_path / "bad.csv"
    p.write_text("state,dept\nhello,billing\n", encoding="utf-8")
    with pytest.raises(ValueError, match="match no question id"):
        lv.VegaAgent.load_rows(str(p), ROUTING_Q)
    p.write_text("text,team\nhello,billing\n", encoding="utf-8")
    with pytest.raises(ValueError, match="needs a `state` column"):
        lv.VegaAgent.load_rows(str(p), ROUTING_Q)


def test_jsonl_rows_load_as_given(tmp_path):
    p = tmp_path / "rows.jsonl"
    p.write_text('{"state": "a", "gold": {"team": "hr"}}\n\n{"state": "b", "gold": {"team": "pr"}}\n',
                 encoding="utf-8")
    rows = lv.VegaAgent.load_rows(str(p))
    assert [r["gold"]["team"] for r in rows] == ["hr", "pr"]


def test_a_gold_keyed_to_no_question_id_is_refused_not_dropped():
    # load_rows refuses an unknown CSV column; the dict form of the same mistake used to be
    # filtered out by `if qid in qs`, so fit reported success on labels that trained nothing.
    a = object.__new__(lv.VegaAgent)
    rows = [{"state": "s", "questions": ROUTING_Q, "gold": {"team": "hr", "dept": "billing"}}]
    with pytest.raises(ValueError, match=r"gold key\(s\) \['dept'\] match no question id"):
        a._examples(rows, None)
    with pytest.raises(ValueError, match=r"gold key\(s\) \['dept', 'x'\]"):
        a._examples([{"state": "s", "gold": {"dept": "billing", "x": "y"}}], ROUTING_Q)
    examples, sheet = a._examples([{"state": "s", "gold": {"team": "hr"}}], ROUTING_Q)
    assert examples[0][1] == {"team": "hr"}, "a gold naming only some of the questions still fits"


@needs_model
def test_fit_from_the_example_csv(agent):
    report = agent.fit(ROUTING_CSV, questions=ROUTING_Q, calibrate=True)
    assert report["n_rows"] == 60 and set(report["heads"]) == {"team", "urgency"}
    assert "calibration" in report and set(report["calibration"]["questions"]) <= {"team", "urgency"}
    out = agent.predict("Our trial ends tomorrow and we want to buy before it lapses.", ROUTING_Q)
    assert out["answers"]["team"]["choice"] in ROUTING_Q["team"]["criteria"]
    assert out["answers"]["team"]["route"] in ("auto", "review")


# ----------------------------------------------------------------------------- fit's own rules
def test_min_rows_counts_the_widest_question_and_the_calibration_share():
    assert lv.VegaAgent.min_rows(ROUTING_Q) == 35            # 5 options x 5 folds, plus 10 to calibrate
    assert lv.VegaAgent.min_rows(ROUTING_Q, calibrate=False) == 25
    assert lv.VegaAgent.min_rows({"q": {"type": "noul", "instructions": "x"}}) == 20


def test_split_holds_out_at_least_ten_rows_across_every_label():
    ex = [("s%d" % i, {"team": "abcde"[i % 5]}, {}) for i in range(40)]
    fit, cal = lv.VegaAgent._split(ex, lv.VegaAgent.CALIBRATION_SHARE)
    assert len(cal) == 10 and len(fit) == 30
    assert {e[1]["team"] for e in cal} == set("abcde"), "every label is on the calibration side"
    ex2 = [("s%d" % i, {"d": "ab"[i % 2]}, {}) for i in range(24)]
    fit2, cal2 = lv.VegaAgent._split(ex2, lv.VegaAgent.CALIBRATION_SHARE)
    assert len(cal2) == 10 and len(fit2) == 14, "a quarter of 24 is 6, but ten is the floor"
    assert fit2 + cal2 and lv.VegaAgent._split(ex2, 0.25) == (fit2, cal2), "deterministic"


def test_fit_refuses_fewer_rows_than_the_minimum():
    a = object.__new__(lv.VegaAgent)
    a.folds = 5
    # spread over the sheet's own five teams: `fit` reads every row's gold before it counts rows
    teams = list(ROUTING_Q["team"]["criteria"])
    rows = [{"state": "s%d" % i, "gold": {"team": teams[i % 5], "urgency": "1"}} for i in range(30)]
    with pytest.raises(ValueError, match="at least 35 labelled rows"):
        a.fit(rows, questions=ROUTING_Q)
    with pytest.raises(ValueError, match="at least 25 labelled rows"):
        a.fit(rows[:20], questions=ROUTING_Q, calibrate=False)


def test_fit_takes_a_bare_yes_no_question_carried_by_its_rows():
    q = {"ok": {"type": "noul", "instructions": "Did it succeed?"}}
    rows = [{"state": "s%d" % i, "questions": q, "expected": {"ok": bool(i % 2)}} for i in range(20)]
    a = object.__new__(lv.VegaAgent)
    a.folds = 5
    a._lock = threading.Lock()
    seen = []

    class Engine:
        def fit(self, examples, sheet, folds):
            seen.append((len(examples), folds))
            return {"ok": {"fitted": True, "used_by_auto": True}}

    a.vega = Engine()
    assert a.fit(rows, calibrate=False)["n_rows"] == 20
    assert seen == [(20, 5)]
    with pytest.raises(ValueError, match="at least 20 labelled rows"):
        a.fit(rows[:19])


@pytest.mark.parametrize("heads_only", [False, True])
def test_prediction_keeps_its_review_line_during_a_policy_reload(tmp_path, monkeypatch, heads_only):
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace

    pytest.importorskip("vegaml")
    from vegaml.band import Band
    from vegaml.calibrate import Calibration

    def policy(threshold, reachable, qhat):
        band = Band({"dept": {"threshold": threshold, "reachable": reachable,
                              "target_precision": 0.95, "examples": 10}})
        return Calibration(0.1, {"dept": {"type": "choice", "labels": ["billing", "hr"],
                                          "temperature": 1.0, "qhat": qhat}}, {}, band)

    a = _bare_agent()
    a.model_id, a.hooks, a.hooks_raise, a.hooks_timeout, a._hooks_lock = "test", [], True, None, None
    a._lock = threading.RLock()
    a.calibration = policy(0.95, True, 0.5)
    raw = {"answers": {"dept": {"probs": {"billing": 0.8, "hr": 0.2}}}}
    a.vega = SimpleNamespace(mode="auto", heads={}, decide=lambda *args, **kw: raw)
    sheet = {"dept": {"type": "choice", "instructions": "Which team?", "criteria": ["billing", "hr"]}}
    before = a.predict("invoice", sheet)["answers"]["dept"]
    assert before["route"] == "review" and before["prediction_set"] == ["billing"]

    path = _heads_dir(tmp_path)
    if not heads_only:
        # The new line is unreachable. Its own set is wide, but the old singleton would pass.
        policy(1.000001, False, 0.99).save(tmp_path / "calibration.json")
    fold = lv._fold
    with ThreadPoolExecutor(max_workers=1) as pool, monkeypatch.context() as patch:
        def reload_before_routing(answer, question):
            pool.submit(a.load_calibration, path).result(timeout=10)
            return fold(answer, question)

        patch.setattr(lv, "_fold", reload_before_routing)
        during = a.predict("invoice", sheet)
    assert during["calibrated"] is True
    assert during["answers"]["dept"] == before
    after = a.predict("invoice", sheet)
    assert after["calibrated"] is not heads_only
    if not heads_only:
        assert after["answers"]["dept"]["route"] == "review"
        assert after["answers"]["dept"]["route_reason"].startswith("band could not hold precision")
        assert after["answers"]["dept"]["prediction_set"] == ["billing", "hr"]


def test_an_unreachable_band_hands_the_route_to_the_conformal_rule():
    a = _bare_agent()
    line = {"threshold": 1.000001, "reachable": False, "examples": 10, "target_precision": 0.95}
    raw = {"route": "review", "route_reason": "confidence 1.000 is below the 1.000 review line"}
    single = {"abstain": False, "unbound": False, "prediction_set": ["billing"], "answer_confidence": 0.9}
    r = a._route(raw, single, None, band_q=line)
    assert r["route"] == "auto" and r["route_reason"].startswith("band could not hold precision 0.95 on 10")
    wide = dict(single, prediction_set=["billing", "hr", "pr"])
    assert a._route(raw, wide, None, band_q=line)["route"] == "review"
    # a band that did hold keeps deciding
    line["reachable"] = True
    assert a._route(raw, single, None, band_q=line) == {"route": "review", "route_reason": "band: " + raw["route_reason"]}


# -----------------------------------------------------------------------------
# frame sampling: the times must be the ones the frames came from, weight-free

def test_sample_frames_reports_the_time_each_frame_came_from(monkeypatch):
    pytest.importorskip("PIL")
    import io
    from PIL import Image
    from laya import video as v

    buf = io.BytesIO()
    Image.new("RGB", (2, 2)).save(buf, "PNG")
    png = buf.getvalue()

    def fake_run(args, what):
        return png if float(args[4]) in (1.25, 6.25, 8.75) else b""   # t=3.75 yields nothing

    monkeypatch.setattr(v, "_run", fake_run)
    monkeypatch.setattr(v.shutil, "which", lambda name: "/usr/bin/ffmpeg")

    frames, times = v.sample_frames("unused.mp4", n=4, duration_s=10.0)
    assert len(frames) == 3
    assert [round(t, 3) for t in times] == [1.25, 6.25, 8.75]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))


# ----------------------------------------------------------------------------- 0.4.29: policies
class _Cal:
    """The two things the helpers read off a vegaml Calibration."""

    def __init__(self, labels):
        self.questions = {"team": {"labels": labels, "type": "choice"}}

    def apply(self, result):
        out = dict(result)
        out["answers"] = {q: dict(a, calibrated_by_test=True) for q, a in result["answers"].items()}
        return out


def test_an_option_the_policy_never_saw_skips_its_calibration():
    cal = _Cal(["billing", "technical"])
    raw = {"answers": {"team": {"probs": {"billing": 0.2, "technical": 0.3, "refunds": 0.5}},
                       "urgent": {"probs": {"false": 0.4, "true": 0.6}}}}
    stale = lv._stale_for_calibration(raw, cal)
    assert stale == {"team": ["refunds"]}
    done = lv._apply_calibration(raw, cal, stale)
    assert "calibrated_by_test" not in done["answers"]["team"]
    assert done["answers"]["urgent"]["calibrated_by_test"] is True
    # a strict subset of the fitted options is padded and calibrated, as before
    sub = {"answers": {"team": {"probs": {"billing": 1.0}}}}
    assert lv._stale_for_calibration(sub, cal) == {}


def test_the_guarded_head_records_its_residual():
    import numpy as np

    class _Head:
        def __init__(self, *a, **k):
            pass

        def predict(self, x, allowed=None):
            return {"a": 1.0}

    head = lv._guarded_head_class(_Head)()
    head.mu, head.sd, head.c = np.zeros(3, np.float32), np.ones(3, np.float32), np.zeros(3, np.float32)
    head.P = np.array([[1.0], [0.0], [0.0]], np.float32)
    head.predict(np.array([1.0, 0.0, 0.0]))
    assert head.last_residual == 0.0
    head.predict(np.array([0.0, 1.0, 0.0]))
    assert abs(head.last_residual - 1.0) < 1e-6


def test_a_record_past_the_limit_is_outbound():
    a = _bare_agent()

    class _V:
        heads = {"team": (type("H", (), {"last_residual": 0.9})(), 0.8)}

    a.vega, a._novelty = _V(), ("team", 0.7)
    assert a._read_novelty() == {"residual": 0.9, "limit": 0.7, "question": "team"}
    a._novelty = ("team", 0.95)
    assert a._read_novelty() is None
    a._novelty = None
    assert a._read_novelty() is None


# ------------------------------------------ the English encoder is the default again (0.6.0)
def _vegaml_present(monkeypatch, present=True):
    import importlib.util

    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec",
                        lambda name, *a: (object() if present else None) if name == "vegaml" else real(name, *a))


def test_no_checkpoint_named_means_the_english_encoder(monkeypatch):
    # vega was the default from 0.5.0 to 0.5.13; 0.6.0 went back to the encoder (see `wants_vega`).
    import laya.agent as la

    _vegaml_present(monkeypatch)
    assert la.wants_vega((), {}) is False
    assert la.wants_vega((), {"device": "cpu", "hooks": []}) is False
    built = []
    monkeypatch.setattr(la.Agent, "__init__", lambda self, *a, **k: built.append(k))
    agent = laya.Agent(device="cpu")
    assert type(agent) is laya.Agent and built == [{"device": "cpu"}]
    assert type(laya.Agent.__new__(laya.Agent)) is laya.Agent             # the bare-object idiom still works


def test_vega_is_one_argument_away(monkeypatch):
    from laya.agent import wants_vega

    _vegaml_present(monkeypatch)
    assert wants_vega((), {"vegaml": True}) is True
    assert wants_vega((), {"vegaml": "4b"}) is True                      # an explicit ask names a reader
    assert wants_vega(("convaiinnovations/laya",), {}) is False          # a checkpoint named
    assert wants_vega((), {"model_id_or_path": "multilingual"}) is False
    assert wants_vega((), {"vegaml": False}) is False                    # said so
    assert wants_vega((), {"vegaml": None}) is False
    assert wants_vega((), {"backend": "onnx"}) is False                  # a classic-only option
    assert type(laya.Agent.__new__(laya.Agent, vegaml=False)) is laya.Agent
    built = []
    monkeypatch.setattr(lv.VegaAgent, "__init__", lambda self, *a, **k: built.append(k))
    assert isinstance(laya.Agent(vegaml=True, device="cpu"), lv.VegaAgent)
    assert built == [{"vegaml": True, "device": "cpu"}]


def test_the_default_needs_no_vegaml_and_says_nothing(monkeypatch):
    # 0.5.x warned when vegaml was missing because the default fell back; the default needs none now.
    import warnings

    import laya.agent as la

    _vegaml_present(monkeypatch, present=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert la.wants_vega((), {}) is False


def test_load_forwards_every_hook_policy_to_vega(monkeypatch):
    # `load()`'s vega branch forwarded `hooks` and the two callbacks but not the three policies,
    # where the classic and ONNX branches below it forward all three. Measured on main, for
    # `load(vegaml=True, hooks_raise=False, hooks_concurrent=False, hooks_timeout=2.5)`:
    # `hooks_raise=True`, `hooks_timeout=None`, `_hooks_lock=None` -- a telemetry hook asked not
    # to fail the request failed it, and a hook asked to run serialised ran concurrently.
    # `hooks_concurrent` also had to start reaching the lock: `VegaAgent.__init__` swallowed it
    # into `**ignored` and `predict` read the class default `None` inherited from `Agent`.
    seen = {}
    monkeypatch.setattr(lv.VegaAgent, "__init__",
                        lambda self, *a, **k: seen.update(k))
    laya.load(vegaml=True, hooks_raise=False, hooks_concurrent=False, hooks_timeout=2.5)
    assert seen["hooks_raise"] is False
    assert seen["hooks_concurrent"] is False
    assert seen["hooks_timeout"] == 2.5


def test_vega_agent_installs_the_hook_policies_it_is_given(monkeypatch):
    import threading

    stub = type("_Vegaml", (), {})()
    stub.load = lambda *a, **k: type("_V", (), {"engine": type("_E", (), {"device": "cpu", "cfg": {}})(),
                                                "heads": {}})()
    monkeypatch.setitem(sys.modules, "vegaml", stub)
    serial = lv.VegaAgent(vegaml=True, hooks_raise=False, hooks_concurrent=False, hooks_timeout=2.5)
    assert serial.hooks_raise is False and serial.hooks_timeout == 2.5
    assert serial.hooks_concurrent is False
    assert isinstance(serial._hooks_lock, type(threading.RLock()))
    concurrent = lv.VegaAgent(vegaml=True)
    assert concurrent.hooks_raise is True and concurrent.hooks_timeout is None
    assert concurrent.hooks_concurrent is True and concurrent._hooks_lock is None


@pytest.mark.parametrize("option, value", [("compile_warmup", False), ("compile_cache", True),
                                           ("compile_mode", "reduce-overhead")])
def test_a_compile_option_keeps_load_on_the_classic_encoder(monkeypatch, option, value):
    # `load()` decides the engine from its own arguments, and the three compile options are the
    # `_CLASSIC_ONLY` ones whose default is not falsy. They were filtered by truthiness alone, so
    # `load(compile_cache=True)` and `load(compile_warmup=False)` returned a VegaAgent -- which
    # takes none of them -- while the same arguments to `laya.Agent(...)` selected the classic
    # encoder. Measured before the fix: both came back as VegaAgent.
    import laya.agent as la

    _vegaml_present(monkeypatch)
    monkeypatch.setattr(lv.VegaAgent, "__init__", lambda self, *a, **k: None)
    built = []
    monkeypatch.setattr(la, "Agent", lambda *a, **k: built.append(k) or "classic")
    assert la.wants_vega((), {option: value}) is False, "Agent(...) already goes classic"
    assert laya.load(**{option: value}) == "classic"
    assert built[0][option] == value
    # Since 0.6.0 the untouched defaults load the classic encoder too.
    assert laya.load() == "classic"
    assert laya.load(compile_mode="default") == "classic"
