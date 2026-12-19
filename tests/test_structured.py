"""Schema-driven decisions: mapping, projection and rejections. No model, no download.

Run: python tests/test_structured.py
"""
import inspect
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import laya  # noqa: E402
from laya.structured import (  # noqa: E402
    SchemaError,
    answers_to_json,
    answer_to_pydantic,
    decide,
    decide_batch,
    plan_from_json_schema,
    questions_from_json_schema,
    questions_from_pydantic,
)

PASS, FAIL = [], []


def check(name, got, want):
    if got == want:
        PASS.append(name)
    else:
        FAIL.append("%s: got %r, want %r" % (name, got, want))


def check_true(name, cond):
    if cond:
        PASS.append(name)
    else:
        FAIL.append(name)


def check_raises(name, exc, fn):
    try:
        fn()
    except exc:
        PASS.append(name)
        return
    except BaseException as other:  # noqa: BLE001
        FAIL.append("%s: raised %r, want %r" % (name, other, exc))
        return
    FAIL.append("%s: did not raise %r" % (name, exc))


SCHEMA = {
    "type": "object",
    "properties": {
        "department": {"type": "string", "enum": ["billing", "support", "sales"],
                       "description": "Which team?"},
        "urgency": {"type": "integer", "minimum": 0, "maximum": 2},
        "needs_human": {"type": "boolean"},
        "priority": {"enum": [1, 2, 3]},
    },
}


# --------------------------------------------------------------- mapping
questions = questions_from_json_schema(SCHEMA)
check("map/enum is a choice", questions["department"]["type"], "choice")
check("map/description becomes instructions", questions["department"]["instructions"], "Which team?")
check("map/enum labels", list(questions["department"]["criteria"]), ["billing", "support", "sales"])
check("map/bounded number is a score", questions["urgency"]["type"], "score")
check("map/score levels", questions["urgency"]["criteria"], ["0", "1", "2"])
check("map/boolean is noul", questions["needs_human"]["type"], "noul")
check("map/integer enum becomes a choice", questions["priority"]["type"], "choice")
check("map/integer enum labels are strings", list(questions["priority"]["criteria"]), ["1", "2", "3"])
check("map/plan has one field per property", len(plan_from_json_schema(SCHEMA)), 4)
check("map/nullable boolean remains noul",
      questions_from_json_schema({"type": "object", "properties": {"a": {"type": ["null", "boolean"]}}})["a"]["type"],
      "noul")

for value in (True, False):
    for constraint in ({"enum": [value]}, {"const": value}):
        schema = {"type": "object", "properties": {"flag": {"type": "boolean", **constraint}}}
        question = questions_from_json_schema(schema)["flag"]
        case = "boolean singleton %r" % constraint
        label = "true" if value else "false"   # the JSON spelling, not str(value)
        check("map/%s is a choice" % case, question["type"], "choice")
        check("map/%s has only the allowed option" % case,
              question.get("criteria"), {label: None})
        projected = answers_to_json({"flag": {"type": "choice", "choice": label}}, schema)
        check_true("project/%s preserves its boolean value" % case, projected["flag"] is value)

for options in ([True, False], [False, True]):
    schema = {"type": "object", "properties": {"flag": {"enum": options}}}
    check("map/two boolean options %r remain noul" % options,
          questions_from_json_schema(schema)["flag"]["type"], "noul")
    for probability, value in ((0.2, False), (0.8, True)):
        projected = answers_to_json({"flag": {"type": "noul", "noul": probability}}, schema)
        check_true("project/boolean options %r with noul %s" % (options, probability),
                   projected["flag"] is value)


# --------------------------------------------------------------- projection
ANSWERS = {
    "department": {"type": "choice", "choice": "billing", "confidence": 0.9,
                   "probabilities": {"billing": 0.9, "support": 0.1, "sales": 0.0}},
    "urgency": {"type": "score", "score": 1.2, "confidence": 0.5,
                "probabilities": {"0": 0.1, "1": 0.2, "2": 0.7}, "legend": {}},
    "needs_human": {"type": "noul", "noul": 0.8, "confidence": 0.8},
    "priority": {"type": "choice", "choice": "2", "confidence": 0.7,
                 "probabilities": {"1": 0.2, "2": 0.7, "3": 0.1}},
}
values = answers_to_json(ANSWERS, SCHEMA)
check("project/choice value", values["department"], "billing")
check("project/score is the argmax level", values["urgency"], 2)
check("project/noul is a bool", values["needs_human"], True)
check("project/integer enum keeps its type", values["priority"], 2)
check_true("project/integer enum is an int", isinstance(values["priority"], int))
check("project/false noul",
      answers_to_json({"x": {"type": "noul", "noul": 0.2}},
                      {"type": "object", "properties": {"x": {"type": "boolean"}}})["x"],
      False)

# A score answer with no `probabilities` -- a cached/replayed decision, or a minimal runner
# that only reports the expected level index -- must still add `minimum`: `score` is the
# 0-based level index (DecisionModel._decode_answers), not the absolute field value, so a
# schema whose levels do not start at 0 must not be projected as if they did.
SEVERITY_SCHEMA = {"type": "object", "properties": {"x": {"type": "integer", "minimum": 3, "maximum": 7}}}
for score, want in ((0, 3), (2.4, 5), (4, 7)):
    got = answers_to_json({"x": {"type": "score", "score": score}}, SEVERITY_SCHEMA)["x"]
    check("project/score with no probabilities honours minimum (score=%r)" % score, got, want)

# A level index past the field's own levels is no usable answer, the same way a choice naming none
# of the field's options is no usable answer: the field is omitted. `minimum + idx` used to be
# returned unchecked, so a score of 99 on this five-level field came back as 102 -- a value the
# schema being projected onto forbids, handed to a caller whose next step is to validate against
# that same schema.
for score in (5, 99, -1, -0.6, 4.6):
    check("project/score outside the field's levels is omitted (score=%r)" % score,
          answers_to_json({"x": {"type": "score", "score": score}}, SEVERITY_SCHEMA), {})

# The highest-probability reported index can fall outside the field's levels too.
check("project/score probabilities past the levels are omitted",
      answers_to_json({"x": {"type": "score",
                             "probabilities": {"0": 0.0, "1": 0.0, "2": 0.0,
                                               "3": 0.0, "4": 0.1, "5": 0.9}}},
                      SEVERITY_SCHEMA), {})
check("project/score probabilities within the levels still project",
      answers_to_json({"x": {"type": "score",
                             "probabilities": {"0": 0.0, "1": 0.0, "2": 0.1,
                                               "3": 0.0, "4": 0.9}}},
                      SEVERITY_SCHEMA), {"x": 7})
for probabilities, expected in (
    ({"2": 0.1, "4": 0.9}, {"x": 7}),
    ({4: 0.5, 2: 0.5}, {"x": 5}),
    ({"5": 1.0}, {}),
):
    check("project/score probabilities use reported level indices (%r)" % probabilities,
          answers_to_json({"x": {"type": "score", "probabilities": probabilities}}, SEVERITY_SCHEMA),
          expected)

# An answer object that carries none of the keys its branch reads gives nothing to project either.
# The defaults read a missing `noul` as 0.0 and a missing level index as 0.0, so `{}` came back as
# a decided `False` and as the field's `minimum` -- values a caller cannot tell apart from a decode
# that really chose them. `choice` already omitted this case, so one field of three was omitted and
# the other two were invented.
EMPTY_SCHEMA = {"type": "object", "properties": {"flag": {"type": "boolean"},
                                                 "level": {"type": "integer", "minimum": 1, "maximum": 3},
                                                 "kind": {"enum": ["a", "b"]}}}
check("project/empty answer objects are omitted, not invented",
      answers_to_json({"flag": {}, "level": {}, "kind": {}}, EMPTY_SCHEMA), {})
check("project/an empty answer beside real ones omits only itself",
      answers_to_json({"flag": {}, "level": {"type": "score", "score": 1},
                       "kind": {"type": "choice", "choice": "b"}}, EMPTY_SCHEMA),
      {"level": 2, "kind": "b"})

# A value the runner did report is a decision, not an absence, even at the bottom of its range:
# these must keep projecting, which is why the test is presence (`in`) and not truthiness.
check("project/a reported noul of 0.0 is still an answer",
      answers_to_json({"flag": {"type": "noul", "noul": 0.0}}, EMPTY_SCHEMA), {"flag": False})
check("project/a reported level index of 0 is still an answer",
      answers_to_json({"level": {"type": "score", "score": 0}}, EMPTY_SCHEMA), {"level": 1})

# A payload that does not read as a finite number is no usable answer either. `noul` and `score`
# read their field through `float()`, so a null, list, mapping or non-numeric string crashed the
# whole projection with a raw TypeError/ValueError, while a NaN compared to 0.5 silently decided
# the boolean as False. Omitting it is the same rule a missing key follows; values `float()`
# reads (numeric text with underscores or non-ASCII decimal digits, a bool) still project.
PAYLOAD_SCHEMA = {"type": "object", "properties": {
    "flag": {"type": "boolean"},
    "level": {"type": "integer", "minimum": 1, "maximum": 5},
}}
UNREADABLE_PAYLOADS = (None, "", "0x10", "false", [], [0.7], {}, float("nan"), float("inf"))
for _i, _payload in enumerate(UNREADABLE_PAYLOADS):
    check("project/unreadable noul payload %d is omitted" % _i,
          answers_to_json({"flag": {"type": "noul", "noul": _payload}}, PAYLOAD_SCHEMA), {})
    check("project/unreadable score payload %d is omitted" % _i,
          answers_to_json({"level": {"type": "score", "score": _payload}}, PAYLOAD_SCHEMA), {})
    check("project/unreadable probability payload %d is omitted" % _i,
          answers_to_json({"level": {"type": "score", "probabilities": {"0": _payload}}},
                          PAYLOAD_SCHEMA), {})
check("project/noul numeric text is a decision",
      answers_to_json({"flag": {"type": "noul", "noul": "1_0"}}, PAYLOAD_SCHEMA), {"flag": True})
check("project/noul bool payload is a decision",
      answers_to_json({"flag": {"type": "noul", "noul": True}}, PAYLOAD_SCHEMA), {"flag": True})
check("project/score arabic-indic text is a level",
      answers_to_json({"level": {"type": "score", "score": "\u0661"}}, PAYLOAD_SCHEMA), {"level": 2})
check("project/score bool payload is a level",
      answers_to_json({"level": {"type": "score", "score": True}}, PAYLOAD_SCHEMA), {"level": 2})
check("project/score probability numeric text is a level",
      answers_to_json({"level": {"type": "score", "probabilities": {"0": "1_0"}}},
                      PAYLOAD_SCHEMA), {"level": 1})
check("project/score probability bool payload is a weight",
      answers_to_json({"level": {"type": "score", "probabilities": {"0": True}}},
                      PAYLOAD_SCHEMA), {"level": 1})
check("project/truthy non-mapping probabilities is omitted",
      answers_to_json({"level": {"type": "score", "probabilities": "0", "score": 1}},
                      PAYLOAD_SCHEMA), {})

# A runner that reports a field as something other than an answer object -- a bare string, number
# or list -- gives nothing to project. `apply_confidence_gate` already skips a non-dict answer
# (confidence.py:298); the projection read `.get` off one and raised AttributeError, crashing the
# whole result. It now omits the field, exactly as an absent answer does.
malformed = dict(ANSWERS, department="oops", urgency=None, needs_human=["not", "an", "answer"])
partial = answers_to_json(malformed, SCHEMA)
check_true("project/non-dict answers are omitted, not fatal",
           "department" not in partial and "urgency" not in partial
           and "needs_human" not in partial)
check("project/valid fields still project beside a non-dict one", partial["priority"], 2)
check("project/all answers non-dict yields no values",
      answers_to_json({"department": 5, "urgency": "x"}, SCHEMA), {})

# A choice naming none of the field's options is no usable answer either: the field is omitted,
# like a non-dict answer, instead of the raw label passing through as the value. The passthrough
# let a {"const": false} schema return the string "true" -- a value the schema forbids.
CONST_SCHEMA = {"type": "object", "properties": {"flag": {"const": False}}}
check("project/off-option choice is omitted, not passed through",
      answers_to_json({"flag": {"type": "choice", "choice": "true"}}, CONST_SCHEMA), {})
check("project/off-option choice beside a valid one",
      answers_to_json({"flag": {"type": "choice", "choice": "true"}, **ANSWERS},
                      {"type": "object", "properties": {**SCHEMA["properties"], "flag": {"const": False}}}),
      values)
check("project/choice answer without a choice key is omitted",
      answers_to_json({"flag": {"type": "choice"}}, CONST_SCHEMA), {})
check_true("project/on-option const choice still projects its value",
           answers_to_json({"flag": {"type": "choice", "choice": "false"}}, CONST_SCHEMA)["flag"] is False)
check_true("project/boolean choice value matches the JSON-spelled label",
           answers_to_json({"flag": {"type": "choice", "choice": True}},
                           {"type": "object", "properties": {"flag": {"const": True}}})["flag"] is True)

# The missing-key guard must discriminate: without it, _choice_label(answer.get("choice")) reads a
# missing key as None and produces "null", so a malformed answer would select the null option of a
# nullable enum. A missing key must stay omitted while an explicit "null" -- the wire spelling of a
# selected null option, since the engine only ever emits a criteria key as a string -- still
# matches, and a JSON null choice (hand-written answers only; the server never emits one) matches
# the same option, exactly as the TS port's String(null) has always done.
NULLABLE_SCHEMA = {"type": "object", "properties": {"x": {"enum": ["a", None]}}}
check("project/choice answer without a choice key does not match the null option",
      answers_to_json({"x": {"type": "choice"}}, NULLABLE_SCHEMA), {})
check_true("project/explicit 'null' choice still matches the null option",
           answers_to_json({"x": {"type": "choice", "choice": "null"}}, NULLABLE_SCHEMA)["x"] is None)
check_true("project/JSON null choice matches the null option",
           answers_to_json({"x": {"type": "choice", "choice": None}}, NULLABLE_SCHEMA)["x"] is None)


# --------------------------------------------------------------- rejections
def _bad(schema):
    return lambda: questions_from_json_schema(schema)


check_raises("reject/free string", SchemaError,
             _bad({"type": "object", "properties": {"a": {"type": "string"}}}))
check_raises("reject/multiple non-null types", SchemaError,
             _bad({"type": "object", "properties": {"a": {"type": ["boolean", "integer"],
                                                              "minimum": 0, "maximum": 2}}}))
check_raises("reject/nullable union of multiple types", SchemaError,
             _bad({"type": "object", "properties": {"a": {"type": ["null", "integer", "boolean"],
                                                              "minimum": 0, "maximum": 2}}}))
check_raises("reject/array", SchemaError,
             _bad({"type": "object", "properties": {"a": {"type": "array", "items": {"type": "string"}}}}))
check_raises("reject/nested object", SchemaError,
             _bad({"type": "object", "properties": {"a": {"type": "object", "properties": {}}}}))
check_raises("reject/$ref", SchemaError,
             _bad({"type": "object", "properties": {"a": {"$ref": "#/$defs/X"}}}))
check_raises("reject/unbounded number", SchemaError,
             _bad({"type": "object", "properties": {"a": {"type": "integer", "minimum": 0}}}))
check_raises("reject/score too wide", SchemaError,
             _bad({"type": "object", "properties": {"a": {"type": "integer", "minimum": 0, "maximum": 100}}}))
# A JSON boolean is not an integer scale bound. `bool` subclasses `int`, so `isinstance(True, int)` is
# true and a `minimum`/`maximum` of `true`/`false` used to slip through and silently become 1/0 -- even
# though the same guard rejects `"0"` (str) and `1.5` (float). Refuse them on the same message.
for bool_bound in ({"minimum": True, "maximum": 3}, {"minimum": 1, "maximum": False},
                   {"minimum": False, "maximum": True}, {"minimum": True, "maximum": True}):
    check_raises("reject/boolean score bound %r" % bool_bound, SchemaError,
                 _bad({"type": "object", "properties": {"a": {"type": "integer", **bool_bound}}}))
try:
    questions_from_json_schema({"type": "object", "properties": {"x": {"type": "integer", "minimum": True, "maximum": 3}}})
except SchemaError as exc:
    check("reject/boolean bound names the field and the integer rule", str(exc),
          "properties.x: a numeric field needs integer 'minimum' and 'maximum' to become a score")
# Positive control: a real integer bound still maps to a score scale (the guard is not over-strict).
check("accept/integer score bounds unchanged",
      questions_from_json_schema({"type": "object", "properties": {"x": {"type": "integer", "minimum": 1, "maximum": 3}}})
      ["x"]["criteria"], ["1", "2", "3"])
check_raises("reject/too many properties", SchemaError,
             _bad({"type": "object", "properties": {("p%d" % i): {"type": "boolean"} for i in range(33)}}))
check_raises("reject/too many options", SchemaError,
             _bad({"type": "object", "properties": {"a": {"type": "string", "enum": ["v%d" % i for i in range(33)]}}}))
for colliding in ([1, "1"], [None, "null"], [True, "true"]):
    check_raises("reject/colliding enum %r" % colliding, SchemaError,
                 _bad({"type": "object", "properties": {"x": {"enum": colliding}}}))
try:
    questions_from_json_schema({"type": "object", "properties": {"x": {"enum": [1, "1"]}}})
except SchemaError as exc:
    check("reject/colliding enum names the field", str(exc),
          "properties.x: enum values produce duplicate choice labels")
# Repeated enum values must be rejected for booleans as they are for other labels.
for repeated in ([True, False, True], [False, True, False], [True, False, False, True],
                 [True, True], [False, False], ["a", "b", "a"]):
    check_raises("reject/repeated enum value %r" % (repeated,), SchemaError,
                 _bad({"type": "object", "properties": {"x": {"enum": repeated}}}))
try:
    questions_from_json_schema({"type": "object", "properties": {"x": {"enum": [True, False, True]}}})
except SchemaError as exc:
    check("reject/repeated boolean enum names the field and the same rule", str(exc),
          "properties.x: enum values produce duplicate choice labels")
# Distinct two-valued boolean enums still map to a noul in either order.
for honest in ([True, False], [False, True]):
    check("accept/two-valued boolean enum %r is still a noul" % (honest,),
          questions_from_json_schema({"type": "object", "properties": {"x": {"enum": honest}}})
          ["x"]["type"], "noul")
# A JSON 'enum' is an array. A bare scalar used to leak TypeError from len(), and a bare string
# silently split into per-character options; both must now raise a SchemaError naming the path.
for scalar in (5, 1.5, True, None, "abc"):
    check_raises("reject/non-array enum %r" % (scalar,), SchemaError,
                 _bad({"type": "object", "properties": {"x": {"enum": scalar}}}))
try:
    questions_from_json_schema({"type": "object", "properties": {"x": {"enum": "abc"}}})
except SchemaError as exc:
    check("reject/non-array enum names the field and type", str(exc),
          "properties.x: 'enum' must be an array of values, got str")
# The same guard the `allOf` branch already applies to its wrapper, `anyOf`/`oneOf` did not: a
# non-array union leaked `TypeError: 'int' object is not iterable` (and a `bool`, which subclasses
# `int`, leaked `TypeError: 'bool' object is not iterable`) instead of the path-naming SchemaError
# the module raises for every other malformed property. Both must now reject as an unsupported schema.
for nonarray in (3, 1.5, True, False):
    check_raises("reject/non-array union %s %r" % ("anyOf", nonarray), SchemaError,
                 _bad({"type": "object", "properties": {"x": {"anyOf": nonarray}}}))
    check_raises("reject/non-array union %s %r" % ("oneOf", nonarray), SchemaError,
                 _bad({"type": "object", "properties": {"x": {"oneOf": nonarray}}}))
try:
    questions_from_json_schema({"type": "object", "properties": {"x": {"anyOf": 3}}})
except SchemaError as exc:
    check("reject/non-array union names the field and shows the schema", str(exc),
          "properties.x: unsupported schema {'anyOf': 3}")
# Positive control: a real one-non-null-branch union still unwraps (the guard is not over-strict).
check("accept/optional anyOf still maps",
      questions_from_json_schema(
          {"type": "object", "properties": {"x": {"anyOf": [{"type": "boolean"}, {"type": "null"}]}}}
      )["x"]["type"], "noul")
check_raises("reject/non-object root", SchemaError, _bad({"type": "array"}))
check_raises("reject/empty properties", SchemaError, _bad({"type": "object", "properties": {}}))


# --------------------------------------------------------------- decide
class FakeRunner:
    def __init__(self, answers):
        self.answers = answers
        self.calls = []

    def predict(self, state, questions, **kwargs):
        self.calls.append({"state": state, "questions": questions, "kwargs": kwargs})
        return {"answers": self.answers, "usage": {"input_tokens": 1, "output_tokens": 0},
                "routing": {"model": "english"}}


runner = FakeRunner(ANSWERS)
out = decide(runner, "some state", schema=SCHEMA)
check("decide/values", out["department"], "billing")
check("decide/builds questions", runner.calls[0]["questions"]["department"]["type"], "choice")
check("decide/forwards state", runner.calls[0]["state"], "some state")

details = decide(runner, "some state", schema=SCHEMA, return_details=True)
check("decide/details confidence", details.confidence["department"], 0.9)
check("decide/details noul probabilities", details.probabilities["needs_human"], {"false": 0.2, "true": 0.8})
check("decide/details usage", details.usage, {"input_tokens": 1, "output_tokens": 0})
check("decide/details routing", details.routing, {"model": "english"})

# The same non-dict answer reaches decide through a runner, not only through answers_to_json:
# `decide` projects onto the schema and builds the DecisionResult from the very same answer objects
# the confidence gate walks. Before the fix both `decide` and `return_details` raised AttributeError
# on a field whose answer was not a dict.
mixed_answers = dict(ANSWERS, department="oops")
runner = FakeRunner(mixed_answers)
out = decide(runner, "some state", schema=SCHEMA)
check_true("decide/non-dict answer omits the field, rest intact",
           "department" not in out and out["urgency"] == 2 and out["needs_human"] is True)
details = decide(FakeRunner(mixed_answers), "some state", schema=SCHEMA, return_details=True)
check_true("decide/details a non-dict answer reports no confidence",
           "department" not in details.confidence and "department" not in details.probabilities)
check("decide/details valid answers still report confidence beside it",
       details.confidence["needs_human"], 0.8)

# The same rule reaches the detail maps: `confidence` and `noul` are read through `float()` there
# too, so a null or a hex string crashed `decide(..., return_details=True)` while the missing key
# defaulted to 0.0. The default is now the answer for an unreadable payload as well, and a numeric
# string Python's `float()` reads still reports its value.
NULL_DETAILS = decide(FakeRunner({"flag": {"type": "noul", "noul": None, "confidence": None}}),
                      "some state", schema={"type": "object", "properties": {
                          "flag": {"type": "boolean"}}}, return_details=True)
check("details/unreadable noul projects no value", NULL_DETAILS.values, {})
check("details/unreadable confidence defaults to 0.0", NULL_DETAILS.confidence["flag"], 0.0)
check("details/unreadable noul reports a missing payload's pair",
      NULL_DETAILS.probabilities["flag"], {"false": 1.0, "true": 0.0})
HEX_DETAILS = decide(FakeRunner({"flag": {"type": "noul", "noul": 0.5, "confidence": "0x10"}}),
                     "some state", schema={"type": "object", "properties": {
                         "flag": {"type": "boolean"}}}, return_details=True)
check("details/hex confidence is not read as 16", HEX_DETAILS.confidence["flag"], 0.0)
TEXT_DETAILS = decide(FakeRunner({"flag": {"type": "noul", "noul": 0.5, "confidence": "1_0"}}),
                      "some state", schema={"type": "object", "properties": {
                          "flag": {"type": "boolean"}}}, return_details=True)
check("details/numeric text confidence is read like float()", TEXT_DETAILS.confidence["flag"], 10.0)

# An off-option choice is omitted from the projected VALUES but kept in the detail maps: unlike a
# non-dict entry (omitted from all four), it is a real answer the model gave, and its confidence
# and probabilities are what diagnose the mismatch. The TS port's detailsOf does the same.
OFF_OPTION = {
    "flag": {"type": "choice", "choice": "true", "confidence": 0.9, "answer_confidence": 0.9,
             "probabilities": {"false": 0.1, "true": 0.9}},
    "dept": {"type": "choice", "choice": "billing", "confidence": 0.8, "answer_confidence": 0.8,
             "probabilities": {"billing": 0.8, "sales": 0.2}},
}
OFF_OPTION_SCHEMA = {"type": "object", "properties": {
    "flag": {"const": False}, "dept": {"enum": ["billing", "sales"]}}}
off_det = decide(FakeRunner(OFF_OPTION), "s", schema=OFF_OPTION_SCHEMA, return_details=True)
check("decide/off-option choice omitted from values", off_det.values, {"dept": "billing"})
check("decide/off-option choice keeps confidence", off_det.confidence["flag"], 0.9)
check("decide/off-option choice keeps answer_confidence", off_det.answer_confidence["flag"], 0.9)
check("decide/off-option choice keeps probabilities",
      off_det.probabilities["flag"], {"false": 0.1, "true": 0.9})

runner = FakeRunner({"a": {"type": "noul", "noul": 0.9, "confidence": 0.9}})
out = decide(runner, "s", questions={"a": {"type": "noul", "instructions": "?"}})
# The pass-through is the raw answer, and no `min_confidence` was passed, so it comes back exactly
# as the runner produced it -- the gate adds nothing to a call it was not asked to gate.
check("decide/questions pass-through returns answers", out,
      {"a": {"type": "noul", "noul": 0.9, "confidence": 0.9}})

check_raises("decide/requires schema or questions", ValueError, lambda: decide(runner, "s"))
check_raises("decide/rejects both", ValueError, lambda: decide(runner, "s", schema=SCHEMA, questions={}))

# kwargs are forwarded to predict
runner = FakeRunner(ANSWERS)
decide(runner, "s", schema=SCHEMA, hooks_raise=False)
check("decide/forwards predict kwargs", runner.calls[0]["kwargs"], {"hooks_raise": False})

# --------------------------------------------------------------- min_confidence abstention (#361)
# Default behavior unchanged: all fields project normally when min_confidence is omitted
runner_default = FakeRunner(ANSWERS)
out_default = decide(runner_default, "s", schema=SCHEMA)
check("decide/default department unchanged", out_default["department"], "billing")
check("decide/default urgency unchanged", out_default["urgency"], 2)
check("decide/default needs_human unchanged", out_default["needs_human"], True)
check("decide/default priority unchanged", out_default["priority"], 2)
check_true("decide/default has no low_confidence flags",
           not any(a.get("low_confidence") for a in ANSWERS.values()))

# With min_confidence=0.85: answers below 0.85 project as None, raw confidence preserved
runner_gated = FakeRunner({k: dict(v) for k, v in ANSWERS.items()})
out_gated = decide(runner_gated, "s", schema=SCHEMA, min_confidence=0.85)
check("decide/gated high-confidence field kept", out_gated["department"], "billing")
check("decide/gated low-confidence score becomes None", out_gated["urgency"], None)
check("decide/gated low-confidence noul becomes None", out_gated["needs_human"], None)
check("decide/gated low-confidence choice becomes None", out_gated["priority"], None)

# With return_details=True, details keep raw confidence and answers dict
runner_det = FakeRunner({k: dict(v) for k, v in ANSWERS.items()})
det = decide(runner_det, "s", schema=SCHEMA, min_confidence=0.85, return_details=True)
check("decide/details values has None for low conf", det.values["urgency"], None)
check("decide/details raw confidence preserved", det.confidence["urgency"], 0.5)
check_true("decide/details answers flag set", det.answers["urgency"].get("low_confidence") is True)
check("decide/details high conf value kept", det.values["department"], "billing")
check_true("decide/details high conf flag unset", det.answers["department"].get("low_confidence") is not True)

# --------------------------------------------------------------------- answer_confidence
# The decision: "which of my structured decisions are safe to automate?" is answered by filtering
# the details artifact, so the number that filter reads has to be the one the gate uses.
#
# `DecisionResult.confidence` is built from the answer's `confidence` field, which is normalized
# entropy: `laya/common.py` calls it "not calibrated: it is not what temperature scaling fits and
# not what the reported ECE measures", `tests/test_confidence.py` pins that a two-option
# distribution reads 0.90 on a `noul` and 0.53 on an equivalent `choice`, and #394 is an open issue
# saying a confidence threshold does not transfer across option counts -- which is the entropy
# definition's failure mode, since `log(k)` is in the denominator.
#
# So a caller filtering `details.confidence` to decide what to escalate filters on a different
# quantity from the one `min_confidence` compares against, and on one that moves with the shape of
# the question rather than with how right the answer is.
#
# Terminology, deliberately careful: `answer_confidence` is `max(p)`, the quantity calibration
# fits and every calibration figure is computed on, and the quantity the gate is defined against.
# That makes it the right number to *filter* on. It is NOT a claim that the number is right --
# "about c of the answers returned at c are correct" holds only after temperatures are fitted and
# validated for that checkpoint and question shape, and the shipped checkpoints are over-confident
# as shipped (README, Calibration).
CAL = {"department": {"type": "choice", "choice": "billing", "confidence": 0.30, "answer_confidence": 0.95},
       "urgency": {"type": "score", "score": 2.0, "confidence": 0.90, "answer_confidence": 0.40,
                   "probabilities": {"0": 0.1, "1": 0.5, "2": 0.4}, "legend": {}}}
cal_det = decide(FakeRunner(CAL), "s", schema=SCHEMA, return_details=True)

# The two numbers differ on the same field, which is the whole point: the entropy value ranks
# `urgency` above `department` and max(p) reverses it.
check_true("details/the two confidences really do disagree",
           cal_det.confidence["department"] < cal_det.confidence["urgency"])
check_true("details/…and answer_confidence reverses that order",
           cal_det.answer_confidence["department"] > cal_det.answer_confidence["urgency"])
check("details/answer_confidence is reported per field", cal_det.answer_confidence["department"], 0.95)

# The name means what it says, so a caller that sorts by it sorts on the same quantity the gate
# and the eval harness use.
check("details/entropy field is left exactly as it was", cal_det.confidence["department"], 0.30)

# A field with no usable answer_confidence is `None`, not 0.0. `confidence` defaults to 0.0, so
# today an absent confidence and a genuinely zero one are the same value, and a caller filtering on
# "below 0.4, escalate" escalates both without being able to tell why.
NO_CONF = {"department": {"type": "choice", "choice": "billing", "confidence": 0.0}}
no_det = decide(FakeRunner(NO_CONF), "s", schema=SCHEMA, return_details=True)
check("details/absent answer_confidence is None, not 0.0", no_det.answer_confidence["department"], None)
check_true("details/…and stays distinct from a reported zero",
           no_det.answer_confidence["department"] is not cal_det.answer_confidence["urgency"])

# A `bool` is not a confidence, and a NaN is not a decision.
BAD_CONF = {"department": {"type": "choice", "choice": "billing", "answer_confidence": True}}
bad_det = decide(FakeRunner(BAD_CONF), "s", schema=SCHEMA, return_details=True)
check("details/a bool is not reported as a confidence", bad_det.answer_confidence["department"], None)
NAN_CONF = {"department": {"type": "choice", "choice": "billing", "answer_confidence": float("nan")}}
nan_det = decide(FakeRunner(NAN_CONF), "s", schema=SCHEMA, return_details=True)
check("details/a NaN is not reported as a confidence", nan_det.answer_confidence["department"], None)

# Every field is accounted for, so a caller can iterate `answer_confidence` without a KeyError on
# a field the model did not answer.
check_true("details/one entry per field", set(cal_det.answer_confidence) == set(CAL))

# Direct projection with low_confidence: True in answer
answers_with_flag = {
    "department": {"type": "choice", "choice": "billing", "confidence": 0.4, "low_confidence": True},
    "urgency": {"type": "score", "score": 2.0, "confidence": 0.9, "probabilities": {"0": 0.0, "1": 0.1, "2": 0.9}, "legend": {}},
}
proj = answers_to_json(answers_with_flag, SCHEMA)
check("project/flagged answer becomes None", proj["department"], None)
check("project/unflagged answer keeps value", proj["urgency"], 2)

# Invalid min_confidence validation
check_raises("decide/rejects min_confidence > 1", ValueError,
             lambda: decide(runner, "s", schema=SCHEMA, min_confidence=1.2))
check_raises("decide/rejects min_confidence < 0", ValueError,
             lambda: decide(runner, "s", schema=SCHEMA, min_confidence=-0.1))
check_raises("decide/rejects bool min_confidence", ValueError,
             lambda: decide(runner, "s", schema=SCHEMA, min_confidence=True))
check_raises("decide/rejects str min_confidence", ValueError,
             lambda: decide(runner, "s", schema=SCHEMA, min_confidence="0.85"))


# --------------------------------------------------------------- decide_batch
class FakeBatchRunner:
    """predict_batch(states, questions, **kwargs) like Agent's/Router's: one
    result dict per state, in input order."""

    def __init__(self, answers_by_state):
        self.answers_by_state = answers_by_state
        self.calls = []

    def predict_batch(self, states, questions, **kwargs):
        self.calls.append({"states": states, "questions": questions, "kwargs": kwargs})
        # like Router.predict_batch: empty answers only for a state that was
        # genuinely skipped by a hook -- the fake keys them off an unknown text.
        return [{"answers": self.answers_by_state.get(s, {}), "routing": {"model": "english"}}
                for s in states]


STATES = ["first ticket", "second ticket"]
BATCH_ANSWERS = {
    "first ticket": ANSWERS,
    "second ticket": {
        "department": {"type": "choice", "choice": "sales", "confidence": 0.8,
                       "probabilities": {"billing": 0.0, "support": 0.1, "sales": 0.9}},
        "urgency": {"type": "score", "score": 0.4, "confidence": 0.5,
                    "probabilities": {"0": 0.7, "1": 0.2, "2": 0.1}},
        "needs_human": {"type": "noul", "noul": 0.1, "confidence": 0.8},
        "priority": {"type": "choice", "choice": "1", "confidence": 0.6,
                    "probabilities": {"1": 0.6, "2": 0.3, "3": 0.1}},
    },
}

batch_runner = FakeBatchRunner(BATCH_ANSWERS)
outs = decide_batch(batch_runner, STATES, schema=SCHEMA)
check("batch/one predict_batch call", len(batch_runner.calls), 1)
check("batch/states forwarded", batch_runner.calls[0]["states"], STATES)
check("batch/questions planned once", batch_runner.calls[0]["questions"],
      {f.name: f.question for f in plan_from_json_schema(SCHEMA)})
check("batch/input order", [o["department"] for o in outs], ["billing", "sales"])
check("batch/projection matches decide", outs[0], decide(FakeRunner(ANSWERS), "x", schema=SCHEMA))
check("batch/per-state values", outs[1],
      {"department": "sales", "urgency": 0, "needs_human": False, "priority": 1})

# Call-level keywords ride through to predict_batch -- but only the ones a real runner declares.
# `lang`/`max_len` are Agent- and ONNXAgent-side keywords, so they are valid here for the Agent
# convention and are per-request keys for the Router convention below. `model=` is only the second.
batch_runner = FakeBatchRunner(BATCH_ANSWERS)
decide_batch(batch_runner, STATES, schema=SCHEMA, batch_size=4, lang="en")
check("batch/forwards predict kwargs", batch_runner.calls[0]["kwargs"],
      {"batch_size": 4, "lang": "en"})

# No runner takes model= as a call-level keyword: the docstring used to list it among the keywords
# forwarded to predict_batch, and this suite used to assert that forwarding -- against a fake whose
# **kwargs absorbs anything. Bound against the real signatures instead, which loads no checkpoint.
from laya.agent import Agent  # noqa: E402
from laya.onnx_agent import ONNXAgent  # noqa: E402
from laya.structured import _ROUTER_REQUEST_KEYS  # noqa: E402

for _cls in (Agent, ONNXAgent, laya.Router):
    check_raises("batch/%s.predict_batch rejects model=" % _cls.__name__, TypeError,
                 lambda _cls=_cls: inspect.signature(_cls.predict_batch).bind(
                     None, STATES, {}, model="english"))
check_true("batch/model is one of the router's per-request keys",
           "model" in _ROUTER_REQUEST_KEYS)


class StrictAgentRunner:
    """An ``Agent``-shaped ``predict_batch``: the keywords it names and no ``**kwargs`` to swallow
    the rest. That is what makes ``model=`` an error a caller meets, not a silent extra argument."""

    def __init__(self, answers):
        self.answers = answers
        self.calls = []

    def predict_batch(self, states, questions, batch_size=None, lang=None, hooks=None):
        self.calls.append({"states": list(states), "kwargs": {"batch_size": batch_size,
                                                             "lang": lang, "hooks": hooks}})
        return [{"answers": self.answers[s], "routing": {"model": "english"}} for s in states]


# Only half of the asymmetry is new here: `decide_batch` gives a Router-like runner the opposite
# answer, because it copies `model=` onto every request instead of passing it as a keyword, and main
# already pins that as "batch/router model= reaches a registered checkpoint".
try:
    decide_batch(StrictAgentRunner(BATCH_ANSWERS), STATES, schema=SCHEMA, model="english")
    _model_error = None
except TypeError as _e:
    _model_error = str(_e)
check("batch/agent-like decide_batch rejects model=",
      "'model'" in (_model_error or ""), True)
_strict = StrictAgentRunner(BATCH_ANSWERS)
check("batch/agent-like decide_batch keeps the keywords it does declare",
      decide_batch(_strict, STATES, schema=SCHEMA, batch_size=4, lang="en"), outs)
check("batch/and the declared keywords reach predict_batch as keywords",
      _strict.calls[0]["kwargs"], {"batch_size": 4, "lang": "en", "hooks": None})

# return_details: one DecisionResult per state with the usual fields
details = decide_batch(FakeBatchRunner(BATCH_ANSWERS), STATES, schema=SCHEMA, return_details=True)
check_true("batch/details are DecisionResult", all(isinstance(d, laya.DecisionResult) for d in details))
check("batch/details values", [d.values["department"] for d in details], ["billing", "sales"])
check("batch/details confidence", details[0].confidence["department"], 0.9)
check("batch/details routing", details[0].routing, {"model": "english"})

# questions= is the raw-answers pass-through, exactly like decide()
raw = decide_batch(FakeBatchRunner({"a": {"x": {"type": "noul", "noul": 0.9, "confidence": 0.9}}}),
                   ["a"], questions={"x": {"type": "noul", "instructions": "?"}})
check("batch/questions pass-through", raw,
      [{"x": {"type": "noul", "noul": 0.9, "confidence": 0.9}}])


class FakeRouterLike:
    """predict_batch(requests, **kwargs) like Router's: one request dict per
    state (no positional questions), routed through route_batch."""

    def __init__(self, answers_by_state):
        self.answers_by_state = answers_by_state
        self.calls = []

    def route_batch(self, requests):
        return [{"model": "english"} for _ in requests]

    def predict_batch(self, requests, **kwargs):
        self.calls.append({"requests": requests, "kwargs": kwargs})
        return [{"answers": self.answers_by_state.get(r["state"], {}),
                 "routing": {"model": "english"}} for r in requests]


router_like = FakeRouterLike(BATCH_ANSWERS)
router_outs = decide_batch(router_like, STATES, schema=SCHEMA, batch_size=3)
expected_questions = {f.name: f.question for f in plan_from_json_schema(SCHEMA)}
check("batch/router one call", len(router_like.calls), 1)
check("batch/router request dicts", [r["state"] for r in router_like.calls[0]["requests"]], STATES)
check("batch/router questions per request",
      all(r["questions"] == expected_questions for r in router_like.calls[0]["requests"]), True)
check("batch/router kwargs forwarded", router_like.calls[0]["kwargs"], {"batch_size": 3})
check("batch/router projection matches agent path", router_outs, outs)


# A real Router, not a fake that takes **kwargs: Router.predict_batch reads model/task/lang/
# lang_guess/max_len/head_max_len off each request and has no such keywords, so forwarding them
# whole raised TypeError and `decide_batch(model=...)` could not pin a checkpoint at all -- the
# only way to reach a registered one, since those are never auto-routed.
class StubCheckpoint:
    """An attached agent that answers every state and records how it was called."""

    def __init__(self, name):
        self.name, self.calls = name, []

    def predict_batch(self, states, questions, **kwargs):
        self.calls.append({"states": list(states), "kwargs": kwargs})
        return [{"model": "laya-rl-agent", "usage": {"input_tokens": 1, "output_tokens": 0},
                 "answers": BATCH_ANSWERS[s]} for s in states]

    def system_one(self, state, questions, **kwargs):
        return self.predict_batch([state], questions, **kwargs)[0]

    predict = system_one


def stub_router():
    router = laya.Router()
    stubs = {name: StubCheckpoint(name) for name in ("english", "multilingual")}
    for name, stub in stubs.items():
        router.attach(name, stub)
    return router, stubs


for pin in ({"model": "multilingual"}, {"model": "ml"}, {"lang": "de"}, {"lang_guess": "de"}):
    router, stubs = stub_router()
    try:
        pinned = router.decide_batch(STATES, schema=SCHEMA, **pin)
    except TypeError as e:
        pinned = repr(e)
    check("batch/router %s answers every state on that checkpoint" % pin,
          (pinned, [c["states"] for c in stubs["multilingual"].calls], stubs["english"].calls),
          (outs, [STATES], []))

router, stubs = stub_router()
try:
    router.decide_batch(STATES, schema=SCHEMA, model="english", max_len=256, head_max_len=128, batch_size=2)
    seen = stubs["english"].calls[0]["kwargs"]
    seen = {k: seen.get(k) for k in ("max_len", "head_max_len", "batch_size")}
except TypeError as e:
    seen = repr(e)
check("batch/router per-request budget and call-level batch_size both reach the agent", seen,
      {"max_len": 256, "head_max_len": 128, "batch_size": 2})

router, stubs = stub_router()
router.register("papers", "/models/papers")
papers = StubCheckpoint("papers")
router.attach("papers", papers)
try:
    pinned = router.decide_batch(STATES, schema=SCHEMA, model="papers")
except TypeError as e:
    pinned = repr(e)
check("batch/router model= reaches a registered checkpoint", (pinned, [c["states"] for c in papers.calls]),
      (outs, [STATES]))

router, stubs = stub_router()
check("batch/router decide_batch(model=) agrees with decide(model=)",
      [router.decide(s, schema=SCHEMA, model="multilingual") for s in STATES], outs)

# a string is a sequence of states only accidentally: refuse it like route_batch does
check_raises("batch/rejects string states", TypeError,
             lambda: decide_batch(FakeBatchRunner({}), "abc", schema=SCHEMA))
check_raises("batch/requires schema or questions", ValueError,
             lambda: decide_batch(FakeBatchRunner({}), ["a"]))
check_raises("batch/rejects both", ValueError,
             lambda: decide_batch(FakeBatchRunner({}), ["a"], schema=SCHEMA, questions={}))
check_raises("batch/rejects bad schema", SchemaError,
             lambda: decide_batch(FakeBatchRunner({}), ["a"],
                                  schema={"type": "object", "properties": {"s": {"type": "string"}}}))


class NoBatchRunner(FakeRunner):
    pass  # has predict() but no predict_batch


check_raises("batch/runner without predict_batch", TypeError,
             lambda: decide_batch(NoBatchRunner(ANSWERS), ["a"], schema=SCHEMA))

# a runner that answers nothing (hook-skipped states surface as empty values)
noop_runner = FakeBatchRunner({})
check("batch/skipped states", decide_batch(noop_runner, ["unmatched"], schema=SCHEMA), [{}])
check("batch/noop still batches", len(noop_runner.calls), 1)


# --------------------------------------------------------------- pydantic (optional)
try:
    from typing import Literal

    import pydantic

    class Ticket(pydantic.BaseModel):
        department: Literal["billing", "support", "sales"]
        urgency: Literal[0, 1, 2]
        needs_human: bool

    pq = questions_from_pydantic(Ticket)
    check("pydantic/choice", pq["department"]["type"], "choice")
    check("pydantic/int literal choice", pq["urgency"]["type"], "choice")
    check("pydantic/bool noul", pq["needs_human"]["type"], "noul")

    ticket = answer_to_pydantic(Ticket, {
        "department": {"type": "choice", "choice": "support", "confidence": 0.9, "probabilities": {}},
        "urgency": {"type": "choice", "choice": "1", "confidence": 0.6, "probabilities": {}},
        "needs_human": {"type": "noul", "noul": 0.7, "confidence": 0.7},
    })
    check("pydantic/instance", (ticket.department, ticket.urgency, ticket.needs_human),
          ("support", 1, True))

    class BooleanLiterals(pydantic.BaseModel):
        enabled: Literal[True]
        disabled: Literal[False]

    literal_questions = questions_from_pydantic(BooleanLiterals)
    check("pydantic/true literal has one option", literal_questions["enabled"].get("criteria"),
          {"true": None})
    check("pydantic/false literal has one option", literal_questions["disabled"].get("criteria"),
          {"false": None})
    literals = answer_to_pydantic(BooleanLiterals, {
        "enabled": {"type": "choice", "choice": "true"},
        "disabled": {"type": "choice", "choice": "false"},
    })
    check_true("pydantic/boolean literals preserve their values",
               literals.enabled is True and literals.disabled is False)
except ImportError:
    PASS.append("pydantic/skipped (not installed)")


# --------------------------------------------------------------- exports and methods
check("export/decide", callable(laya.decide), True)
check("export/decide_batch", callable(laya.decide_batch), True)
check("export/DecisionResult", hasattr(laya, "DecisionResult"), True)
check("method/Agent.decide", callable(getattr(laya.Agent, "decide", None)), True)
check("method/Agent.decide_batch", callable(getattr(laya.Agent, "decide_batch", None)), True)
check("method/Router.decide", callable(getattr(laya.Router, "decide", None)), True)
check("method/Router.decide_batch", callable(getattr(laya.Router, "decide_batch", None)), True)
from laya.onnx_agent import ONNXAgent  # noqa: E402

check("method/ONNXAgent.decide", callable(getattr(ONNXAgent, "decide", None)), True)


# --------------------------------------------------------------- nullable via anyOf (pydantic v2)
# Pydantic v2 renders Optional[X] as {"anyOf": [<X>, {"type": "null"}]}, the same nullable intent
# as the list form type:["string","null"]. Both must map to the underlying field, not raise.
NULLABLE = {
    "type": "object",
    "properties": {
        "dept": {"anyOf": [{"type": "string", "enum": ["billing", "sales"]}, {"type": "null"}],
                 "description": "Which team?"},
        "score": {"anyOf": [{"type": "integer", "minimum": 0, "maximum": 2}, {"type": "null"}]},
        "flag": {"anyOf": [{"type": "boolean"}, {"type": "null"}]},
    },
}
nq = questions_from_json_schema(NULLABLE)
check("nullable/anyOf enum is a choice", nq["dept"]["type"], "choice")
check("nullable/anyOf carries the outer description", nq["dept"]["instructions"], "Which team?")
check("nullable/anyOf bounded integer is a score", nq["score"]["type"], "score")
check("nullable/anyOf boolean is a noul", nq["flag"]["type"], "noul")
# oneOf is accepted the same way
check("nullable/oneOf enum is a choice",
      questions_from_json_schema(
          {"type": "object", "properties": {"a": {"oneOf": [{"enum": ["x", "y"]}, {"type": "null"}]}}}
      )["a"]["type"], "choice")
# a union of two real types stays ambiguous and is rejected
check_raises("nullable/two real branches rejected", SchemaError,
             _bad({"type": "object",
                   "properties": {"a": {"anyOf": [{"type": "boolean"}, {"type": "integer"}]}}}))
# Unsupported union members must not be dropped as if they were the null branch.
for unsupported in (True, False, 3, 1.5, "x", None, [{"type": "boolean"}]):
    for key in ("anyOf", "oneOf"):
        check_raises("reject/unsupported union branch %s %r" % (key, unsupported), SchemaError,
                     _bad({"type": "object",
                           "properties": {"a": {key: [unsupported, {"type": "boolean"}]}}}))
# Check the second position and the null branch too.
check_raises("reject/union branch that is not a schema, in second position", SchemaError,
             _bad({"type": "object", "properties": {"a": {"anyOf": [{"type": "boolean"}, True]}}}))
check_raises("reject/union of a non-schema and the null branch", SchemaError,
             _bad({"type": "object", "properties": {"a": {"anyOf": [True, {"type": "null"}]}}}))
check_raises("reject/union of only a non-schema", SchemaError,
             _bad({"type": "object", "properties": {"a": {"anyOf": [True]}}}))
try:
    questions_from_json_schema(
        {"type": "object", "properties": {"a": {"anyOf": [True, {"type": "boolean"}]}}})
except SchemaError as exc:
    check("reject/a non-schema union branch names the path and shows the branch", str(exc),
          "properties.a: unsupported schema {'anyOf': [True, {'type': 'boolean'}]}")
# Existing unsupported cases and supported Optional[...] forms keep their behavior.
try:
    questions_from_json_schema({"type": "object", "properties": {"a": {"anyOf": True}}})
except SchemaError as exc:
    check("reject/non-array union is still the unsupported-schema rejection", str(exc),
          "properties.a: unsupported schema {'anyOf': True}")
try:
    questions_from_json_schema(
        {"type": "object", "properties": {"a": {"anyOf": [{"type": "boolean"}, {"type": "integer"}]}}})
except SchemaError as exc:
    check("reject/two real branches still report the count", str(exc),
          "properties.a: only 'Optional[...]' unions (one non-null branch) are supported, got 2")
check("accept/Optional[bool] still maps after the branch guard", nq["flag"]["type"], "noul")
check("accept/Optional[Literal] still maps after the branch guard", nq["dept"]["type"], "choice")
check("accept/Optional[int] still maps after the branch guard", nq["score"]["type"], "score")
check("accept/Optional[ref] still maps after the branch guard",
      questions_from_json_schema(
          {"type": "object", "$defs": {"D": {"enum": ["x", "y"]}},
           "properties": {"a": {"anyOf": [{"$ref": "#/$defs/D"}, {"type": "null"}]}}}
      )["a"]["type"], "choice")


# --------------------------------------------------------------- local $ref (pydantic Enum)
# Pydantic renders every `Enum` field as `{"$ref": "#/$defs/<Name>"}` (v1 and draft-07 use
# `#/definitions/`, and wrap a described ref in a one-item `allOf`), so a local ref to an enum
# definition must plan as the enum it points at, with the property's own keys kept on top.
def _schema_with_defs(props, key="$defs"):
    return {"type": "object", "properties": props, key: {
        "Dept": {"enum": ["billing", "support"], "type": "string", "title": "Dept",
                 "description": "The team that owns it."},
        "Prio": {"enum": [0, 1, 2], "type": "integer", "title": "Prio"},
        "Alias": {"$ref": "#/%s/Prio" % key},
        "Node": {"type": "object", "properties": {"next": {"$ref": "#/%s/Node" % key}}},
        "Loop": {"$ref": "#/%s/Loop" % key},
        "Maybe": {"anyOf": [{"$ref": "#/%s/Maybe" % key}, {"type": "null"}]},
    }}


def _ref_error(prop, key="$defs"):
    try:
        plan_from_json_schema(_schema_with_defs({"a": prop}, key))
    except SchemaError as exc:
        return str(exc)
    return None


REFS = _schema_with_defs({
    "dept": {"$ref": "#/$defs/Dept"},
    "described": {"$ref": "#/$defs/Dept", "description": "Which team?"},
    "optional": {"anyOf": [{"$ref": "#/$defs/Dept"}, {"type": "null"}], "default": None,
                 "description": "Which team, if any?"},
    "wrapped": {"allOf": [{"$ref": "#/$defs/Dept"}], "description": "Which team (v1)?"},
    "prio": {"$ref": "#/$defs/Prio", "default": 0},
    "alias": {"$ref": "#/$defs/Alias"},
})
rq = questions_from_json_schema(REFS)
check("ref/enum definition is a choice", rq["dept"]["type"], "choice")
check("ref/enum labels come from the definition", list(rq["dept"]["criteria"]), ["billing", "support"])
# The definition's description is pydantic's copy of the enum docstring ("An enumeration." on v1
# when there is none): it describes the type, not this field, so it is not the question wording.
check("ref/definition's own description is not the wording", rq["dept"]["instructions"],
      "What is `dept`?")
check("ref/sibling description is the wording", rq["described"]["instructions"], "Which team?")
check("ref/Optional ref is a choice", rq["optional"]["type"], "choice")
check("ref/Optional ref carries the outer description", rq["optional"]["instructions"], "Which team, if any?")
check("ref/allOf-wrapped ref is a choice", rq["wrapped"]["type"], "choice")
check("ref/allOf-wrapped ref keeps the sibling description", rq["wrapped"]["instructions"], "Which team (v1)?")
check("ref/integer enum labels", list(rq["prio"]["criteria"]), ["0", "1", "2"])
check("ref/a ref to a ref resolves", list(rq["alias"]["criteria"]), ["0", "1", "2"])
check("ref/draft-07 #/definitions/ resolves",
      questions_from_json_schema(_schema_with_defs({"a": {"$ref": "#/definitions/Dept"}}, "definitions"))
      ["a"]["type"], "choice")
check("ref/allOf wraps an inline schema too",
      questions_from_json_schema({"type": "object", "properties": {"a": {"allOf": [{"type": "boolean"}]}}})
      ["a"]["type"], "noul")
rv = answers_to_json({"dept": {"choice": "support"}, "prio": {"choice": "2"}, "alias": {"choice": "1"}}, REFS)
check("ref/projects the definition's values", rv, {"dept": "support", "prio": 2, "alias": 1})
_before = repr(REFS)
plan_from_json_schema(REFS)
check("ref/planning does not mutate the schema", repr(REFS), _before)

check("ref/missing definition is rejected", _ref_error({"$ref": "#/$defs/Nope"}),
      "properties.a: $ref '#/$defs/Nope' does not resolve to an entry of this schema's '$defs' or 'definitions'")
check("ref/wrong definitions key is rejected", _ref_error({"$ref": "#/definitions/Dept"}),
      "properties.a: $ref '#/definitions/Dept' does not resolve to an entry of this schema's '$defs' or "
      "'definitions'")
check("ref/non-local ref is rejected", _ref_error({"$ref": "other.json#/$defs/Dept"}),
      "properties.a: $ref 'other.json#/$defs/Dept' does not resolve to an entry of this schema's '$defs' or "
      "'definitions'")
check("ref/a ref with no definitions at all is rejected", _ref_error({"$ref": "#/$defs/X"}, "unused"),
      "properties.a: $ref '#/$defs/X' does not resolve to an entry of this schema's '$defs' or 'definitions'")
check("ref/self-reference is rejected", _ref_error({"$ref": "#/$defs/Loop"}),
      "properties.a: $ref '#/$defs/Loop' is recursive; flatten the schema")
check("ref/recursion through Optional is rejected", _ref_error({"$ref": "#/$defs/Maybe"}),
      "properties.a: $ref '#/$defs/Maybe' is recursive; flatten the schema")
check("ref/an object definition is a nested object", _ref_error({"$ref": "#/$defs/Node"}),
      "properties.a: nested objects are not supported; flatten the schema")

# RFC 6901 escapes `/` as `~1` and `~` as `~0`; `~01` must decode to `~1`.
ESCAPED_REFS = {
    "type": "object",
    "$defs": {
        "a/b": {"enum": ["a", "b"]},
        "a~b": {"enum": ["c", "d"]},
        "~1": {"enum": ["tilde-one"]},
        "/": {"enum": ["slash"]},
    },
    "properties": {
        "slashed": {"$ref": "#/$defs/a~1b"},
        "tilded": {"$ref": "#/$defs/a~0b"},
        "ordered": {"$ref": "#/$defs/~01"},
    },
}
eq = questions_from_json_schema(ESCAPED_REFS)
check("ref/escape '~1' resolves a name holding '/'", eq["slashed"]["type"], "choice")
check("ref/escape '~1' keeps the definition's options", list(eq["slashed"]["criteria"]), ["a", "b"])
check("ref/escape '~0' resolves a name holding '~'", list(eq["tilded"]["criteria"]), ["c", "d"])
check("ref/'~01' decodes to '~1', not to '/'", list(eq["ordered"]["criteria"]), ["tilde-one"])
check("ref/escapes resolve under #/definitions/ too",
      list(questions_from_json_schema(
          {"type": "object", "definitions": {"a/b": {"enum": ["a", "b"]}},
           "properties": {"a": {"$ref": "#/definitions/a~1b"}}}
      )["a"]["criteria"]), ["a", "b"])
# Missing escaped names remain rejected, with the original ref in the error.
check("ref/an escaped name that is absent is still rejected", _ref_error({"$ref": "#/$defs/no~1such"}),
      "properties.a: $ref '#/$defs/no~1such' does not resolve to an entry of this schema's '$defs' or "
      "'definitions'")

try:
    import enum
    from typing import Optional

    import pydantic

    class Dept(str, enum.Enum):
        billing = "billing"
        support = "support"
        sales = "sales"

    class Prio(enum.IntEnum):
        low = 0
        high = 1

    class Colour(enum.Enum):
        red = "red"
        blue = "blue"

    class EnumTicket(pydantic.BaseModel):
        department: Dept = pydantic.Field(description="Which team should handle this?")
        prio: Prio
        colour: Colour
        backup: Optional[Dept] = None

    eq = questions_from_pydantic(EnumTicket)
    check("pydantic-enum/str Enum is a choice", eq["department"]["type"], "choice")
    check("pydantic-enum/Field description is the wording", eq["department"]["instructions"],
          "Which team should handle this?")
    check("pydantic-enum/labels are the member values", list(eq["department"]["criteria"]),
          ["billing", "support", "sales"])
    check("pydantic-enum/IntEnum is a choice", (eq["prio"]["type"], list(eq["prio"]["criteria"])),
          ("choice", ["0", "1"]))
    check("pydantic-enum/plain Enum is a choice", eq["colour"]["type"], "choice")
    check("pydantic-enum/Optional[Enum] is a choice", eq["backup"]["type"], "choice")

    enum_answers = {
        "department": {"type": "choice", "choice": "support", "confidence": 0.9, "probabilities": {}},
        "prio": {"type": "choice", "choice": "1", "confidence": 0.8, "probabilities": {}},
        "colour": {"type": "choice", "choice": "blue", "confidence": 0.8, "probabilities": {}},
    }
    et = answer_to_pydantic(EnumTicket, enum_answers)
    check("pydantic-enum/round trip to members", (et.department, et.prio, et.colour, et.backup),
          (Dept.support, Prio.high, Colour.blue, None))
    check_true("pydantic-enum/IntEnum comes back as the member", et.prio is Prio.high)
    et = answer_to_pydantic(EnumTicket, dict(enum_answers, backup={"type": "choice", "choice": "sales"}))
    check("pydantic-enum/Optional[Enum] answered", et.backup, Dept.sales)
    check("pydantic-enum/decide projects values",
          decide(FakeRunner(enum_answers), "s", schema=EnumTicket),
          {"department": "support", "prio": 1, "colour": "blue"})

    class Inner(pydantic.BaseModel):
        flag: bool

    class Outer(pydantic.BaseModel):
        inner: Inner

    try:
        questions_from_pydantic(Outer)
        FAIL.append("pydantic-enum/nested model: did not raise")
    except SchemaError as exc:
        check("pydantic-enum/nested model is still a nested object", str(exc),
              "properties.inner: nested objects are not supported; flatten the schema")
except ImportError:
    PASS.append("pydantic-enum/skipped (not installed)")


print("\n%d passed, %d failed" % (len(PASS), len(FAIL)))
for f in FAIL:
    print("  FAIL", f)
if not FAIL:
    print("all structured tests passed")
sys.exit(1 if FAIL else 0)
