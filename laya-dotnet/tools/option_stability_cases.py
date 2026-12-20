"""Shared cases and recorder for the model-free option-stability probe, `routing/option_stability_probe.json`.

`record()` runs Python's own `laya.hooks` (`make_variants`, `decide_reliability`, `calibrate_reliability`,
`OptionStabilityHook`, and the `random.Random` / CRC32 it seeds from) over the inputs below and returns what each
did, so a port is checked against the shipping code with no model. This file is SDK-neutral: it is the shared
corpus for the .NET and Rust ports, and each port keeps a verbatim copy. The reference root (the directory that
holds the `laya` package) must be on `sys.path`, as `dump_routing_golden.py` arranges.

Values JSON cannot state are written as `{"$float": "nan" | "inf" | "-inf"}` and `{"$int": "<digits>"}` (an integer
past float range); `decode()` turns them back into Python values, and a port reads them the same way. Floats and ints
are told apart by their JSON text (`1.0` is a float, `1` an int), which matters because Python's error texts print `%r`.

Sections of the probe:

- `constants`    ALL_VARIANTS, VARIANT_PRESETS and the id separator.
- `random`       `random.Random(seed)` for a seed list: the first raw 32-bit outputs, a digest of the first 1500 (past
                 the 624-word state refill, twice), and `shuffle()` of `range(n)` for several n.
- `variants`     `make_variants(labels, seed_key, ...)`: seeds, presets, include filters, the 624-word boundary, a NUL in
                 the seed, a seed made from `repr()` of a non-str state.
- `surrogates`   text holding a lone surrogate, written as code points because JSON text cannot carry one: `make_variants`
                 and a hook (state text or explicit seed) refuse it with Python's `UnicodeEncodeError` when the seed is encoded
                 as UTF-8, or do nothing wrong when no question is probed. A case with a surrogate is `python_only`: a Rust
                 `String` cannot hold one, so that port skips those cases and pins how many it skipped.
- `distinct_sort` `sorted()` of the distinct choice labels, by code point (a lone surrogate is a code point of its own), written as code
                 points. A case with a lone surrogate is `python_only`.
- `decide`       `decide_reliability(soft, accept, escalate)`.
- `calibrate`    `calibrate_reliability(scores, correct, ...)`: the pair or the exception (type and text).
- `constructor`  every `OptionStabilityHook(...)` refusal in the order Python checks, with the exact text, and the
                 values a valid construction keeps. `python_only` marks inputs a typed SDK cannot state.
- `runs`         full `on_predict_start` -> `on_predict_end` runs over a hand-built result, as `tests/test_option_stability.py`
                 does. A run records the questions after start, the results fed to the end hook, and the results after it.
                 The scorer is written in the original option space (`beliefs`), per question and variant name, then rendered
                 into whatever labels the variant showed, so the recorded answers are exactly what a model would return.
"""
import copy
import hashlib
import json
import random
import warnings
import zlib

# ============================================================================ encoding of values JSON cannot state


def decode(value):
    """`{"$float": ...}` / `{"$int": ...}` markers back to Python values, recursively."""
    if isinstance(value, dict):
        if set(value) == {"$float"}:
            return float(value["$float"])
        if set(value) == {"$int"}:
            return int(value["$int"])
        return {k: decode(v) for k, v in value.items()}
    if isinstance(value, list):
        return [decode(v) for v in value]
    return value


def _encode_floats(value):
    """Non-finite floats and ints past float range as the markers `decode` reads."""
    if isinstance(value, bool):
        return value
    if isinstance(value, float):
        if value != value:
            return {"$float": "nan"}
        if value in (float("inf"), float("-inf")):
            return {"$float": "inf" if value > 0 else "-inf"}
        return value
    if isinstance(value, int) and abs(value) > 2 ** 63:
        return {"$int": str(value)}
    if isinstance(value, (list, tuple)):
        return [_encode_floats(v) for v in value]
    if isinstance(value, dict):
        return {k: _encode_floats(v) for k, v in value.items()}
    return value


# ============================================================================ random.Random and CRC32
RANDOM_SEEDS = [0, 1, 42, 5489, 2 ** 31, 2 ** 32 - 1, 2 ** 32, 2 ** 32 + 1, 2 ** 63 + 12345, 2 ** 64 - 1,
                zlib.crc32(b"fixed-seed|ask"), zlib.crc32(b"batch|ask"), zlib.crc32(b"")]
RANDOM_SHUFFLE_SIZES = [2, 3, 4, 5, 10, 26, 27, 100]
RANDOM_DIGEST_COUNT = 1500
CRC_INPUTS = ["", "a", "seed|ask", "batch|q1", "a\u0000b", "caf\u00e9", "\u6211\u8fd9\u4e2a", "\U0001F600|x", "x" * 1000]

# ============================================================================ make_variants
LABELS_3 = ["a", "b", "c"]
LABELS_4 = ["north", "south", "east", "west"]
LABELS_26 = [chr(ord("a") + i) for i in range(26)]
LABELS_27 = [chr(ord("a") + i) for i in range(26)] + ["zz"]
LABELS_640 = ["opt%03d" % i for i in range(640)]

# (label, labels, seed_key, kwargs of make_variants)
MAKE_VARIANTS_CASES = [
    ("default", LABELS_3, "seed", {}),
    ("same seed again", LABELS_3, "seed", {}),
    ("other seed", LABELS_3, "other", {}),
    ("empty seed", LABELS_3, "", {}),
    ("two options, ten shuffles", ["x", "y"], "s", {"n_shuffles": 10}),
    ("fast preset", LABELS_3, "s", {"include": ["reversed", "letters_reversed"]}),
    ("include one shuffle and letters", LABELS_4, "s", {"include": ["shuffle2", "letters"]}),
    ("include none but the original", LABELS_4, "s", {"include": []}),
    ("include unknown names", LABELS_4, "s", {"include": ["nope"]}),
    ("no relabel", LABELS_3, "s", {"relabel": False}),
    ("no reorder", LABELS_4, "s", {"reorder": False}),
    ("no reorder, no relabel", LABELS_4, "s", {"reorder": False, "relabel": False}),
    ("no shuffles", LABELS_4, "s", {"n_shuffles": 0}),
    ("five shuffles", LABELS_4, "s", {"n_shuffles": 5}),
    ("single option", ["only"], "s", {}),
    ("no options", [], "s", {}),
    ("duplicate labels", ["a", "a", "b"], "s", {}),
    ("26 options relabel", LABELS_26, "s", {}),
    ("27 options never relabel", LABELS_27, "s", {}),
    ("640 options, one shuffle (past the 624-word state)", LABELS_640, "boundary", {"n_shuffles": 1, "relabel": False}),
    ("NUL in the seed", LABELS_4, "a\u0000b|ask", {}),
    ("NUL only", LABELS_4, "\u0000", {}),
    ("non-ASCII seed", LABELS_4, "caf\u00e9 \u6211|q", {}),
    ("astral seed", LABELS_4, "\U0001F600|q", {}),
    ("long seed", LABELS_4, "long " * 400, {}),
    ("seed from repr of a dict", LABELS_4, repr({"a": 1, "b": [1, 2.5, None, True]}) + "|ask", {}),
    ("seed from repr of a list", LABELS_4, repr([1, "two", 3.0]) + "|ask", {}),
    ("seed from repr of an int", LABELS_4, repr(7) + "|ask", {}),
    ("seed from repr of a float", LABELS_4, repr(2.5) + "|ask", {}),
    ("seed from repr of True", LABELS_4, repr(True) + "|ask", {}),
    ("seed from repr of None", LABELS_4, repr(None) + "|ask", {}),
]

# ============================================================================ lone surrogates
# (label, kind, code points). kind: "make_variants" (the seed key), "hook_state" (one text state), "hook_seed" (the hook's
# seed=). The hook cases ask one four-option choice question, except where the label says otherwise. A lone surrogate is never
# followed by a low one here, so a UTF-16 string holds the same code points as Python's.
SURROGATE_CASES = [
    ("seed: lone high surrogate", "make_variants", [0xD800]),
    ("seed: lone low surrogate", "make_variants", [0xDC00]),
    ("seed: surrogate after text", "make_variants", [97, 98, 0xD800, 99]),
    ("seed: low then high surrogate", "make_variants", [97, 0xDC00, 0xD800, 98]),
    ("seed: surrogate run of three", "make_variants", [0x20, 0xDFFF, 0xDC00, 0xDBFF, 0x20]),
    ("seed: two separate surrogates reports the first run", "make_variants", [97, 0xD800, 98, 0xDC00]),
    ("seed: surrogate at the end", "make_variants", [97, 0xDBFF]),
    ("seed: astral beside a surrogate", "make_variants", [0x1F600, 0xD800]),
    ("seed: astral alone is fine", "make_variants", [0x1F600, 97]),
    ("hook state: surrogate", "hook_state", [104, 105, 0xD800]),
    ("hook state: surrogate run", "hook_state", [0xDC00, 0xDC01, 0x20]),
    ("hook state: astral is fine", "hook_state", [0x1F600]),
    ("hook seed: surrogate", "hook_seed", [115, 0xD800, 100]),
    ("hook seed: astral is fine", "hook_seed", [0x1F600, 115]),
    ("hook state: surrogate but no question to probe", "hook_state_single_option", [104, 0xD800]),
    ("hook seed: surrogate with two states", "hook_seed_two_states", [0xD800]),
]

# ============================================================================ distinct_sort
# (label, labels as code points): Python sorts the distinct labels by code point.
SORT_CASES = [
    ("plain", [[98], [97], [98], [99]]),
    ("empty", []),
    ("one", [[0x1F600]]),
    ("astral after the last BMP point", [[0x1F600], [0xFFFF], [0xE000]]),
    ("astral first in UTF-16 order", [[0x10000], [0xFFFF]]),
    ("prefix sorts first", [[97, 98], [97], [98]]),
    ("lone high surrogate before a private-use point", [[0xE000], [0xD800]]),
    ("lone high before lone low", [[0xDC00], [0xD800]]),
    ("lone low after a high one", [[0xD800], [0xDC00]]),
    ("lone surrogate before an astral point", [[0x10000], [0xDFFF]]),
    ("lone surrogate inside a longer label", [[97, 0xD800], [97, 0xE000], [97]]),
]

# ============================================================================ decide_reliability
DECIDE_SOFT = [0.0, 0.3, 0.5, 0.6, 0.61, 0.6099999, 0.7, 0.77, 0.7699999, 0.9, 1.0]
DECIDE_CUTS = [(0.77, 0.61), (0.77, None), (None, 0.61), (None, None), (0.0, 0.0), (1.01, 0.0), (1.0, 1.0), (0.5, 0.5)]

# ============================================================================ calibrate_reliability
SCORES_12 = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.99]
CORRECT_12 = [False, False, False, True, False, True, False, True, True, True, True, True]
NAN = {"$float": "nan"}
INF = {"$float": "inf"}
NINF = {"$float": "-inf"}

# (label, scores, correct, kwargs of calibrate_reliability; the values may carry the markers `decode` reads)
CALIBRATE_CASES = [
    ("twelve examples, default targets", SCORES_12, CORRECT_12, {}),
    ("twelve examples, target 0.5", SCORES_12, CORRECT_12, {"target_accuracy": 0.5}),
    ("twelve examples, target 1.0", SCORES_12, CORRECT_12, {"target_accuracy": 1.0}),
    ("twelve examples, nothing escalates", SCORES_12, CORRECT_12, {"max_escalate_accuracy": 0.0}),
    ("twelve examples, escalate everything below", SCORES_12, CORRECT_12, {"max_escalate_accuracy": 1.0}),
    ("complete tied evidence accepts nothing", [0.9, 0.9], [True, False], {}),
    ("plain floats", [0.9, 0.4, 0.8], [True, False, True], {"target_accuracy": 1.0}),
    ("integer endpoints t=0 m=0", [0.0, 1.0], [False, True], {"target_accuracy": 0, "max_escalate_accuracy": 0}),
    ("integer endpoints t=1 m=1", [0.0, 1.0], [False, True], {"target_accuracy": 1, "max_escalate_accuracy": 1}),
    ("unsorted evidence", [0.9, 0.1, 0.5], [True, False, False], {}),
    ("lone correct row rounds up", [0.80006], [True], {"target_accuracy": 1.0}),
    ("nearby scores stay separable", [0.80001, 0.80002], [False, True], {"target_accuracy": 1.0}),
    ("exact ties cannot be split", [0.8, 0.8], [False, True], {"target_accuracy": 1.0}),
    ("duplicate scores enter as a group", [0.8, 0.8], [False, True], {"target_accuracy": 0.5}),
    ("zero and one retain their cuts", [0.0, 1.0], [False, True], {"target_accuracy": 1.0}),
    ("single wrong row", [0.5], [False], {}),
    ("all correct", [0.2, 0.4, 0.6], [True, True, True], {}),
    ("all wrong", [0.2, 0.4, 0.6], [False, False, False], {}),
    ("empty", [], [], {}),
    ("short labels", [0.9, 0.9], [True], {}),
    ("short scores", [0.9], [True, False], {}),
    ("empty labels", [0.9], [], {}),
    ("empty scores", [], [True], {}),
    ("NaN first", [NAN, 0.9], [False, True], {}),
    ("NaN last", [0.9, NAN], [True, False], {}),
    ("negative score", [0.9, -0.1], [True, False], {}),
    ("score above one", [0.9, 1.01], [True, False], {}),
    ("infinite score", [0.9, INF], [True, False], {}),
    ("negative infinite score", [0.9, NINF], [True, False], {}),
    ("bool score (python only)", [0.9, True], [True, False], {}),
    ("string score (python only)", [0.9, "0.9"], [True, False], {}),
    ("None score (python only)", [0.9, None], [True, False], {}),
    ("huge int score (python only)", [0.9, {"$int": "1" + "0" * 400}], [True, False], {}),
    ("integer score above one (python only)", [0.9, 2], [True, False], {}),
    ("target -0.1", [0.9], [False], {"target_accuracy": -0.1}),
    ("target 1.01", [0.9], [False], {"target_accuracy": 1.01}),
    ("target NaN", [0.9], [False], {"target_accuracy": NAN}),
    ("target inf", [0.9], [False], {"target_accuracy": INF}),
    ("target True (python only)", [0.9], [False], {"target_accuracy": True}),
    ("target string (python only)", [0.9], [False], {"target_accuracy": "0.9"}),
    ("max_escalate -0.1", [0.9], [False], {"max_escalate_accuracy": -0.1}),
    ("max_escalate 1.01", [0.9], [False], {"max_escalate_accuracy": 1.01}),
    ("max_escalate NaN", [0.9], [False], {"max_escalate_accuracy": NAN}),
    ("max_escalate None (python only)", [0.9], [False], {"max_escalate_accuracy": None}),
    ("target is checked before max_escalate", [0.9], [False], {"target_accuracy": -1.0, "max_escalate_accuracy": 2.0}),
    ("scores are checked after the targets", [2.0], [False], {"target_accuracy": -1.0}),
    ("label 0 (python only)", [0.9, 0.9], [True, 0], {}),
    ("label 1.0 (python only)", [0.9, 0.9], [True, 1.0], {}),
    ("label string (python only)", [0.9, 0.9], [True, "false"], {}),
    ("label None (python only)", [0.9, 0.9], [True, None], {}),
]

# ============================================================================ constructor refusals
DEFAULTS = {"accept": 0.8, "escalate": 0.6}


def K(**kw):
    """The keyword arguments of a hook: accept and escalate are required, so they default to a valid pair."""
    out = dict(DEFAULTS)
    out.update(kw)
    return out


BIG = {"$int": "1" + "0" * 400}
NBIG = {"$int": "-1" + "0" * 400}

# (label, kwargs, python_only) -- python_only: the SDK's types cannot state it (a str threshold, a bool count, a str
# seed given as an int, a wide integer threshold). A typed port skips those and pins how many it skipped.
CONSTRUCTOR_CASES = [
    ("valid defaults", K(), False),
    ("valid uncalibrated", {"accept": None, "escalate": None}, False),
    ("valid accept only", K(escalate=None), False),
    ("valid escalate only", K(accept=None), False),
    ("valid equal thresholds", K(accept=0.5, escalate=0.5), False),
    ("valid boundary thresholds", {"accept": 1.01, "escalate": 0.0}, False),
    ("valid integer thresholds", {"accept": 1, "escalate": 0}, False),
    ("valid zero accept", {"accept": 0.0, "escalate": 0.0}, False),
    ("valid everything", K(probes="all", n_shuffles=5, relabel=False, rename_max_options=2, variants="fast", seed="s"), False),
    # probes: string
    ("probes auto", K(probes="auto"), False),
    ("probes reorder", K(probes="reorder"), False),
    ("probes rename", K(probes="rename"), False),
    ("probes all", K(probes="all"), False),
    ("probes unknown string", K(probes="nonsense"), False),
    ("probes empty string", K(probes=""), False),
    ("probes wrong case", K(probes="Reorder"), False),
    # probes: sequence
    ("probes list", K(probes=["rename", "reorder"]), False),
    ("probes list with duplicates", K(probes=["rename", "reorder", "rename"]), False),
    ("probes empty list", K(probes=[]), False),
    ("probes one bad item", K(probes=["reorder", "bad"]), False),
    ("probes two bad items", K(probes=["bad", "worse"]), False),
    ("probes bad item that is a number (python only)", K(probes=[1]), True),
    ("probes a number (python only)", K(probes=5), True),
    ("probes a dict (python only)", K(probes={"reorder": 1}), True),
    # n_shuffles
    ("n_shuffles zero", K(n_shuffles=0), False),
    ("n_shuffles five", K(n_shuffles=5), False),
    ("n_shuffles negative", K(n_shuffles=-1), False),
    ("n_shuffles bool (python only)", K(n_shuffles=True), True),
    ("n_shuffles float (python only)", K(n_shuffles=2.5), True),
    ("n_shuffles string (python only)", K(n_shuffles="3"), True),
    # relabel
    ("relabel false", K(relabel=False), False),
    ("relabel string (python only)", K(relabel="yes"), True),
    ("relabel int (python only)", K(relabel=1), True),
    ("relabel None (python only)", K(relabel=None), True),
    # rename_max_options
    ("rename_max_options two", K(rename_max_options=2), False),
    ("rename_max_options 26", K(rename_max_options=26), False),
    ("rename_max_options one", K(rename_max_options=1), False),
    ("rename_max_options zero", K(rename_max_options=0), False),
    ("rename_max_options negative", K(rename_max_options=-5), False),
    ("rename_max_options bool (python only)", K(rename_max_options=True), True),
    ("rename_max_options float (python only)", K(rename_max_options=2.0), True),
    # variants
    ("variants full", K(variants="full"), False),
    ("variants fast", K(variants="fast"), False),
    ("variants None", K(variants=None), False),
    ("variants list", K(variants=["reversed", "letters"]), False),
    ("variants list with duplicates", K(variants=["letters", "reversed", "letters"]), False),
    ("variants all names", K(variants=["reversed", "shuffle1", "shuffle2", "shuffle3", "letters", "letters_reversed", "letters_shuffle"]), False),
    ("variants unknown preset", K(variants="invalid"), False),
    ("variants empty string", K(variants=""), False),
    ("variants empty list", K(variants=[]), False),
    ("variants one unknown name", K(variants=["reversed", "nope"]), False),
    ("variants two unknown names", K(variants=["nope", "also"]), False),
    ("variants a number (python only)", K(variants=5), True),
    ("variants bad item that is a number (python only)", K(variants=[1]), True),
    # accept
    ("accept above range", K(accept=1.5, escalate=0.5), False),
    ("accept just above range", K(accept=1.0100001, escalate=0.5), False),
    ("accept negative", K(accept=-0.1, escalate=0.0), False),
    ("accept NaN", K(accept=NAN), False),
    ("accept inf", K(accept=INF), False),
    ("accept -inf", K(accept=NINF), False),
    ("accept integer above range (python only)", K(accept=2), True),
    ("accept negative integer (python only)", K(accept=-1), True),
    ("accept wide integer (python only)", K(accept=BIG), True),
    ("accept wide negative integer (python only)", K(accept=NBIG), True),
    ("accept bool (python only)", K(accept=True), True),
    ("accept string (python only)", K(accept="0.8"), True),
    # escalate
    ("escalate above range", K(escalate=1.1), False),
    ("escalate negative", K(escalate=-0.1), False),
    ("escalate NaN", K(escalate=NAN), False),
    ("escalate inf", K(escalate=INF), False),
    ("escalate -inf", K(escalate=NINF), False),
    ("escalate integer above range (python only)", K(escalate=2), True),
    ("escalate wide integer (python only)", K(escalate=BIG), True),
    ("escalate wide negative integer (python only)", K(escalate=NBIG), True),
    ("escalate bool (python only)", K(escalate=True), True),
    ("escalate string (python only)", K(escalate="0.5"), True),
    # cross-check
    ("escalate greater than accept", K(accept=0.5, escalate=0.8), False),
    ("escalate barely greater than accept", K(accept=0.5, escalate=0.5000001), False),
    ("escalate greater than a lone accept of one", K(accept=0.0, escalate=0.1), False),
    # seed
    ("seed text", K(seed="s"), False),
    ("seed empty text", K(seed=""), False),
    ("seed None", K(seed=None), False),
    ("seed int (python only)", K(seed=5), True),
    ("seed float (python only)", K(seed=1.5), True),
    # order of the checks: probes, n_shuffles, relabel, rename_max_options, variants, accept, escalate, cross, seed
    ("order: probes before n_shuffles", K(probes="bad", n_shuffles=-1), False),
    ("order: n_shuffles before rename_max_options", K(n_shuffles=-1, rename_max_options=1), False),
    ("order: n_shuffles before relabel (python only)", K(n_shuffles=-1, relabel="x"), True),
    ("order: relabel before rename_max_options (python only)", K(relabel="x", rename_max_options=1), True),
    ("order: rename_max_options before variants", K(rename_max_options=1, variants="bad"), False),
    ("order: variants before accept", K(variants="bad", accept=5.5), False),
    ("order: accept before escalate", K(accept=5.5, escalate=5.5), False),
    ("order: escalate before the cross-check", K(accept=0.5, escalate=1.5), False),
    ("order: probes before accept", K(probes="bad", accept=5.5), False),
    ("order: accept range before finiteness", K(accept=INF, escalate=NAN), False),
]

# ============================================================================ full runs
Q_ASK = {"type": "choice", "instructions": "Which team?",
         "criteria": {"refund": "money back", "tech": "bug fix", "sales": "pricing"}}
Q_SCORE = {"type": "score", "instructions": "Rate?", "criteria": ["low", "high"]}
Q_NOUL = {"type": "noul", "instructions": "Yes or no?"}
Q_REVIEW = {"type": "choice", "instructions": "Is this review positive?",
            "criteria": {"A": "yes, the review is positive", "B": "no, the review is negative"}}
Q_ACTION = {"type": "choice", "instructions": "Choose action", "criteria": {"approve": None, "reject": None}}
Q_KEEP = {"type": "choice", "instructions": "Which action?",
          "criteria": {"keep": "keep request", "defer": "defer request"}}
Q_FOUR = {"type": "choice", "instructions": "Where?",
          "criteria": {"north": "up", "south": "down", "east": "right", "west": "left"}}
Q_BARE = {"type": "choice", "instructions": "Where?",
          "criteria": {"north": None, "south": None, "east": None, "west": None}}
Q_SINGLE = {"type": "choice", "instructions": "only one", "criteria": {"a": "only"}}
Q_NAN = {"type": "choice", "instructions": "pick", "criteria": {"A": NAN, "B": NAN}}


def Q_AB(a, b):
    """A choice whose option keys are already A and B, so a letters probe renders it again unless the descriptions differ."""
    return {"type": "choice", "instructions": "pick", "criteria": {"A": a, "B": b}}


Q_LIST = {"type": "choice", "instructions": "Action?", "criteria": ["approve", "reject"]}
Q_ONE_WORD = {"type": "choice", "instructions": "Pick", "criteria": {"x": "ex", "y": "why"}}
Q_27 = {"type": "choice", "instructions": "Pick one of many",
        "criteria": {lab: "option " + lab for lab in LABELS_27}}

STABLE = {"*": {"refund": 0.85, "tech": 0.075, "sales": 0.075}}
USAGE_ASK = {"input_tokens": 100, "output_tokens": 0, "truncated_at": [1], "options_for_choice": True,
             "tokens_per_option_at": 2}

# A run: label, ctor (hook kwargs), states, questions, beliefs, plus optional:
#   layout      the agent's `config["option_layout"]` (a MockAgent holds only its config); absent = no agent
#   usage       see USAGE_ASK; absent = an empty usage dict
#   flow        "normal" | "error" (start, on_error, end) | "empty" (results = []) | "none" (results never set)
#   shape       "list" (default) or "dict" (the single answer VegaAgent hands the end hook)
#   drop        indices into the post-start question keys whose answers are missing from every result
#   python_only true when the run uses an input a typed SDK cannot state
# `beliefs` is {question id: {variant name | "*": {original label: probability}}}, or a list of those, one per state.
RUN_CASES = [
    dict(label="single state, stable agent", ctor=K(accept=0.77, escalate=0.61, seed="fixed-seed"),
         states=["I want my money back."], questions={"ask": Q_ASK, "score_q": Q_SCORE, "noul_q": Q_NOUL},
         beliefs={"ask": STABLE}, usage=USAGE_ASK),
    dict(label="single state, fragile agent", ctor=K(accept=0.77, escalate=0.61, seed="fixed-seed"),
         states=["test"], questions={"ask": Q_ASK},
         beliefs={"ask": {"original": {"refund": 0.9, "tech": 0.05, "sales": 0.05},
                          "reversed": {"tech": 0.8, "refund": 0.1, "sales": 0.1},
                          "*": {"sales": 0.7, "refund": 0.2, "tech": 0.1}}}),
    dict(label="single state, mixed stability", ctor=K(accept=0.77, escalate=0.61, seed="mixed"),
         states=["t"], questions={"ask": Q_ASK},
         beliefs={"ask": {"original": {"refund": 0.6, "tech": 0.3, "sales": 0.1},
                          "reversed": {"refund": 0.55, "tech": 0.25, "sales": 0.2},
                          "shuffle1": {"tech": 0.5, "refund": 0.3, "sales": 0.2},
                          "shuffle2": {"refund": 0.45, "sales": 0.35, "tech": 0.2},
                          "letters": {"tech": 0.4, "refund": 0.35, "sales": 0.25},
                          "*": {"refund": 0.5, "sales": 0.3, "tech": 0.2}}}),
    dict(label="single state, seed from the state text", ctor=K(accept=0.77, escalate=0.61),
         states=["I want my money back."], questions={"ask": Q_ASK}, beliefs={"ask": STABLE}),
    dict(label="two states, batch seed", ctor=K(accept=0.77, escalate=0.61),
         states=["s1", "s2"], questions={"ask": Q_ASK},
         beliefs=[{"ask": STABLE},
                  {"ask": {"original": {"refund": 0.6, "tech": 0.3, "sales": 0.1}, "*": {"tech": 0.5, "refund": 0.3, "sales": 0.2}}}]),
    dict(label="two states, explicit seed", ctor=K(accept=0.77, escalate=0.61, seed="batch-test"),
         states=["s1", "s2"], questions={"ask": Q_ASK}, beliefs={"ask": STABLE}),
    dict(label="no states, batch seed", ctor=K(accept=0.77, escalate=0.61), states=[], questions={"ask": Q_ASK},
         beliefs={"ask": STABLE}),
    dict(label="uncalibrated", ctor={"accept": None, "escalate": None, "seed": "fixed-seed"},
         states=["I want my money back."], questions={"ask": Q_ASK},
         beliefs={"ask": {"*": {"refund": 0.85}}}),
    dict(label="accept only", ctor=K(escalate=None, seed="fixed-seed"),
         states=["x"], questions={"ask": Q_ASK}, beliefs={"ask": {"*": {"refund": 0.5, "tech": 0.3, "sales": 0.2}}}),
    dict(label="escalate only", ctor=K(accept=None, seed="fixed-seed"),
         states=["x"], questions={"ask": Q_ASK}, beliefs={"ask": {"*": {"refund": 0.5, "tech": 0.3, "sales": 0.2}}}),
    # layout-aware probes (#635, #951)
    dict(label="parallel layout runs rename only", ctor=K(accept=0.77, escalate=0.61, seed="fixed-seed"), layout="parallel",
         states=["test parallel"], questions={"ask": Q_ASK}, beliefs={"ask": {"*": {"refund": 0.9}}}),
    dict(label="parallel layout, relabel off, runs nothing", ctor=K(accept=0.77, escalate=0.61, relabel=False), layout="parallel",
         states=["x"], questions={"ask": Q_ASK}, beliefs={"ask": STABLE}),
    dict(label="sequential layout runs both", ctor=K(accept=0.77, escalate=0.61, seed="fixed-seed"), layout="sequential",
         states=["test sequential"], questions={"ask": Q_ASK}, beliefs={"ask": {"*": {"refund": 0.9}}}),
    dict(label="probes=reorder overrides a parallel layout", ctor=K(accept=0.77, escalate=0.61, probes="reorder", seed="fixed-seed"),
         layout="parallel", states=["test forced"], questions={"ask": Q_ASK}, beliefs={"ask": STABLE}),
    dict(label="probes=rename on a sequential layout", ctor=K(probes="rename", seed="fixed-seed"), layout="sequential",
         states=["x"], questions={"ask": Q_ASK}, beliefs={"ask": STABLE}),
    dict(label="probes=all on a parallel layout", ctor=K(probes="all", seed="fixed-seed"), layout="parallel",
         states=["x"], questions={"ask": Q_ASK}, beliefs={"ask": STABLE}),
    dict(label="layout is stripped and lowered", ctor=K(accept=0.77, escalate=0.61, seed="fixed-seed"), layout="  Parallel  ",
         states=["test case normalization"], questions={"ask": Q_ASK}, beliefs={"ask": STABLE}),
    dict(label="unknown layout falls back to sequential with a warning", ctor=K(accept=0.77, escalate=0.61, seed="fixed-seed"),
         layout="unsupported_layout", states=["test bogus layout"], questions={"ask": Q_ASK}, beliefs={"ask": STABLE}),
    # no probe could run
    dict(label="single option has nothing to probe", ctor=K(accept=0.77, escalate=0.61), layout="sequential",
         states=["test single"], questions={"single": Q_SINGLE}, beliefs={"single": {"*": {"a": 1.0}}}),
    dict(label="single option next to a probed question", ctor=K(seed="s"),
         states=["x"], questions={"single": Q_SINGLE, "ask": Q_ASK}, beliefs={"single": {"*": {"a": 1.0}}, "ask": STABLE}),
    dict(label="rename_max_options below the option count, sequential", ctor=K(rename_max_options=2, seed="s"),
         states=["x"], questions={"ask": Q_ASK}, beliefs={"ask": STABLE}),
    dict(label="rename_max_options below the option count, parallel", ctor=K(rename_max_options=2, seed="s"), layout="parallel",
         states=["x"], questions={"ask": Q_ASK}, beliefs={"ask": STABLE}),
    dict(label="rename_max_options equals the option count", ctor=K(rename_max_options=3, seed="s"),
         states=["x"], questions={"ask": Q_ASK}, beliefs={"ask": STABLE}),
    dict(label="27 options are never renamed", ctor=K(n_shuffles=1, seed="s"),
         states=["x"], questions={"many": Q_27}, beliefs={"many": {"*": {"a": 0.5, "b": 0.5}}}),
    dict(label="reorder only, no shuffles", ctor=K(probes="reorder", n_shuffles=0, relabel=False, seed="s"),
         states=["x"], questions={"ask": Q_ASK}, beliefs={"ask": STABLE}),
    dict(label="variants filter drops every probe but one", ctor=K(variants=["letters"], seed="s"),
         states=["x"], questions={"ask": Q_ASK}, beliefs={"ask": STABLE}),
    dict(label="two choice questions and two other kinds", ctor=K(seed="s"),
         states=["x"], questions={"q1": Q_ASK, "q2": Q_FOUR, "q3": Q_SCORE, "q4": Q_NOUL},
         beliefs={"q1": STABLE, "q2": {"original": {"north": 0.7, "south": 0.3}, "*": {"east": 0.6, "north": 0.4}}}),
    # #1285: descriptions
    dict(label="undescribed options keep their label as the description", ctor=K(accept=0.77, escalate=0.61, seed="undescribed-test"),
         states=["Please confirm my invoice"], questions={"action": Q_ACTION},
         beliefs={"action": {"*": {"approve": 0.9, "reject": 0.1}}}),
    dict(label="empty and blank descriptions", ctor=K(seed="d"), states=["x"],
         questions={"empty": {"type": "choice", "instructions": "Action?", "criteria": {"approve": "", "reject": ""}},
                    "blank": {"type": "choice", "instructions": "Action?", "criteria": {"approve": "   ", "reject": "  "}}},
         beliefs={"empty": {"*": {"approve": 0.8, "reject": 0.2}}, "blank": {"*": {"approve": 0.8, "reject": 0.2}}}),
    dict(label="mixed descriptions", ctor=K(seed="d"), states=["x"],
         questions={"mixed": {"type": "choice", "instructions": "Action?",
                              "criteria": {"approve": "Confirm order", "reject": None}}},
         beliefs={"mixed": {"*": {"approve": 0.8, "reject": 0.2}}}),
    dict(label="falsy numeric and boolean descriptions are kept", ctor=K(seed="d"), states=["x"],
         questions={"falsy": {"type": "choice", "instructions": "Action?",
                              "criteria": {"level_0": 0, "flag": False, "zero_f": 0.0, "three": 3}}},
         beliefs={"falsy": {"*": {"level_0": 0.4, "flag": 0.3, "zero_f": 0.2, "three": 0.1}}}),
    # the #1493 comparison is Python's ==: 1 == 1.0 == True, 0 == 0.0 == False, and an object equals itself (NaN included)
    dict(label="NaN descriptions: the rename renders the same objects, so it is dropped", ctor=K(probes="rename", seed="s"),
         states=["x"], questions={"ask": Q_NAN}, beliefs={"ask": {"*": {"A": 0.7, "B": 0.3}}}),
    dict(label="NaN descriptions: reorder probes and letters_reversed (different objects) are kept", ctor=K(probes="all", seed="s"),
         states=["x"], questions={"ask": Q_NAN}, beliefs={"ask": {"*": {"A": 0.7, "B": 0.3}}}),
    dict(label="descriptions 1 and 1.0 swap equal", ctor=K(probes="rename", variants=["letters_reversed"], seed="s"),
         states=["x"], questions={"ask": Q_AB(1, 1.0)}, beliefs={"ask": {"*": {"A": 0.7, "B": 0.3}}}),
    dict(label="descriptions 1.0 and 1 swap equal", ctor=K(probes="rename", variants=["letters_reversed"], seed="s"),
         states=["x"], questions={"ask": Q_AB(1.0, 1)}, beliefs={"ask": {"*": {"A": 0.7, "B": 0.3}}}),
    dict(label="descriptions True and 1 swap equal", ctor=K(probes="rename", variants=["letters_reversed"], seed="s"),
         states=["x"], questions={"ask": Q_AB(True, 1)}, beliefs={"ask": {"*": {"A": 0.7, "B": 0.3}}}),
    dict(label="descriptions 1 and True swap equal", ctor=K(probes="rename", variants=["letters_reversed"], seed="s"),
         states=["x"], questions={"ask": Q_AB(1, True)}, beliefs={"ask": {"*": {"A": 0.7, "B": 0.3}}}),
    dict(label="descriptions 0 and False swap equal", ctor=K(probes="rename", variants=["letters_reversed"], seed="s"),
         states=["x"], questions={"ask": Q_AB(0, False)}, beliefs={"ask": {"*": {"A": 0.7, "B": 0.3}}}),
    dict(label="descriptions 0.0 and 0 swap equal", ctor=K(probes="rename", variants=["letters_reversed"], seed="s"),
         states=["x"], questions={"ask": Q_AB(0.0, 0)}, beliefs={"ask": {"*": {"A": 0.7, "B": 0.3}}}),
    dict(label="descriptions 0.0 and False swap equal", ctor=K(probes="rename", variants=["letters_reversed"], seed="s"),
         states=["x"], questions={"ask": Q_AB(0.0, False)}, beliefs={"ask": {"*": {"A": 0.7, "B": 0.3}}}),
    dict(label="descriptions 1 and 2 differ, so the swap is kept", ctor=K(probes="rename", variants=["letters_reversed"], seed="s"),
         states=["x"], questions={"ask": Q_AB(1, 2)}, beliefs={"ask": {"*": {"A": 0.7, "B": 0.3}}}),
    dict(label="descriptions 1 and 1.5 differ, so the swap is kept", ctor=K(probes="rename", variants=["letters_reversed"], seed="s"),
         states=["x"], questions={"ask": Q_AB(1, 1.5)}, beliefs={"ask": {"*": {"A": 0.7, "B": 0.3}}}),
    dict(label="descriptions 1 and the text 1 differ", ctor=K(probes="rename", variants=["letters_reversed"], seed="s"),
         states=["x"], questions={"ask": Q_AB(1, "1")}, beliefs={"ask": {"*": {"A": 0.7, "B": 0.3}}}),
    dict(label="descriptions True and 2 differ", ctor=K(probes="rename", variants=["letters_reversed"], seed="s"),
         states=["x"], questions={"ask": Q_AB(True, 2)}, beliefs={"ask": {"*": {"A": 0.7, "B": 0.3}}}),
    dict(label="descriptions None and 0 differ", ctor=K(probes="rename", variants=["letters_reversed"], seed="s"),
         states=["x"], questions={"ask": Q_AB(None, 0)}, beliefs={"ask": {"*": {"A": 0.7, "B": 0.3}}}),
    dict(label="equal descriptions inside lists", ctor=K(probes="rename", variants=["letters_reversed"], seed="s"),
         states=["x"], questions={"ask": Q_AB([1, 2.0], [1.0, 2])}, beliefs={"ask": {"*": {"A": 0.7, "B": 0.3}}}),
    dict(label="list-form criteria (python only)", ctor=K(accept=0.77, escalate=0.61, seed="undescribed-test"),
         states=["Please confirm my invoice"], questions={"action": Q_LIST},
         beliefs={"action": {"*": {"approve": 0.9, "reject": 0.1}}}, python_only=True),
    # #1493: a rename probe that renders the original again is dropped
    dict(label="#1493 no-op rename dropped", ctor=K(accept=0.77, escalate=0.61, seed="issue-1493"),
         states=["The review is great."], questions={"review": Q_REVIEW},
         beliefs={"review": {"original": {"A": 0.95, "B": 0.05}, "*": {"A": 0.65, "B": 0.35}}}),
    dict(label="#1493 the dropped duplicate was the only probe", ctor=K(accept=0.77, escalate=0.61, n_shuffles=0, variants=["letters"]),
         states=["s"], questions={"review": Q_REVIEW},
         beliefs={"review": {"original": {"A": 0.95, "B": 0.05}, "*": {"A": 0.65, "B": 0.35}}}),
    dict(label="#1493 keys keep the gap the dropped probe left", ctor=K(seed="issue-1493", n_shuffles=3),
         states=["x"], questions={"review": Q_REVIEW}, beliefs={"review": {"*": {"A": 0.7, "B": 0.3}}}),
    # precision and rounding
    dict(label="precision accept round-up", ctor=K(accept=0.8, escalate=0.6, variants="fast"), states=["Keep the request"],
         questions={"action": Q_KEEP}, beliefs={"action": {"original": {"keep": 0.7999, "defer": 1.0 - 0.7999},
                                                            "reversed": {"keep": 0.8, "defer": 1.0 - 0.8},
                                                            "letters_reversed": {"keep": 0.8, "defer": 1.0 - 0.8}}}),
    dict(label="precision escalate round-up", ctor=K(accept=0.8, escalate=0.6, variants="fast"), states=["Keep the request"],
         questions={"action": Q_KEEP}, beliefs={"action": {"original": {"keep": 0.5999, "defer": 1.0 - 0.5999},
                                                            "reversed": {"keep": 0.6, "defer": 1.0 - 0.6},
                                                            "letters_reversed": {"keep": 0.6, "defer": 1.0 - 0.6}}}),
    dict(label="precision precise caller cut", ctor=K(accept=0.80002, escalate=0.6, variants="fast"), states=["Keep the request"],
         questions={"action": Q_KEEP}, beliefs={"action": {"original": {"keep": 0.8001, "defer": 1.0 - 0.8001},
                                                            "reversed": {"keep": 0.8, "defer": 1.0 - 0.8},
                                                            "letters_reversed": {"keep": 0.8, "defer": 1.0 - 0.8}}}),
    dict(label="precision uncalibrated", ctor={"accept": None, "escalate": None, "variants": "fast"}, states=["Keep the request"],
         questions={"action": Q_KEEP}, beliefs={"action": {"original": {"keep": 0.7999, "defer": 1.0 - 0.7999},
                                                            "reversed": {"keep": 0.8, "defer": 1.0 - 0.8},
                                                            "letters_reversed": {"keep": 0.8, "defer": 1.0 - 0.8}}}),
    dict(label="precision three-way mean", ctor=K(accept=0.77, escalate=0.61, variants="fast"), states=["Keep the request"],
         questions={"action": Q_KEEP}, beliefs={"action": {"original": {"keep": 0.8, "defer": 0.2},
                                                            "reversed": {"keep": 0.6, "defer": 0.4},
                                                            "letters_reversed": {"keep": 0.7002, "defer": 0.2998}}}),
    dict(label="support rounds to four places", ctor=K(variants="fast"), states=["x"], questions={"action": Q_KEEP},
         beliefs={"action": {"original": {"keep": 0.123456789, "defer": 0.876543211},
                             "reversed": {"keep": 0.00005, "defer": 0.99995},
                             "letters_reversed": {"keep": 0.33335, "defer": 0.66665}}}),
    dict(label="options with no probability count as zero support", ctor=K(accept=0.5, escalate=0.2, variants="fast"),
         states=["x"], questions={"action": Q_KEEP},
         beliefs={"action": {"original": {"keep": 1.0}, "reversed": {"defer": 1.0}, "letters_reversed": {"keep": 0.5}}}),
    dict(label="thirds sum with compensation", ctor=K(variants="fast"), states=["x"], questions={"action": Q_KEEP},
         beliefs={"action": {"original": {"keep": 0.1, "defer": 0.9}, "reversed": {"keep": 0.2, "defer": 0.8},
                             "letters_reversed": {"keep": 0.3, "defer": 0.7}}}),
    # results shapes and clean-up
    dict(label="usage is cleaned of variant keys", ctor=K(seed="s"), states=["x"], questions={"ask": Q_ASK, "q2": Q_FOUR},
         beliefs={"ask": STABLE, "q2": {"*": {"north": 1.0}}},
         usage={"input_tokens": 321, "output_tokens": 0, "truncated_at": [0, 1, 2, 5], "options_for_choice": True,
                "tokens_per_option_at": 1}),
    dict(label="one answer given as a dict (VegaAgent)", ctor=K(accept=0.77, escalate=0.61, seed="fixed-seed"), shape="dict",
         states=["I want my money back."], questions={"ask": Q_ASK}, beliefs={"ask": STABLE}, usage=USAGE_ASK),
    dict(label="a variant answer is missing", ctor=K(seed="s"), states=["x"], questions={"ask": Q_ASK, "q2": Q_FOUR},
         beliefs={"ask": STABLE, "q2": {"*": {"north": 1.0}}}, drop=[2]),
    dict(label="the original answer is missing", ctor=K(seed="s"), states=["x"], questions={"ask": Q_ASK, "q2": Q_FOUR},
         beliefs={"ask": STABLE, "q2": {"*": {"north": 1.0}}}, drop=[0]),
    dict(label="on_error clears the plan", ctor=K(accept=0.77, escalate=0.61), states=["err"], questions={"ask": Q_ASK},
         beliefs={"ask": STABLE}, flow="error"),
    dict(label="empty results leave the plan out", ctor=K(seed="s"), states=["x"], questions={"ask": Q_ASK},
         beliefs={"ask": STABLE}, flow="empty"),
    dict(label="no results set", ctor=K(seed="s"), states=["x"], questions={"ask": Q_ASK},
         beliefs={"ask": STABLE}, flow="none"),
    dict(label="no questions", ctor=K(seed="s"), states=["x"], questions={}, beliefs={}),
    dict(label="no choice question", ctor=K(seed="s"), states=["x"], questions={"score_q": Q_SCORE, "noul_q": Q_NOUL}, beliefs={}),
    dict(label="reserved separator in a question id", ctor=K(seed="s"), states=["x"], questions={"bad::rel1": Q_ASK}, beliefs={}),
    dict(label="reserved separator in a later question id", ctor=K(seed="s"), states=["x"],
         questions={"ok": Q_ASK, "also::rel": Q_ASK}, beliefs={}),
    dict(label="a colon pair is not the separator", ctor=K(seed="s"), states=["x"], questions={"a::b": Q_ASK, "c:rel": Q_ASK},
         beliefs={"a::b": STABLE, "c:rel": STABLE}),
    dict(label="a question id that already looks like a variant key's prefix", ctor=K(seed="s"), states=["x"],
         questions={"ask": Q_ASK, "ask1": Q_ASK}, beliefs={"ask": STABLE, "ask1": STABLE}),
    # seeds made from the repr of a non-str state
    dict(label="state: dict", ctor=K(), states=[{"a": 1, "b": [1, 2.5, None, True, "x'y"]}], questions={"ask": Q_FOUR},
         beliefs={"ask": {"*": {"north": 0.6, "south": 0.4}}}),
    dict(label="state: list", ctor=K(), states=[[1, "two", 3.0]], questions={"ask": Q_FOUR},
         beliefs={"ask": {"*": {"north": 0.6, "south": 0.4}}}),
    dict(label="state: int", ctor=K(), states=[7], questions={"ask": Q_FOUR}, beliefs={"ask": {"*": {"north": 0.6, "south": 0.4}}}),
    dict(label="state: negative int", ctor=K(), states=[-12], questions={"ask": Q_FOUR},
         beliefs={"ask": {"*": {"north": 0.6, "south": 0.4}}}),
    dict(label="state: float", ctor=K(), states=[2.5], questions={"ask": Q_FOUR}, beliefs={"ask": {"*": {"north": 0.6, "south": 0.4}}}),
    dict(label="state: whole float", ctor=K(), states=[3.0], questions={"ask": Q_FOUR},
         beliefs={"ask": {"*": {"north": 0.6, "south": 0.4}}}),
    dict(label="state: large float", ctor=K(), states=[1e22], questions={"ask": Q_FOUR},
         beliefs={"ask": {"*": {"north": 0.6, "south": 0.4}}}),
    dict(label="state: small float", ctor=K(), states=[1e-7], questions={"ask": Q_FOUR},
         beliefs={"ask": {"*": {"north": 0.6, "south": 0.4}}}),
    dict(label="state: True", ctor=K(), states=[True], questions={"ask": Q_FOUR}, beliefs={"ask": {"*": {"north": 0.6, "south": 0.4}}}),
    dict(label="state: None", ctor=K(), states=[None], questions={"ask": Q_FOUR}, beliefs={"ask": {"*": {"north": 0.6, "south": 0.4}}}),
    dict(label="state: empty list", ctor=K(), states=[[]], questions={"ask": Q_FOUR}, beliefs={"ask": {"*": {"north": 0.6, "south": 0.4}}}),
    dict(label="state: empty dict", ctor=K(), states=[{}], questions={"ask": Q_FOUR}, beliefs={"ask": {"*": {"north": 0.6, "south": 0.4}}}),
    dict(label="state: nested", ctor=K(), states=[{"k": {"j": [[], {}, "q\"s", "caf\u00e9", "\u6211"]}}], questions={"ask": Q_FOUR},
         beliefs={"ask": {"*": {"north": 0.6, "south": 0.4}}}),
    dict(label="state: text is used as it is", ctor=K(), states=["plain"], questions={"ask": Q_FOUR},
         beliefs={"ask": {"*": {"north": 0.6, "south": 0.4}}}),
    dict(label="state: text with a NUL", ctor=K(), states=["a\u0000b"], questions={"ask": Q_FOUR},
         beliefs={"ask": {"*": {"north": 0.6, "south": 0.4}}}),
    dict(label="two non-text states use the batch seed", ctor=K(), states=[1, 2], questions={"ask": Q_FOUR},
         beliefs={"ask": {"*": {"north": 0.6, "south": 0.4}}}),
    dict(label="bare four-option question, default hook", ctor=K(accept=0.77, escalate=0.61), states=["s"], questions={"ask": Q_BARE},
         beliefs={"ask": {"*": {"north": 0.9, "south": 0.1}}}),
    dict(label="two options, reverse equals a shuffle", ctor=K(n_shuffles=6, seed="s"), states=["s"], questions={"ask": Q_ONE_WORD},
         beliefs={"ask": {"*": {"x": 0.8, "y": 0.2}}}),
]


# ============================================================================ the recorder
def _ctor_error(exc):
    return {"type": type(exc).__name__, "text": str(exc)}


def _usage_for(spec, keys, questions):
    if spec is None:
        return {}
    usage = {"input_tokens": spec["input_tokens"], "output_tokens": spec["output_tokens"]}
    usage["truncated_questions"] = [keys[i] for i in spec.get("truncated_at", []) if i < len(keys)]
    if spec.get("options_for_choice"):
        options = {}
        for key in keys:
            q = questions[key]
            if q.get("type") == "choice":
                total = len(q["criteria"])
                options[key] = {"total": total, "distinct": total, "tokens_per_option": None}
        at = spec.get("tokens_per_option_at")
        if at is not None and at < len(keys) and keys[at] in options:
            options[keys[at]]["tokens_per_option"] = 7
        usage["options"] = options
    return usage


def _answer(question, belief, back):
    if question.get("type") == "score":
        return {"type": "score", "score": 1.0, "confidence": 0.9, "answer_confidence": 0.9}
    if question.get("type") == "noul":
        return {"type": "noul", "noul": 0.8, "confidence": 0.8, "answer_confidence": 0.8}
    inverse = {orig: shown for shown, orig in back.items()}
    probs = {inverse[orig]: p for orig, p in belief.items()}
    best = max(belief, key=belief.get)
    return {"type": "choice", "choice": inverse[best], "probabilities": probs, "confidence": 0.7,
            "answer_confidence": belief[best]}


def _record_run(hooks, case):
    class MockAgent:
        def __init__(self, layout):
            self.config = {"option_layout": layout}

    ctor = decode(case["ctor"])
    out = {"label": case["label"], "ctor": case["ctor"], "layout": case.get("layout"),
           "states": case["states"], "questions": case["questions"],
           "flow": case.get("flow", "normal"), "shape": case.get("shape", "list"),
           "python_only": bool(case.get("python_only", False))}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        hook = hooks.OptionStabilityHook(**ctor)
        agent = MockAgent(case["layout"]) if "layout" in case else None
        ctx = hooks.PredictContext(states=copy.deepcopy(case["states"]), questions=decode(copy.deepcopy(case["questions"])), agent=agent)
        try:
            hook.on_predict_start(ctx)
        except Exception as exc:  # noqa: BLE001 -- the refusal is what is recorded
            out["start_error"] = _ctor_error(exc)
            out["plans_after"] = len(hook._plans)
            out["warnings"] = [str(w.message) for w in caught]
            return out
        out["start_questions"] = copy.deepcopy(ctx.questions)
        flow = out["flow"]
        keys = list(ctx.questions)
        out["warnings"] = [str(w.message) for w in caught]
        if flow == "none":
            hook.on_predict_end(ctx)
            out["results_out"] = ctx.results
            out["plans_after"] = len(hook._plans)
            return out
        plan = hook._plans.get(ctx.run_id, {})
        origin = {}   # post-start key -> (variant name, back map)
        for qid, q_plan in plan.items():
            for name, key, back, _rel in q_plan["variants"]:
                origin[key] = (name, back)
        results = []
        beliefs = case["beliefs"]
        dropped = {keys[i] for i in case.get("drop", [])}
        for index in range(len(case["states"]) or 1):
            per_state = beliefs[index] if isinstance(beliefs, list) else beliefs
            answers = {}
            for key in keys:
                q = ctx.questions[key]
                if key in dropped:
                    continue
                name, back = origin.get(key, ("original", None))
                if q.get("type") == "choice":
                    crit = q["criteria"]
                    root = key.split("::rel")[0]
                    table = per_state.get(root, {})
                    belief = table.get(name, table.get("*"))
                    if belief is None:
                        first = list(back.values())[0] if back else next(iter(crit))
                        belief = {first: 1.0}
                    if back is None:
                        back = {k: k for k in crit}
                    answers[key] = _answer(q, belief, back)
                else:
                    answers[key] = _answer(q, None, {})
            results.append({"model": "fake", "answers": answers, "usage": _usage_for(case.get("usage"), keys, ctx.questions)})
        if case.get("shape") == "dict":
            ctx.results = results[0]
        else:
            ctx.results = [] if flow == "empty" else results
        out["results_in"] = copy.deepcopy(ctx.results)
        if flow == "error":
            hook.on_error(ctx)
            out["plans_after_error"] = len(hook._plans)
        hook.on_predict_end(ctx)
        out["results_out"] = ctx.results
        out["plans_after"] = len(hook._plans)
    return out


def _record_random():
    out = []
    for seed in RANDOM_SEEDS:
        rng = random.Random(seed)
        first = [rng.getrandbits(32) for _ in range(8)]
        rng = random.Random(seed)
        stream = ",".join(str(rng.getrandbits(32)) for _ in range(RANDOM_DIGEST_COUNT))
        shuffles = []
        for n in RANDOM_SHUFFLE_SIZES:
            order = list(range(n))
            random.Random(seed).shuffle(order)
            shuffles.append({"n": n, "order": order})
        out.append({"seed": seed, "first": first, "digest": hashlib.sha256(stream.encode("ascii")).hexdigest(),
                    "shuffles": shuffles})
    crc = [{"text": text, "crc32": zlib.crc32(text.encode("utf-8"))} for text in CRC_INPUTS]
    return {"digest_count": RANDOM_DIGEST_COUNT, "seeds": out, "crc32": crc}


def _record_variants(hooks):
    out = []
    for label, labels, seed_key, kwargs in MAKE_VARIANTS_CASES:
        got = hooks.make_variants(list(labels), seed_key, **kwargs)
        out.append({"label": label, "labels": labels, "seed": seed_key, "kwargs": kwargs,
                    "variants": [[name, order, rel] for name, order, rel in got]})
    return out


def _record_surrogates(hooks):
    out = []
    for label, kind, points in SURROGATE_CASES:
        text = "".join(chr(c) for c in points)
        case = {"label": label, "kind": kind, "points": points,
                "python_only": any(0xD800 <= c <= 0xDFFF for c in points)}
        try:
            if kind == "make_variants":
                case["variants"] = [[n, o, r] for n, o, r in hooks.make_variants(list(LABELS_4), text)]
            else:
                questions = {"ask": Q_SINGLE if kind == "hook_state_single_option" else Q_FOUR}
                ctor = K(seed=text) if kind.startswith("hook_seed") else K()
                states = ["a", "b"] if kind == "hook_seed_two_states" else [text if kind.startswith("hook_state") else "x"]
                ctx = hooks.PredictContext(states=states, questions=copy.deepcopy(questions))
                hooks.OptionStabilityHook(**ctor).on_predict_start(ctx)
                case["questions"] = list(ctx.questions)
        except Exception as exc:  # noqa: BLE001
            case["error"] = _ctor_error(exc)
        out.append(case)
    return out


def _record_distinct_sort():
    out = []
    for label, labels in SORT_CASES:
        texts = ["".join(chr(c) for c in points) for points in labels]
        got = sorted(set(texts))
        out.append({"label": label, "labels": labels, "sorted": [[ord(ch) for ch in text] for text in got],
                    "python_only": any(0xD800 <= c <= 0xDFFF for points in labels for c in points)})
    return out


def _record_decide(hooks):
    return [{"soft": soft, "accept": accept, "escalate": escalate,
             "result": hooks.decide_reliability(soft, accept, escalate)}
            for soft in DECIDE_SOFT for accept, escalate in DECIDE_CUTS]


def _record_calibrate(hooks):
    out = []
    for label, scores, correct, kwargs in CALIBRATE_CASES:
        case = {"label": label, "scores": scores, "correct": correct, "kwargs": kwargs}
        try:
            case["result"] = list(hooks.calibrate_reliability(decode(scores), decode(correct), **decode(kwargs)))
        except Exception as exc:  # noqa: BLE001
            case["error"] = _ctor_error(exc)
        out.append(case)
    return out


def _record_constructor(hooks):
    out = []
    for label, kwargs, python_only in CONSTRUCTOR_CASES:
        case = {"label": label, "kwargs": kwargs, "python_only": python_only}
        try:
            hook = hooks.OptionStabilityHook(**decode(kwargs))
        except Exception as exc:  # noqa: BLE001
            case["error"] = _ctor_error(exc)
        else:
            case["kept"] = {"accept": hook.accept, "escalate": hook.escalate,
                            "probes": None if hook.probes is None else list(hook.probes),
                            "n_shuffles": hook.n_shuffles, "relabel": hook.relabel,
                            "rename_max_options": hook.rename_max_options, "variants": hook.variants,
                            "include": hook._include, "seed": hook.seed}
        out.append(case)
    return out


def record(hooks=None):
    """The whole probe, recorded from `laya.hooks` (imported here unless the caller passes the module)."""
    if hooks is None:
        from laya import hooks  # noqa: PLC0415 -- the reference root is on sys.path by the caller
    probe = {
        "constants": {"all_variants": list(hooks.ALL_VARIANTS),
                      "presets": {k: (None if v is None else list(v)) for k, v in hooks.VARIANT_PRESETS.items()},
                      "separator": hooks._SEP},
        "random": _record_random(),
        "variants": _record_variants(hooks),
        "surrogates": _record_surrogates(hooks),
        "distinct_sort": _record_distinct_sort(),
        "decide": _record_decide(hooks),
        "calibrate": _record_calibrate(hooks),
        "constructor": _record_constructor(hooks),
        "runs": [_record_run(hooks, case) for case in RUN_CASES],
    }
    return _encode_floats(json.loads(json.dumps(probe, ensure_ascii=False)))
