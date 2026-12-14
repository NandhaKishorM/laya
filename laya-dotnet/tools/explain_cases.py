"""Probe corpus for the language-detection diagnostics goldens (`analyse`/`route`/`route_batch` with
`explain=True`) and for `Router.predict_batch(diagnostics=...)`.

Consumed only by `laya-dotnet/tools/dump_routing_golden.py`, which runs every entry through the real
`laya.lang` / `laya.router` code and records whatever Python actually produces. Nothing in this module is
itself a golden value. It is a separate file so `routing_cases.py`, which other changes edit, stays untouched.

Sections, one per probe file:
    EXPLAIN_LANG_STATES               -> lang_explain_probe.json            (lang.analyse(state, explain=True))
    EXPLAIN_ROUTE_CASES               -> route_explain_probe.json           (Router.route(..., explain=True))
    EXPLAIN_ROUTE_BATCH_CASES         -> route_batch_explain_probe.json     (Router.route_batch(..., explain=True))
    PREDICT_BATCH_DIAGNOSTICS_CASES   -> predict_batch_diagnostics_probe.json
                                         (Router.predict_batch(..., diagnostics=sink) over stub agents)

JSON has no non-string object keys, so `encode_state` writes a dict that has one as
`{"$map": [[key, value], ...]}` (keys and values encoded the same way). A port rebuilds that as a mapping whose
keys keep their JSON type (int or string). `bool` keys are written as JSON booleans.
"""
from routing_cases import LANG_STATES, Q_GENERIC, _TD_IDS, _td_questions

_ENG = "Please review the error and send me the details of this and what you would like to do."
_ENG_LONG = (_ENG + " ") * 60          # more than 4000 characters: the segment scan's budget is spent here
_PT = "Eu nao consigo entrar na minha conta, por favor me ajude agora."
_UNKNOWN_LATIN = "žluťoučký kůň úpěl ďábelské ódy"
_HINDI = "मुझसे दो बार शुल्क लिया गया और मैं वापसी चाहता हूँ"


def encode_state(state):
    """The JSON form of a state: plain JSON, except a dict with a non-string key becomes `{"$map": [[k, v], ...]}`."""
    if isinstance(state, dict):
        if all(type(k) is str for k in state):
            return {k: encode_state(v) for k, v in state.items()}
        return {"$map": [[k, encode_state(v)] for k, v in state.items()]}
    if isinstance(state, (list, tuple)):
        return [encode_state(v) for v in state]
    return state


def _nest(leaf, keys):
    for key in reversed(keys):
        leaf = {key: leaf}
    return leaf


# ============================================================================ lang_explain_probe
#
# Every lang_probe state first (the diagnostic must be right on all of them), then the cases that pin one
# reason, one stage or one path rule each.
_EXTRA_LANG_STATES = [
    # ---- whole_state reasons ----
    ("explain/no_letters", "12345 6789"),
    ("explain/empty_string", ""),
    ("explain/non_latin_script", "Հայերեն"),
    ("explain/insufficient_words", "refund me"),
    ("explain/short_swedish", "glömt lösenord"),
    ("explain/language_evidence", "ich habe mein paket noch nicht bekommen und das ist nicht gut"),
    ("explain/english_language_evidence", "Please refund the duplicate charge on invoice 4411 today."),
    ("explain/no_language_evidence", "zxqv wlmn trpd hjkl qwrt"),
    ("explain/non_english_markers", "Müşteriden iki kez ücret alındı ve para iadesi istiyor"),
    ("explain/caps_veto", "MON DES EST LA"),
    ("explain/caps_filtered_english", "Please send me the report MON DES EST LA now thanks"),
    ("explain/caps_filtered_french", "le chat est sur la table dans la maison avec les enfants OK"),
    ("explain/nordic_overlap_markers", "hej min vän"),
    ("explain/none_state", None),
    ("explain/empty_dict", {}),
    ("explain/number_state_leaf", {"count": 3, "body": "Hello there my friend"}),
    # ---- root string and root list ----
    ("explain/root_string_foreign", _PT),
    ("explain/root_string_two_lines", _ENG + "\n" + _PT),
    ("explain/root_string_line_three", _ENG + "\n" + _ENG + "\n" + _PT),
    ("explain/root_list_index", [_ENG, _PT]),
    ("explain/root_tuple_index", (_ENG, _PT)),
    # ---- segment stage: leaf index, path, 1-based line ----
    ("explain/segment_dict_key", {"subject": _ENG, "body": _PT}),
    ("explain/segment_nested_path", {"ticket": {"messages": [_ENG, _ENG, _PT]}}),
    ("explain/segment_line_in_second_leaf", {"a": _ENG + "\n" + _ENG, "b": _ENG + "\n" + _PT}),
    ("explain/segment_after_blank_line", {"a": _ENG, "b": "\n\n" + _PT}),
    ("explain/segment_list_of_dicts", [{"role": "user", "text": _ENG}, {"role": "user", "text": _PT}]),
    ("explain/segment_first_leaf_wins", {"a": _PT, "b": "Eu nao tenho certeza sobre isso aqui agora mesmo"}),
    ("explain/segment_skips_number_leaf", {"n": 7, "flag": True, "none": None, "a": _ENG, "b": _PT}),
    ("explain/segment_depth_limit_reached", _nest([_ENG, _PT], ["a", "b", "c", "d", "e"])),
    ("explain/segment_beyond_depth_limit", _nest([_ENG, _PT], ["a", "b", "c", "d", "e", "f"])),
    # ---- value stage: the winning leaf only ----
    ("explain/value_named", {"note": _ENG_LONG, "body": "ich habe mein paket noch nicht"}),
    ("explain/value_diacritic", {"note": _ENG_LONG, "body": _UNKNOWN_LATIN}),
    ("explain/value_non_latin", {"note": _ENG_LONG, "body": "我的账户无法登录请帮助我"}),
    ("explain/value_second_line", {"note": _ENG_LONG, "body": _ENG + "\n" + _UNKNOWN_LATIN}),
    ("explain/value_late_winner", {"note": _ENG_LONG, "a": "žluťoučký kůň úpěl", "b": "žluťoučký kůň úpěl ďábelské ódy a více"}),
    ("explain/value_first_wins_on_tie", {"note": _ENG_LONG, "a": _UNKNOWN_LATIN, "b": _UNKNOWN_LATIN}),
    ("explain/value_later_shorter_loses", {"note": _ENG_LONG, "a": _UNKNOWN_LATIN + " a více", "b": "žluťoučký kůň úpěl"}),
    ("explain/value_reason_of_winner_only",
     {"note": _ENG_LONG, "a": "我的账户无法登录请帮助我", "b": "ich habe mein paket noch nicht und das ist ganz schlecht"}),
    ("explain/value_in_list", {"note": _ENG_LONG, "rows": [_ENG, _UNKNOWN_LATIN]}),
    ("explain/value_string_tuple", (_ENG_LONG, _UNKNOWN_LATIN)),
    ("explain/value_not_needed_english", {"note": _ENG_LONG, "body": _ENG}),
    # ---- path keys: kept, and None once one is out of bounds ----
    ("explain/key_128_chars", {"note": _ENG_LONG, "k" * 128: _UNKNOWN_LATIN}),
    ("explain/key_129_chars", {"note": _ENG_LONG, "k" * 129: _UNKNOWN_LATIN}),
    ("explain/key_128_astral_chars", {"note": _ENG_LONG, "\U0001F600" * 128: _UNKNOWN_LATIN}),
    ("explain/key_129_astral_chars", {"note": _ENG_LONG, "\U0001F600" * 129: _UNKNOWN_LATIN}),
    ("explain/key_empty_string", {"note": _ENG_LONG, "": _UNKNOWN_LATIN}),
    ("explain/key_nested_beyond_limit_stays_none", {"note": _ENG_LONG, "k" * 129: {"inner": [_ENG, _UNKNOWN_LATIN]}}),
    ("explain/key_none_then_list_index_stays_none", {"note": _ENG_LONG, "k" * 129: [_ENG, _PT]}),
    ("explain/key_int", {"note": _ENG_LONG, 7: _UNKNOWN_LATIN}),
    ("explain/key_int_negative", {"note": _ENG_LONG, -7: _UNKNOWN_LATIN}),
    ("explain/key_int_zero", {"note": _ENG_LONG, 0: _UNKNOWN_LATIN}),
    ("explain/key_int_max_63_bits", {"note": _ENG_LONG, 2 ** 63 - 1: _UNKNOWN_LATIN}),
    ("explain/key_int_min_63_bits", {"note": _ENG_LONG, -(2 ** 63 - 1): _UNKNOWN_LATIN}),
    ("explain/key_int_64_bits", {"note": _ENG_LONG, 2 ** 63: _UNKNOWN_LATIN}),
    ("explain/key_int_negative_64_bits", {"note": _ENG_LONG, -(2 ** 63): _UNKNOWN_LATIN}),
    ("explain/key_bool_is_not_int", {"note": _ENG_LONG, True: _UNKNOWN_LATIN}),
    ("explain/key_int_segment", {"a": _ENG, 12: {"b": [_ENG, _PT]}}),
    ("explain/key_int_and_string_digits_are_distinct", {"note": _ENG_LONG, "1": {1: _UNKNOWN_LATIN}}),
    ("explain/key_mixed_int_and_string", {"note": _ENG_LONG, "rows": {3: {"x": _UNKNOWN_LATIN}}}),
]

EXPLAIN_LANG_STATES = list(LANG_STATES) + _EXTRA_LANG_STATES

# ============================================================================ route_explain_probe
#
# (label, Router kwargs, route kwargs); the dump passes explain=True. Detection runs only when no explicit model,
# task, usable lang, lang_guess or workflow decides first, and only then does `decision.detection.diagnostic` exist.
EXPLAIN_ROUTE_CASES = [
    # ---- built-in detection runs ----
    ("english_text", {}, {"state": {"body": "I was charged twice, please refund."}, "questions": Q_GENERIC}),
    ("german_text", {}, {"state": {"body": "Der Kunde wurde zweimal belastet und moechte eine Rueckerstattung "
                                            "fuer die Rechnung die nicht korrekt ist"}, "questions": Q_GENERIC}),
    ("armenian_text", {}, {"state": {"body": "Հայերեն"}, "questions": Q_GENERIC}),
    ("hindi_text", {}, {"state": {"body": _HINDI}, "questions": Q_GENERIC}),
    ("no_letters", {}, {"state": "12345", "questions": Q_GENERIC}),
    ("empty_state", {}, {"state": {}, "questions": Q_GENERIC}),
    ("no_questions", {}, {"state": _PT}),
    ("mixed_foreign_line", {}, {"state": _ENG + "\n" + _PT, "questions": Q_GENERIC}),
    ("mixed_foreign_field", {}, {"state": {"subject": _ENG, "thread": [{"text": _PT}]}, "questions": Q_GENERIC}),
    ("value_stage_field", {}, {"state": {"note": _ENG_LONG, "body": _UNKNOWN_LATIN}, "questions": Q_GENERIC}),
    ("unknown_latin_markers", {}, {"state": "Müşteriden iki kez ücret alındı ve para iadesi istiyor",
                                   "questions": Q_GENERIC}),
    ("int_key_path", {}, {"state": {"note": _ENG_LONG, 7: _UNKNOWN_LATIN}, "questions": Q_GENERIC}),
    ("custom_default_undecided", {"default": "multilingual"}, {"state": "Hello", "questions": Q_GENERIC}),
    # ---- a lang or lang_guess that names nothing falls through to detection ----
    ("blank_lang_falls_through", {}, {"state": _PT, "questions": Q_GENERIC, "lang": "C"}),
    ("lang_guess_und_falls_through", {}, {"state": _PT, "questions": Q_GENERIC, "lang_guess": "und"}),
    # ---- every explicit decision skips detection: no diagnostic, and the state is never read ----
    ("explicit_model", {}, {"state": _PT, "questions": Q_GENERIC, "model": "english"}),
    ("explicit_model_alias", {}, {"state": {"body": "Hello there"}, "questions": Q_GENERIC, "model": "ml"}),
    ("explicit_task", {}, {"state": _PT, "questions": Q_GENERIC, "task": "typed_decisions"}),
    ("explicit_lang_en", {}, {"state": _HINDI, "questions": Q_GENERIC, "lang": "en"}),
    ("explicit_lang_de", {}, {"state": {"body": "hello there"}, "questions": Q_GENERIC, "lang": "de"}),
    ("per_call_lang_guess_ro", {}, {"state": "Care este ora in Tokyo?", "questions": Q_GENERIC, "lang_guess": "ro"}),
    ("per_call_lang_guess_en", {}, {"state": _PT, "questions": Q_GENERIC, "lang_guess": "en"}),
    ("installed_lang_guess", {"lang_guess": "ro"}, {"state": "Care este ora in Tokyo?", "questions": Q_GENERIC}),
    ("workflow_auto_on", {"auto_task_detection": True},
     {"state": {"body": "I was charged twice"}, "questions": _td_questions(_TD_IDS["customer_service"])}),
    ("workflow_auto_off_detects", {},
     {"state": {"body": "I was charged twice"}, "questions": _td_questions(_TD_IDS["customer_service"])}),
    ("model_beats_workflow", {"auto_task_detection": True},
     {"state": {"body": "x"}, "questions": _td_questions(_TD_IDS["customer_service"]), "model": "multilingual"}),
]

# ============================================================================ route_batch_explain_probe
#
# (label, Router kwargs, requests); the dump passes explain=True once for the whole batch.
EXPLAIN_ROUTE_BATCH_CASES = [
    ("empty", {}, []),
    ("order_with_detection", {}, [
        {"state": "I was charged twice, please refund.", "questions": Q_GENERIC},
        {"state": _ENG + "\n" + _PT, "questions": Q_GENERIC},
        {"state": {"note": _ENG_LONG, "body": _UNKNOWN_LATIN}, "questions": Q_GENERIC},
        {"state": {"body": _HINDI}, "questions": Q_GENERIC},
        {"state": "12345", "questions": Q_GENERIC},
    ]),
    ("overrides_skip_detection", {}, [
        {"state": _PT, "questions": Q_GENERIC, "model": "english"},
        {"state": _PT, "questions": Q_GENERIC},
        {"state": _PT, "questions": Q_GENERIC, "task": "typed_decisions"},
        {"state": _PT, "questions": Q_GENERIC, "lang": "en"},
        {"state": _PT, "questions": Q_GENERIC, "lang_guess": "ro"},
        {"state": _PT, "questions": Q_GENERIC, "lang": "C"},
    ]),
    ("workflow_and_detection", {"auto_task_detection": True}, [
        {"state": {"body": "I was charged twice"}, "questions": _td_questions(_TD_IDS["customer_service"])},
        {"state": {"body": "I was charged twice"}, "questions": Q_GENERIC},
        {"state": _PT, "questions": Q_GENERIC},
    ]),
    ("installed_lang_guess", {"lang_guess": "ro"}, [
        {"state": "Care este ora in Tokyo?", "questions": Q_GENERIC},
        {"state": "Care este ora in Tokyo?", "questions": Q_GENERIC, "lang_guess": "und"},
    ]),
]

# ============================================================================ predict_batch_diagnostics_probe
#
# (label, requests, call kwargs, failing model). Routed with the stub agents of dump_routing_golden's
# `build_predict_batch_diagnostics_probe`: no model is loaded. `failing` names the checkpoint whose agent raises.
_Q_A = {"intent": {"type": "choice", "instructions": "Which intent?", "criteria": {"refund": None, "other": None}}}
_Q_B = {"urgent": {"type": "noul", "instructions": "Is it urgent?"}}


def _sorted_requests(count, model, questions=None):
    return [{"state": {"body": "line %d" % i}, "questions": questions or Q_GENERIC, "model": model}
            for i in range(count)]


_SIX = _sorted_requests(4, "english") + _sorted_requests(2, "multilingual")

PREDICT_BATCH_DIAGNOSTICS_CASES = [
    # the issue's file: four requests to one checkpoint, two to another
    ("two_groups_batch_wider_than_both", _SIX, {"batch_size": 5, "sort_by_length": True}, None),
    ("two_groups_batch_between_sizes", _SIX, {"batch_size": 3, "sort_by_length": True}, None),
    ("batch_equals_the_smaller_group", _SIX, {"batch_size": 2, "sort_by_length": True}, None),
    ("batch_size_one_never_reorders", _SIX, {"batch_size": 1, "sort_by_length": True}, None),
    ("no_batch_size_never_reorders", _SIX, {"sort_by_length": True}, None),
    ("batch_size_equal_to_group", _SIX, {"batch_size": 4, "sort_by_length": True}, None),
    ("knob_off_leaves_sink_untouched", _SIX, {"batch_size": 3}, None),
    ("knob_off_explicit_false", _SIX, {"batch_size": 3, "sort_by_length": False}, None),
    ("empty_requests_leave_sink_untouched", [], {"batch_size": 3, "sort_by_length": True}, None),
    ("single_request", _sorted_requests(1, "english"), {"batch_size": 3, "sort_by_length": True}, None),
    ("single_group", _sorted_requests(5, "english"), {"batch_size": 2, "sort_by_length": True}, None),
    # test_predict_batch.py: interleaved schemas inside one checkpoint split into two groups of three
    ("interleaved_schemas_sorted", [
        {"state": "s%d" % i, "questions": _Q_A if i % 2 == 0 else _Q_B, "model": "english"} for i in range(6)
    ], {"batch_size": 2, "sort_by_length": True}, None),
    ("interleaved_schemas_unsorted", [
        {"state": "s%d" % i, "questions": _Q_A if i % 2 == 0 else _Q_B, "model": "english"} for i in range(6)
    ], {"batch_size": 2, "sort_by_length": False}, None),
    # groups that differ in size across two schemas and two checkpoints
    ("three_groups_mixed_sizes", (
        [{"state": "a%d" % i, "questions": _Q_A, "model": "english"} for i in range(5)]
        + [{"state": "b%d" % i, "questions": _Q_B, "model": "english"} for i in range(2)]
        + [{"state": "c%d" % i, "questions": _Q_A, "model": "multilingual"} for i in range(3)]
    ), {"batch_size": 3, "sort_by_length": True}, None),
    # detection routes them: two English requests and one Hindi one
    ("auto_routed_by_detection", [
        {"state": "I was charged twice, please refund.", "questions": Q_GENERIC},
        {"state": {"body": _HINDI}, "questions": Q_GENERIC},
        {"state": "Please refund the duplicate charge on invoice 4411 today.", "questions": Q_GENERIC},
        {"state": "Where is my parcel?", "questions": Q_GENERIC},
    ], {"batch_size": 2, "sort_by_length": True}, None),
    # an agent that raises: the report is never stored on an error path, even after another group answered
    ("second_group_raises", _SIX, {"batch_size": 3, "sort_by_length": True}, "multilingual"),
    ("first_group_raises", _SIX, {"batch_size": 3, "sort_by_length": True}, "english"),
]
