"""Registered-checkpoint corpus for register_probe.json (SDK-neutral).

Consumed by `dump_routing_golden.py`, which calls `build_register_probe()` to run every scenario through
Python's own `laya.router.Router` with a stub in place of `laya.Agent`, so no model weights, no network and
no torch work are involved. A port copies this file verbatim and replays `register_probe.json` against its
own router, building each checkpoint with a fake predictor.

A scenario is {label, router, env, built, steps}:

    router   the Router(...) keyword arguments that matter: models ({name: source}, in order), default,
             revisions, sha256_digests, max_loaded, standalone_repos, revision. `hooks` is always one
             recorder of on_load / on_evict, and the vega lane is always off (`vega=False`): the ports
             have none.
    env      the environment variables set for the whole scenario (every other LAYA_* one is unset):
             {"LAYA_SHA256_DIGESTS": "..."} or null.
    built    {"ok": true, "warnings": [...]} when the Router was built, else the exception, as below.
    steps    run in order on that Router: {op, args, result, state}.

A source is a JSON string (a Hub repo id or a local path), null (no source) or a JSON array [repo, subfolder]
of one or two strings (the second may be null). The probe passes an array to Python as a tuple, so two
registrations of the same pair are equal. Anything else is invalid and Python raises TypeError.

ops (the `args` of each):
    register    {name, source, description?}    result ok = the canonical name; description is left out when
                                                the call passes none
    unregister  {name}                          result ok = null
    resolve     {name}                          result ok = the canonical key
    route       {model?, task?, state?}         result ok = {model, reason}; state defaults to an English line
    attach      {name}                          attaches a stub agent; result ok = null
    load        {name}                          result ok = what the build received {repo, subfolder, revision,
                                                expected_sha256}, or {resident: name} for an attached agent
    preload     {names}                         names null = every checkpoint with a source; result ok = null
    unload      {name}                          name null = everything; result ok = null
    setenv      {name, value}                   sets (or, with null, unsets) an environment variable mid-scenario;
                                                result ok = null

`result` is {"ok": value} or {"error_type": <Python class name>, "error_message": <str(exception)>}.
`state` is the router after the step: registered ([name, source, description] in order), models (every name,
built-ins first, in order), loaded (least recently used first), default, revisions, sha256_digests,
events (this step's [hook, name] pairs, on_load / on_evict), warnings (this step's laya near-typo
RuntimeWarnings, text only).
"""
import os
import sys
import types

ENV_NAMES = ("LAYA_SHA256_DIGESTS", "LAYA_REVISION", "LAYA_ONNX_DIR", "LAYA_ONNX_ROOT")
STATE_TEXT = "Please refund the duplicate charge on invoice 4411"
UNDECIDED_TEXT = "Quero cancelar"
SHA = {"a": "a" * 64, "b": "b" * 64, "c": "c" * 64}

# (label, router kwargs, env, steps)
SCENARIOS = []


def scenario(label, steps, router=None, env=None):
    SCENARIOS.append((label, router or {}, env, steps))


def reg(name, source, **extra):
    args = {"name": name, "source": source}
    args.update(extra)
    return {"op": "register", "args": args}


def unreg(name):
    return {"op": "unregister", "args": {"name": name}}


def resolve(name):
    return {"op": "resolve", "args": {"name": name}}


def route(**args):
    return {"op": "route", "args": args}


def attach(name):
    return {"op": "attach", "args": {"name": name}}


def load(name):
    return {"op": "load", "args": {"name": name}}


def preload(names=None):
    return {"op": "preload", "args": {"names": names}}


def unload(name=None):
    return {"op": "unload", "args": {"name": name}}


def setenv(name, value):
    return {"op": "setenv", "args": {"name": name, "value": value}}


# ------------------------------------------------------------------------------------------------ the registry
scenario("fresh_router", [
    resolve("english"), resolve(" ML "), resolve("typed"), resolve("DEFAULT"), resolve("laya-multilingual"),
    resolve("papers"), resolve(""), resolve("  Papers/Q "),
    route(model="papers"), route(task="papers"), route(model="en"), route(task="typed_decisions"),
    route(task="typed-decisions"), route(),
])

scenario("constructor_models", [
    resolve("papers"), resolve(" PAPERS "), resolve("ml"), resolve("nope"),
    route(model="papers"), route(model="tone"), route(task="tone"), route(model="Papers "),
    route(state=STATE_TEXT), route(state=UNDECIDED_TEXT),
    route(model="nope"),
], router={"models": {"papers": "/tmp/laya-papers", "tone": ["acme/laya-tone", None]}})

scenario("constructor_models_keep_order_and_canonicalise", [
    resolve("zeta"), resolve("alpha"), resolve("mid.dle_1-x"),
], router={"models": {"Zeta": "/z", "alpha": "/a", "Mid.dle_1-X": ["org/repo", "folder"]}})

scenario("constructor_repoints_a_builtin_or_an_alias", [
    load("english"), load("en"), load("multilingual"), load("typed-decisions"),
], router={"models": {"english": "/tmp/my-english", "ml": ["org/ml", "sub"]}, "max_loaded": 3})

scenario("constructor_refuses_an_invalid_name", [], router={"models": {"Bad/Name": "/x"}})
scenario("constructor_refuses_auto", [], router={"models": {"auto": "/x"}})
scenario("constructor_refuses_vega", [], router={"models": {"vega": "/x"}})
scenario("constructor_default_must_be_known", [], router={"default": "papers"})
scenario("constructor_revisions_must_name_known_checkpoints", [], router={"revisions": {"papers": "abc"}})
scenario("constructor_digests_must_name_known_checkpoints", [],
         router={"sha256_digests": {"papers": {"model.safetensors": SHA["a"]}}})

# ------------------------------------------------------------------------------------------------ register
scenario("register_returns_the_canonical_name", [
    reg("Tone", "acme/laya-tone", description="tone"),
    reg("tone", "/tmp/tone-v2"),
    reg(" Papers.V2 ", "/tmp/papers"),
    reg("0day", "/tmp/zero"),
    reg("a", ["org/x", "sub"], description=""),
    reg("b", ["org/y", ""]),
    reg("c", ["org/z", None]),
    reg("d", ["only-repo"]),
    reg("e", ""),
    reg("f", None),
])

scenario("register_replaces_source_and_keeps_description", [
    reg("tone", "acme/laya-tone", description="first"),
    reg("tone", "acme/laya-tone-v2"),
    reg("tone", "acme/laya-tone-v3", description="second"),
    reg("Tone", "acme/laya-tone-v3", description=None),
])

scenario("register_repoints_a_builtin_and_its_aliases", [
    reg("english", "/tmp/my-english"),
    reg("en", "/tmp/alias"),
    reg("ML", ["org/ml", "sub"]),
    reg("default", "/tmp/default-alias"),
    reg("Typed", "/tmp/typed", description="ignored by registered"),
    load("english"), load("multilingual"), load("typed-decisions"),
], router={"max_loaded": 3})

scenario("register_refuses_invalid_names", [
    reg("Bad/Name", "/x"), reg("", "/x"), reg("   ", "/x"), reg("-dash", "/x"), reg("a b", "/x"),
    reg(".dot", "/x"), reg("_under", "/x"), reg("a/b", "/x"), reg("na\u00efve", "/x"), reg("tab\there", "/x"),
    reg("line\nbreak", "/x"), reg("\u212a", "/x"),
    reg("a.b_c-d", "/x"), reg("9", "/x"), reg("x" * 64, "/x"),
])

scenario("register_refuses_auto_and_vega", [
    reg("auto", "/x"), reg("AUTO", "/x"), reg(" Auto ", "/x"), reg("vega", "/x"), reg("Vega", "/x"),
    reg("vega", None), reg("auto", None), reg("vega", 5),
    reg("autopilot", "/x"), reg("vega2", "/x"),
])

scenario("register_refuses_an_invalid_source_and_stores_nothing", [
    reg("tone", 42), reg("tone", 4.5), reg("tone", True), reg("tone", {"a": 1}), reg("tone", 0),
    reg("tone", []), reg("tone", ["a", "b", "c"]), reg("tone", [None, None]), reg("tone", ["acme/laya-tone", 5]),
    reg("tone", [5]), reg("tone", [5, "x"]), reg("tone", [["a"], "b"]), reg("tone", [True, "b"]),
    reg("tone", [None]),
])

scenario("register_refusal_keeps_the_old_entry", [
    reg("a", "/a", description="A"),
    reg("a", 42, description="B"),
    reg("Bad/Name", "/x", description="x"),
    reg("a", ["a", "b", "c"]),
], router={"models": {"b": "/b"}, "sha256_digests": {"b": None}})

scenario("register_name_check_comes_before_the_source_check", [
    reg("Bad/Name", 42), reg("auto", 42), reg("vega", 42), reg("tone", 42), reg("english", 42),
])

# ------------------------------------------------------------------------------------------------ near-typo warning
scenario("near_typo_warns_and_registers", [
    reg("englsh", "/tmp/x"), reg("typed-decision", "/tmp/x"), reg("enlgish", "/tmp/x"),
    reg("multilingua", "/tmp/x"), reg("multilingual2", "/tmp/x"), reg("Englis", "/tmp/x"),
    reg("typed-decisionz", "/tmp/x"), reg("multi-lingual", "/tmp/x"),
    reg("englsh", "/tmp/y"),
    route(model="englsh"),
])

scenario("near_typo_stays_quiet", [
    reg("papers", "/tmp/papers"), reg("tone", "/tmp/tone"), reg("english", "/tmp/my-english"),
    reg("en", "/tmp/alias"), reg("ml", "/tmp/ml-alias"), reg("enx", "/tmp/x"), reg("engl", "/tmp/x"),
    reg("englishh2", "/tmp/x"), reg("laya", "/tmp/laya-alias"),
    reg("Bad/Name", "/tmp/x"), reg("englsh/x", "/tmp/x"), reg("englsh", 42), reg("auto", "/x"), reg("vega", "/x"),
])

scenario("near_typo_in_the_constructor", [
    resolve("englsh"),
], router={"models": {"englsh": "/tmp/x"}})

# ------------------------------------------------------------------------------------------------ attach
scenario("attach_registers_an_unknown_name_with_no_source", [
    attach("adhoc"),
    route(model="adhoc"),
    unload("adhoc"),
    load("adhoc"),
    preload(),
    attach("Bad/Name"),
    attach("auto"),
    attach("vega"),
    attach("englsh"),
])

scenario("attach_keeps_the_source_of_a_known_name", [
    attach("papers"), load("papers"), unload("papers"), load("papers"),
], router={"models": {"papers": "/tmp/laya-papers"}})

scenario("register_over_an_attached_name_unloads_it", [
    attach("adhoc"),
    reg("adhoc", "/tmp/adhoc"),
    load("adhoc"),
    reg("adhoc", "/tmp/adhoc"),
    reg("adhoc", "/tmp/adhoc-2"),
])

# ------------------------------------------------------------------------------------------------ unregister
scenario("unregister_removes_a_registered_name", [
    attach("a"),
    unreg("a"),
    resolve("a"),
    route(model="a"),
    unreg("A"),
    reg("a", "/a"),
    unreg(" a "),
], router={"models": {"a": "/a", "b": "/b"}, "revisions": {"a": "main"}, "sha256_digests": {"a": None}})

scenario("unregister_refuses_builtins_and_unknown_names", [
    unreg("english"), unreg("ml"), unreg("typed"), unreg("TYPED-DECISIONS"), unreg("never-registered"),
    unreg(""), unreg("vega"), unreg("auto"),
], router={"models": {"b": "/b"}})

scenario("unregister_refuses_the_default", [
    unreg("papers"), route(state="12345"), reg("papers", "/y"), unreg("Papers"), route(state=UNDECIDED_TEXT),
], router={"models": {"papers": "/x"}, "default": "papers"})

scenario("unregister_drops_pins_and_digests", [
    load("a"),
    unreg("a"),
    reg("a", "/again"),
    load("a"),
], router={"models": {"a": "/a"}, "revisions": {"a": "abc123"},
           "sha256_digests": {"a": {"model.safetensors": SHA["a"]}}})

scenario("unregister_unloads_a_resident_agent", [
    load("papers"), load("tone"), unreg("papers"), unreg("tone"),
], router={"models": {"papers": "/p", "tone": "/t"}, "max_loaded": 3})

# ------------------------------------------------------------------------------------------------ replace and evict
scenario("register_with_a_new_source_unloads_and_evicts", [
    attach("papers"),
    reg("papers", "/y"),
    attach("papers"),
    reg("papers", "/y"),
    reg("fresh", "/z"),
    load("papers"),
    reg("papers", ["/y", None]),
    reg("papers", "/y"),
], router={"models": {"papers": "/x"}})

scenario("register_repointing_a_builtin_to_its_own_source_keeps_it", [
    load("english"),
    reg("english", ["convaiinnovations/laya", None]),
    reg("multilingual", ["convaiinnovations/laya", "multilingual"]),
    reg("english", "/mine"),
], router={"max_loaded": 3})

scenario("max_loaded_evicts_registered_names_like_builtins", [
    load("papers"), load("tone"), load("papers"), load("english"), preload(["tone"]),
], router={"models": {"papers": "/p", "tone": ["acme/tone", "v2"]}, "max_loaded": 1})

# ------------------------------------------------------------------------------------------------ load, preload, unload
scenario("load_hands_the_source_to_the_agent", [
    load("papers"), load("tone"), load("english"), load("multilingual"), load("typed-decisions"),
    preload(["papers", "english"]),
    unload("papers"),
    unload(),
], router={"models": {"papers": "/tmp/laya-papers", "tone": ["acme/laya-tone", "v2"]}, "max_loaded": 5})

scenario("preload_without_names_builds_every_checkpoint_with_a_source", [
    attach("adhoc"), unload("adhoc"), preload(),
], router={"models": {"papers": "/tmp/laya-papers"}})

scenario("preload_unknown_name", [
    preload(["papers", "nope"]),
], router={"models": {"papers": "/p"}})

scenario("load_and_unload_unknown_name", [
    load("nope"), unload("nope"), load(""), preload(["Nope"]),
])

# ------------------------------------------------------------------------------------------------ routing
scenario("a_registered_checkpoint_is_never_chosen_automatically", [
    route(state=STATE_TEXT), route(state=UNDECIDED_TEXT), route(state="12345"), route(state="Mein Konto wurde belastet"),
    route(state=STATE_TEXT, model="papers"), route(state=STATE_TEXT, task="Tone"),
], router={"models": {"papers": "/tmp/laya-papers", "tone": ["acme/laya-tone", None]}})

scenario("default_may_be_a_registered_name", [
    route(state=UNDECIDED_TEXT), route(state="12345"), route(state=STATE_TEXT), route(state="Mein Konto wurde belastet"),
    reg("papers", "/other"), route(state="12345"),
], router={"models": {"papers": "/x"}, "default": " Papers "})

scenario("default_may_be_an_alias_of_a_builtin", [
    route(state="12345"), unreg("english"),
], router={"default": "en"})

# ------------------------------------------------------------------------------------------------ revisions and digests
scenario("revisions_and_digests_are_keyed_by_the_registered_name", [
    load("papers"), load("tone"), load("english"),
], router={"models": {"papers": "/tmp/laya-papers", "tone": ["acme/tone", None]},
           "revisions": {"Papers": "abc123", "tone": "  ", "en": "main"}, "revision": "shared",
           "sha256_digests": {"papers": {"model.safetensors": SHA["a"]}, "tone": None},
           "max_loaded": 5})

scenario("a_router_revision_reaches_a_registered_checkpoint", [
    load("papers"), reg("tone", "/t"), load("tone"),
], router={"models": {"papers": "/tmp/laya-papers"}, "revision": "v1", "max_loaded": 5})

scenario("nested_env_digests_name_a_registered_checkpoint", [
    load("papers"), load("english"),
], router={"models": {"papers": "/tmp/laya-papers"}, "max_loaded": 5},
    env={"LAYA_SHA256_DIGESTS": '{"papers": {"model.safetensors": "%s"}}' % SHA["b"]})

scenario("nested_env_digests_for_an_unregistered_name_fail_the_constructor", [], router={},
         env={"LAYA_SHA256_DIGESTS": '{"papers": {"model.safetensors": "%s"}}' % SHA["b"]})

scenario("nested_env_digests_reach_a_checkpoint_registered_later", [
    setenv("LAYA_SHA256_DIGESTS", '{"english": {"model.safetensors": "%s"}, "papers": {"model.safetensors": "%s"}}'
           % (SHA["c"], SHA["b"])),
    reg("mine", "/tmp/laya-mine"),
    reg("papers", "/tmp/laya-papers"),
    load("mine"), load("papers"),
    reg("mine", "/tmp/laya-mine-2"),
    unreg("papers"),
    setenv("LAYA_SHA256_DIGESTS", '{"papers": {"model.safetensors": "%s"}}' % SHA["a"]),
    reg("papers", "/tmp/laya-papers"),
    load("papers"),
], router={"max_loaded": 5})

scenario("nested_env_digests_for_a_later_name_are_a_placeholder_when_unnamed", [
    reg("mine", "/tmp/laya-mine"), load("mine"),
], router={"max_loaded": 5},
    env={"LAYA_SHA256_DIGESTS": '{"english": {"model.safetensors": "%s"}}' % SHA["c"]})

scenario("a_flat_env_names_no_checkpoint", [
    reg("mine", "/tmp/laya-mine"), load("mine"),
], router={"max_loaded": 5}, env={"LAYA_SHA256_DIGESTS": '{"model.safetensors": "%s"}' % SHA["a"]})

scenario("a_mixed_env_refuses_register_and_rolls_it_back", [
    setenv("LAYA_SHA256_DIGESTS", '{"english": {"model.safetensors": "%s"}, "multilingual": "x"}' % SHA["a"]),
    reg("mine", "/tmp/laya-mine", description="mine"),
    reg("b", "/b-v2", description="B"),
    reg("english", "/tmp/my-english"),
    resolve("mine"),
    setenv("LAYA_SHA256_DIGESTS", '{"mine": {"model.safetensors": "%s"}}' % SHA["a"]),
    reg("mine", "/tmp/laya-mine", description="mine"),
], router={"models": {"b": "/b"}, "sha256_digests": {"b": None}})

# ------------------------------------------------------------------------------------------------ standalone repos
scenario("standalone_repos_swap_the_builtin_sources", [
    load("english"), load("multilingual"), load("typed-decisions"), load("ml"),
    reg("english", ["convaiinnovations/laya", None]),
    reg("multilingual", "convaiinnovations/laya-multilingual"),
    reg("typed", ["convaiinnovations/laya", "typed-decisions"]),
], router={"standalone_repos": True, "max_loaded": 5})

scenario("standalone_repos_keep_registered_names", [
    load("papers"), preload(),
], router={"standalone_repos": True, "models": {"papers": "org/papers"}, "max_loaded": 5})

scenario("bundle_repo_is_the_default", [
    load("english"), load("multilingual"), load("typed-decisions"),
], router={"standalone_repos": False, "max_loaded": 5})


# ------------------------------------------------------------------------------------------------ the driver
class _Recorder:
    """A hook that records on_load / on_evict as [event, model]."""

    def __init__(self):
        self.events = []

    def on_load(self, ctx):
        self.events.append(["on_load", ctx.model])

    def on_evict(self, ctx):
        self.events.append(["on_evict", ctx.model])


class _Built:
    """What `Agent(repo, **kwargs)` would have been given."""

    def __init__(self, repo, **kwargs):
        self.received = {"repo": repo, "subfolder": kwargs.get("subfolder"), "revision": kwargs.get("revision"),
                         "expected_sha256": kwargs.get("expected_sha256")}


class _Attached:
    def __init__(self, name):
        self.name = name


def _result(fn):
    try:
        return {"ok": fn()}
    except Exception as exc:  # the probe records whatever Python raised
        return {"error_type": type(exc).__name__, "error_message": str(exc)}


def _source_of(value):
    return tuple(value) if isinstance(value, (list, tuple)) else value


def _done(fn):
    """The result of a call whose return value is not part of the probe."""
    fn()
    return None


def _models_arg(models):
    return {name: _source_of(spec) for name, spec in models.items()}


def _state(router, recorder, warned):
    registered = router.registered
    return {
        "registered": [[name, entry["source"], entry["description"]] for name, entry in registered.items()],
        "models": list(router.models),
        "loaded": list(router.loaded),
        "default": router.default,
        "revisions": dict(router.revisions),
        "sha256_digests": {k: (None if v is None else dict(v)) for k, v in router.sha256_digests.items()},
        "events": list(recorder.events),
        "warnings": list(warned),
    }


def _run_step(router, step):
    op, args = step["op"], step["args"]
    if op == "register":
        kwargs = {"description": args["description"]} if "description" in args else {}
        return _result(lambda: router.register(args["name"], _source_of(args["source"]), **kwargs))
    if op == "unregister":
        return _result(lambda: router.unregister(args["name"]))
    if op == "resolve":
        return _result(lambda: router.resolve(args["name"]))
    if op == "route":
        kwargs = {k: args[k] for k in ("model", "task") if k in args}

        def decide():
            decision = router.route(args.get("state", STATE_TEXT), **kwargs)
            return {"model": decision.model, "reason": decision.reason}
        return _result(decide)
    if op == "attach":
        return _result(lambda: _done(lambda: router.attach(args["name"], _Attached(args["name"]))))
    if op == "load":
        def build():
            agent = router.load(args["name"])
            return agent.received if isinstance(agent, _Built) else {"resident": agent.name}
        return _result(build)
    if op == "preload":
        return _result(lambda: _done(lambda: router.preload(args["names"])))
    if op == "unload":
        return _result(lambda: router.unload(args["name"]))
    if op == "setenv":
        if args["value"] is None:
            os.environ.pop(args["name"], None)
        else:
            os.environ[args["name"]] = args["value"]
        return {"ok": None}
    raise ValueError("unknown op %r" % op)


def _near_typo(caught):
    return [str(w.message) for w in caught if str(w.message).startswith("laya: checkpoint name")]


def _with_env(values, fn):
    saved = {name: os.environ.pop(name, None) for name in ENV_NAMES}
    try:
        for name, value in (values or {}).items():
            os.environ[name] = value
        return fn()
    finally:
        for name in ENV_NAMES:
            os.environ.pop(name, None)
        for name, value in saved.items():
            if value is not None:
                os.environ[name] = value


def _run_scenario(label, kwargs, env, steps):
    import warnings

    from laya.router import Router

    def run():
        recorder = _Recorder()
        ctor = {k: v for k, v in kwargs.items() if k != "models"}
        if "models" in kwargs:
            ctor["models"] = _models_arg(kwargs["models"])
        holder = {}

        def construct():
            holder["router"] = Router(hooks=[recorder], vega=False, **ctor)
            return True

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            built = _result(construct)
        built_warnings = _near_typo(caught)
        record = {"label": label, "router": kwargs, "env": env, "built": built, "steps": []}
        if "ok" in built:
            built["warnings"] = built_warnings
        else:
            return record
        router = holder["router"]
        recorder.events.clear()
        for step in steps:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                result = _run_step(router, step)
            state = _state(router, recorder, _near_typo(caught))
            recorder.events.clear()
            record["steps"].append({"op": step["op"], "args": step["args"], "result": result, "state": state})
        return record

    return _with_env(env, run)


def build_register_probe():
    import laya  # noqa: F401  (the package, so that `laya.agent` below is a submodule of it)

    stub = types.ModuleType("laya.agent")
    stub.Agent = _Built
    previous = sys.modules.get("laya.agent")
    sys.modules["laya.agent"] = stub
    try:
        cases = [_run_scenario(*scenario_) for scenario_ in SCENARIOS]
    finally:
        if previous is None:
            sys.modules.pop("laya.agent", None)
        else:
            sys.modules["laya.agent"] = previous
    return {"cases": cases}
