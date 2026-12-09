//! Replays `laya-java/fixtures/hooks.json`, the hook cases Python recorded with stub hooks and a fake
//! inference (`laya-java/scripts/gen_fixtures.py`, `hook_dispatch()`), against the engine's hook flow
//! with no model: the engine's dispatch, its `predict_batch` over a fake whose result `i` is `110 + i`,
//! the registry, the process-wide defaults, `skip`, usage and the timeout validation. The cases
//! Rust has no counterpart for are in the pinned lists below, each with its reason.
//!
//! Default hooks and the `log` capture are process-wide, so every test here takes the lock `serial` returns.

use laya::answers::{LayaResult, Usage};
use laya::hook_harness::{HookedFake, dispatch_event};
use laya::hooks::{
    CallHooks, Hook, HookError, HookEvent, HookRef, HookRegistry, HookSettings, HooksInstalled,
    PredictContext, add_default_hook, aggregate_usage, clear_default_hooks, default_hooks,
    set_default_hooks, validate_timeout, validate_timeout_opt,
};
use laya::questions::{Question, QuestionSet};
use laya::{BatchOptions, LayaError};
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, MutexGuard, Once};
use std::thread::ThreadId;

// ---- the fixture ----------------------------------------------------------------------------------

fn golden() -> Value {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("laya-java")
        .join("fixtures")
        .join("hooks.json");
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("cannot read the hooks fixture {}: {e}", path.display()));
    serde_json::from_str(&text).expect("hooks.json is JSON")
}

fn section(name: &str) -> Vec<Value> {
    golden()[name]
        .as_array()
        .unwrap_or_else(|| panic!("{name} is a list"))
        .clone()
}

fn strings(value: &Value) -> Vec<String> {
    value
        .as_array()
        .unwrap_or_else(|| panic!("{value} is a list"))
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect()
}

fn ints(value: &Value) -> Vec<i64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_i64().unwrap())
        .collect()
}

// ---- warnings and the lock ------------------------------------------------------------------------

struct Capture;
static SEEN: Mutex<Vec<(ThreadId, String, log::Level, String)>> = Mutex::new(Vec::new());
static INSTALL: Once = Once::new();
static LOGGER: Capture = Capture;

impl log::Log for Capture {
    fn enabled(&self, _: &log::Metadata) -> bool {
        true
    }
    fn log(&self, record: &log::Record) {
        SEEN.lock().unwrap().push((
            std::thread::current().id(),
            record.target().to_string(),
            record.level(),
            record.args().to_string(),
        ));
    }
    fn flush(&self) {}
}

fn take_warnings() -> Vec<String> {
    let me = std::thread::current().id();
    let mut seen = SEEN.lock().unwrap();
    let mine = seen
        .iter()
        .filter(|(thread, target, level, _)| {
            *thread == me && target == "laya" && *level == log::Level::Warn
        })
        .map(|(_, _, _, message)| message.clone())
        .collect();
    seen.retain(|(thread, ..)| *thread != me);
    mine
}

static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

struct Serial(#[allow(dead_code)] MutexGuard<'static, ()>);

/// The test lock, with no default hooks left over, a clean warning capture and no warning remembered
/// as already shown.
fn serial() -> Serial {
    let guard = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    clear_default_hooks();
    INSTALL.call_once(|| {
        log::set_logger(&LOGGER).expect("no other logger in the hooks golden binary");
        log::set_max_level(log::LevelFilter::Warn);
    });
    laya::long_prediction::reset_warnings_shown();
    take_warnings();
    Serial(guard)
}

impl Drop for Serial {
    fn drop(&mut self) {
        clear_default_hooks();
    }
}

// ---- the stub hook --------------------------------------------------------------------------------

#[derive(Debug, Clone, Default)]
struct Call {
    name: String,
    event: &'static str,
    states: Vec<String>,
    questions: Vec<String>,
    model: Option<String>,
    max_len: Option<i64>,
    head_max_len: Option<i64>,
    results: Option<Vec<i64>>,
    usage: Option<(i64, i64)>,
    error: Option<String>,
    elapsed_set: bool,
    run_id: String,
}

#[derive(Default)]
struct Recorder {
    calls: Mutex<Vec<Call>>,
}

/// The prediction the golden's stub makes: `in = v`, `out = v - 10`.
fn pred(v: u32) -> LayaResult {
    LayaResult::new(
        "stub",
        Vec::new(),
        HashMap::new(),
        Usage {
            input_tokens: v,
            output_tokens: v.saturating_sub(10),
        },
    )
}

fn questions_of(ids: &[&str]) -> QuestionSet {
    let mut set = QuestionSet::new();
    for id in ids {
        set.insert(
            *id,
            Question::noul(json!(format!("q {id}")), Value::Null, Value::Null),
        )
        .unwrap();
    }
    set
}

fn state_text(state: &Value) -> String {
    state
        .as_str()
        .map_or_else(|| state.to_string(), str::to_string)
}

/// Named `StubHook`, as the recorded warnings say; `label` is the fixture's own name for it. It
/// implements the events in `events` (all of them when empty), records each call, then acts out
/// `behaviour[event]`.
struct StubHook {
    label: String,
    events: HashSet<String>,
    behaviour: HashMap<String, String>,
    rec: Arc<Recorder>,
}

fn stub(label: &str, rec: &Arc<Recorder>) -> StubHook {
    StubHook {
        label: label.to_string(),
        events: HashSet::new(),
        behaviour: HashMap::new(),
        rec: rec.clone(),
    }
}

impl StubHook {
    fn fire(&self, event: HookEvent, ctx: &mut PredictContext) -> Result<(), HookError> {
        let event_name = event.as_str();
        self.rec.calls.lock().unwrap().push(Call {
            name: self.label.clone(),
            event: event_name,
            states: ctx.states.iter().map(state_text).collect(),
            questions: ctx.questions.ids().map(str::to_string).collect(),
            model: ctx.model.clone(),
            max_len: ctx.max_len,
            head_max_len: ctx.head_max_len,
            results: ctx.results.as_ref().map(|rs| {
                rs.iter()
                    .map(|r| i64::from(r.usage().input_tokens))
                    .collect()
            }),
            usage: ctx
                .usage
                .map(|u| (i64::from(u.input_tokens), i64::from(u.output_tokens))),
            error: ctx.error.clone(),
            elapsed_set: ctx.elapsed_ms.is_some(),
            run_id: ctx.run_id.clone(),
        });
        let Some(behaviour) = self.behaviour.get(event_name) else {
            return Ok(());
        };
        let (kind, arg) = behaviour.split_once(':').unwrap_or((behaviour, ""));
        match kind {
            "raise" => return Err(HookError::new(format!("boom from {}", self.label))),
            "skip" => {
                let n: u32 = arg.parse().unwrap();
                ctx.skip((0..n).map(|i| pred(10 + i)).collect())?;
            }
            "states" => ctx.states = arg.split(',').map(|s| json!(s)).collect(),
            "questions" => {
                ctx.questions = questions_of(&arg.split(',').collect::<Vec<_>>());
            }
            "max_len" => ctx.max_len = Some(arg.parse().unwrap()),
            "head_max_len" => ctx.head_max_len = Some(arg.parse().unwrap()),
            "results" => ctx.results = Some(vec![pred(510)]),
            other => panic!("unknown behaviour {other}"),
        }
        Ok(())
    }
}

impl Hook for StubHook {
    fn handles(&self, event: HookEvent) -> bool {
        self.events.is_empty() || self.events.contains(event.as_str())
    }
    fn on_predict_start(&self, ctx: &mut PredictContext) -> Result<(), HookError> {
        self.fire(HookEvent::PredictStart, ctx)
    }
    fn on_predict_end(&self, ctx: &mut PredictContext) -> Result<(), HookError> {
        self.fire(HookEvent::PredictEnd, ctx)
    }
    fn on_route(&self, ctx: &mut PredictContext) -> Result<(), HookError> {
        self.fire(HookEvent::Route, ctx)
    }
    fn on_load(&self, ctx: &mut PredictContext) -> Result<(), HookError> {
        self.fire(HookEvent::Load, ctx)
    }
    fn on_evict(&self, ctx: &mut PredictContext) -> Result<(), HookError> {
        self.fire(HookEvent::Evict, ctx)
    }
    fn on_error(&self, ctx: &mut PredictContext) -> Result<(), HookError> {
        self.fire(HookEvent::Error, ctx)
    }
}

fn event_of(name: &str) -> HookEvent {
    match name {
        "on_predict_start" => HookEvent::PredictStart,
        "on_predict_end" => HookEvent::PredictEnd,
        "on_route" => HookEvent::Route,
        "on_load" => HookEvent::Load,
        "on_evict" => HookEvent::Evict,
        "on_error" => HookEvent::Error,
        other => panic!("unknown event {other}"),
    }
}

/// The fixture's labels for `hooks`, looked up by identity in `named`.
fn labels(hooks: &[HookRef], named: &[(String, Arc<StubHook>)]) -> Vec<String> {
    hooks
        .iter()
        .map(|h| {
            named
                .iter()
                .find(|(_, s)| std::ptr::addr_eq(Arc::as_ptr(s), Arc::as_ptr(h)))
                .map_or_else(|| "?".to_string(), |(label, _)| label.clone())
        })
        .collect()
}

// ---- dispatch -------------------------------------------------------------------------------------

#[test]
fn dispatch_replays_every_recorded_case() {
    let _one = serial();
    let cases = section("dispatch");
    for case in &cases {
        let name = case["case"].as_str().unwrap();
        laya::long_prediction::reset_warnings_shown();
        take_warnings();
        let rec = Arc::new(Recorder::default());
        let event = event_of(case["event"].as_str().unwrap());
        let chain: Vec<HookRef> = case["chain"]
            .as_array()
            .unwrap()
            .iter()
            .map(|h| {
                let mut hook = stub(h["name"].as_str().unwrap(), &rec);
                hook.events = strings(&h["events"]).into_iter().collect();
                if let Some(b) = h["behaviour"].as_str() {
                    hook.behaviour
                        .insert(event.as_str().to_string(), b.to_string());
                }
                Arc::new(hook) as HookRef
            })
            .collect();
        let mut ctx = PredictContext::new(
            vec![json!("s0"), json!("s1"), json!("s2")],
            questions_of(&["q"]),
        );
        let outcome = dispatch_event(
            &chain,
            event,
            &mut ctx,
            case["raise_errors"].as_bool().unwrap(),
        );
        let calls: Vec<String> = rec
            .calls
            .lock()
            .unwrap()
            .iter()
            .map(|c| format!("{}.{}", c.name, c.event))
            .collect();
        assert_eq!(strings(&case["calls"]), calls, "{name}: calls");
        match case["raised"].get("message") {
            Some(message) => {
                let error = outcome.expect_err(name);
                assert_eq!(message.as_str().unwrap(), error.to_string(), "{name}");
            }
            None => assert!(outcome.is_ok(), "{name}: {outcome:?}"),
        }
        assert_eq!(
            strings(&case["warnings"]),
            take_warnings(),
            "{name}: warnings"
        );
        match case["results"].as_u64() {
            Some(n) => assert_eq!(
                n as usize,
                ctx.results.as_ref().map_or(0, Vec::len),
                "{name}: results"
            ),
            None => assert!(ctx.results.is_none(), "{name}: results"),
        }
    }
    assert_eq!(10, cases.len());
}

// ---- skip -----------------------------------------------------------------------------------------

#[test]
fn skip_replays_every_recorded_case() {
    let cases = section("skip");
    for case in &cases {
        let name = case["case"].as_str().unwrap();
        let mut ctx = PredictContext::new(
            vec![Value::Null; case["states"].as_u64().unwrap() as usize],
            QuestionSet::new(),
        );
        let results: Vec<LayaResult> = (0..case["results"].as_u64().unwrap() as u32)
            .map(|i| pred(10 + i))
            .collect();
        let outcome = ctx.skip(results);
        if case["accepted"].as_bool().unwrap() {
            outcome.unwrap_or_else(|e| panic!("{name}: {e}"));
            let assigned: Vec<i64> = ctx
                .results
                .as_ref()
                .unwrap()
                .iter()
                .map(|r| i64::from(r.usage().input_tokens))
                .collect();
            assert_eq!(ints(&case["assigned"]), assigned, "{name}");
        } else {
            let error = outcome.expect_err(name);
            assert_eq!(case["error"].as_str().unwrap(), error.to_string(), "{name}");
            assert!(
                ctx.results.is_none(),
                "{name}: a refused skip assigned results"
            );
        }
    }
    assert_eq!(10, cases.len());
}

// ---- usage ----------------------------------------------------------------------------------------

#[test]
fn usage_replays_every_recorded_case_but_the_none_usage_one() {
    // A Rust `LayaResult` always carries a `Usage` value, so Python's result whose usage is None has
    // no counterpart. Pinned: exactly this one case.
    const PYTHON_ONLY: [&str; 1] = ["a-null-usage-block"];
    let cases = section("usage");
    let mut skipped = Vec::new();
    for case in &cases {
        let name = case["case"].as_str().unwrap();
        if case["results"]
            .as_array()
            .unwrap()
            .iter()
            .any(|r| r.get("__usage_is_none__").is_some())
        {
            skipped.push(name.to_string());
            continue;
        }
        // A missing or null token count is 0 and a float truncates, as `int()` does in Python.
        let tokens = |r: &Value, key: &str| -> u32 {
            r.get(key)
                .and_then(Value::as_f64)
                .map_or(0, |v| v.trunc() as u32)
        };
        let results: Vec<LayaResult> = case["results"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| {
                LayaResult::new(
                    "stub",
                    Vec::new(),
                    HashMap::new(),
                    Usage {
                        input_tokens: tokens(r, "input_tokens"),
                        output_tokens: tokens(r, "output_tokens"),
                    },
                )
            })
            .collect();
        let total = aggregate_usage(&results);
        assert_eq!(
            (
                case["total"]["input_tokens"].as_u64().unwrap() as u32,
                case["total"]["output_tokens"].as_u64().unwrap() as u32
            ),
            (total.input_tokens, total.output_tokens),
            "{name}"
        );
    }
    assert_eq!(PYTHON_ONLY.to_vec(), skipped);
    assert_eq!(9, cases.len());
}

// ---- timeouts -------------------------------------------------------------------------------------

#[test]
fn timeouts_replay_every_recorded_case_but_the_integer_spellings() {
    // Python's `0` and `-1` are ints, which it prints as `0` and `-1`; a Rust timeout is always an
    // `f64`, whose refusal reads `0.0` and `-1.0`, the same text Python gives the floats `0.0` and
    // `-1.0`. Pinned: these two inputs, whose float spelling is asserted instead.
    const INT_SPELLED: [(&str, &str); 2] = [("0", "0.0"), ("-1", "-1.0")];
    let cases = section("timeouts");
    let mut checked = 0;
    for case in &cases {
        let input = case["input"].as_str().unwrap();
        let accepted = case["accepted"].as_bool().unwrap();
        if input == "None" {
            assert_eq!(None, validate_timeout_opt(None).unwrap());
            checked += 1;
            continue;
        }
        let seconds: f64 = if accepted {
            case["value"].as_f64().unwrap()
        } else {
            input.parse().unwrap_or_else(|e| panic!("{input}: {e}"))
        };
        let outcome = validate_timeout(seconds);
        if accepted {
            assert_eq!(seconds, outcome.unwrap(), "{input}");
        } else {
            let error = outcome.expect_err(input);
            assert!(
                matches!(error, LayaError::InvalidHooksTimeout(_)),
                "{input}"
            );
            let want = case["error"].as_str().unwrap();
            let want = match INT_SPELLED.iter().find(|(spelled, _)| *spelled == input) {
                Some((_, float)) => want.replace(&format!("got {input}"), &format!("got {float}")),
                None => want.to_string(),
            };
            assert_eq!(want, error.to_string(), "{input}");
        }
        checked += 1;
    }
    assert_eq!(16, checked);
    assert_eq!(16, cases.len());
}

// ---- registry -------------------------------------------------------------------------------------

#[test]
fn registry_replays_every_recorded_case() {
    let cases = section("registry");
    for case in &cases {
        let name = case["case"].as_str().unwrap();
        let registry = HookRegistry::new();
        let rec = Arc::new(Recorder::default());
        let named: std::cell::RefCell<Vec<(String, Arc<StubHook>)>> = Default::default();
        let get = |label: &str| -> Arc<StubHook> {
            if let Some((_, hook)) = named.borrow().iter().find(|(l, _)| l == label) {
                return hook.clone();
            }
            let hook = Arc::new(stub(label, &rec));
            named.borrow_mut().push((label.to_string(), hook.clone()));
            hook
        };
        let names = |list: &str| -> Vec<String> {
            list.split(['[', ']', ','])
                .filter(|n| !n.is_empty())
                .map(str::to_string)
                .collect()
        };
        let mut blocks: HashMap<String, HooksInstalled<'_>> = HashMap::new();
        let script = strings(&case["script"]);
        let steps = case["steps"].as_array().unwrap();
        for (i, op) in script.iter().enumerate() {
            assert_eq!(steps[i]["op"].as_str().unwrap(), op, "{name}");
            let (verb, rest) = op.split_once(':').unwrap();
            match verb {
                "add" => {
                    let hooks: Vec<HookRef> =
                        names(rest).iter().map(|n| get(n) as HookRef).collect();
                    registry.add_hooks(hooks);
                }
                "remove" => {
                    let removed = registry.remove_hook(&(get(rest) as HookRef));
                    assert_eq!(
                        steps[i]["returned"].as_bool().unwrap(),
                        removed,
                        "{name}: {op}"
                    );
                }
                "enter" => {
                    let (id, list) = rest.split_once(':').unwrap();
                    let hooks: Vec<HookRef> =
                        names(list).iter().map(|n| get(n) as HookRef).collect();
                    blocks.insert(id.to_string(), registry.hooks_installed(hooks));
                }
                "exit" => drop(blocks.remove(rest).unwrap()),
                other => panic!("{name}: unknown op {other}"),
            }
            assert_eq!(
                strings(&steps[i]["hooks"]),
                labels(&registry.hooks(), &named.borrow()),
                "{name}: after {op}"
            );
        }
        drop(blocks);
        assert_eq!(
            strings(&case["final"]),
            labels(&registry.hooks(), &named.borrow()),
            "{name}: final"
        );
    }
    assert_eq!(13, cases.len());
}

#[test]
fn default_hooks_api_replays_the_recorded_sequence() {
    let _one = serial();
    let golden = golden();
    let api = &golden["default_hooks_api"];
    let rec = Arc::new(Recorder::default());
    let probe = Arc::new(stub("probe", &rec));
    let added = Arc::new(stub("added", &rec));
    let named = vec![
        ("probe".to_string(), probe.clone()),
        ("added".to_string(), added.clone()),
    ];
    let check = |key: &str| {
        assert_eq!(
            strings(&api[key]),
            labels(&default_hooks(), &named),
            "{key}"
        );
    };
    set_default_hooks([probe.clone() as HookRef]);
    check("after_set");
    // `default_hooks()` is a copy: changing it changes nothing.
    let mut copy = default_hooks();
    copy[0] = added.clone();
    check("mutating_the_returned_list_changes_nothing");
    add_default_hook(added.clone());
    check("after_add");
    clear_default_hooks();
    check("after_clear");
}

// ---- normalise and as_sequence --------------------------------------------------------------------

#[test]
fn normalise_refusals_are_python_only() {
    // Python refuses a class, an object with no event method, a non-callable event attribute and a
    // non-callable `on_predict_start=`/`on_predict_end=`. A `HookRef` is always an instance of the
    // `Hook` trait whose methods are callable, and the two closure arguments are typed, so the
    // compiler refuses what Python checks at run time. Pinned: all six, no case replayed.
    const PYTHON_ONLY: [&str; 6] = [
        "a class rather than an instance",
        "an object implementing no event",
        "an event attribute that is not callable",
        "a plain object",
        "a non-callable on_predict_start",
        "a non-callable on_predict_end",
    ];
    let inputs: Vec<String> = section("normalise_refusals")
        .iter()
        .map(|c| c["input"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(PYTHON_ONLY.to_vec(), inputs);
}

#[test]
fn as_sequence_replays_every_recorded_length() {
    let cases = section("as_sequence");
    let rec = Arc::new(Recorder::default());
    for case in &cases {
        let n = case["length"].as_u64().unwrap() as usize;
        let registry = HookRegistry::new();
        let hook = Arc::new(stub("h", &rec)) as HookRef;
        registry.add_hooks(std::iter::repeat_n(hook, n));
        assert_eq!(n, registry.hooks().len(), "{}", case["input"]);
    }
    assert_eq!(5, cases.len());
}

// ---- composition ----------------------------------------------------------------------------------

fn fake_results(states: usize) -> Vec<LayaResult> {
    (0..states as u32).map(|i| pred(110 + i)).collect()
}

#[test]
fn composition_replays_every_recorded_case() {
    let _one = serial();
    let cases = section("composition");
    for case in &cases {
        let name = case["case"].as_str().unwrap();
        clear_default_hooks();
        let order = Arc::new(Mutex::new(Vec::<String>::new()));
        struct Ordered {
            label: String,
            order: Arc<Mutex<Vec<String>>>,
        }
        impl Hook for Ordered {
            fn name(&self) -> String {
                "StubHook".to_string()
            }
            fn handles(&self, event: HookEvent) -> bool {
                event == HookEvent::PredictStart
            }
            fn on_predict_start(&self, _: &mut PredictContext) -> Result<(), HookError> {
                self.order.lock().unwrap().push(self.label.clone());
                Ok(())
            }
        }
        let mk = |label: &String| -> HookRef {
            Arc::new(Ordered {
                label: label.clone(),
                order: order.clone(),
            })
        };
        let defaults: Vec<HookRef> = strings(&case["defaults"]).iter().map(mk).collect();
        let installed: Vec<HookRef> = strings(&case["installed"]).iter().map(mk).collect();
        let per_call: Vec<HookRef> = strings(&case["hooks"]).iter().map(mk).collect();
        set_default_hooks(defaults);
        let fake = HookedFake::new(HookSettings {
            hooks: installed,
            ..HookSettings::default()
        })
        .unwrap();
        let mut hooks = CallHooks::new().hooks(per_call);
        for label in strings(&case["on_predict_start"]) {
            let order = order.clone();
            hooks = hooks.on_predict_start(move |_| {
                order.lock().unwrap().push(format!("start:{label}"));
                Ok(())
            });
        }
        for label in strings(&case["on_predict_end"]) {
            let order = order.clone();
            hooks = hooks.on_predict_end(move |_| {
                order.lock().unwrap().push(format!("end:{label}"));
                Ok(())
            });
        }
        fake.predict_batch(
            "stub-checkpoint",
            vec![json!("s")],
            &questions_of(&["q"]),
            &BatchOptions::new().hooks(hooks),
            case["skip_defaults"].as_bool().unwrap(),
            Box::new(|states, _, _, _| Ok(fake_results(states.len()))),
        )
        .unwrap();
        assert_eq!(strings(&case["order"]), *order.lock().unwrap(), "{name}");
    }
    assert_eq!(10, cases.len());
}

// ---- predict_batch --------------------------------------------------------------------------------

#[derive(Default)]
struct Inference {
    ran: bool,
    states: Vec<String>,
    questions: Vec<String>,
    max_len: Option<i64>,
    head_max_len: Option<i64>,
}

#[test]
fn predict_batch_replays_every_recorded_case() {
    let _one = serial();
    let cases = section("predict_batch");
    for case in &cases {
        let name = case["case"].as_str().unwrap();
        clear_default_hooks();
        laya::long_prediction::reset_warnings_shown();
        take_warnings();
        let rec = Arc::new(Recorder::default());
        let mk = |spec: &Value| -> HookRef {
            let mut hook = stub(spec["name"].as_str().unwrap(), &rec);
            if let Some(behaviour) = spec["behaviour"].as_object() {
                for (event, what) in behaviour {
                    hook.behaviour
                        .insert(event.clone(), what.as_str().unwrap().to_string());
                }
            }
            Arc::new(hook)
        };
        let list =
            |key: &str| -> Vec<HookRef> { case[key].as_array().unwrap().iter().map(&mk).collect() };
        set_default_hooks(list("defaults"));
        let fake = HookedFake::new(HookSettings {
            hooks: list("installed"),
            hooks_raise: case["hooks_raise"].as_bool().unwrap(),
            ..HookSettings::default()
        })
        .unwrap();
        let inference_raises = case["inference_raises"].as_bool().unwrap();
        let inf = Arc::new(Mutex::new(Inference::default()));
        let seen = inf.clone();
        let outcome = fake.predict_batch(
            "stub-checkpoint",
            strings(&case["states"])
                .into_iter()
                .map(Value::from)
                .collect(),
            &questions_of(
                &strings(&case["questions"])
                    .iter()
                    .map(String::as_str)
                    .collect::<Vec<_>>(),
            ),
            &BatchOptions::new().hooks(CallHooks::new().hooks(list("hooks"))),
            false,
            Box::new(move |states, questions, max_len, head_max_len| {
                let mut inf = seen.lock().unwrap();
                inf.ran = true;
                inf.states = states.iter().map(state_text).collect();
                inf.questions = questions.ids().map(str::to_string).collect();
                inf.max_len = max_len;
                inf.head_max_len = head_max_len;
                if inference_raises {
                    return Err(LayaError::Onnx("the graph refused this batch".to_string()));
                }
                Ok(fake_results(states.len()))
            }),
        );

        let inf = inf.lock().unwrap();
        match case["inference"].as_object() {
            Some(want) => {
                assert!(inf.ran, "{name}: inference did not run");
                assert_eq!(
                    strings(&want["states"]),
                    inf.states,
                    "{name}: inference states"
                );
                assert_eq!(
                    strings(&want["questions"]),
                    inf.questions,
                    "{name}: inference questions"
                );
                let overrides = &want["overrides"];
                assert_eq!(
                    overrides["max_len"].as_i64(),
                    inf.max_len,
                    "{name}: max_len"
                );
                assert_eq!(
                    overrides["head_max_len"].as_i64(),
                    inf.head_max_len,
                    "{name}: head_max_len"
                );
            }
            None => assert!(!inf.ran, "{name}: inference ran, a hook answered the call"),
        }

        let want_calls = case["calls"].as_array().unwrap();
        let calls = rec.calls.lock().unwrap();
        assert_eq!(want_calls.len(), calls.len(), "{name}: {calls:?}");
        let mut run_ids = HashSet::new();
        for (i, (want, got)) in want_calls.iter().zip(calls.iter()).enumerate() {
            run_ids.insert(got.run_id.clone());
            let at = format!("{name}: call {i}");
            assert_eq!(
                want["call"].as_str().unwrap(),
                format!("{}.{}", got.name, got.event),
                "{at}"
            );
            assert_eq!(strings(&want["states"]), got.states, "{at}: states");
            assert_eq!(
                strings(&want["questions"]),
                got.questions,
                "{at}: questions"
            );
            assert_eq!(Some("stub-checkpoint"), got.model.as_deref(), "{at}: model");
            assert_eq!(want["max_len"].as_i64(), got.max_len, "{at}: max_len");
            assert_eq!(
                want["head_max_len"].as_i64(),
                got.head_max_len,
                "{at}: head_max_len"
            );
            assert_eq!(
                want["results"].as_array().map(|_| ints(&want["results"])),
                got.results,
                "{at}: results"
            );
            assert_eq!(
                want["usage"].as_object().map(|u| {
                    (
                        u["input_tokens"].as_i64().unwrap(),
                        u["output_tokens"].as_i64().unwrap(),
                    )
                }),
                got.usage,
                "{at}: usage"
            );
            assert_eq!(
                want["error"].as_str().map(str::to_string),
                got.error,
                "{at}: error"
            );
            assert_eq!(
                want["elapsed_ms_set"].as_bool().unwrap(),
                got.elapsed_set,
                "{at}: elapsed"
            );
        }
        if case["one_run_id_per_call"].as_bool().unwrap() {
            assert!(run_ids.len() <= 1, "{name}: {} run ids", run_ids.len());
        }
        if let Some(length) = case["run_id_hex_length"].as_u64() {
            for id in &run_ids {
                assert!(
                    id.len() == length as usize && id.bytes().all(|b| b.is_ascii_hexdigit()),
                    "{name}: run id {id}"
                );
            }
        }

        match case["raised"].get("message") {
            Some(message) => {
                let error = outcome.expect_err(name);
                assert_eq!(message.as_str().unwrap(), error.to_string(), "{name}");
                // A second failure while the call was already failing rides on the first.
                assert_eq!(
                    !case["raised"]["context"].is_null(),
                    error.hook_error().is_some(),
                    "{name}: context"
                );
            }
            None => {
                let results = outcome.unwrap_or_else(|e| panic!("{name}: {e}"));
                let got: Vec<i64> = results
                    .iter()
                    .map(|r| i64::from(r.usage().input_tokens))
                    .collect();
                assert_eq!(ints(&case["result"]), got, "{name}: result");
            }
        }
        assert_eq!(
            strings(&case["warnings"]),
            take_warnings(),
            "{name}: warnings"
        );
    }
    assert_eq!(21, cases.len());
}

// ---- events ---------------------------------------------------------------------------------------

#[test]
fn the_six_events_are_the_ones_python_lists() {
    let events = [
        HookEvent::PredictStart,
        HookEvent::PredictEnd,
        HookEvent::Route,
        HookEvent::Load,
        HookEvent::Evict,
        HookEvent::Error,
    ];
    let names: Vec<&str> = events.iter().map(|e| e.as_str()).collect();
    assert_eq!(
        strings(&golden()["events"]),
        names.iter().map(|n| n.to_string()).collect::<Vec<_>>()
    );
}
