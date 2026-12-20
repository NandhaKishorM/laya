//! Replays the router hook cases Python recorded (`laya-go/fixtures/go_extra.json`, section `router`:
//! `hooks`, `hook_batches` and `timeout_text`) against `LayaRouter::route_with_hooks` and
//! `route_batch_with_hooks`, with no model: routing decides without loading anything. Each case
//! builds a router with the recorded options, installs the chain's hooks as defaults, on the router or
//! per call, routes, and compares the decision or the error, the warnings and what every hook saw.
//!
//! What Rust has no counterpart for is pinned in the constants below, each with its reason.
//!
//! Default hooks and the `log` capture are process-wide, so every test here takes the lock `serial` returns.

use laya::hook_harness::timeout_text;
use laya::hooks::{
    CallHooks, Hook, HookError, HookEvent, HookRef, HookSettings, PredictContext,
    clear_default_hooks, set_default_hooks,
};
use laya::laya_router::{BatchRequest, LayaRouter, LayaRouterOptions, RouteDecision};
use laya::questions::{Question, QuestionSet};
use serde_json::Value;
use std::collections::HashSet;
use std::sync::{Arc, Mutex, MutexGuard, Once};
use std::thread::ThreadId;

/// Python prints an integer timeout as `0` or `-1`, a Rust timeout is an `f64` and prints `0.0` and
/// `-1.0`, which is what Python prints for those floats. A case recorded with an integer timeout is
/// compared against the float spelling, and counted so a new one is noticed.
const INTEGER_TIMEOUT_CASES: usize = 42;

/// `router_is_self` records that the context's `router` was the router that made the call. A Rust
/// `PredictContext` carries no router, so there is nothing to compare; the recorded value must still
/// be `true` in every case.
const ROUTER_IS_SELF_ALWAYS: bool = true;

fn golden() -> Value {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("laya-go")
        .join("fixtures")
        .join("go_extra.json");
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("cannot read the router fixture {}: {e}", path.display()));
    let mut root: Value = serde_json::from_str(&text).expect("go_extra.json is JSON");
    root["router"].take()
}

fn list<'a>(value: &'a Value, key: &str) -> &'a [Value] {
    value[key]
        .as_array()
        .unwrap_or_else(|| panic!("{key} is a list"))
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

fn serial() -> Serial {
    let guard = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    clear_default_hooks();
    INSTALL.call_once(|| {
        log::set_logger(&LOGGER).expect("no other logger in the router hooks golden binary");
        log::set_max_level(log::LevelFilter::Warn);
    });
    // The cases were recorded with every warning shown, repeats too.
    laya::long_prediction::warnings_always(true);
    take_warnings();
    Serial(guard)
}

impl Drop for Serial {
    fn drop(&mut self) {
        laya::long_prediction::warnings_always(false);
        clear_default_hooks();
    }
}

// ---- the route hook -------------------------------------------------------------------------------

#[derive(Debug)]
struct Seen {
    hook: String,
    model: String,
    reason: String,
    states: Vec<String>,
    questions: Vec<String>,
    run_id: String,
}

#[derive(Default)]
struct Recorder {
    calls: Mutex<Vec<Seen>>,
}

/// The golden's hook: named as the fixture names it (the warning and the timeout text print that
/// name), it records what it sees on `on_route`, then acts out its behaviour. A hook the golden gives
/// no `on_route` handles no event the router fires.
struct RouteStub {
    name: String,
    behaviour: String,
    has_route: bool,
    rec: Arc<Recorder>,
}

fn state_text(state: &Value) -> String {
    match state {
        Value::String(text) => text.clone(),
        Value::Object(_) => "<dict>".to_string(),
        Value::Array(_) => "<list>".to_string(),
        other => format!("<{other}>"),
    }
}

impl Hook for RouteStub {
    fn name(&self) -> String {
        self.name.clone()
    }
    fn handles(&self, event: HookEvent) -> bool {
        self.has_route && event == HookEvent::Route
    }
    fn on_route(&self, ctx: &mut PredictContext) -> Result<(), HookError> {
        let decision = ctx.decision.as_ref().expect("on_route has a decision");
        self.rec.calls.lock().unwrap().push(Seen {
            hook: self.name.clone(),
            model: decision.model.subdir().to_string(),
            reason: decision.reason.clone(),
            states: ctx.states.iter().map(state_text).collect(),
            questions: ctx.questions.ids().map(str::to_string).collect(),
            run_id: ctx.run_id.clone(),
        });
        let (kind, arg) = self
            .behaviour
            .split_once(':')
            .unwrap_or((&self.behaviour, ""));
        let replace = |ctx: &mut PredictContext| {
            let model = LayaRouter::normalise_name(arg).unwrap();
            ctx.decision = Some(RouteDecision {
                model,
                name: model.subdir().to_string(),
                reason: format!("replaced by {}", self.name),
                detection: None,
                workflow: None,
            });
        };
        match kind {
            "replace" => replace(ctx),
            "replace_raise" => {
                replace(ctx);
                return Err(HookError::new(format!("boom from {}", self.name)));
            }
            "suffix" => {
                if let Some(decision) = ctx.decision.as_mut() {
                    decision.reason.push_str(&format!("|{}", self.name));
                }
            }
            "raise" => return Err(HookError::new(format!("boom from {}", self.name))),
            "sleep" => std::thread::sleep(std::time::Duration::from_secs_f64(arg.parse().unwrap())),
            "ok" => {}
            other => panic!("unknown behaviour {other}"),
        }
        Ok(())
    }
}

// ---- building a case ------------------------------------------------------------------------------

struct Built {
    router: Result<LayaRouter, laya::LayaError>,
    rec: Arc<Recorder>,
    call: CallHooks,
    integer_timeout: bool,
}

fn is_integer(value: &Value) -> bool {
    value.as_i64().is_some() || value.as_u64().is_some()
}

fn build(case: &Value) -> Built {
    let rec = Arc::new(Recorder::default());
    let (mut defaults, mut installed, mut per_call): (Vec<HookRef>, Vec<HookRef>, Vec<HookRef>) =
        Default::default();
    for spec in list(case, "chain") {
        let events: Vec<&str> = spec["events"]
            .as_array()
            .unwrap()
            .iter()
            .map(|e| e.as_str().unwrap())
            .collect();
        let hook: HookRef = Arc::new(RouteStub {
            name: spec["name"].as_str().unwrap().to_string(),
            behaviour: spec["behaviour"].as_str().unwrap().to_string(),
            has_route: events.contains(&"on_route"),
            rec: rec.clone(),
        });
        match spec["where"].as_str().unwrap() {
            "default" => defaults.push(hook),
            "installed" => installed.push(hook),
            "call" => per_call.push(hook),
            other => panic!("unknown placement {other}"),
        }
    }
    let mut integer_timeout = false;
    let mut settings = HookSettings {
        hooks: installed,
        ..HookSettings::default()
    };
    let mut options = LayaRouterOptions::default();
    for (key, value) in case["router"].as_object().unwrap() {
        match key.as_str() {
            "hooks_raise" => settings.hooks_raise = value.as_bool().unwrap(),
            "hooks_timeout" => {
                integer_timeout |= is_integer(value);
                settings.hooks_timeout = Some(value.as_f64().unwrap());
            }
            "hooks_concurrent" => settings.hooks_concurrent = value.as_bool().unwrap(),
            "auto_task_detection" => options.auto_task_detection = value.as_bool().unwrap(),
            other => panic!("unhandled router option {other}"),
        }
    }
    options.hooks = settings;
    let router = LayaRouter::with_factory(options, |_, _| {
        Err(laya::LayaError::Onnx("routing loads no model".to_string()))
    });
    let mut call = CallHooks::new().hooks(per_call);
    for (key, value) in case["call"].as_object().unwrap() {
        match key.as_str() {
            "hooks_raise" => call = call.hooks_raise(value.as_bool().unwrap()),
            "hooks_timeout" => {
                integer_timeout |= is_integer(value);
                call = call.hooks_timeout(value.as_f64().unwrap());
            }
            other => panic!("unhandled call option {other}"),
        }
    }
    set_default_hooks(defaults);
    Built {
        router,
        rec,
        call,
        integer_timeout,
    }
}

fn questions_of(wire: &Value) -> QuestionSet {
    let mut set = QuestionSet::new();
    for (id, question) in wire.as_object().expect("questions are an object") {
        assert_eq!(
            Some("noul"),
            question["type"].as_str(),
            "only noul questions are recorded"
        );
        set.insert(
            id.clone(),
            Question::noul(question["instructions"].clone(), Value::Null, Value::Null),
        )
        .unwrap();
    }
    set
}

/// Python's text for a timeout it refused, with an integer spelled as the float Rust prints.
fn rust_text(message: &str, integer_timeout: bool) -> String {
    const PREFIX: &str = "hooks_timeout must be a positive finite number or None; got ";
    match message.strip_prefix(PREFIX) {
        Some(shown) if integer_timeout && shown.parse::<i64>().is_ok() => {
            format!("{PREFIX}{shown}.0")
        }
        _ => message.to_string(),
    }
}

fn check_calls(name: &str, got: &[Seen], want: &[Value]) {
    assert_eq!(want.len(), got.len(), "{name}: hook calls {got:?}");
    let first_run = got.first().map(|g| g.run_id.clone());
    for (i, (want, got)) in want.iter().zip(got).enumerate() {
        let at = format!("{name}: call {i}");
        assert_eq!(want["hook"].as_str().unwrap(), got.hook, "{at}: hook");
        assert_eq!("on_route", want["event"].as_str().unwrap(), "{at}: event");
        assert_eq!(want["model"].as_str().unwrap(), got.model, "{at}: model");
        assert_eq!(want["reason"].as_str().unwrap(), got.reason, "{at}: reason");
        let strings = |key: &str| -> Vec<String> {
            want[key]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_str().unwrap().to_string())
                .collect()
        };
        assert_eq!(strings("states"), got.states, "{at}: states");
        assert_eq!(strings("questions"), got.questions, "{at}: questions");
        assert_eq!(
            want["run_id_len"].as_u64().unwrap() as usize,
            got.run_id.len(),
            "{at}: run id"
        );
        assert_eq!(
            want["run_id_shared"].as_bool().unwrap(),
            Some(&got.run_id) == first_run.as_ref(),
            "{at}: run id shared"
        );
        assert_eq!(
            ROUTER_IS_SELF_ALWAYS,
            want["router_is_self"].as_bool().unwrap(),
            "{at}"
        );
    }
}

fn check_decision(at: &str, got: &RouteDecision, want: &Value) {
    assert_eq!(
        want["model"].as_str().unwrap(),
        got.model.subdir(),
        "{at}: model"
    );
    assert_eq!(want["reason"].as_str().unwrap(), got.reason, "{at}: reason");
    assert_eq!(
        want["workflow"].as_str(),
        got.workflow.as_deref(),
        "{at}: workflow"
    );
    // `repo` is not ported: the router resolves artifacts per checkpoint, see `RouteDecision`.
    let detection = &want["detection"];
    match (&got.detection, detection.as_object()) {
        (None, None) => {}
        (Some(got), Some(want)) => {
            assert_eq!(want["script"].as_str().unwrap(), got.script, "{at}: script");
            assert_eq!(
                want["language"].as_str(),
                got.language.as_deref(),
                "{at}: language"
            );
            assert_eq!(
                want["is_english"].as_bool().unwrap(),
                got.is_english,
                "{at}"
            );
            assert_eq!(
                want["language_undecided"].as_bool().unwrap(),
                got.language_undecided,
                "{at}"
            );
            assert_eq!(
                want["mixed_segment"].as_str(),
                got.mixed_segment.as_deref(),
                "{at}: mixed_segment"
            );
            for (key, value) in [
                ("non_latin_fraction", got.non_latin_fraction),
                ("diacritic_rate", got.diacritic_rate),
            ] {
                let expected = want[key].as_f64().unwrap();
                assert!(
                    (expected - value).abs() < 1e-9,
                    "{at}: {key} {expected} vs {value}"
                );
            }
        }
        (got, want) => panic!("{at}: detection {got:?} vs {want:?}"),
    }
}

// ---- the tests ------------------------------------------------------------------------------------

#[test]
fn route_replays_every_recorded_hook_case() {
    let _one = serial();
    let router_section = golden();
    let cases = list(&router_section, "hooks");
    assert_eq!(339, cases.len());
    let (mut decided, mut failed, mut refused, mut timed_out) = (0, 0, 0, 0);
    for case in cases {
        let name = case["case"].as_str().unwrap();
        take_warnings();
        let built = build(case);
        if let Some(want) = case.get("router_error") {
            refused += 1;
            let error = built
                .router
                .err()
                .unwrap_or_else(|| panic!("{name}: the router was built"));
            assert_eq!(
                rust_text(want.as_str().unwrap(), built.integer_timeout),
                error.to_string(),
                "{name}"
            );
            continue;
        }
        let router = built
            .router
            .unwrap_or_else(|e| panic!("{name}: the router was refused: {e}"));
        let route = &case["route"];
        let questions = route.get("questions").map(questions_of);
        let outcome = router.route_with_hooks(
            &route["state"],
            questions.as_ref(),
            route["model"].as_str(),
            None,
            route["lang"].as_str(),
            None,
            &built.call,
        );
        check_calls(name, &built.rec.calls.lock().unwrap(), list(case, "calls"));
        assert_eq!(
            list(case, "warnings")
                .iter()
                .map(|w| w.as_str().unwrap().to_string())
                .collect::<Vec<_>>(),
            take_warnings(),
            "{name}: warnings"
        );
        match case.get("error").filter(|e| !e.is_null()) {
            Some(want) => {
                failed += 1;
                let message = want["message"].as_str().unwrap();
                if message.contains("exceeded") {
                    timed_out += 1;
                }
                let error = outcome
                    .err()
                    .unwrap_or_else(|| panic!("{name}: the call succeeded"));
                assert_eq!(
                    rust_text(message, built.integer_timeout),
                    error.to_string(),
                    "{name}"
                );
            }
            None => {
                decided += 1;
                let decision = outcome.unwrap_or_else(|e| panic!("{name}: {e}"));
                check_decision(name, &decision, &case["decision"]);
            }
        }
    }
    assert_eq!(
        339,
        decided + failed + refused,
        "every case is one of the three outcomes"
    );
    assert!(decided >= 150 && failed >= 100 && timed_out >= 15 && refused == 2);
}

#[test]
fn route_batch_replays_every_recorded_hook_case() {
    let _one = serial();
    let router_section = golden();
    let cases = list(&router_section, "hook_batches");
    assert_eq!(42, cases.len());
    let (mut failed, mut hooked) = (0, 0);
    for case in cases {
        let name = case["case"].as_str().unwrap();
        take_warnings();
        let built = build(case);
        let router = built
            .router
            .unwrap_or_else(|e| panic!("{name}: the router was refused: {e}"));
        let requests: Vec<BatchRequest> = list(case, "requests")
            .iter()
            .map(|item| {
                let mut request =
                    BatchRequest::new(item["state"].clone(), questions_of(&item["questions"]));
                if let Some(model) = item["model"].as_str() {
                    request = request.model(model);
                }
                request
            })
            .collect();
        let outcome = router.route_batch_with_hooks(&requests, &built.call);
        let calls = built.rec.calls.lock().unwrap();
        check_calls(name, &calls, list(case, "calls"));
        assert_eq!(
            list(case, "warnings")
                .iter()
                .map(|w| w.as_str().unwrap().to_string())
                .collect::<Vec<_>>(),
            take_warnings(),
            "{name}: warnings"
        );
        match case.get("error").filter(|e| !e.is_null()) {
            Some(want) => {
                failed += 1;
                let error = outcome
                    .err()
                    .unwrap_or_else(|| panic!("{name}: the call succeeded"));
                assert_eq!(
                    rust_text(want["message"].as_str().unwrap(), built.integer_timeout),
                    error.to_string(),
                    "{name}"
                );
            }
            None => {
                let decisions = outcome.unwrap_or_else(|e| panic!("{name}: {e}"));
                let want = list(case, "decisions");
                assert_eq!(want.len(), decisions.len(), "{name}: decisions");
                if !calls.is_empty() {
                    hooked += 1;
                }
                for (i, (got, want)) in decisions.iter().zip(want).enumerate() {
                    check_decision(&format!("{name}: decision {i}"), got, want);
                }
            }
        }
    }
    assert!(
        failed >= 3 && hooked >= 15,
        "{failed} failed, {hooked} hooked"
    );
}

#[test]
fn integer_timeouts_are_counted() {
    // The cases recorded with an integer timeout, whose refusal Rust spells with a float.
    let _one = serial();
    let router_section = golden();
    let count = list(&router_section, "hooks")
        .iter()
        .chain(list(&router_section, "hook_batches"))
        .filter(|case| {
            ["router", "call"]
                .iter()
                .any(|place| case[*place].get("hooks_timeout").is_some_and(is_integer))
        })
        .count();
    assert_eq!(INTEGER_TIMEOUT_CASES, count);
}

#[test]
fn timeout_text_replays_every_recorded_case() {
    let router_section = golden();
    let cases = list(&router_section, "timeout_text");
    assert!(cases.len() >= 20, "{} cases", cases.len());
    let mut seen = HashSet::new();
    for case in cases {
        let seconds = case["seconds"].as_f64().unwrap();
        assert_eq!(
            case["text"].as_str().unwrap(),
            timeout_text(seconds),
            "{seconds}"
        );
        seen.insert(case["text"].as_str().unwrap().to_string());
    }
    assert!(seen.len() >= 20);
}
