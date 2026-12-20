//! Replays `tests/golden/routing/register_probe.json`, recorded from Python's own `Router`
//! (`register`, `unregister`, `registered`, `attach`, `load`, `preload`, `unload`, `resolve`,
//! `route`) over a stub in place of `laya.Agent`; corpus `tools/router_register_cases.py`. Every
//! scenario is replayed through `LayaRouter::with_named_factory`: results, error texts, the router's
//! state after each step, the `on_load` / `on_evict` events and the near-typo warnings must equal
//! the recorded ones. No model, no network.
//!
//! Two things Python does cannot be said in Rust's types, and are handled as such: a source that is
//! neither a string, a `[repo, subfolder]` pair of strings nor null (Python's `TypeError`) has no
//! [`CheckpointSource`], so the call is not made and the recorded state, which is the unchanged
//! one, is compared as usual; and Python's `subfolder` of `""` and `None` both mean the repo root, so
//! they compare equal.

mod common;

use common::routing_golden;
use indexmap::IndexMap;
use laya::answers::{LayaResult, Usage};
use laya::error::{LayaError, Result};
use laya::hooks::{Hook, HookError, HookEvent, HookRef, HookSettings, PredictContext};
use laya::laya_options::LayaOptions;
use laya::laya_router::{CheckpointSource, LayaPredictor, LayaRouter, LayaRouterOptions};
use laya::questions::QuestionSet;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

const ENV_NAMES: [&str; 4] = [
    "LAYA_SHA256_DIGESTS",
    "LAYA_REVISION",
    "LAYA_ONNX_DIR",
    "LAYA_ONNX_ROOT",
];
const STATE_TEXT: &str = "Please refund the duplicate charge on invoice 4411";

static ENV_LOCK: Mutex<()> = Mutex::new(());
static WARNINGS: Mutex<Vec<String>> = Mutex::new(Vec::new());
static EVENTS: Mutex<Vec<Value>> = Mutex::new(Vec::new());

struct Capture;
impl log::Log for Capture {
    fn enabled(&self, _: &log::Metadata) -> bool {
        true
    }
    fn log(&self, record: &log::Record) {
        if record.target() == "laya" {
            WARNINGS.lock().unwrap().push(record.args().to_string());
        }
    }
    fn flush(&self) {}
}
static LOGGER: Capture = Capture;

struct Recorder;
impl Hook for Recorder {
    fn handles(&self, event: HookEvent) -> bool {
        matches!(event, HookEvent::Load | HookEvent::Evict)
    }
    fn on_load(&self, ctx: &mut PredictContext) -> std::result::Result<(), HookError> {
        EVENTS
            .lock()
            .unwrap()
            .push(json!(["on_load", ctx.model.clone()]));
        Ok(())
    }
    fn on_evict(&self, ctx: &mut PredictContext) -> std::result::Result<(), HookError> {
        EVENTS
            .lock()
            .unwrap()
            .push(json!(["on_evict", ctx.model.clone()]));
        Ok(())
    }
}

struct Stub;
impl LayaPredictor for Stub {
    fn predict(&self, _state: Value, questions: &QuestionSet) -> Result<LayaResult> {
        Ok(LayaResult::new(
            "stub",
            questions.ids().map(String::from).collect(),
            HashMap::new(),
            Usage::default(),
        ))
    }
}

/// What the harness knows about each predictor: the options it was built with, or the name it was
/// attached under. Keyed by the address of the `Arc`'s allocation.
type Registry = Arc<Mutex<HashMap<usize, Value>>>;

fn address(predictor: &Arc<dyn LayaPredictor>) -> usize {
    Arc::as_ptr(predictor) as *const () as usize
}

fn root(value: Option<&str>) -> Value {
    match value {
        Some(v) if !v.is_empty() => json!(v),
        _ => Value::Null,
    }
}

fn map_json(map: &IndexMap<String, String>) -> Value {
    Value::Object(map.iter().map(|(k, v)| (k.clone(), json!(v))).collect())
}

fn received(options: &LayaOptions) -> Value {
    let (repo, subfolder) = match &options.model_directory {
        Some(dir) => (dir.to_string_lossy().into_owned(), Value::Null),
        None => (
            options.hugging_face_repo.clone(),
            root(Some(&options.hugging_face_download_subfolder())),
        ),
    };
    json!({
        "repo": repo,
        "subfolder": subfolder,
        "revision": options.revision,
        "expected_sha256": options.expected_sha256.as_ref().map(map_json),
    })
}

/// A recorded source as a [`CheckpointSource`]: a string is a local path when it looks like one
/// and a Hub id otherwise. `Err` is a source Python refuses with a `TypeError`; `Ok(None)` is null.
fn source_of(value: &Value) -> std::result::Result<Option<CheckpointSource>, ()> {
    match value {
        Value::Null => Ok(None),
        Value::String(text) => {
            let path = text.starts_with('/')
                || text.starts_with('~')
                || text.starts_with("./")
                || text.contains('\\');
            Ok(Some(if path {
                CheckpointSource::directory(text)
            } else {
                CheckpointSource::repo(text)
            }))
        }
        Value::Array(parts) => {
            let strings: Vec<Option<&str>> = parts
                .iter()
                .map(|p| match p {
                    Value::Null => Ok(None),
                    Value::String(s) => Ok(Some(s.as_str())),
                    _ => Err(()),
                })
                .collect::<std::result::Result<_, _>>()?;
            match strings.as_slice() {
                [Some(repo)] => Ok(Some(CheckpointSource::Subfolder {
                    repo: repo.to_string(),
                    subfolder: None,
                })),
                [Some(repo), sub] => Ok(Some(CheckpointSource::Subfolder {
                    repo: repo.to_string(),
                    subfolder: sub.map(str::to_string),
                })),
                _ => Err(()),
            }
        }
        _ => Err(()),
    }
}

fn error_type(error: &LayaError) -> &'static str {
    match error {
        LayaError::InvalidConfig(_) | LayaError::InvalidDigests(_) => "ValueError",
        other => panic!("an error with no recorded Python type: {other}"),
    }
}

fn outcome<T>(result: Result<T>, ok: impl FnOnce(T) -> Value) -> Value {
    match result {
        Ok(value) => json!({ "ok": ok(value) }),
        Err(error) => json!({
            "error_type": error_type(&error),
            "error_message": error.to_string(),
        }),
    }
}

fn options_of(router: &Value, hook: HookRef) -> std::result::Result<LayaRouterOptions, ()> {
    let mut options = LayaRouterOptions {
        hooks: HookSettings {
            hooks: vec![hook],
            ..Default::default()
        },
        ..LayaRouterOptions::default()
    };
    if let Some(models) = router.get("models").and_then(Value::as_object) {
        for (name, source) in models {
            match source_of(source)? {
                Some(source) => options.models.insert(name.clone(), source),
                None => return Err(()),
            };
        }
    }
    if let Some(default) = router.get("default").and_then(Value::as_str) {
        options.default_name = Some(default.to_string());
    }
    if let Some(revisions) = router.get("revisions").and_then(Value::as_object) {
        for (name, pin) in revisions {
            options
                .revisions
                .insert(name.clone(), pin.as_str().map(str::to_string));
        }
    }
    if let Some(digests) = router.get("sha256_digests").and_then(Value::as_object) {
        for (name, map) in digests {
            let map: Option<IndexMap<String, String>> = map.as_object().map(|m| {
                m.iter()
                    .map(|(k, v)| (k.clone(), v.as_str().unwrap().to_string()))
                    .collect()
            });
            options.sha256_digests.insert(name.clone(), map);
        }
    }
    if let Some(n) = router.get("max_loaded").and_then(Value::as_u64) {
        options.max_loaded = n as usize;
    }
    options.standalone_repos = router
        .get("standalone_repos")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    options.engine_options.revision = router
        .get("revision")
        .and_then(Value::as_str)
        .map(str::to_string);
    Ok(options)
}

fn state_of(router: &LayaRouter, warnings: Vec<String>) -> Value {
    let registered: Vec<Value> = router
        .registered()
        .into_iter()
        .map(|(name, entry)| json!([name, entry.source, entry.description]))
        .collect();
    let models: Vec<String> = router.models().keys().cloned().collect();
    json!({
        "registered": registered,
        "models": models,
        "loaded": router.loaded_names(),
        "default": router.default_name(),
        "revisions": Value::Object(
            router.revisions().into_iter().map(|(k, v)| (k, json!(v))).collect()
        ),
        "sha256_digests": Value::Object(
            router
                .sha256_digests()
                .into_iter()
                .map(|(k, v)| (k, json!(v.as_ref().map(map_json))))
                .collect()
        ),
        "events": std::mem::take(&mut *EVENTS.lock().unwrap()),
        "warnings": warnings,
    })
}

fn run_step(router: &LayaRouter, registry: &Registry, step: &Value) -> Value {
    let args = &step["args"];
    let name = || args["name"].as_str().expect("a name");
    match step["op"].as_str().unwrap() {
        "register" => {
            let description = args.get("description").and_then(Value::as_str);
            match source_of(&args["source"]) {
                Err(()) if step["result"]["error_type"] == "ValueError" => {
                    // The name is checked before the source, so a bad name answers first: any
                    // source we can express reaches the same refusal.
                    outcome(
                        router.register(name(), CheckpointSource::directory("/x"), description),
                        |n| json!(n),
                    )
                }
                Err(()) => {
                    // Python's TypeError: the typed API has no such source, so nothing is called.
                    assert_eq!(
                        step["result"]["error_type"], "TypeError",
                        "{}",
                        step["args"]
                    );
                    step["result"].clone()
                }
                Ok(Some(source)) => {
                    outcome(router.register(name(), source, description), |n| json!(n))
                }
                Ok(None) => outcome(router.register_without_source(name(), description), |n| {
                    json!(n)
                }),
            }
        }
        "unregister" => outcome(router.unregister(name()), |()| Value::Null),
        "resolve" => outcome(router.resolve(name()), |n| json!(n)),
        "route" => {
            let state = args
                .get("state")
                .and_then(Value::as_str)
                .unwrap_or(STATE_TEXT);
            let model = args.get("model").and_then(Value::as_str);
            let task = args.get("task").and_then(Value::as_str);
            outcome(
                router.route(&json!(state), None, model, task, None),
                |d| json!({ "model": d.name, "reason": d.reason }),
            )
        }
        "attach" => {
            let predictor: Arc<dyn LayaPredictor> = Arc::new(Stub);
            registry
                .lock()
                .unwrap()
                .insert(address(&predictor), json!({ "resident": name() }));
            outcome(router.attach(name(), predictor), |_| Value::Null)
        }
        "load" => outcome(router.load(name()), |p| {
            registry.lock().unwrap()[&address(&p)].clone()
        }),
        "preload" => {
            let names: Option<Vec<&str>> = args["names"]
                .as_array()
                .map(|a| a.iter().map(|n| n.as_str().unwrap()).collect());
            outcome(router.preload(names.as_deref()), |()| Value::Null)
        }
        "unload" => outcome(router.unload(args["name"].as_str()), |()| Value::Null),
        "setenv" => {
            let key = name();
            // SAFETY: `ENV_LOCK` is held for the whole scenario.
            match args["value"].as_str() {
                Some(v) => unsafe { std::env::set_var(key, v) },
                None => unsafe { std::env::remove_var(key) },
            }
            json!({ "ok": null })
        }
        other => panic!("unknown op {other}"),
    }
}

/// Maps `""` and null to null, in the places Python treats them alike.
fn normalise(value: &Value) -> Value {
    match value {
        Value::Object(map) => Value::Object(
            map.iter()
                .map(|(k, v)| {
                    let v = if k == "subfolder" && v == &json!("") {
                        Value::Null
                    } else {
                        normalise(v)
                    };
                    (k.clone(), v)
                })
                .collect(),
        ),
        Value::Array(items) => Value::Array(items.iter().map(normalise).collect()),
        other => other.clone(),
    }
}

fn run_case(case: &Value) {
    let label = case["label"].as_str().unwrap();
    let _lock = ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let saved: Vec<_> = ENV_NAMES
        .iter()
        .map(|n| (*n, std::env::var(n).ok()))
        .collect();
    // SAFETY: `ENV_LOCK` is held until the end of this function.
    for name in ENV_NAMES {
        unsafe { std::env::remove_var(name) };
    }
    if let Some(env) = case["env"].as_object() {
        for (k, v) in env {
            unsafe { std::env::set_var(k, v.as_str().unwrap()) };
        }
    }
    WARNINGS.lock().unwrap().clear();
    EVENTS.lock().unwrap().clear();

    let registry: Registry = Arc::default();
    let hook: HookRef = Arc::new(Recorder);
    let built = {
        let registry = Arc::clone(&registry);
        options_of(&case["router"], hook).map(|options| {
            LayaRouter::with_named_factory(options, move |_name, opts| {
                let predictor: Arc<dyn LayaPredictor> = Arc::new(Stub);
                registry
                    .lock()
                    .unwrap()
                    .insert(address(&predictor), received(opts));
                Ok(predictor)
            })
        })
    };
    let recorded = &case["built"];
    match built {
        Err(()) => assert_eq!(recorded["error_type"], "TypeError", "{label}: constructor"),
        Ok(Err(error)) => {
            assert_eq!(recorded["error_type"], error_type(&error), "{label}: built");
            assert_eq!(
                recorded["error_message"],
                error.to_string(),
                "{label}: built text"
            );
        }
        Ok(Ok(router)) => {
            assert!(
                recorded.get("ok").is_some(),
                "{label}: built, Python refused: {recorded}"
            );
            assert_eq!(
                recorded["warnings"],
                json!(std::mem::take(&mut *WARNINGS.lock().unwrap())),
                "{label}: constructor warnings"
            );
            EVENTS.lock().unwrap().clear();
            for (index, step) in case["steps"].as_array().unwrap().iter().enumerate() {
                let at = format!("{label} step {index} ({} {})", step["op"], step["args"]);
                let result = run_step(&router, &registry, step);
                assert_eq!(
                    normalise(&step["result"]),
                    normalise(&result),
                    "{at}: result"
                );
                let warnings = std::mem::take(&mut *WARNINGS.lock().unwrap());
                let state = state_of(&router, warnings);
                assert_eq!(normalise(&step["state"]), normalise(&state), "{at}: state");
            }
        }
    }
    for (name, value) in saved {
        match value {
            Some(v) => unsafe { std::env::set_var(name, v) },
            None => unsafe { std::env::remove_var(name) },
        }
    }
}

#[test]
fn every_recorded_register_scenario_replays() {
    let _ = log::set_logger(&LOGGER);
    log::set_max_level(log::LevelFilter::Warn);
    laya::long_prediction::warnings_always(true);
    let probe = routing_golden::load("register_probe.json")
        .expect("tests/golden/routing/register_probe.json is part of the source tree");
    let cases = probe["cases"].as_array().expect("cases");
    assert_eq!(
        cases.len(),
        50,
        "the probe records 50 scenarios, all replayed"
    );
    for case in cases {
        run_case(case);
    }
    laya::long_prediction::warnings_always(false);
}
