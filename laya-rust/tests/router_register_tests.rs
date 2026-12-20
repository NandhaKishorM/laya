//! Registered checkpoints: ports the "registered checkpoints" section of `tests/test_router.py`
//! (:1850-2311) and the router `on_evict` check of `tests/test_hooks.py` (:925-944), over fake
//! predictors built through `LayaRouter::with_named_factory`, so no weights are needed.
//! `Router(models=)` is `LayaRouterOptions::models`.

use indexmap::IndexMap;
use laya::answers::{LayaResult, Usage};
use laya::error::{LayaError, Result};
use laya::hooks::{Hook, HookRef, PredictContext};
use laya::laya_options::LayaOptions;
use laya::laya_router::{CheckpointSource, LayaPredictor, LayaRouter, LayaRouterOptions};
use laya::questions::QuestionSet;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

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

type Built = Arc<Mutex<Vec<(String, LayaOptions)>>>;

fn router(options: LayaRouterOptions) -> (LayaRouter, Built) {
    let built: Built = Arc::default();
    let log = Arc::clone(&built);
    let router = LayaRouter::with_named_factory(options, move |name, opts| {
        log.lock().unwrap().push((name.to_string(), opts.clone()));
        Ok(Arc::new(Stub) as Arc<dyn LayaPredictor>)
    })
    .expect("router builds");
    (router, built)
}

fn with_models(models: &[(&str, CheckpointSource)]) -> LayaRouterOptions {
    LayaRouterOptions {
        models: models
            .iter()
            .map(|(n, s)| (n.to_string(), s.clone()))
            .collect(),
        ..LayaRouterOptions::default()
    }
}

fn plain() -> LayaRouter {
    router(LayaRouterOptions::default()).0
}

fn dir(path: &str) -> CheckpointSource {
    CheckpointSource::directory(path)
}

fn route_name(r: &LayaRouter, model: Option<&str>, task: Option<&str>) -> String {
    r.route(
        &json!("Transparency improved operator performance in 11 of 17 studies."),
        None,
        model,
        task,
        None,
    )
    .unwrap()
    .name
}

#[test]
fn canonical_name_lowercases_and_aliases() {
    let _serial = serial();
    assert_eq!(LayaRouter::canonical_name(" ML "), "multilingual");
    assert_eq!(LayaRouter::canonical_name("Papers"), "papers");
}

#[test]
fn registered_names_resolve_and_are_routable() {
    let _serial = serial();
    let (r, _) = router(with_models(&[
        ("papers", dir("/tmp/laya-papers")),
        ("tone", CheckpointSource::repo("acme/laya-tone")),
    ]));
    assert_eq!(r.resolve("papers").unwrap(), "papers");
    assert_eq!(r.resolve(" PAPERS ").unwrap(), "papers");
    assert_eq!(r.resolve("ml").unwrap(), "multilingual");
    let names: Vec<String> = r.models().keys().cloned().collect();
    assert_eq!(
        names,
        [
            "english",
            "multilingual",
            "typed-decisions",
            "papers",
            "tone"
        ]
    );
    let error = r.resolve("nope").unwrap_err().to_string();
    assert!(
        error.contains("'papers'") && error.contains("unknown model 'nope'"),
        "{error}"
    );
    assert!(LayaRouter::normalise_name("papers").is_err());
    assert_eq!(route_name(&r, Some("papers"), None), "papers");
    assert_eq!(route_name(&r, None, Some("tone")), "tone");
    assert_eq!(route_name(&r, None, None), "english");
    let registered = r.registered();
    assert_eq!(
        registered["papers"].source.as_deref(),
        Some("/tmp/laya-papers")
    );
    assert_eq!(registered["papers"].description, None);
    assert!(plain().registered().is_empty());
}

#[test]
fn register_returns_the_canonical_name_and_keeps_the_description() {
    let _serial = serial();
    let r = plain();
    let name = r
        .register(
            "Tone",
            CheckpointSource::repo("acme/laya-tone"),
            Some("tone"),
        )
        .unwrap();
    assert_eq!(name, "tone");
    assert_eq!(r.registered()["tone"].description.as_deref(), Some("tone"));
    r.register("tone", dir("/tmp/tone-v2"), None).unwrap();
    assert_eq!(
        r.registered()["tone"].source.as_deref(),
        Some("/tmp/tone-v2")
    );
    assert_eq!(r.registered()["tone"].description.as_deref(), Some("tone"));
    r.register_without_source("f", None).unwrap();
    assert_eq!(r.registered()["f"].source, None);
}

#[test]
fn register_repoints_a_builtin_or_an_alias() {
    let _serial = serial();
    let (r, _) = router(with_models(&[("en", dir("/tmp/mine"))]));
    assert_eq!(r.models()["english"], Some(dir("/tmp/mine")));
    assert!(r.registered().is_empty());
}

#[test]
fn register_refuses_bad_names_auto_and_vega_with_pythons_text() {
    let _serial = serial();
    let r = plain();
    for bad in ["Bad/Name", "", "-dash", "a b", ".dot", "na\u{ef}ve"] {
        let e = r.register(bad, dir("/x"), None).unwrap_err().to_string();
        assert!(e.starts_with("invalid checkpoint name "), "{bad}: {e}");
    }
    let e = r.register("AUTO", dir("/x"), None).unwrap_err().to_string();
    assert_eq!(
        e,
        "invalid checkpoint name 'AUTO': 'auto' means automatic routing in every model= argument"
    );
    let e = r.register("vega", dir("/x"), None).unwrap_err().to_string();
    assert_eq!(
        e,
        "invalid checkpoint name 'vega': it names the vega lane; pass Router(vega=...) to configure it"
    );
    assert!(r.registered().is_empty());
}

#[test]
fn a_tilde_source_is_expanded() {
    let _serial = serial();
    let (r, _) = router(with_models(&[("mine", dir("~/laya-mine"))]));
    let source = r.registered()["mine"].source.clone().unwrap();
    assert!(!source.starts_with('~'), "{source}");
    assert!(source.ends_with("laya-mine"));
}

#[test]
fn default_revisions_and_digests_may_name_a_registered_checkpoint() {
    let _serial = serial();
    let digests: IndexMap<String, String> =
        [("model.safetensors".to_string(), "a".repeat(64))].into();
    let options = LayaRouterOptions {
        default_name: Some("papers".into()),
        revisions: [("papers".to_string(), Some("abc123".to_string()))].into(),
        sha256_digests: [("papers".to_string(), Some(digests.clone()))].into(),
        ..with_models(&[("papers", dir("/tmp/laya-papers"))])
    };
    let (r, built) = router(options);
    assert_eq!(r.default_name(), "papers");
    assert_eq!(r.revisions()["papers"].as_deref(), Some("abc123"));
    assert_eq!(r.sha256_digests()["papers"], Some(digests.clone()));
    let d = r
        .route(&json!("Quero cancelar"), None, None, None, None)
        .unwrap();
    assert_eq!(d.name, "papers");
    r.load("papers").unwrap();
    let built = built.lock().unwrap();
    assert_eq!(built[0].1.revision.as_deref(), Some("abc123"));
    assert_eq!(built[0].1.expected_sha256, Some(digests));
    assert_eq!(
        built[0].1.model_directory.as_deref(),
        Some(std::path::Path::new("/tmp/laya-papers"))
    );
}

#[test]
fn an_unknown_default_or_pin_is_refused_at_construction() {
    let _serial = serial();
    let options = LayaRouterOptions {
        default_name: Some("papers".into()),
        ..LayaRouterOptions::default()
    };
    assert!(LayaRouter::with_named_factory(options, |_, _| Ok(Arc::new(Stub) as _)).is_err());
}

#[test]
fn attach_of_a_new_name_registers_it_without_a_source() {
    let _serial = serial();
    let (r, _) = router(LayaRouterOptions::default());
    r.attach("adhoc", Arc::new(Stub)).unwrap();
    assert!(r.loaded_names().contains(&"adhoc".to_string()));
    assert_eq!(route_name(&r, Some("adhoc"), None), "adhoc");
    assert_eq!(r.models()["adhoc"], None);
    r.unload(Some("adhoc")).unwrap();
    let e = r.load("adhoc").err().expect("refused").to_string();
    assert!(e.contains("has no source"), "{e}");
    // an attached name with no source is not part of a whole-router preload
    r.preload(None).unwrap();
    assert_eq!(
        r.loaded_names(),
        ["english", "multilingual", "typed-decisions"]
    );
}

#[test]
fn load_hands_the_source_to_the_factory_and_registered_names_behave_like_builtins() {
    let _serial = serial();
    let options = LayaRouterOptions {
        max_loaded: 3,
        ..with_models(&[
            ("papers", dir("/tmp/laya-papers")),
            ("tone", CheckpointSource::subfolder("acme/laya-tone", "v2")),
        ])
    };
    let (r, built) = router(options);
    r.load("papers").unwrap();
    r.load("tone").unwrap();
    {
        let built = built.lock().unwrap();
        assert_eq!(
            built[0].1.model_directory.as_deref(),
            Some(std::path::Path::new("/tmp/laya-papers"))
        );
        assert_eq!(built[1].1.hugging_face_repo, "acme/laya-tone");
        assert_eq!(built[1].1.hugging_face_subfolder.as_deref(), Some("v2"));
        assert!(built[1].1.cache_subdirectory.is_some());
    }
    assert_eq!(r.loaded_names(), ["papers", "tone"]);
    r.preload(Some(&["papers", "english"])).unwrap();
    assert!(r.loaded_names().contains(&"english".to_string()));
    r.unload(Some("papers")).unwrap();
    assert!(!r.loaded_names().contains(&"papers".to_string()));
    // stock built-ins keep the template's own location
    let built = built.lock().unwrap();
    let english = built.iter().find(|(n, _)| n == "english").unwrap();
    assert!(english.1.cache_subdirectory.is_none());
}

#[test]
fn standalone_repos_select_the_standalone_sources() {
    let _serial = serial();
    let options = LayaRouterOptions {
        standalone_repos: true,
        max_loaded: 3,
        ..LayaRouterOptions::default()
    };
    let (r, built) = router(options);
    for name in ["english", "multilingual", "typed-decisions"] {
        r.load(name).unwrap();
    }
    let built = built.lock().unwrap();
    assert_eq!(built[0].1.hugging_face_repo, "convaiinnovations/laya");
    assert!(built[0].1.cache_subdirectory.is_none());
    assert_eq!(
        built[1].1.hugging_face_repo,
        "convaiinnovations/laya-multilingual"
    );
    assert_eq!(built[1].1.hugging_face_subfolder.as_deref(), Some(""));
    assert_eq!(
        built[2].1.hugging_face_repo,
        "convaiinnovations/laya-typed-decisions"
    );
    assert_eq!(
        r.models()["multilingual"],
        Some(CheckpointSource::repo(
            "convaiinnovations/laya-multilingual"
        ))
    );
}

#[test]
fn a_refused_register_leaves_the_router_as_it_was() {
    let _serial = serial();
    let options = LayaRouterOptions {
        sha256_digests: [("a".to_string(), None)].into(),
        ..with_models(&[("a", dir("/a"))])
    };
    let (r, _) = router(options);
    assert!(r.register("Bad/Name", dir("/x"), Some("x")).is_err());
    assert!(!r.models().contains_key("bad/name"));
    assert!(r.registered()["a"].description.is_none());
    assert_eq!(r.sha256_digests()["a"], None);
    assert_eq!(r.models()["a"], Some(dir("/a")));
}

#[test]
fn a_mixed_digest_environment_refuses_register_and_rolls_it_back() {
    let _env = EnvGuard::set("LAYA_SHA256_DIGESTS", None);
    let r = plain();
    drop(_env);
    let _env = EnvGuard::set(
        "LAYA_SHA256_DIGESTS",
        Some(r#"{"english": {"model.safetensors": "aa"}, "multilingual": "x"}"#),
    );
    let e = r.register("mine", dir("/m"), Some("mine"));
    assert!(matches!(e, Err(LayaError::InvalidDigests(_))));
    assert!(!r.models().contains_key("mine"));
    assert!(r.registered().is_empty());
}

static ENV_LOCK: Mutex<()> = Mutex::new(());

/// Router construction and `register` read `LAYA_SHA256_DIGESTS`, which three tests set, so every
/// test takes the same lock.
fn serial() -> std::sync::MutexGuard<'static, ()> {
    ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner())
}

struct EnvGuard {
    _lock: std::sync::MutexGuard<'static, ()>,
    key: &'static str,
    old: Option<String>,
}

impl EnvGuard {
    fn set(key: &'static str, value: Option<&str>) -> Self {
        let lock = ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let old = std::env::var(key).ok();
        // SAFETY: `ENV_LOCK` is held for the guard's whole life.
        match value {
            Some(v) => unsafe { std::env::set_var(key, v) },
            None => unsafe { std::env::remove_var(key) },
        }
        Self {
            _lock: lock,
            key,
            old,
        }
    }
}

impl Drop for EnvGuard {
    fn drop(&mut self) {
        match &self.old {
            Some(v) => unsafe { std::env::set_var(self.key, v) },
            None => unsafe { std::env::remove_var(self.key) },
        }
    }
}

#[test]
fn a_nested_digest_environment_reaches_a_checkpoint_registered_later() {
    let _env = EnvGuard::set(
        "LAYA_SHA256_DIGESTS",
        Some(r#"{"english": {"model.safetensors": "cc"}}"#),
    );
    let r = plain();
    r.register("mine", dir("/tmp/laya-mine"), None).unwrap();
    assert_eq!(r.sha256_digests()["mine"], Some(IndexMap::new()));
}

#[test]
fn a_nested_digest_environment_may_name_a_registered_checkpoint() {
    let _env = EnvGuard::set(
        "LAYA_SHA256_DIGESTS",
        Some(r#"{"papers": {"model.safetensors": "bb"}}"#),
    );
    let (r, _) = router(with_models(&[("papers", dir("/p"))]));
    assert_eq!(
        r.sha256_digests()["papers"].as_ref().unwrap()["model.safetensors"],
        "bb"
    );
}

#[test]
fn unregister_removes_a_name_everywhere_and_refuses_the_rest() {
    let _serial = serial();
    let options = LayaRouterOptions {
        revisions: [("a".to_string(), Some("main".to_string()))].into(),
        sha256_digests: [("a".to_string(), None)].into(),
        ..with_models(&[("a", dir("/a")), ("b", dir("/b"))])
    };
    let (r, _) = router(options);
    r.attach("a", Arc::new(Stub)).unwrap();
    r.unregister("a").unwrap();
    assert!(r.resolve("a").is_err());
    assert!(r.revisions().is_empty() && r.sha256_digests().is_empty());
    assert!(r.loaded_names().is_empty());
    assert_eq!(r.registered().keys().collect::<Vec<_>>(), ["b"]);
    for bad in ["english", "ml", "never-registered"] {
        assert!(r.unregister(bad).is_err(), "{bad}");
    }
    assert_eq!(
        r.unregister("english").unwrap_err().to_string(),
        "'english' is a built-in checkpoint and cannot be unregistered"
    );
    r.register("a", dir("/a"), None).unwrap();
    assert!(r.registered().contains_key("a"));
}

#[test]
fn the_default_cannot_be_unregistered() {
    let _serial = serial();
    let options = LayaRouterOptions {
        default_name: Some("papers".into()),
        ..with_models(&[("papers", dir("/x"))])
    };
    let (r, _) = router(options);
    let e = r.unregister("papers").unwrap_err().to_string();
    assert!(e.contains("default"), "{e}");
    assert_eq!(
        r.route(&json!("12345"), None, None, None, None)
            .unwrap()
            .name,
        "papers"
    );
}

struct EvictLog(Arc<Mutex<Vec<String>>>);

impl Hook for EvictLog {
    fn on_evict(
        &self,
        ctx: &mut PredictContext,
    ) -> std::result::Result<(), laya::hooks::HookError> {
        self.0
            .lock()
            .unwrap()
            .push(ctx.model.clone().unwrap_or_default());
        Ok(())
    }
    fn handles(&self, event: laya::hooks::HookEvent) -> bool {
        event == laya::hooks::HookEvent::Evict
    }
}

#[test]
fn a_new_source_unloads_and_fires_on_evict_the_same_source_does_not() {
    let _serial = serial();
    let log: Arc<Mutex<Vec<String>>> = Arc::default();
    let hook: HookRef = Arc::new(EvictLog(Arc::clone(&log)));
    let options = LayaRouterOptions {
        hooks: laya::hooks::HookSettings {
            hooks: vec![hook],
            ..Default::default()
        },
        ..LayaRouterOptions::default()
    };
    let (r, _) = router(options);
    r.attach("papers", Arc::new(Stub)).unwrap();
    r.register("papers", dir("/y"), None).unwrap();
    assert!(!r.loaded_names().contains(&"papers".to_string()));
    assert_eq!(*log.lock().unwrap(), ["papers"]);
    r.attach("papers", Arc::new(Stub)).unwrap();
    r.register("papers", dir("/y"), None).unwrap();
    assert!(r.loaded_names().contains(&"papers".to_string()));
    r.register("fresh", dir("/z"), None).unwrap();
    assert_eq!(*log.lock().unwrap(), ["papers"]);
}

#[test]
fn load_eviction_and_unload_fire_on_evict_with_the_name() {
    let _serial = serial();
    let log: Arc<Mutex<Vec<String>>> = Arc::default();
    let hook: HookRef = Arc::new(EvictLog(Arc::clone(&log)));
    let options = LayaRouterOptions {
        max_loaded: 1,
        hooks: laya::hooks::HookSettings {
            hooks: vec![hook],
            ..Default::default()
        },
        ..with_models(&[("papers", dir("/p"))])
    };
    let (r, _) = router(options);
    r.load("papers").unwrap();
    r.load("english").unwrap();
    r.unload(None).unwrap();
    assert_eq!(*log.lock().unwrap(), ["papers", "english"]);
}

#[test]
fn routing_while_registering_and_unregistering_stays_consistent() {
    let _serial = serial();
    let (r, _) = router(with_models(&[("a", dir("/a"))]));
    let r = Arc::new(r);
    let churn = {
        let r = Arc::clone(&r);
        std::thread::spawn(move || {
            for _ in 0..40 {
                r.register("a", dir("/a"), None).unwrap();
                r.register("c", dir("/c"), None).unwrap();
                r.unregister("c").unwrap();
            }
        })
    };
    let routers: Vec<_> = (0..3)
        .map(|_| {
            let r = Arc::clone(&r);
            std::thread::spawn(move || {
                for _ in 0..200 {
                    assert_eq!(route_name(&r, Some("a"), None), "a");
                    let _ = r.registered();
                    // unregistered at that instant is an error, nothing else is
                    let _ = r.route(&json!("x"), None, Some("c"), None, None);
                }
            })
        })
        .collect();
    for t in routers {
        t.join().unwrap();
    }
    churn.join().unwrap();
}

#[test]
fn unregister_waits_for_a_build_in_flight_and_leaves_nothing_behind() {
    let _serial = serial();
    let (started_tx, started_rx) = mpsc::channel::<()>();
    let (release_tx, release_rx) = mpsc::channel::<()>();
    let started_tx = Mutex::new(started_tx);
    let release_rx = Mutex::new(release_rx);
    let r = Arc::new(
        LayaRouter::with_named_factory(with_models(&[("tone", dir("/tone"))]), move |_, _| {
            let _ = started_tx.lock().unwrap().send(());
            let _ = release_rx
                .lock()
                .unwrap()
                .recv_timeout(Duration::from_secs(5));
            Ok(Arc::new(Stub) as Arc<dyn LayaPredictor>)
        })
        .unwrap(),
    );
    let loader = {
        let r = Arc::clone(&r);
        std::thread::spawn(move || r.load("tone").is_ok())
    };
    started_rx.recv_timeout(Duration::from_secs(2)).unwrap();
    let timer = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(300));
        let _ = release_tx.send(());
    });
    let t0 = Instant::now();
    r.unregister("tone").unwrap();
    assert!(t0.elapsed() >= Duration::from_millis(200), "did not wait");
    loader.join().unwrap();
    timer.join().unwrap();
    assert!(r.loaded_names().is_empty());
    assert!(!r.models().contains_key("tone"));
}

#[test]
fn concurrent_loads_of_one_checkpoint_build_it_once() {
    let _serial = serial();
    let (r, built) = router(LayaRouterOptions::default());
    let r = Arc::new(r);
    let threads: Vec<_> = (0..8)
        .map(|_| {
            let r = Arc::clone(&r);
            std::thread::spawn(move || r.load("english").unwrap())
        })
        .collect();
    for t in threads {
        t.join().unwrap();
    }
    assert_eq!(built.lock().unwrap().len(), 1);
}

#[test]
fn near_typo_names_register_and_warn_once_with_pythons_text() {
    let _serial = serial();
    static SEEN: Mutex<Vec<String>> = Mutex::new(Vec::new());
    struct Capture;
    impl log::Log for Capture {
        fn enabled(&self, _: &log::Metadata) -> bool {
            true
        }
        fn log(&self, record: &log::Record) {
            if record.target() == "laya" {
                SEEN.lock().unwrap().push(record.args().to_string());
            }
        }
        fn flush(&self) {}
    }
    static LOGGER: Capture = Capture;
    let _ = log::set_logger(&LOGGER);
    log::set_max_level(log::LevelFilter::Warn);
    laya::long_prediction::warnings_always(true);
    let r = plain();
    for quiet in ["papers", "en", "enx", "engl"] {
        r.register(quiet, dir("/x"), None).unwrap();
    }
    assert!(r.register("Bad/Name", dir("/x"), None).is_err());
    assert!(SEEN.lock().unwrap().is_empty());
    r.register("enlgish", dir("/x"), None).unwrap();
    r.register("typed-decision", dir("/x"), None).unwrap();
    let seen = SEEN.lock().unwrap().clone();
    laya::long_prediction::warnings_always(false);
    assert_eq!(
        seen,
        [
            "laya: checkpoint name 'enlgish' is one edit from the built-in 'english'; it is \
             registered as a separate checkpoint and 'english' is unchanged.",
            "laya: checkpoint name 'typed-decision' is one edit from the built-in \
             'typed-decisions'; it is registered as a separate checkpoint and 'typed-decisions' \
             is unchanged."
        ]
    );
    assert!(r.registered().contains_key("enlgish"));
}

struct Rewrite(Box<dyn Fn(&mut laya::laya_router::RouteDecision) + Send + Sync>);

impl Hook for Rewrite {
    fn handles(&self, event: laya::hooks::HookEvent) -> bool {
        event == laya::hooks::HookEvent::Route
    }
    fn on_route(
        &self,
        ctx: &mut PredictContext,
    ) -> std::result::Result<(), laya::hooks::HookError> {
        if let Some(decision) = ctx.decision.as_mut() {
            (self.0)(decision);
        }
        Ok(())
    }
}

fn rewriting(
    options: LayaRouterOptions,
    f: impl Fn(&mut laya::laya_router::RouteDecision) + Send + Sync + 'static,
) -> (LayaRouter, Built) {
    let hook: HookRef = Arc::new(Rewrite(Box::new(f)));
    router(LayaRouterOptions {
        hooks: laya::hooks::HookSettings {
            hooks: vec![hook],
            ..Default::default()
        },
        ..options
    })
}

#[test]
fn a_hook_that_changes_only_model_keeps_name_in_step() {
    let _serial = serial();
    let (r, built) = rewriting(LayaRouterOptions::default(), |d| {
        d.model = laya::laya_options::LayaCheckpoint::TypedDecisions;
    });
    let d = r
        .route(
            &json!("Transparency improved operator performance in 11 of 17 studies."),
            None,
            None,
            None,
            None,
        )
        .unwrap();
    assert_eq!(d.name, "typed-decisions");
    assert!(d.to_string().contains("'typed-decisions'"), "{d}");
    let questions = QuestionSet::new();
    let result = r
        .predict(json!("hello there"), &questions, None, None, None)
        .unwrap();
    assert_eq!(result.routing().unwrap().name, "typed-decisions");
    assert_eq!(built.lock().unwrap()[0].0, "typed-decisions");
}

#[test]
fn a_hook_can_move_a_registered_decision_to_a_builtin_by_model_and_back_by_name() {
    let _serial = serial();
    let options = LayaRouterOptions {
        default_name: Some("papers".into()),
        ..with_models(&[("papers", dir("/p")), ("tone", dir("/t"))])
    };
    let (r, _) = rewriting(options, |d| {
        if d.name == "papers" {
            d.model = laya::laya_options::LayaCheckpoint::Multilingual;
        } else if d.name == "english" {
            d.name = "tone".to_string();
        }
    });
    let state = json!("12345");
    assert_eq!(
        r.route(&state, None, Some("papers"), None, None)
            .unwrap()
            .name,
        "multilingual"
    );
    assert_eq!(
        r.route(&state, None, None, None, None).unwrap().name,
        "multilingual"
    );
    let moved = r.route(&state, None, Some("english"), None, None).unwrap();
    assert_eq!(moved.name, "tone");
}

#[test]
fn a_registered_source_is_not_replaced_by_the_process_wide_export() {
    let _env = EnvGuard::set(
        "LAYA_ONNX_DIR",
        Some("D:/nomodel/none-for-the-registered-source"),
    );
    let cache = tempfile::tempdir().unwrap();
    let options = LayaRouterOptions {
        engine_options: LayaOptions {
            cache_directory: Some(cache.path().to_path_buf()),
            ..LayaOptions::default()
        },
        ..with_models(&[("papers", CheckpointSource::repo("acme/laya-papers"))])
    };
    let (r, built) = router(options);
    r.load("papers").unwrap();
    let opts = built.lock().unwrap()[0].1.clone();
    let error = laya::model_artifacts::ModelArtifacts::resolve(&opts)
        .expect_err("nothing is cached for the registered source");
    assert!(
        matches!(error, LayaError::ArtifactsNotFound { .. }),
        "LAYA_ONNX_DIR must not answer for a registered source: {error}"
    );
}
