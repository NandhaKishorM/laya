//! The router's hooks without weights: the parts of `tests/test_hooks.py`, `tests/test_router.py` and
//! `tests/test_router_batch.py` that are about hook behaviour. Every checkpoint is a fake predictor, so
//! nothing here loads a model. The process-wide defaults are shared, so every test takes `serial()`.

use laya::answers::{LayaResult, Usage};
use laya::hooks::{
    CallHooks, Hook, HookError, HookEvent, HookRef, HookSettings, PredictContext, add_default_hook,
    clear_default_hooks, compose_hooks, start_hook, validate_timeout,
};
use laya::laya_options::LayaCheckpoint;
use laya::laya_router::{
    BatchDiagnostics, BatchRequest, LayaBatchPredictor, LayaLongPredictor, LayaPredictor,
    LayaRouter, LayaRouterOptions, RouteOptions,
};
use laya::questions::QuestionSet;
use laya::{BatchOptions, LayaError, LongOptions, PredictOptions};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

struct Serial(#[allow(dead_code)] MutexGuard<'static, ()>);

fn serial() -> Serial {
    let guard = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    clear_default_hooks();
    Serial(guard)
}

impl Drop for Serial {
    fn drop(&mut self) {
        clear_default_hooks();
    }
}

// ---- a hook that records, fails and rewrites on cue ------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
struct Seen {
    label: String,
    n_states: usize,
    model: Option<String>,
    run_id: String,
    decision: Option<&'static str>,
    error: Option<String>,
}

type Log = Arc<Mutex<Vec<Seen>>>;

fn log() -> Log {
    Log::default()
}

fn labels(log: &Log) -> Vec<String> {
    log.lock()
        .unwrap()
        .iter()
        .map(|seen| seen.label.clone())
        .collect()
}

fn short(event: HookEvent) -> &'static str {
    match event {
        HookEvent::PredictStart => "start",
        HookEvent::PredictEnd => "end",
        HookEvent::Route => "route",
        HookEvent::Load => "load",
        HookEvent::Evict => "evict",
        HookEvent::Error => "error",
    }
}

type Rewrite = Box<dyn Fn(HookEvent, &mut PredictContext) + Send + Sync>;

struct Rec {
    name: &'static str,
    log: Log,
    /// The events the hook has; `None` is every one.
    handled: Option<Vec<HookEvent>>,
    fail: Vec<(HookEvent, &'static str)>,
    rewrite: Option<Rewrite>,
    sleep: Option<(HookEvent, f64)>,
}

fn rec(name: &'static str, log: &Log) -> Rec {
    Rec {
        name,
        log: log.clone(),
        handled: None,
        fail: Vec::new(),
        rewrite: None,
        sleep: None,
    }
}

impl Rec {
    fn only(mut self, events: &[HookEvent]) -> Self {
        self.handled = Some(events.to_vec());
        self
    }
    fn failing(mut self, event: HookEvent, message: &'static str) -> Self {
        self.fail.push((event, message));
        self
    }
    fn rewriting(
        mut self,
        f: impl Fn(HookEvent, &mut PredictContext) + Send + Sync + 'static,
    ) -> Self {
        self.rewrite = Some(Box::new(f));
        self
    }
    fn sleeping(mut self, event: HookEvent, seconds: f64) -> Self {
        self.sleep = Some((event, seconds));
        self
    }
    fn build(self) -> HookRef {
        Arc::new(self)
    }
    fn run(&self, event: HookEvent, ctx: &mut PredictContext) -> Result<(), HookError> {
        self.log.lock().unwrap().push(Seen {
            label: format!("{}.{}", self.name, short(event)),
            n_states: ctx.states.len(),
            model: ctx.model.clone(),
            run_id: ctx.run_id.clone(),
            decision: ctx.decision.as_ref().map(|d| d.model.subdir()),
            error: ctx.error.clone(),
        });
        if let Some((slow, seconds)) = self.sleep
            && slow == event
        {
            std::thread::sleep(std::time::Duration::from_secs_f64(seconds));
        }
        if let Some(rewrite) = &self.rewrite {
            rewrite(event, ctx);
        }
        match self.fail.iter().find(|(failing, _)| *failing == event) {
            Some((_, message)) => Err(HookError::new(*message)),
            None => Ok(()),
        }
    }
}

impl Hook for Rec {
    fn name(&self) -> String {
        self.name.to_string()
    }
    fn handles(&self, event: HookEvent) -> bool {
        self.handled
            .as_ref()
            .is_none_or(|events| events.contains(&event))
    }
    fn on_predict_start(&self, ctx: &mut PredictContext) -> Result<(), HookError> {
        self.run(HookEvent::PredictStart, ctx)
    }
    fn on_predict_end(&self, ctx: &mut PredictContext) -> Result<(), HookError> {
        self.run(HookEvent::PredictEnd, ctx)
    }
    fn on_error(&self, ctx: &mut PredictContext) -> Result<(), HookError> {
        self.run(HookEvent::Error, ctx)
    }
    fn on_route(&self, ctx: &mut PredictContext) -> Result<(), HookError> {
        self.run(HookEvent::Route, ctx)
    }
    fn on_load(&self, ctx: &mut PredictContext) -> Result<(), HookError> {
        self.run(HookEvent::Load, ctx)
    }
    fn on_evict(&self, ctx: &mut PredictContext) -> Result<(), HookError> {
        self.run(HookEvent::Evict, ctx)
    }
}

// ---- a router over fake checkpoints ---------------------------------------------------------------------

/// What the fake checkpoints saw: how many process-wide defaults a hook composition on their thread
/// included (`compose_hooks` honours the suppression the router enters), and how often they were called.
#[derive(Default)]
struct Agents {
    defaults_seen: Mutex<Vec<usize>>,
    calls: AtomicUsize,
    fail: Mutex<bool>,
    builds: Mutex<Vec<LayaCheckpoint>>,
    fail_build: Mutex<Option<LayaCheckpoint>>,
}

struct Fake {
    name: &'static str,
    agents: Arc<Agents>,
}

impl Fake {
    fn visit(&self) -> laya::Result<()> {
        self.agents.calls.fetch_add(1, Ordering::SeqCst);
        let defaults = compose_hooks(&[], &CallHooks::new()).len();
        self.agents.defaults_seen.lock().unwrap().push(defaults);
        if *self.agents.fail.lock().unwrap() {
            return Err(LayaError::HookFailed(HookError::new("agent boom")));
        }
        Ok(())
    }
    fn result(&self) -> LayaResult {
        answer(
            self.name,
            Usage {
                input_tokens: 3,
                output_tokens: 1,
            },
        )
    }
}

fn answer(model: &str, usage: Usage) -> LayaResult {
    LayaResult::new(model, Vec::new(), HashMap::new(), usage)
}

fn cache(ctx: &mut PredictContext, input_tokens: u32) {
    let usage = Usage {
        input_tokens,
        output_tokens: 0,
    };
    ctx.skip(vec![answer("cached", usage)]).unwrap();
}

impl LayaPredictor for Fake {
    fn predict(&self, _state: Value, _questions: &QuestionSet) -> laya::Result<LayaResult> {
        self.visit()?;
        Ok(self.result())
    }
    fn as_long_predictor(&self) -> Option<&dyn LayaLongPredictor> {
        Some(self)
    }
    fn as_batch_predictor(&self) -> Option<&dyn LayaBatchPredictor> {
        Some(self)
    }
}

impl LayaBatchPredictor for Fake {
    fn predict_batch(
        &self,
        states: &[Value],
        _questions: &QuestionSet,
        _options: &BatchOptions,
    ) -> laya::Result<Vec<LayaResult>> {
        self.visit()?;
        Ok(states.iter().map(|_| self.result()).collect())
    }
}

impl LayaLongPredictor for Fake {
    fn predict_long(
        &self,
        _state: Value,
        _questions: &QuestionSet,
        _options: &LongOptions,
    ) -> laya::Result<LayaResult> {
        self.visit()?;
        Ok(self.result())
    }
}

fn router_with(settings: HookSettings, max_loaded: usize) -> (LayaRouter, Arc<Agents>) {
    let agents = Arc::new(Agents::default());
    let seen = agents.clone();
    let router = LayaRouter::with_factory(
        LayaRouterOptions {
            max_loaded,
            hooks: settings,
            ..LayaRouterOptions::default()
        },
        move |checkpoint, _| {
            if *seen.fail_build.lock().unwrap() == Some(checkpoint) {
                return Err(LayaError::HookFailed(HookError::new("build boom")));
            }
            seen.builds.lock().unwrap().push(checkpoint);
            Ok(Arc::new(Fake {
                name: checkpoint.subdir(),
                agents: seen.clone(),
            }) as Arc<dyn LayaPredictor>)
        },
    )
    .expect("a router with valid settings");
    (router, agents)
}

fn router() -> (LayaRouter, Arc<Agents>) {
    router_with(HookSettings::default(), 2)
}

fn warn_only() -> HookSettings {
    HookSettings {
        hooks_raise: false,
        ..HookSettings::default()
    }
}

fn timeout(seconds: f64) -> HookSettings {
    HookSettings {
        hooks_timeout: Some(seconds),
        ..HookSettings::default()
    }
}

fn q() -> QuestionSet {
    QuestionSet::new()
}

fn predict(router: &LayaRouter, model: &str, options: &PredictOptions) -> laya::Result<LayaResult> {
    router.predict_with_options(json!("hello"), &q(), Some(model), None, None, None, options)
}

fn route(router: &LayaRouter, model: &str) -> laya::Result<laya::laya_router::RouteDecision> {
    router.route(&json!("hello"), None, Some(model), None, None)
}

fn with_hooks(hooks: CallHooks) -> PredictOptions {
    PredictOptions::new().hooks(hooks)
}

fn long(router: &LayaRouter) -> laya::Result<LayaResult> {
    router.predict_long(
        json!("hello"),
        &q(),
        &LongOptions::new(),
        Some("english"),
        None,
        None,
    )
}

fn requests(models: &[&str]) -> Vec<BatchRequest> {
    models
        .iter()
        .map(|model| BatchRequest::new(json!("hello"), q()).model(*model))
        .collect()
}

fn models(log: &Log) -> Vec<String> {
    log.lock()
        .unwrap()
        .iter()
        .map(|s| s.model.clone().unwrap())
        .collect()
}

// ---- API surface ----------------------------------------------------------------------------------------

#[test]
fn add_and_remove_work_by_identity_and_remove_every_copy() {
    let _one = serial();
    let (router, _) = router();
    let (a, b) = (rec("A", &log()).build(), rec("B", &log()).build());
    router
        .add_hook(a.clone())
        .add_hook(b.clone())
        .add_hook(a.clone());
    assert_eq!(3, router.hooks().len());
    assert!(router.remove_hook(&a));
    assert_eq!(1, router.hooks().len());
    assert!(Arc::ptr_eq(&b, &router.hooks()[0]));
    assert!(!router.remove_hook(&a), "already gone");
    let lookalike = rec("B", &log()).build();
    assert!(
        !router.remove_hook(&lookalike),
        "an equal name is not identity"
    );
}

#[test]
fn hooks_installed_is_scoped_to_its_guard() {
    let _one = serial();
    let (router, _) = router();
    let seen = log();
    {
        let _guard = router.hooks_installed([rec("G", &seen).build()]);
        route(&router, "english").unwrap();
        assert_eq!(vec!["G.route"], labels(&seen));
    }
    assert!(router.hooks().is_empty());
    route(&router, "english").unwrap();
    assert_eq!(
        1,
        seen.lock().unwrap().len(),
        "nothing after the guard dropped"
    );
}

#[test]
fn the_router_reports_its_policy() {
    let _one = serial();
    let (router, _) = router_with(
        HookSettings {
            hooks_raise: false,
            hooks_concurrent: false,
            hooks_timeout: Some(0.75),
            ..HookSettings::default()
        },
        2,
    );
    assert!(!router.hooks_raise());
    assert!(!router.hooks_concurrent());
    assert_eq!(Some(0.75), router.hooks_timeout());
    let (plain, _) = self::router();
    assert!(plain.hooks_raise() && plain.hooks_concurrent() && plain.hooks_timeout().is_none());
}

#[test]
fn a_bad_router_timeout_is_refused_at_construction_with_pythons_text() {
    let _one = serial();
    for seconds in [0.0, -1.5, f64::NAN, f64::INFINITY] {
        let built = LayaRouter::with_factory(
            LayaRouterOptions {
                hooks: timeout(seconds),
                ..LayaRouterOptions::default()
            },
            |_, _| unreachable!("nothing is built"),
        );
        let error = built.err().expect("refused");
        assert!(
            matches!(error, LayaError::InvalidHooksTimeout(_)),
            "{error:?}"
        );
        assert_eq!(
            validate_timeout(seconds).unwrap_err().to_string(),
            error.to_string()
        );
    }
}

#[test]
fn a_bad_per_call_timeout_is_refused_after_routing_and_by_every_path() {
    let _one = serial();
    let (router, agents) = router();
    let seen = log();
    router.add_hook(rec("W", &seen).build());
    let bad = CallHooks::new().hooks_timeout(0.0);
    let state = json!("hello");
    // `route` decides first, so an unknown model is the error, as in Python.
    let error = router
        .route_with_hooks(&state, None, Some("bogus"), None, None, None, &bad)
        .unwrap_err();
    assert!(
        !matches!(error, LayaError::InvalidHooksTimeout(_)),
        "{error}"
    );
    let error = router
        .route_with_hooks(&state, None, Some("english"), None, None, None, &bad)
        .unwrap_err();
    assert!(matches!(error, LayaError::InvalidHooksTimeout(_)));
    assert!(matches!(
        predict(&router, "english", &with_hooks(bad.clone())).unwrap_err(),
        LayaError::InvalidHooksTimeout(_)
    ));
    assert!(matches!(
        router
            .predict_batch(
                &requests(&["english"]),
                &BatchOptions::new().hooks(bad.clone())
            )
            .unwrap_err(),
        LayaError::InvalidHooksTimeout(_)
    ));
    // No requests: nothing to route, so the timeout is never looked at.
    assert!(router.route_batch_with_hooks(&[], &bad).unwrap().is_empty());
    assert!(
        router
            .predict_batch(&[], &BatchOptions::new().hooks(bad))
            .unwrap()
            .is_empty()
    );
    assert!(
        seen.lock().unwrap().is_empty(),
        "no hook ran for a refused call"
    );
    assert_eq!(0, agents.calls.load(Ordering::SeqCst));
}

// ---- on_route ---------------------------------------------------------------------------------------------

#[test]
fn on_route_is_dispatched_only_to_hooks_that_handle_it() {
    let _one = serial();
    let (router, _) = router();
    let seen = log();
    let decide = |hooks: CallHooks| {
        router
            .route_with_hooks(
                &json!("hello"),
                None,
                Some("english"),
                None,
                None,
                None,
                &hooks,
            )
            .unwrap()
    };
    // The closure adapters and a hook without the event never see it.
    router.add_hook(
        rec("NoRoute", &seen)
            .only(&[HookEvent::PredictStart, HookEvent::PredictEnd])
            .build(),
    );
    decide(CallHooks::new().on_predict_start(|_| Ok(())));
    assert!(seen.lock().unwrap().is_empty());
    router.add_hook(rec("Route", &seen).only(&[HookEvent::Route]).build());
    decide(CallHooks::new());
    assert_eq!(vec!["Route.route"], labels(&seen));
    let one = seen.lock().unwrap()[0].clone();
    assert_eq!(
        (1, None, Some("english")),
        (one.n_states, one.model, one.decision)
    );
}

#[test]
fn a_replaced_decision_is_returned_and_used() {
    let _one = serial();
    let (router, agents) = router();
    router.add_hook(
        rec("Pin", &log())
            .only(&[HookEvent::Route])
            .rewriting(|_, ctx| {
                let mut decision = ctx.decision.clone().expect("a decision");
                decision.model = LayaCheckpoint::TypedDecisions;
                decision.reason = "pinned".to_string();
                ctx.decision = Some(decision);
            })
            .build(),
    );
    let decision = route(&router, "english").unwrap();
    assert_eq!(
        (LayaCheckpoint::TypedDecisions, "pinned"),
        (decision.model, decision.reason.as_str())
    );
    let result = predict(&router, "english", &PredictOptions::new()).unwrap();
    assert_eq!("typed-decisions", result.model());
    assert_eq!(
        Some(LayaCheckpoint::TypedDecisions),
        result.routing().map(|r| r.model)
    );
    assert_eq!(
        vec![LayaCheckpoint::TypedDecisions],
        *agents.builds.lock().unwrap()
    );
}

#[test]
fn an_on_route_hook_that_removes_the_decision_fails_the_call() {
    let _one = serial();
    let (router, _) = router();
    router.add_hook(
        rec("Drop", &log())
            .only(&[HookEvent::Route])
            .rewriting(|_, ctx| ctx.decision = None)
            .build(),
    );
    let error = route(&router, "english").unwrap_err();
    assert!(matches!(error, LayaError::HookFailed(_)), "{error:?}");
    assert!(
        error.to_string().contains("left ctx.decision unset"),
        "{error}"
    );
    let error = router.route_batch(&requests(&["english"])).unwrap_err();
    assert!(matches!(error, LayaError::HookFailed(_)));
}

#[test]
fn on_route_failures_follow_hooks_raise() {
    let _one = serial();
    let seen = log();
    let bad = || {
        rec("Bad", &seen)
            .only(&[HookEvent::Route])
            .failing(HookEvent::Route, "route boom")
            .build()
    };
    let (router, _) = router();
    router.add_hook(bad());
    assert_eq!(
        "route boom",
        route(&router, "english").unwrap_err().to_string()
    );
    let hooks = CallHooks::new().hooks_raise(false);
    let decision = router
        .route_with_hooks(
            &json!("hello"),
            None,
            Some("english"),
            None,
            None,
            None,
            &hooks,
        )
        .unwrap();
    assert_eq!(LayaCheckpoint::English, decision.model);
    let (warning, _) = router_with(warn_only(), 2);
    warning.add_hook(bad());
    assert!(route(&warning, "english").is_ok());
}

#[test]
fn route_batch_has_one_context_per_request_and_stops_at_a_failure() {
    let _one = serial();
    let (router, _) = router();
    let seen = log();
    router.add_hook(rec("R", &seen).only(&[HookEvent::Route]).build());
    let batch = requests(&["english", "multilingual", "english"]);
    assert_eq!(3, router.route_batch(&batch).unwrap().len());
    let all = seen.lock().unwrap().clone();
    assert_eq!(3, all.len());
    let mut runs: Vec<_> = all.iter().map(|s| s.run_id.clone()).collect();
    runs.sort();
    runs.dedup();
    assert_eq!(3, runs.len(), "each request has its own context");
    assert_eq!(
        vec![Some("english"), Some("multilingual"), Some("english")],
        all.iter().map(|s| s.decision).collect::<Vec<_>>()
    );
    // A null state fails after the earlier requests already ran their hooks.
    seen.lock().unwrap().clear();
    let mut batch = requests(&["english", "english"]);
    batch[1].state = Value::Null;
    let error = router.route_batch(&batch).unwrap_err();
    assert_eq!(
        "request 1 'state' must not be None; pass a string, dict, or list",
        error.to_string()
    );
    assert_eq!(1, seen.lock().unwrap().len());
}

// ---- predict --------------------------------------------------------------------------------------------

#[test]
fn predict_runs_route_load_start_end_and_the_route_context_is_its_own_run() {
    let _one = serial();
    let (router, _) = router();
    let seen = log();
    router.add_hook(rec("W", &seen).build());
    predict(&router, "english", &PredictOptions::new()).unwrap();
    assert_eq!(vec!["W.route", "W.load", "W.start", "W.end"], labels(&seen));
    let all = seen.lock().unwrap().clone();
    assert_ne!(
        all[0].run_id, all[2].run_id,
        "on_route is not the prediction's run"
    );
    assert_eq!(all[2].run_id, all[3].run_id);
    assert_eq!(
        (0, Some("english".to_string())),
        (all[1].n_states, all[1].model.clone())
    );
    assert_eq!(
        (Some("english"), Some("english".to_string())),
        (all[2].decision, all[2].model.clone())
    );
    // Resident now: no second load.
    seen.lock().unwrap().clear();
    predict(&router, "english", &PredictOptions::new()).unwrap();
    assert_eq!(vec!["W.route", "W.start", "W.end"], labels(&seen));
}

#[test]
fn routing_and_loading_failures_fire_on_error_and_on_predict_end() {
    let _one = serial();
    let (router, agents) = router();
    let seen = log();
    router.add_hook(
        rec("W", &seen)
            .only(&[
                HookEvent::PredictStart,
                HookEvent::Error,
                HookEvent::PredictEnd,
            ])
            .build(),
    );
    let error = predict(&router, "bogus", &PredictOptions::new()).unwrap_err();
    assert_eq!(vec!["W.error", "W.end"], labels(&seen));
    assert_eq!(Some(error.to_string()), seen.lock().unwrap()[0].error);
    seen.lock().unwrap().clear();
    *agents.fail_build.lock().unwrap() = Some(LayaCheckpoint::English);
    let error = predict(&router, "english", &PredictOptions::new()).unwrap_err();
    assert_eq!("build boom", error.to_string());
    assert_eq!(vec!["W.error", "W.end"], labels(&seen));
    assert!(
        seen.lock().unwrap()[0].decision.is_some(),
        "the decision was made before the load failed"
    );
}

#[test]
fn an_agent_failure_gets_the_hook_failures_chained_on_it() {
    let _one = serial();
    let (router, agents) = router();
    *agents.fail.lock().unwrap() = true;
    router.add_hook(
        rec("Bad", &log())
            .only(&[HookEvent::Error, HookEvent::PredictEnd])
            .failing(HookEvent::Error, "error boom")
            .failing(HookEvent::PredictEnd, "end boom")
            .build(),
    );
    let error = predict(&router, "english", &PredictOptions::new()).unwrap_err();
    assert_eq!("agent boom", error.original().to_string());
    assert_eq!(
        Some("end boom".to_string()),
        error.hook_error().map(ToString::to_string)
    );
}

#[test]
fn a_start_hook_that_answers_skips_the_agent_and_the_result_keeps_its_routing() {
    let _one = serial();
    let (router, agents) = router();
    router.add_hook(
        rec("Cache", &log())
            .only(&[HookEvent::PredictStart])
            .rewriting(|_, ctx| cache(ctx, 7))
            .build(),
    );
    let result = predict(&router, "english", &PredictOptions::new()).unwrap();
    assert_eq!("cached", result.model());
    assert_eq!(
        Some(LayaCheckpoint::English),
        result.routing().map(|r| r.model)
    );
    assert_eq!(0, agents.calls.load(Ordering::SeqCst));
}

#[test]
fn a_cached_answer_followed_by_a_start_failure_still_closes_the_call() {
    // #1558: the end hook sees the cached usage, and the failure the hook raised is what the caller gets.
    let _one = serial();
    let (router, _) = router();
    let seen = log();
    let usage = Arc::new(Mutex::new(None));
    let probe = usage.clone();
    router.add_hook(
        rec("Cache", &seen)
            .only(&[HookEvent::PredictStart])
            .rewriting(|_, ctx| cache(ctx, 7))
            .failing(HookEvent::PredictStart, "start boom")
            .build(),
    );
    router.add_hook(
        rec("End", &seen)
            .only(&[HookEvent::Error, HookEvent::PredictEnd])
            .rewriting(move |event, ctx| {
                if event == HookEvent::PredictEnd {
                    *probe.lock().unwrap() = ctx.usage;
                }
            })
            .build(),
    );
    let error = predict(&router, "english", &PredictOptions::new()).unwrap_err();
    assert_eq!("start boom", error.to_string());
    assert_eq!(vec!["Cache.start", "End.error", "End.end"], labels(&seen));
    assert_eq!(7, usage.lock().unwrap().expect("usage").input_tokens);
}

#[test]
fn per_call_hooks_run_after_the_routers_and_never_see_lifecycle_events() {
    let _one = serial();
    let (router, _) = router();
    let seen = log();
    add_default_hook(rec("D", &seen).build());
    router.add_hook(rec("I", &seen).build());
    let hooks = CallHooks::new().hook(rec("C", &seen).build());
    predict(&router, "english", &with_hooks(hooks)).unwrap();
    assert_eq!(
        vec![
            "D.route", "I.route", "C.route", "D.load", "I.load", "D.start", "I.start", "C.start",
            "D.end", "I.end", "C.end"
        ],
        labels(&seen)
    );
}

// ---- the defaults and the nested call -------------------------------------------------------------------

#[test]
fn the_defaults_run_once_and_are_suppressed_for_the_nested_call_on_every_path() {
    let _one = serial();
    let (router, agents) = router();
    let seen = log();
    add_default_hook(rec("D", &seen).only(&[HookEvent::PredictStart]).build());
    predict(&router, "english", &PredictOptions::new()).unwrap();
    router
        .predict_batch(&requests(&["english", "english"]), &BatchOptions::new())
        .unwrap();
    long(&router).unwrap();
    assert_eq!(1 + 2 + 1, seen.lock().unwrap().len(), "once per request");
    assert_eq!(
        vec![0, 0, 0],
        *agents.defaults_seen.lock().unwrap(),
        "the checkpoint composed no default"
    );
    // The suppression ends with the call.
    assert_eq!(1, compose_hooks(&[], &CallHooks::new()).len());
}

#[test]
fn the_suppression_is_restored_when_the_nested_call_fails() {
    let _one = serial();
    let (router, agents) = router();
    add_default_hook(rec("D", &log()).build());
    *agents.fail.lock().unwrap() = true;
    assert!(predict(&router, "english", &PredictOptions::new()).is_err());
    assert_eq!(1, compose_hooks(&[], &CallHooks::new()).len());
}

// ---- predict_long ---------------------------------------------------------------------------------------

#[test]
fn predict_long_hooks_see_one_state_and_an_answering_start_hook_wins() {
    let _one = serial();
    let (router, agents) = router();
    let seen = log();
    router.add_hook(
        rec("W", &seen)
            .only(&[HookEvent::PredictStart, HookEvent::PredictEnd])
            .build(),
    );
    long(&router).unwrap();
    assert_eq!(2, seen.lock().unwrap().len());
    assert!(seen.lock().unwrap().iter().all(|s| s.n_states == 1));
    assert_eq!(1, agents.calls.load(Ordering::SeqCst));
    let (router, agents) = self::router();
    router.add_hook(
        rec("Cache", &log())
            .only(&[HookEvent::PredictStart])
            .rewriting(|_, ctx| cache(ctx, 1))
            .build(),
    );
    assert_eq!("cached", long(&router).unwrap().model());
    assert_eq!(
        0,
        agents.calls.load(Ordering::SeqCst),
        "no scan after an answer"
    );
}

#[test]
fn the_scan_is_not_bounded_by_the_routers_hook_timeout() {
    let _one = serial();
    let (router, _) = router_with(timeout(0.5), 2);
    router.add_hook(rec("W", &log()).only(&[HookEvent::PredictStart]).build());
    assert!(long(&router).is_ok());
}

// ---- predict_batch --------------------------------------------------------------------------------------

#[test]
fn a_batch_starts_every_request_of_a_group_then_ends_them_in_reverse() {
    let _one = serial();
    let (router, _) = router();
    let seen = log();
    router.add_hook(
        rec("W", &seen)
            .only(&[HookEvent::PredictStart, HookEvent::PredictEnd])
            .build(),
    );
    let results = router
        .predict_batch(
            &requests(&["english", "multilingual", "english"]),
            &BatchOptions::new(),
        )
        .unwrap();
    assert_eq!(
        vec!["english", "multilingual", "english"],
        results.iter().map(LayaResult::model).collect::<Vec<_>>()
    );
    let order: Vec<_> = seen
        .lock()
        .unwrap()
        .iter()
        .map(|s| (s.label.clone(), s.run_id.clone()))
        .collect();
    let run = |i: usize| order[i].1.clone();
    assert_eq!(
        vec!["W.start", "W.start", "W.end", "W.end", "W.start", "W.end"],
        order.iter().map(|(l, _)| l.as_str()).collect::<Vec<_>>()
    );
    assert_eq!(
        (run(0), run(1)),
        (run(3), run(2)),
        "the last started ends first"
    );
}

#[test]
fn a_group_failure_gives_every_request_on_error_and_the_last_hook_failure_rides_on_it() {
    let _one = serial();
    let (router, agents) = router();
    *agents.fail.lock().unwrap() = true;
    let seen = log();
    router.add_hook(
        rec("W", &seen)
            .only(&[
                HookEvent::PredictStart,
                HookEvent::Error,
                HookEvent::PredictEnd,
            ])
            .build(),
    );
    router.add_hook(
        rec("Bad", &log())
            .only(&[HookEvent::PredictEnd])
            .failing(HookEvent::PredictEnd, "end boom")
            .build(),
    );
    let error = router
        .predict_batch(&requests(&["english", "english"]), &BatchOptions::new())
        .unwrap_err();
    assert_eq!("agent boom", error.original().to_string());
    assert_eq!(
        Some("end boom".to_string()),
        error.hook_error().map(ToString::to_string)
    );
    assert_eq!(
        vec!["W.start", "W.start", "W.error", "W.end", "W.error", "W.end"],
        labels(&seen)
    );
}

#[test]
fn every_end_runs_before_the_first_end_failure_is_raised() {
    let _one = serial();
    let (router, _) = router();
    let seen = log();
    router.add_hook(
        rec("Bad", &seen)
            .only(&[HookEvent::PredictEnd])
            .failing(HookEvent::PredictEnd, "end boom")
            .build(),
    );
    let error = router
        .predict_batch(&requests(&["english", "english"]), &BatchOptions::new())
        .unwrap_err();
    assert_eq!("end boom", error.to_string());
    assert_eq!(
        2,
        labels(&seen).len(),
        "both requests ended before the raise"
    );
    let (warning, _) = router_with(warn_only(), 2);
    warning.add_hook(
        rec("Bad", &log())
            .only(&[HookEvent::PredictEnd])
            .failing(HookEvent::PredictEnd, "end boom")
            .build(),
    );
    assert_eq!(
        2,
        warning
            .predict_batch(&requests(&["english", "english"]), &BatchOptions::new())
            .unwrap()
            .len()
    );
}

#[test]
fn a_load_failure_between_groups_is_outside_the_try() {
    let _one = serial();
    let (router, agents) = router();
    let seen = log();
    router.add_hook(
        rec("W", &seen)
            .only(&[
                HookEvent::PredictStart,
                HookEvent::Error,
                HookEvent::PredictEnd,
            ])
            .build(),
    );
    *agents.fail_build.lock().unwrap() = Some(LayaCheckpoint::Multilingual);
    let error = router
        .predict_batch(
            &requests(&["english", "multilingual"]),
            &BatchOptions::new(),
        )
        .unwrap_err();
    assert_eq!("build boom", error.to_string());
    assert_eq!(
        vec!["W.start", "W.end"],
        labels(&seen),
        "the first group ran its hooks; the second never started, so no error event"
    );
}

#[test]
fn a_batch_start_hook_that_sets_a_budget_splits_its_request_off() {
    let _one = serial();
    let (router, agents) = router();
    let calls = Arc::new(AtomicUsize::new(0));
    let counter = calls.clone();
    router.add_hook(
        rec("Budget", &log())
            .only(&[HookEvent::PredictStart])
            .rewriting(move |_, ctx| {
                if counter.fetch_add(1, Ordering::SeqCst) == 0 {
                    ctx.max_len = Some(60);
                }
            })
            .build(),
    );
    // The fake takes no budget (a predictor must accept one to be handed it), so this only checks that
    // the hook's rewrite splits the group: two passes for one distinct budget each.
    let batch = requests(&["english", "english", "english"]);
    let _ = router.predict_batch(&batch, &BatchOptions::new());
    assert_eq!(2, agents.calls.load(Ordering::SeqCst));
}

// ---- lifecycle ------------------------------------------------------------------------------------------

#[test]
fn load_fires_on_load_once_and_a_resident_checkpoint_fires_nothing() {
    let _one = serial();
    let (router, _) = router();
    let seen = log();
    router.add_hook(
        rec("L", &seen)
            .only(&[HookEvent::Load, HookEvent::Evict])
            .build(),
    );
    router.load("english").unwrap();
    router.load("EN").unwrap();
    assert_eq!(vec!["L.load"], labels(&seen));
    let one = seen.lock().unwrap()[0].clone();
    assert_eq!(
        (0, Some("english".to_string()), None),
        (one.n_states, one.model, one.decision)
    );
}

#[test]
fn a_load_over_the_limit_evicts_the_least_recently_used_first() {
    let _one = serial();
    let (router, _) = router_with(HookSettings::default(), 1);
    let seen = log();
    router.add_hook(
        rec("L", &seen)
            .only(&[HookEvent::Load, HookEvent::Evict])
            .build(),
    );
    router.load("english").unwrap();
    router.load("multilingual").unwrap();
    assert_eq!(vec!["L.load", "L.evict", "L.load"], labels(&seen));
    assert_eq!(vec!["english", "english", "multilingual"], models(&seen));
}

#[test]
fn preload_fires_on_load_for_each_checkpoint_it_builds() {
    let _one = serial();
    let (router, _) = router();
    let seen = log();
    router.add_hook(
        rec("L", &seen)
            .only(&[HookEvent::Load, HookEvent::Evict])
            .build(),
    );
    let attached = Arc::new(Fake {
        name: "english",
        agents: Arc::default(),
    });
    router.attach("english", attached).unwrap();
    router.preload(None).unwrap();
    // The attached checkpoint is resident already; the others are built, in preload's order.
    assert_eq!(vec!["multilingual", "typed-decisions"], models(&seen));
    assert!(
        labels(&seen).iter().all(|l| l == "L.load"),
        "preload raises the limit, so nothing is evicted"
    );
}

#[test]
fn unload_fires_on_evict_for_what_it_freed_and_nothing_for_what_was_not_loaded() {
    let _one = serial();
    let (router, _) = router();
    let seen = log();
    router.add_hook(rec("L", &seen).only(&[HookEvent::Evict]).build());
    router.unload(Some("english")).unwrap();
    router.unload(None).unwrap();
    assert!(seen.lock().unwrap().is_empty());
    router.load("english").unwrap();
    router.load("multilingual").unwrap();
    router.load("english").unwrap();
    router.unload(None).unwrap();
    assert_eq!(
        vec!["multilingual", "english"],
        models(&seen),
        "least recently used first"
    );
    assert!(router.loaded().is_empty());
    assert!(router.unload(Some("bogus")).is_err());
}

#[test]
fn lifecycle_events_reach_the_defaults_and_installed_hooks_only() {
    let _one = serial();
    let (router, _) = router();
    let seen = log();
    add_default_hook(
        rec("D", &seen)
            .only(&[HookEvent::Load, HookEvent::Evict])
            .build(),
    );
    router.add_hook(
        rec("I", &seen)
            .only(&[HookEvent::Load, HookEvent::Evict])
            .build(),
    );
    router.load("english").unwrap();
    router.unload(None).unwrap();
    assert_eq!(
        vec!["D.load", "I.load", "D.evict", "I.evict"],
        labels(&seen)
    );
}

#[test]
fn a_failing_lifecycle_hook_follows_hooks_raise_and_the_checkpoint_stays_loaded() {
    let _one = serial();
    let bad = |seen: &Log| {
        rec("Bad", seen)
            .only(&[HookEvent::Load, HookEvent::Evict])
            .failing(HookEvent::Load, "load boom")
            .failing(HookEvent::Evict, "evict boom")
            .build()
    };
    let (router, _) = router();
    router.add_hook(bad(&log()));
    assert_eq!(
        "load boom",
        router.load("english").err().unwrap().to_string()
    );
    assert_eq!(
        vec![LayaCheckpoint::English],
        router.loaded(),
        "built before its hook failed"
    );
    assert_eq!("evict boom", router.unload(None).unwrap_err().to_string());
    assert!(router.loaded().is_empty());
    let (warning, _) = router_with(warn_only(), 2);
    warning.add_hook(bad(&log()));
    assert!(warning.load("english").is_ok());
    assert!(warning.unload(None).is_ok());
}

#[test]
fn a_failed_build_fires_no_lifecycle_event() {
    let _one = serial();
    let (router, agents) = router();
    *agents.fail_build.lock().unwrap() = Some(LayaCheckpoint::English);
    let seen = log();
    router.add_hook(rec("L", &seen).build());
    assert!(router.load("english").is_err());
    assert!(seen.lock().unwrap().is_empty());
    assert!(router.loaded().is_empty());
}

#[test]
fn a_lifecycle_hook_may_call_the_router() {
    let _one = serial();
    let (router, _) = router();
    let router = Arc::new(router);
    let inner = router.clone();
    let reached = Arc::new(AtomicUsize::new(0));
    let counter = reached.clone();
    router.add_hook(
        rec("Reenter", &log())
            .only(&[HookEvent::Load])
            .rewriting(move |_, _| {
                // Fired after the router's lock was released, so this does not deadlock.
                let _ = inner.loaded();
                counter.fetch_add(1, Ordering::SeqCst);
            })
            .build(),
    );
    router.load("english").unwrap();
    assert_eq!(1, reached.load(Ordering::SeqCst));
}

// ---- timeouts on the router's policy --------------------------------------------------------------------

#[test]
fn the_routers_timeout_bounds_its_hooks_with_pythons_text() {
    let _one = serial();
    let (router, _) = router_with(timeout(0.5), 2);
    router.add_hook(
        rec("Slow", &log())
            .only(&[HookEvent::Route])
            .sleeping(HookEvent::Route, 1.5)
            .build(),
    );
    let error = route(&router, "english").unwrap_err();
    assert!(matches!(error, LayaError::HookTimeout(_)));
    assert_eq!("laya: hook Slow.on_route exceeded 0.5s", error.to_string());
}

#[test]
fn a_per_call_timeout_overrides_the_routers() {
    let _one = serial();
    let (router, _) = router_with(timeout(0.5), 2);
    router.add_hook(
        rec("Nap", &log())
            .only(&[HookEvent::Route])
            .sleeping(HookEvent::Route, 1.5)
            .build(),
    );
    let roomy = CallHooks::new().hooks_timeout(5.0);
    assert!(
        router
            .route_with_hooks(
                &json!("hello"),
                None,
                Some("english"),
                None,
                None,
                None,
                &roomy
            )
            .is_ok()
    );
    assert!(route(&router, "english").is_err());
}

#[test]
fn start_hook_closures_are_per_call_start_events_only() {
    let _one = serial();
    let (router, _) = router();
    let fired = Arc::new(AtomicUsize::new(0));
    let counter = fired.clone();
    let hooks = CallHooks::new().hook(start_hook(move |_| {
        counter.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }));
    predict(&router, "english", &with_hooks(hooks)).unwrap();
    assert_eq!(1, fired.load(Ordering::SeqCst));
}

#[test]
fn explain_and_hooks_reach_one_route_and_one_route_batch_together() {
    // Python's `route(..., hooks=..., explain=True)` and `route_batch(..., explain=True)`: the hook
    // sees the decision with its diagnostic, and the installed hooks run for `route_with_options`.
    let _one = serial();
    let (router, _) = router();
    let seen = log();
    let explained = Arc::new(Mutex::new(Vec::new()));
    let saw = explained.clone();
    router.add_hook(
        rec("Route", &seen)
            .only(&[HookEvent::Route])
            .rewriting(move |_, ctx| {
                let diagnostic = ctx
                    .decision
                    .as_ref()
                    .and_then(|d| d.detection.as_ref())
                    .is_some_and(|d| d.diagnostic.is_some());
                saw.lock().unwrap().push(diagnostic);
            })
            .build(),
    );
    let call = CallHooks::new().hook(rec("Call", &seen).only(&[HookEvent::Route]).build());
    let explain = RouteOptions::new().explain(true);
    let decision = router
        .route_with_options_and_hooks(
            &json!("hello"),
            None,
            None,
            None,
            None,
            None,
            &explain,
            &call,
        )
        .unwrap();
    assert!(decision.detection.unwrap().diagnostic.is_some());
    let decision = router
        .route_with_options(&json!("hello"), None, None, None, None, None, &explain)
        .unwrap();
    assert!(decision.detection.unwrap().diagnostic.is_some());
    let batch = [
        BatchRequest::new(json!("hello"), q()),
        BatchRequest::new(json!("good morning"), q()),
    ];
    let decisions = router
        .route_batch_with_options_and_hooks(&batch, &explain, &call)
        .unwrap();
    assert!(
        decisions
            .iter()
            .all(|d| d.detection.as_ref().unwrap().diagnostic.is_some())
    );
    let plain = router
        .route_with_hooks(&json!("hello"), None, None, None, None, None, &call)
        .unwrap();
    assert!(plain.detection.unwrap().diagnostic.is_none());
    assert_eq!(
        vec![true, true, true, true, false],
        *explained.lock().unwrap()
    );
    assert_eq!(
        vec![
            "Route.route",
            "Call.route",
            "Route.route",
            "Route.route",
            "Call.route",
            "Route.route",
            "Call.route",
            "Route.route",
            "Call.route",
        ],
        labels(&seen)
    );
}

#[test]
fn the_sort_report_counts_only_the_groups_that_reached_a_checkpoint() {
    // router.py predict_batch: a request a start hook answers from a cache joins no question
    // group, so the report counts the three that ran (one group of three, which reorders under
    // batch_size 2) and not the cached one.
    let _one = serial();
    let (router, _) = router();
    router.add_hook(
        rec("Cache", &log())
            .only(&[HookEvent::PredictStart])
            .rewriting(|_, ctx| {
                if ctx.states[0] == json!("cached") {
                    cache(ctx, 1);
                }
            })
            .build(),
    );
    let mut batch = requests(&["english", "english", "english"]);
    batch.push(BatchRequest::new(json!("cached"), q()).model("english"));
    let options = BatchOptions::new().batch_size(2).sort_by_length(true);
    let mut sink = BatchDiagnostics::default();
    let results = router
        .predict_batch_with_diagnostics(&batch, &options, &mut sink)
        .unwrap();
    assert_eq!("cached", results[3].model());
    let report = sink.sort_by_length.expect("a report");
    assert_eq!(
        (1, 1, Some(3), Some(3)),
        (
            report.groups,
            report.reordered,
            report.smallest,
            report.largest
        )
    );
}
