//! `LayaRouter::route_with_options`, `route_bytes_with_options` and `route_batch_with_options`
//! with `RouteOptions { explain }`, against every runnable entry of the routing golden's
//! `route_explain_probe.json` and `route_batch_explain_probe.json`, recorded from Python's
//! `Router.route(..., explain=True)` and `route_batch(..., explain=True)`. Model-free: routing
//! builds no checkpoint.
//!
//! The goldens are committed, so a missing file fails the test: it never skips.

mod common;

use common::explain_golden::{assert_analysis, assert_diagnostic, assert_skips_are_the_map_cases};
use common::golden_data;
use common::routing_golden;
use laya::RouteDecision;
use laya::laya_options::LayaCheckpoint;
use laya::laya_router::{BatchRequest, LangGuess, LayaRouter, LayaRouterOptions, RouteOptions};
use laya::questions::QuestionSet;
use serde_json::Value;

const RECORDED_ROUTE_CASES: usize = 26;
const RECORDED_BATCH_CASES: usize = 5;

/// Cases left out on purpose: the state is a dict with an int key, written in the probe as
/// `{"$map": [[key, value], ...]}`, and a `serde_json::Value` object only has string keys, so
/// Rust cannot build it. Every other case runs, and the test below pins this list to exactly the
/// probe's `$map` cases.
const UNREPRESENTABLE_STATES: &[&str] = &["int_key_path"];

fn explain() -> RouteOptions {
    RouteOptions::new().explain(true)
}

fn route_probe() -> Vec<Value> {
    routing_golden::load_array("route_explain_probe.json")
        .expect("tests/golden/routing/route_explain_probe.json is committed and must be readable")
}

fn batch_probe() -> Vec<Value> {
    routing_golden::load_array("route_batch_explain_probe.json").expect(
        "tests/golden/routing/route_batch_explain_probe.json is committed and must be readable",
    )
}

fn runnable(cases: &[Value]) -> Vec<&Value> {
    cases
        .iter()
        .filter(|case| !UNREPRESENTABLE_STATES.contains(&case["label"].as_str().unwrap()))
        .collect()
}

fn router_from_kwargs(kwargs: &Value) -> LayaRouter {
    let mut options = LayaRouterOptions::default();
    if let Some(default) = kwargs.get("default").and_then(Value::as_str) {
        options.default = LayaRouter::normalise_name(default).unwrap();
    }
    if let Some(auto) = kwargs.get("auto_task_detection").and_then(Value::as_bool) {
        options.auto_task_detection = auto;
    }
    // Routing alone never builds a checkpoint, so the real factory is never called.
    let router = LayaRouter::new(options).expect("router construction never fails");
    match kwargs.get("lang_guess").and_then(Value::as_str) {
        Some(code) => router.with_lang_guess(code),
        None => router,
    }
}

/// What one `route_kwargs` entry passes.
struct Args {
    state: Value,
    questions: Option<QuestionSet>,
    model: Option<String>,
    task: Option<String>,
    lang: Option<String>,
    guess: Option<LangGuess>,
}

fn args_of(case: &Value) -> Args {
    let kwargs = &case["route_kwargs"];
    let text = |key: &str| kwargs.get(key).and_then(Value::as_str).map(String::from);
    Args {
        state: kwargs["state"].clone(),
        questions: kwargs
            .get("questions")
            .filter(|q| !q.is_null())
            .map(|q| golden_data::build_questions(q).unwrap()),
        model: text("model"),
        task: text("task"),
        lang: text("lang"),
        guess: text("lang_guess").map(LangGuess::from),
    }
}

impl Args {
    fn route(&self, router: &LayaRouter, options: &RouteOptions) -> RouteDecision {
        router
            .route_with_options(
                &self.state,
                self.questions.as_ref(),
                self.model.as_deref(),
                self.task.as_deref(),
                self.lang.as_deref(),
                self.guess.as_ref(),
                options,
            )
            .expect("the route succeeds")
    }
}

fn assert_decision(label: &str, want: &Value, got: &RouteDecision, explained: bool) {
    assert_eq!(
        want["model"].as_str(),
        Some(got.model.subdir()),
        "{label}: model"
    );
    assert_eq!(
        want["reason"].as_str(),
        Some(got.reason.as_str()),
        "{label}: reason"
    );
    assert_eq!(
        want["workflow"].as_str(),
        got.workflow.as_deref(),
        "{label}: workflow"
    );

    let want_detection = &want["detection"];
    if want_detection.is_null() {
        assert!(got.detection.is_none(), "{label}: detection should be None");
        return;
    }
    let detection = got
        .detection
        .as_ref()
        .unwrap_or_else(|| panic!("{label}: detection is missing"));
    assert_analysis(label, want_detection, detection);
    if explained {
        assert_diagnostic(
            label,
            &want_detection["diagnostic"],
            detection.diagnostic.as_ref(),
        );
    } else {
        assert!(
            detection.diagnostic.is_none(),
            "{label}: unexpected diagnostic"
        );
    }
}

// ---------------------------------------------------------------- route

#[test]
fn route_probe_has_every_recorded_case_and_the_left_out_one_is_exactly_the_map_case() {
    let cases = route_probe();
    assert_eq!(RECORDED_ROUTE_CASES, cases.len());
    assert_skips_are_the_map_cases(
        "route_explain_probe.json",
        &cases,
        |case| &case["route_kwargs"]["state"],
        UNREPRESENTABLE_STATES,
    );
    assert_eq!(
        RECORDED_ROUTE_CASES - UNREPRESENTABLE_STATES.len(),
        runnable(&cases).len()
    );
}

#[test]
fn explained_route_matches_python_for_every_runnable_case() {
    let cases = route_probe();
    for case in runnable(&cases) {
        let label = case["label"].as_str().unwrap();
        let router = router_from_kwargs(&case["router_kwargs"]);

        let decision = args_of(case).route(&router, &explain());

        assert_decision(label, &case["decision"], &decision, true);
    }
}

#[test]
fn route_with_explain_off_is_the_old_route_with_no_diagnostic() {
    let cases = route_probe();
    for case in runnable(&cases) {
        let label = case["label"].as_str().unwrap();
        let router = router_from_kwargs(&case["router_kwargs"]);
        let a = args_of(case);
        let want = &case["decision"];

        let off = a.route(&router, &RouteOptions::default());
        let explicit_off = a.route(&router, &RouteOptions::new().explain(false));
        let old = router
            .route_with_lang_guess(
                &a.state,
                a.questions.as_ref(),
                a.model.as_deref(),
                a.task.as_deref(),
                a.lang.as_deref(),
                a.guess.as_ref(),
            )
            .unwrap();

        for got in [&off, &explicit_off, &old] {
            assert_decision(label, want, got, false);
        }
        if a.guess.is_none() {
            let plain = router
                .route(
                    &a.state,
                    a.questions.as_ref(),
                    a.model.as_deref(),
                    a.task.as_deref(),
                    a.lang.as_deref(),
                )
                .unwrap();
            assert_decision(label, want, &plain, false);
        }
        // Explaining changes only the diagnostic.
        let mut explained = a.route(&router, &explain());
        if let Some(detection) = explained.detection.as_mut() {
            detection.diagnostic = None;
        }
        assert_eq!(off.detection, explained.detection, "{label}");
        assert_eq!(
            (off.model, &off.reason),
            (explained.model, &explained.reason)
        );
    }
}

#[test]
fn route_bytes_with_options_explains_a_text_state() {
    let cases = route_probe();
    let mut checked = 0;
    for case in runnable(&cases) {
        let label = case["label"].as_str().unwrap();
        let a = args_of(case);
        let Some(text) = a.state.as_str() else {
            continue;
        };
        let router = router_from_kwargs(&case["router_kwargs"]);
        let route = |options: &RouteOptions| {
            router
                .route_bytes_with_options(
                    text.as_bytes(),
                    a.questions.as_ref(),
                    a.model.as_deref(),
                    a.task.as_deref(),
                    a.lang.as_deref(),
                    a.guess.as_ref(),
                    options,
                )
                .unwrap()
        };

        assert_decision(label, &case["decision"], &route(&explain()), true);
        assert_decision(
            label,
            &case["decision"],
            &route(&RouteOptions::default()),
            false,
        );
        let old = router
            .route_bytes(
                text.as_bytes(),
                a.questions.as_ref(),
                a.model.as_deref(),
                a.task.as_deref(),
                a.lang.as_deref(),
                a.guess.as_ref(),
            )
            .unwrap();
        assert_decision(label, &case["decision"], &old, false);
        checked += 1;
    }
    assert!(checked > 0, "no text-state case ran");
}

/// A route that does not detect (an explicit model, task or language, a hint that answers, a
/// workflow match) has no `detection` to explain, and never reads the state: a null one is fine.
#[test]
fn routes_without_detection_have_none_and_never_read_the_state() {
    let cases = route_probe();
    let mut checked = Vec::new();
    for case in runnable(&cases) {
        if !case["decision"]["detection"].is_null() {
            continue;
        }
        let label = case["label"].as_str().unwrap();
        let router = router_from_kwargs(&case["router_kwargs"]);
        let mut a = args_of(case);
        a.state = Value::Null;

        let decision = a.route(&router, &explain());

        assert_decision(label, &case["decision"], &decision, true);
        checked.push(label);
    }
    for label in [
        "explicit_model",
        "explicit_task",
        "explicit_lang_en",
        "per_call_lang_guess_ro",
        "installed_lang_guess",
        "workflow_auto_on",
        "model_beats_workflow",
    ] {
        assert!(checked.contains(&label), "{label} was not covered");
    }
}

#[test]
fn explain_is_per_call_and_leaves_the_router_unchanged() {
    let cases = route_probe();
    let case = cases.iter().find(|c| c["label"] == "english_text").unwrap();
    let router = router_from_kwargs(&case["router_kwargs"]);
    let a = args_of(case);

    assert!(
        a.route(&router, &explain())
            .detection
            .unwrap()
            .diagnostic
            .is_some()
    );
    assert!(
        a.route(&router, &RouteOptions::default())
            .detection
            .unwrap()
            .diagnostic
            .is_none()
    );
    assert!(
        router.loaded().is_empty(),
        "routing loaded {:?}",
        router.loaded()
    );
    assert_eq!(LayaCheckpoint::English, a.route(&router, &explain()).model);
}

// ---------------------------------------------------------------- route_batch

fn requests_of(case: &Value) -> Vec<BatchRequest> {
    case["requests"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| {
            let questions = golden_data::build_questions(&r["questions"]).unwrap();
            let mut request = BatchRequest::new(r["state"].clone(), questions);
            if let Some(model) = r["model"].as_str() {
                request = request.model(model);
            }
            if let Some(task) = r["task"].as_str() {
                request = request.task(task);
            }
            if let Some(lang) = r["lang"].as_str() {
                request = request.lang(lang);
            }
            if let Some(guess) = r["lang_guess"].as_str() {
                request = request.lang_guess(guess);
            }
            request
        })
        .collect()
}

#[test]
fn batch_probe_has_every_recorded_case_and_none_needs_a_map() {
    let cases = batch_probe();
    assert_eq!(RECORDED_BATCH_CASES, cases.len());
    assert_skips_are_the_map_cases(
        "route_batch_explain_probe.json",
        &cases,
        |case| &case["requests"],
        &[],
    );
}

#[test]
fn explained_route_batch_matches_python_in_input_order() {
    for case in &batch_probe() {
        let label = case["label"].as_str().unwrap();
        let router = router_from_kwargs(&case["router_kwargs"]);

        let got = router
            .route_batch_with_options(&requests_of(case), &explain())
            .unwrap();

        let want = case["decisions"].as_array().unwrap();
        assert_eq!(want.len(), got.len(), "{label}: decision count");
        for (index, (want, got)) in want.iter().zip(&got).enumerate() {
            assert_decision(&format!("{label}[{index}]"), want, got, true);
        }
    }
}

#[test]
fn route_batch_with_explain_off_is_the_old_route_batch_with_no_diagnostic() {
    for case in &batch_probe() {
        let label = case["label"].as_str().unwrap();
        let router = router_from_kwargs(&case["router_kwargs"]);
        let requests = requests_of(case);
        let want = case["decisions"].as_array().unwrap();

        let results = [
            router.route_batch(&requests).unwrap(),
            router
                .route_batch_with_options(&requests, &RouteOptions::default())
                .unwrap(),
            router
                .route_batch_with_options(&requests, &RouteOptions::new().explain(false))
                .unwrap(),
        ];
        for got in &results {
            assert_eq!(want.len(), got.len(), "{label}: decision count");
            for (index, (want, got)) in want.iter().zip(got).enumerate() {
                assert_decision(&format!("{label}[{index}]"), want, got, false);
            }
        }
    }
}
