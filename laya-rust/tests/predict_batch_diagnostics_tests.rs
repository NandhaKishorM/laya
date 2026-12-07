//! `LayaRouter::predict_batch_with_diagnostics` and its `SortByLengthReport`, against every entry
//! of the routing golden's `predict_batch_diagnostics_probe.json`, recorded from Python's
//! `Router.predict_batch(..., diagnostics=sink)` over stub agents. Model-free: the stub
//! predictors answer nothing, record what they were handed, and fail when told to.
//!
//! The golden is committed, so a missing file fails the test: it never skips. No case is left out.

mod common;

use common::golden_data;
use common::routing_golden;
use laya::answers::{LayaResult, Usage};
use laya::batch_prediction::BatchOptions;
use laya::error::{LayaError, Result};
use laya::laya_router::{
    BatchDiagnostics, BatchRequest, LayaBatchPredictor, LayaPredictor, LayaRouter,
    LayaRouterOptions, SortByLengthReport,
};
use laya::questions::QuestionSet;
use serde_json::Value;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

const RECORDED_CASES: usize = 17;

/// One `predict_batch` call a stub received: state count, batch size, sort flag.
type Call = (usize, Option<usize>, bool);
type CallLog = Arc<Mutex<HashMap<String, Vec<Call>>>>;

struct Stub {
    name: &'static str,
    calls: CallLog,
    fails: bool,
}

impl LayaPredictor for Stub {
    fn predict(&self, _: Value, _: &QuestionSet) -> Result<LayaResult> {
        Err(LayaError::InvalidConfig(
            "the stub only answers batches".into(),
        ))
    }

    fn as_batch_predictor(&self) -> Option<&dyn LayaBatchPredictor> {
        Some(self)
    }
}

impl LayaBatchPredictor for Stub {
    fn predict_batch(
        &self,
        states: &[Value],
        questions: &QuestionSet,
        options: &BatchOptions,
    ) -> Result<Vec<LayaResult>> {
        self.calls
            .lock()
            .unwrap()
            .entry(self.name.to_string())
            .or_default()
            .push((states.len(), options.batch_size, options.sort_by_length));
        if self.fails {
            return Err(LayaError::InvalidConfig(format!(
                "stub agent {} failed",
                self.name
            )));
        }
        Ok(states
            .iter()
            .map(|_| {
                LayaResult::new(
                    self.name,
                    questions.ids().map(String::from).collect(),
                    HashMap::new(),
                    Usage {
                        input_tokens: 0,
                        output_tokens: 0,
                    },
                )
            })
            .collect())
    }
}

fn probe() -> Vec<Value> {
    routing_golden::load_array("predict_batch_diagnostics_probe.json").expect(
        "tests/golden/routing/predict_batch_diagnostics_probe.json is committed and must be readable",
    )
}

fn find(label: &str) -> Value {
    probe()
        .into_iter()
        .find(|case| case["label"] == label)
        .unwrap_or_else(|| {
            panic!("no predict_batch_diagnostics_probe.json entry labelled '{label}'")
        })
}

/// What the caller left in the sink before the call; any call that stores a report overwrites it.
fn sentinel() -> SortByLengthReport {
    let mut report = SortByLengthReport::default();
    report.groups = 999;
    report.reordered = 998;
    report.smallest = Some(997);
    report.largest = Some(996);
    report
}

struct Run {
    results: Result<Vec<LayaResult>>,
    calls: HashMap<String, Vec<Call>>,
    sink: BatchDiagnostics,
}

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
            request
        })
        .collect()
}

fn options_of(case: &Value) -> BatchOptions {
    let kwargs = &case["call_kwargs"];
    let mut options = BatchOptions::new();
    if let Some(size) = kwargs["batch_size"].as_u64() {
        options = options.batch_size(size as usize);
    }
    options.sort_by_length(kwargs["sort_by_length"].as_bool().unwrap_or(false))
}

fn router_over(calls: &CallLog, failing: Option<String>) -> LayaRouter {
    let calls = Arc::clone(calls);
    let options = LayaRouterOptions {
        max_loaded: 3,
        ..LayaRouterOptions::default()
    };
    LayaRouter::with_factory(options, move |checkpoint, _| {
        let name = checkpoint.subdir();
        Ok(Arc::new(Stub {
            name,
            calls: Arc::clone(&calls),
            fails: failing.as_deref() == Some(name),
        }) as Arc<dyn LayaPredictor>)
    })
    .expect("a stub router never fails to construct")
}

fn execute(case: &Value, seed_sink: bool) -> Run {
    let log = CallLog::default();
    let router = router_over(&log, case["failing_model"].as_str().map(String::from));
    let mut sink = BatchDiagnostics::default();
    if seed_sink {
        sink.sort_by_length = Some(sentinel());
    }
    let results =
        router.predict_batch_with_diagnostics(&requests_of(case), &options_of(case), &mut sink);
    let calls = log.lock().unwrap().clone();
    Run {
        results,
        calls,
        sink,
    }
}

fn nullable_usize(value: &Value) -> Option<usize> {
    value.as_u64().map(|n| n as usize)
}

#[test]
fn probe_has_every_recorded_case() {
    let cases = probe();
    assert_eq!(RECORDED_CASES, cases.len());
    let mut labels: Vec<&str> = cases.iter().map(|c| c["label"].as_str().unwrap()).collect();
    labels.sort_unstable();
    labels.dedup();
    assert_eq!(cases.len(), labels.len(), "labels are unique");
}

#[test]
fn sort_report_calls_and_results_match_python_for_every_case() {
    for case in &probe() {
        let label = case["label"].as_str().unwrap();
        let run = execute(case, true);

        // The outcome: the models each request was routed to, or Python's error message.
        match (&run.results, case["error"].as_object()) {
            (Ok(results), None) => {
                let want: Vec<&str> = case["models"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|m| m.as_str().unwrap())
                    .collect();
                let got: Vec<&str> = results
                    .iter()
                    .map(|r| r.routing().expect("a routed result").model.subdir())
                    .collect();
                assert_eq!(want, got, "{label}: routed models");
            }
            (Err(error), Some(want)) => {
                assert_eq!(
                    want["message"].as_str().unwrap(),
                    error.to_string(),
                    "{label}: error message"
                );
            }
            (Ok(_), Some(want)) => panic!("{label}: expected the error {want:?}"),
            (Err(error), None) => panic!("{label}: unexpected error {error}"),
        }

        // The sink: the report Python stored, or exactly what the caller left in it.
        match case["diagnostics"].get("sort_by_length") {
            Some(want) => {
                let mut expected = SortByLengthReport::default();
                expected.groups = want["groups"].as_u64().unwrap() as usize;
                expected.reordered = want["reordered"].as_u64().unwrap() as usize;
                expected.smallest = nullable_usize(&want["smallest"]);
                expected.largest = nullable_usize(&want["largest"]);
                assert_eq!(Some(expected), run.sink.sort_by_length, "{label}: report");
            }
            None => assert_eq!(
                Some(sentinel()),
                run.sink.sort_by_length,
                "{label}: the sink must be left as the caller had it"
            ),
        }

        // What each stub was handed, per model and in call order.
        let want_calls: HashMap<String, Vec<Call>> = case["calls"]
            .as_object()
            .unwrap()
            .iter()
            .map(|(model, list)| {
                let calls = list
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|c| {
                        (
                            c["states"].as_u64().unwrap() as usize,
                            nullable_usize(&c["batch_size"]),
                            c["sort_by_length"].as_bool().unwrap(),
                        )
                    })
                    .collect();
                (model.clone(), calls)
            })
            .collect();
        assert_eq!(want_calls, run.calls, "{label}: per-model calls");
    }
}

#[test]
fn the_sink_starts_empty_and_only_a_report_is_ever_stored() {
    for case in &probe() {
        let label = case["label"].as_str().unwrap();
        let run = execute(case, false);

        let stored = case["diagnostics"].get("sort_by_length").is_some();
        assert_eq!(stored, run.sink.sort_by_length.is_some(), "{label}");
    }
}

#[test]
fn a_failed_call_leaves_the_sink_untouched() {
    for label in ["first_group_raises", "second_group_raises"] {
        let run = execute(&find(label), true);
        assert!(run.results.is_err(), "{label}: the call should fail");
        assert_eq!(Some(sentinel()), run.sink.sort_by_length, "{label}");
    }
    // The second group failed after the first had already answered.
    let second = execute(&find("second_group_raises"), true);
    let mut models: Vec<&String> = second.calls.keys().collect();
    models.sort();
    assert_eq!(["english", "multilingual"], models.as_slice());
}

#[test]
fn knob_off_explicit_false_and_empty_requests_leave_the_sink_untouched() {
    for label in [
        "knob_off_leaves_sink_untouched",
        "knob_off_explicit_false",
        "interleaved_schemas_unsorted",
        "empty_requests_leave_sink_untouched",
    ] {
        let run = execute(&find(label), true);
        assert!(run.results.is_ok(), "{label}: {:?}", run.results.err());
        assert_eq!(Some(sentinel()), run.sink.sort_by_length, "{label}");
    }
}

#[test]
fn predict_batch_is_the_same_call_without_a_sink() {
    let case = find("two_groups_batch_between_sizes");
    let log = CallLog::default();
    let router = router_over(&log, None);
    let requests = requests_of(&case);
    let options = options_of(&case);

    let plain = router.predict_batch(&requests, &options).unwrap();
    let with_sink = router
        .predict_batch_with_diagnostics(&requests, &options, &mut BatchDiagnostics::default())
        .unwrap();

    assert_eq!(6, plain.len());
    assert_eq!(6, with_sink.len());
    // Both calls reached the stubs identically.
    let calls = log.lock().unwrap();
    assert_eq!(calls["english"][0], calls["english"][1]);
    assert_eq!(calls["multilingual"][0], calls["multilingual"][1]);
}
