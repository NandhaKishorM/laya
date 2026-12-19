//! Model-free tests of structured decisions: Python's own `laya/structured.py` over the synthetic
//! inputs of `tools/structured_cases.py` (`tests/golden/routing/structured_probe.json`, re-recorded
//! by `tools/dump_routing_golden.py`): every schema's planned questions and error text, the
//! projection and details of synthetic answers, the order in which `decide` checks its arguments,
//! and `Router.decide` / `decide_batch` over stub agents (what each agent received and what came
//! back, section `router`).
//!
//! A schema is read from its own text (`serde_json`'s `RawValue`), so an integer past 64 bits is
//! the exact integer Python read: the crate's `*_text` entry points take it as `json.loads` does.

mod common;

use common::golden_data;
use common::routing_golden;
use common::structured_replay::{
    assert_decision, assert_raw_answers, assert_same, recorded_threshold, result_of,
};
use laya::answers::LayaResult;
use laya::batch_prediction::BatchOptions;
use laya::error::{LayaError, Result};
use laya::laya_router::{
    LangGuess, LayaBatchPredictor, LayaPredictor, LayaRouter, LayaRouterOptions,
};
use laya::predict_options::PredictOptions;
use laya::questions::{Question, QuestionSet};
use laya::structured::{
    MAX_OPTIONS, MAX_PROPERTIES, MAX_SCORE_LEVELS, answers_to_json_text,
    questions_from_json_schema_text,
};
use serde_json::Value;
use serde_json::value::RawValue;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

fn probe() -> Value {
    routing_golden::load("structured_probe.json").expect(
        "tests/golden/routing/structured_probe.json: run tools/regen_golden.py --checkpoint routing",
    )
}

/// The text of the `schema` member of each entry of `section`.
fn schema_texts(section: &str) -> Vec<String> {
    let path = routing_golden::routing_dir().join("structured_probe.json");
    let text = std::fs::read_to_string(&path).expect("structured_probe.json");
    let top: HashMap<String, Box<RawValue>> = serde_json::from_str(&text).expect("a probe object");
    let entries: Vec<Box<RawValue>> = serde_json::from_str(top[section].get()).expect("an array");
    entries
        .iter()
        .map(|entry| {
            let members: HashMap<String, Box<RawValue>> =
                serde_json::from_str(entry.get()).expect("an entry object");
            members["schema"].get().to_string()
        })
        .collect()
}

/// A question as the JSON Python's question dict dumps to.
fn question_json(question: &Question) -> Value {
    let mut out = serde_json::Map::new();
    out.insert(
        "type".to_string(),
        Value::from(match question {
            Question::Choice(_) => "choice",
            Question::Score(_) => "score",
            Question::Noul(_) => "noul",
        }),
    );
    out.insert("instructions".to_string(), question.instructions().clone());
    match question {
        Question::Choice(choice) => {
            let criteria = choice
                .labels()
                .map(|label| (label.to_string(), Value::Null))
                .collect();
            out.insert("criteria".to_string(), Value::Object(criteria));
        }
        Question::Score(score) => {
            out.insert(
                "criteria".to_string(),
                Value::Array(score.levels().to_vec()),
            );
        }
        Question::Noul(_) => {}
    }
    Value::Object(out)
}

fn questions_json(questions: &QuestionSet) -> Value {
    Value::Object(
        questions
            .iter()
            .map(|(id, question)| (id.to_string(), question_json(question)))
            .collect(),
    )
}

/// Python's exception as the error this crate gives for it, and its text.
fn assert_error(want: &Value, error: &LayaError, at: &str) {
    let kind = want["error_type"].as_str().unwrap();
    let matches = matches!(
        (kind, error),
        ("SchemaError", LayaError::SchemaError(_))
            | (
                "ValueError" | "OverflowError",
                LayaError::InvalidQuestion(_)
            )
            | ("ValueError", LayaError::InvalidMinConfidence(_))
            | ("TypeError", LayaError::InvalidState(_))
    );
    assert!(matches, "{at}: python {kind}, rust {error:?}");
    assert_eq!(
        want["error_message"].as_str().unwrap(),
        error.to_string(),
        "{at}"
    );
}

#[test]
fn the_limits_are_the_python_ones() {
    let probe = probe();
    let limits = &probe["limits"];
    assert_eq!(MAX_PROPERTIES as u64, limits["max_properties"]);
    assert_eq!(MAX_OPTIONS as u64, limits["max_options"]);
    assert_eq!(MAX_SCORE_LEVELS as u64, limits["max_score_levels"]);
}

// ---------------------------------------------------------------- plan_from_json_schema

#[test]
fn schemas_are_planned_like_python() {
    let probe = probe();
    let cases = probe["schemas"].as_array().unwrap();
    let texts = schema_texts("schemas");
    assert_eq!(cases.len(), texts.len());
    assert!(cases.len() > 200, "only {} schema cases", cases.len());
    for (want, text) in cases.iter().zip(&texts) {
        let label = want["label"].as_str().unwrap();
        let planned = questions_from_json_schema_text(text);
        if want.get("error_type").is_some() {
            let error = planned.expect_err(&format!("{label}: expected a schema error"));
            assert_error(want, &error, label);
            continue;
        }
        let questions = planned.unwrap_or_else(|e| panic!("{label}: {e}"));
        assert_same(&want["questions"], &questions_json(&questions), label);
    }
}

/// `decide` reads a schema through `_schema_of` before it plans it: only a non-object differs,
/// and a JSON `null` is no schema at all, which Python reports first.
#[test]
fn decide_reads_an_accepted_schema_only_if_it_is_an_object() {
    let probe = probe();
    let (router, _) = router(&HashMap::new(), &HashMap::new());
    let mut checked = 0;
    for want in probe["schemas"].as_array().unwrap() {
        let Some(error) = want.get("decide_error") else {
            continue;
        };
        let schema = &want["schema"];
        let got = router
            .decide_detailed(
                "x",
                Some(schema),
                None,
                None,
                None,
                None,
                None,
                &PredictOptions::new(),
            )
            .expect_err("a schema that is no object is refused");
        if schema.is_null() {
            assert_eq!(
                "pass exactly one of schema= or questions=",
                got.to_string(),
                "{want}"
            );
        } else {
            assert_error(error, &got, want["label"].as_str().unwrap());
        }
        checked += 1;
    }
    assert!(checked >= 5, "only {checked} non-object schemas");
}

// ---------------------------------------------------------------- answers_to_json / _details

#[test]
fn answers_are_projected_like_python() {
    let probe = probe();
    let cases = probe["answers"].as_array().unwrap();
    let texts = schema_texts("answers");
    assert_eq!(cases.len(), texts.len());
    for (want, text) in cases.iter().zip(&texts) {
        let label = want["label"].as_str().unwrap();
        let result = result_of("probe", &want["answers"], 0);
        let got = answers_to_json_text(&result, text);
        if let Some(error) = want.get("values_error") {
            let error_of = got.expect_err(&format!("{label}: expected an error"));
            assert_error(error, &error_of, label);
        } else {
            let values = got.unwrap_or_else(|e| panic!("{label}: {e}"));
            assert_same(&want["values"], &Value::Object(values), label);
        }
    }
}

/// A predictor that answers with one fixed result, as the router calls it.
struct Fixed(LayaResult);

impl LayaPredictor for Fixed {
    fn predict(&self, _: Value, _: &QuestionSet) -> Result<LayaResult> {
        Ok(self.0.clone())
    }
}

#[test]
fn details_are_built_like_python() {
    let probe = probe();
    for want in probe["answers"].as_array().unwrap() {
        let label = want["label"].as_str().unwrap();
        assert!(want.get("details_error").is_none(), "{label}");
        let usage = want["usage"]["input_tokens"].as_u64().unwrap() as u32;
        let result = result_of("probe", &want["answers"], usage);
        let router = LayaRouter::with_factory(LayaRouterOptions::default(), move |_, _| {
            Ok(Arc::new(Fixed(result.clone())) as Arc<dyn LayaPredictor>)
        })
        .unwrap();
        // With questions the decision is the answers as they are, so no projection can refuse.
        let questions = QuestionSet::new()
            .with("q", Question::noul("Is it?", Value::Null, Value::Null))
            .unwrap();
        let got = router
            .decide_detailed(
                "state",
                None,
                Some(&questions),
                None,
                None,
                None,
                None,
                &PredictOptions::new(),
            )
            .unwrap_or_else(|e| panic!("{label}: {e}"));
        let details = &want["details"];
        let mut shown = want.clone();
        shown["confidence"] = details["confidence"].clone();
        shown["answer_confidence"] = details["answer_confidence"].clone();
        shown["probabilities"] = details["probabilities"].clone();
        shown["values"] = want["answers"].clone();
        // A synthetic `low_confidence: false` is no flag (Python writes the key only when true),
        // so there is no verdict on the typed answer to compare it with.
        for answer in shown["answers"].as_object_mut().unwrap().values_mut() {
            if answer.get("low_confidence") == Some(&Value::Bool(false)) {
                answer.as_object_mut().unwrap().remove("low_confidence");
            }
        }
        assert_decision(&shown, &got, false, label);
        assert!(got.routing.is_some(), "{label}: routed");
    }
}

// ---------------------------------------------------------------- the order of the checks

fn string_arg(args: &Value, key: &str) -> Option<String> {
    args.get(key).and_then(Value::as_str).map(str::to_string)
}

fn predict_options(args: &Value) -> PredictOptions {
    let mut options = PredictOptions::new();
    options.min_confidence = recorded_threshold(args);
    options.max_len = golden_data::recorded_budget(args, "max_len");
    options.head_max_len = golden_data::recorded_budget(args, "head_max_len");
    options
}

fn batch_options(args: &Value) -> BatchOptions {
    let mut options = BatchOptions::new();
    options.batch_size = args
        .get("batch_size")
        .and_then(Value::as_u64)
        .map(|n| n as usize);
    options.sort_by_length = args.get("sort_by_length") == Some(&Value::Bool(true));
    options.min_confidence = recorded_threshold(args);
    options.lang = string_arg(args, "lang");
    options.max_len = golden_data::recorded_budget(args, "max_len");
    options.head_max_len = golden_data::recorded_budget(args, "head_max_len");
    options
}

fn decide_inputs(args: &Value) -> (Option<Value>, Option<QuestionSet>) {
    (
        args.get("schema").cloned(),
        args.get("questions")
            .map(|questions| golden_data::build_questions(questions).unwrap()),
    )
}

#[test]
fn decide_checks_its_arguments_in_pythons_order() {
    let probe = probe();
    let cases = probe["error_order"].as_array().unwrap();
    let mut refused = 0;
    for want in cases {
        let label = want["label"].as_str().unwrap();
        let args = &want["args"];
        let batch = want["kind"] == "decide_batch";
        // The states of a batch are a slice here: what is not an array has no call to make.
        if batch && !args["states"].is_array() {
            continue;
        }
        let (schema, questions) = decide_inputs(args);
        let built = Arc::new(Mutex::new(0));
        let counted = Arc::clone(&built);
        let router = LayaRouter::with_factory(LayaRouterOptions::default(), move |_, _| {
            *counted.lock().unwrap() += 1;
            Err(LayaError::NotSupported(
                "no checkpoint is built before an argument is refused".to_string(),
            ))
        })
        .unwrap();
        let error = if batch {
            let states = args["states"].as_array().unwrap();
            router
                .decide_batch_detailed(
                    states,
                    schema.as_ref(),
                    questions.as_ref(),
                    None,
                    None,
                    None,
                    &batch_options(args),
                )
                .map(|_| ())
        } else {
            router
                .decide_detailed(
                    args["state"].clone(),
                    schema.as_ref(),
                    questions.as_ref(),
                    None,
                    None,
                    None,
                    None,
                    &predict_options(args),
                )
                .map(|_| ())
        };
        let Some(kind) = want.get("error_type") else {
            continue;
        };
        let error = error.expect_err(&format!("{label}: expected an error"));
        assert_eq!(0, *built.lock().unwrap(), "{label}: a checkpoint was built");
        // Python's router names the media keywords it also accepts; this SDK has none, and says
        // what it takes (the text `LayaRouter::predict` has always had here).
        let mut recorded = want.clone();
        let message = want["error_message"].as_str().unwrap();
        recorded["error_message"] =
            Value::from(message.replace(" (or image=, audio=, video=)", ""));
        assert!(kind.is_string());
        assert_error(&recorded, &error, label);
        refused += 1;
    }
    assert!(refused >= 18, "only {refused} refusals replayed");
}

// ---------------------------------------------------------------- Router.decide / decide_batch

#[derive(Debug, Clone, PartialEq)]
struct Call {
    model: String,
    entry: &'static str,
    states: Vec<String>,
    lang: Option<String>,
    max_len: Option<i64>,
    head_max_len: Option<i64>,
    batch_size: Option<i64>,
    sorted: bool,
}

type Log = Arc<Mutex<Vec<Call>>>;

/// An agent that answers each state with its recorded answers and records what it received.
struct Stub {
    name: &'static str,
    log: Log,
    answers: HashMap<String, Value>,
    lang_temperatures: bool,
}

impl Stub {
    fn answered(&self, state: &Value) -> LayaResult {
        let text = state.as_str().expect("a text state");
        result_of(self.name, &self.answers[text], text.chars().count() as u32)
    }
}

impl LayaPredictor for Stub {
    fn predict(&self, state: Value, questions: &QuestionSet) -> Result<LayaResult> {
        self.predict_with_options(state, questions, &PredictOptions::new())
    }

    fn predict_with_options(
        &self,
        state: Value,
        _: &QuestionSet,
        options: &PredictOptions,
    ) -> Result<LayaResult> {
        self.log.lock().unwrap().push(Call {
            model: self.name.to_string(),
            entry: "system_one",
            states: vec![state.as_str().unwrap().to_string()],
            lang: options.lang.clone(),
            max_len: options.max_len,
            head_max_len: options.head_max_len,
            batch_size: None,
            sorted: false,
        });
        Ok(self.answered(&state))
    }

    fn has_lang_temperatures(&self) -> bool {
        self.lang_temperatures
    }

    fn as_batch_predictor(&self) -> Option<&dyn LayaBatchPredictor> {
        Some(self)
    }
}

impl LayaBatchPredictor for Stub {
    fn predict_batch(
        &self,
        states: &[Value],
        _: &QuestionSet,
        options: &BatchOptions,
    ) -> Result<Vec<LayaResult>> {
        self.log.lock().unwrap().push(Call {
            model: self.name.to_string(),
            entry: "predict_batch",
            states: states
                .iter()
                .map(|s| s.as_str().unwrap().to_string())
                .collect(),
            lang: options.lang.clone(),
            max_len: options.max_len,
            head_max_len: options.head_max_len,
            batch_size: options.batch_size.map(|n| n as i64),
            sorted: options.sort_by_length,
        });
        Ok(states.iter().map(|state| self.answered(state)).collect())
    }
}

fn router(has: &HashMap<String, bool>, answers: &HashMap<String, Value>) -> (LayaRouter, Log) {
    let log: Log = Arc::default();
    let shared = Arc::clone(&log);
    let has = has.clone();
    let answers = answers.clone();
    let router = LayaRouter::with_factory(LayaRouterOptions::default(), move |checkpoint, _| {
        let name = checkpoint.subdir();
        Ok(Arc::new(Stub {
            name,
            log: Arc::clone(&shared),
            answers: answers.clone(),
            lang_temperatures: has.get(name).copied().unwrap_or(false),
        }) as Arc<dyn LayaPredictor>)
    })
    .unwrap();
    (router, log)
}

fn assert_routing(want: &Value, got: &laya::structured::DecisionResult, at: &str) {
    let routing = got
        .routing
        .as_ref()
        .unwrap_or_else(|| panic!("{at}: routed"));
    assert_eq!(
        want["routing"]["model"],
        routing.model.subdir(),
        "{at}: model"
    );
    assert_eq!(want["routing"]["reason"], routing.reason, "{at}: reason");
}

#[test]
fn router_decide_hands_the_checkpoints_and_returns_what_pythons_router_does() {
    let probe = probe();
    let cases = probe["router"].as_array().unwrap();
    assert!(cases.len() >= 20, "only {} router cases", cases.len());
    for want in cases {
        let label = want["label"].as_str().unwrap();
        let args = &want["args"];
        let batch = want["kind"] == "decide_batch";
        let details = args.get("return_details") == Some(&Value::Bool(true));
        let has: HashMap<String, bool> = want["has_lang_temperatures"]
            .as_object()
            .unwrap()
            .iter()
            .map(|(k, v)| (k.clone(), v.as_bool().unwrap()))
            .collect();
        let answers: HashMap<String, Value> = want
            .get("stub_answers")
            .and_then(Value::as_object)
            .map(|map| map.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
            .unwrap_or_default();
        let (router, log) = router(&has, &answers);
        let (schema, questions) = decide_inputs(args);
        let guess = string_arg(args, "lang_guess").map(LangGuess::from);
        let model = string_arg(args, "model");
        let task = string_arg(args, "task");
        let lang = string_arg(args, "lang");
        let result = &want["result"];

        if batch {
            let states = args["states"].as_array().unwrap();
            let options = batch_options(args);
            let expected = result.as_array().unwrap();
            if details {
                let got = router
                    .decide_batch_detailed(
                        states,
                        schema.as_ref(),
                        questions.as_ref(),
                        model.as_deref(),
                        task.as_deref(),
                        guess.as_ref(),
                        &options,
                    )
                    .unwrap_or_else(|e| panic!("{label}: {e}"));
                assert_eq!(expected.len(), got.len(), "{label}: results");
                for (i, (want, got)) in expected.iter().zip(&got).enumerate() {
                    let at = format!("{label}[{i}]");
                    assert_decision(want, got, schema.is_some(), &at);
                    assert_routing(want, got, &at);
                }
            } else if let Some(schema) = &schema {
                let got = router
                    .decide_batch(
                        states,
                        schema,
                        model.as_deref(),
                        task.as_deref(),
                        guess.as_ref(),
                        &options,
                    )
                    .unwrap_or_else(|e| panic!("{label}: {e}"));
                assert_eq!(expected.len(), got.len(), "{label}: results");
                for (i, (want, got)) in expected.iter().zip(got).enumerate() {
                    assert_same(want, &Value::Object(got), &format!("{label}[{i}]"));
                }
            } else {
                let got = router
                    .decide_batch_questions(
                        states,
                        questions.as_ref().unwrap(),
                        model.as_deref(),
                        task.as_deref(),
                        guess.as_ref(),
                        &options,
                    )
                    .unwrap_or_else(|e| panic!("{label}: {e}"));
                assert_eq!(expected.len(), got.len(), "{label}: results");
                for (i, (want, got)) in expected.iter().zip(&got).enumerate() {
                    assert_raw_answers(want, got, &format!("{label}[{i}]"));
                }
            }
        } else {
            let state = args["state"].clone();
            let options = predict_options(args);
            if details {
                let got = router
                    .decide_detailed(
                        state,
                        schema.as_ref(),
                        questions.as_ref(),
                        model.as_deref(),
                        task.as_deref(),
                        lang.as_deref(),
                        guess.as_ref(),
                        &options,
                    )
                    .unwrap_or_else(|e| panic!("{label}: {e}"));
                assert_decision(result, &got, schema.is_some(), label);
                assert_routing(result, &got, label);
            } else if let Some(schema) = &schema {
                let got = router
                    .decide(
                        state,
                        schema,
                        model.as_deref(),
                        task.as_deref(),
                        lang.as_deref(),
                        guess.as_ref(),
                        &options,
                    )
                    .unwrap_or_else(|e| panic!("{label}: {e}"));
                assert_same(result, &Value::Object(got), label);
            } else {
                let got = router
                    .decide_questions(
                        state,
                        questions.as_ref().unwrap(),
                        model.as_deref(),
                        task.as_deref(),
                        lang.as_deref(),
                        guess.as_ref(),
                        &options,
                    )
                    .unwrap_or_else(|e| panic!("{label}: {e}"));
                assert_raw_answers(result, &got, label);
            }
        }

        // What each agent received: the order, the states and the language and budgets.
        let calls: Vec<Call> = want["calls"]
            .as_array()
            .unwrap()
            .iter()
            .map(|call| {
                let kwargs = &call["kwargs"];
                Call {
                    model: call["model"].as_str().unwrap().to_string(),
                    entry: if call["entry"] == "system_one" {
                        "system_one"
                    } else {
                        "predict_batch"
                    },
                    states: call["states"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|s| s.as_str().unwrap().to_string())
                        .collect(),
                    lang: string_arg(kwargs, "lang"),
                    max_len: golden_data::recorded_budget(kwargs, "max_len"),
                    head_max_len: golden_data::recorded_budget(kwargs, "head_max_len"),
                    batch_size: kwargs.get("batch_size").and_then(Value::as_i64),
                    sorted: kwargs.get("sort_by_length") == Some(&Value::Bool(true)),
                }
            })
            .collect();
        assert_eq!(
            calls,
            *log.lock().unwrap(),
            "{label}: what the agents received"
        );
    }
}
