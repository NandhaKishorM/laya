//! What the structured-decide tests share: recorded JSON read back into typed answers, JSON
//! compared as Python wrote it, and the replay of one recorded `"kind": "decide"` /
//! `"decide_batch"` golden case on an engine (replayed from the per-checkpoint cells, `predict_parity_tests.rs`).

use super::golden_data;
use super::result_compare::{PROB_TOLERANCE, assert_close, assert_gate_matches};
use indexmap::IndexMap;
use laya::LayaResult;
use laya::answers::{ActionInfo, Answer, ChoiceAnswer, NoulAnswer, ScoreAnswer, Usage};
use laya::batch_prediction::BatchOptions;
use laya::confidence::GATE_STATES;
use laya::error::LayaError;
use laya::laya_engine::LayaEngine;
use laya::questions::QuestionSet;
use laya::sequence_builder::SequenceBuilder;
use laya::structured::DecisionResult;
use serde_json::Value;

/// A recorded number, or one of the strings the dumper uses for the non-finite ones; anything
/// else is "no usable number" (NaN), which is how a typed answer holds it.
pub fn num(value: &Value) -> f64 {
    match value {
        Value::Number(n) => n.as_f64().unwrap_or(f64::NAN),
        Value::String(s) => match s.as_str() {
            "inf" => f64::INFINITY,
            "-inf" => f64::NEG_INFINITY,
            _ => f64::NAN,
        },
        _ => f64::NAN,
    }
}

fn field(raw: &Value, name: &str) -> f64 {
    raw.get(name).map_or(f64::NAN, num)
}

/// The typed answer a recorded raw answer stands for, with the gate's verdict if the recording
/// has one.
pub fn to_answer(raw: &Value) -> Answer {
    let confidence = field(raw, "confidence");
    let answer_confidence = field(raw, "answer_confidence");
    let action = ActionInfo::default();
    let answer = match raw["type"].as_str().expect("a typed answer") {
        "choice" => Answer::Choice(ChoiceAnswer::new(
            raw["choice"].as_str().expect("choice"),
            raw["probabilities"]
                .as_object()
                .expect("probabilities")
                .iter()
                .map(|(label, p)| (label.clone(), num(p)))
                .collect::<IndexMap<_, _>>(),
            confidence,
            answer_confidence,
            action,
        )),
        "score" => {
            let mut levels: Vec<(usize, f64)> = raw["probabilities"]
                .as_object()
                .expect("probabilities")
                .iter()
                .map(|(level, p)| (level.parse().expect("a level index"), num(p)))
                .collect();
            levels.sort_by_key(|(level, _)| *level);
            let probabilities: Vec<f64> = levels.into_iter().map(|(_, p)| p).collect();
            let legend = (0..probabilities.len())
                .map(|i| Value::String(i.to_string()))
                .collect();
            Answer::Score(ScoreAnswer::new(
                num(&raw["score"]),
                legend,
                probabilities,
                confidence,
                answer_confidence,
                action,
            ))
        }
        "noul" => Answer::Noul(NoulAnswer::new(
            num(&raw["noul"]),
            confidence,
            answer_confidence,
            action,
        )),
        other => panic!("not a typed answer: {other}"),
    };
    let low = raw.get("low_confidence") == Some(&Value::Bool(true));
    let state = raw.get("abstention").and_then(Value::as_str);
    if !low && state.is_none() {
        return answer;
    }
    let state = state.map(|state| {
        GATE_STATES
            .into_iter()
            .find(|known| *known == state)
            .expect("a gate state")
    });
    answer.with_gate_verdict(low, state, raw.get("abstention_threshold").map(num))
}

/// A result holding the recorded answers (a JSON object, in order), as a predictor returns them.
pub fn result_of(name: &str, answers: &Value, input_tokens: u32) -> LayaResult {
    let typed: Vec<(String, Answer)> = answers
        .as_object()
        .expect("answers")
        .iter()
        .map(|(id, raw)| (id.clone(), to_answer(raw)))
        .collect();
    LayaResult::new(
        name,
        typed.iter().map(|(id, _)| id.clone()).collect(),
        typed.into_iter().collect(),
        Usage {
            input_tokens,
            output_tokens: 0,
        },
    )
}

/// A recorded value against a JSON value: same kinds, same members in the same order, numbers
/// exactly (an integer past 64 bits is the double it rounds to on both sides).
pub fn assert_same(want: &Value, got: &Value, at: &str) {
    match (want, got) {
        (Value::Object(want), Value::Object(got)) => {
            assert_eq!(
                want.keys().collect::<Vec<_>>(),
                got.keys().collect::<Vec<_>>(),
                "{at}: members"
            );
            for (key, want) in want {
                assert_same(want, &got[key], &format!("{at}.{key}"));
            }
        }
        (Value::Array(want), Value::Array(got)) => {
            assert_eq!(want.len(), got.len(), "{at}: length");
            for (i, (want, got)) in want.iter().zip(got).enumerate() {
                assert_same(want, got, &format!("{at}[{i}]"));
            }
        }
        (want, got) => assert_eq!(want, got, "{at}"),
    }
}

/// The raw answers a decide returned against the recorded answer dicts, within the parity
/// tolerances: ids in order, then each answer's type, confidences, gate and per-type content.
pub fn assert_raw_answers(want: &Value, got: &IndexMap<String, Answer>, at: &str) {
    let want = want.as_object().expect("recorded answers");
    assert_eq!(
        want.keys().map(String::as_str).collect::<Vec<_>>(),
        got.keys().map(String::as_str).collect::<Vec<_>>(),
        "{at}: answer ids in order"
    );
    for (id, want) in want {
        let answer = &got[id];
        let where_q = format!("{at}/{id}");
        assert_eq!(
            want["type"].as_str().unwrap(),
            SequenceBuilder::type_name(answer.question_type()),
            "{where_q}: type"
        );
        assert_number(
            &want["confidence"],
            answer.confidence(),
            &format!("{where_q}.confidence"),
        );
        assert_number(
            &want["answer_confidence"],
            answer.answer_confidence(),
            &format!("{where_q}.answer_confidence"),
        );
        assert_gate_matches(want, answer, &where_q);
        match answer {
            Answer::Choice(choice) => {
                let probabilities = want["probabilities"].as_object().unwrap();
                assert_eq!(
                    probabilities.keys().collect::<Vec<_>>(),
                    choice.probabilities.keys().collect::<Vec<_>>(),
                    "{where_q}: probability label order"
                );
                for (label, p) in probabilities {
                    assert_number(
                        p,
                        choice.probabilities[label],
                        &format!("{where_q}[{label}]"),
                    );
                }
                assert_eq!(want["choice"], choice.choice, "{where_q}: choice");
            }
            Answer::Score(score) => {
                let probabilities = want["probabilities"].as_object().unwrap();
                assert_eq!(
                    probabilities.len(),
                    score.probabilities.len(),
                    "{where_q}: levels"
                );
                for (i, p) in score.probabilities.iter().enumerate() {
                    assert_number(
                        &probabilities[&i.to_string()],
                        *p,
                        &format!("{where_q}[{i}]"),
                    );
                }
                assert_number(&want["score"], score.score, &format!("{where_q}.score"));
            }
            Answer::Noul(noul) => {
                assert_number(&want["noul"], noul.probability, &format!("{where_q}.noul"));
            }
        }
    }
}

/// A recorded number against a computed one within the parity tolerance; a recorded non-finite
/// number (the dumper's `"nan"`, `"inf"`) against the same.
fn assert_number(want: &Value, got: f64, what: &str) {
    let want = num(want);
    if want.is_nan() {
        assert!(got.is_nan(), "{what}: python nan, rust {got}");
    } else if want.is_infinite() {
        assert_eq!(want, got, "{what}");
    } else {
        assert_close(want, got, PROB_TOLERANCE, what);
    }
}

/// A recorded `DecisionResult`, as `decision_payload` (`tools/dump_golden.py`) dumps it. With a
/// router the routing is the caller's to check.
pub fn assert_decision(want: &Value, got: &DecisionResult, schema_mode: bool, at: &str) {
    let values = Value::Object(got.values.clone());
    if schema_mode {
        assert_same(&want["values"], &values, &format!("{at}.values"));
    } else {
        // Python's values are `dict(answers)`: the keys here, the content in `answers`.
        assert_eq!(
            want["values"]
                .as_object()
                .unwrap()
                .keys()
                .collect::<Vec<_>>(),
            got.values.keys().collect::<Vec<_>>(),
            "{at}.values: the raw answers"
        );
        for (id, raw) in want["values"].as_object().unwrap() {
            assert_eq!(
                raw["type"], got.values[id]["type"],
                "{at}.values[{id}]: type"
            );
        }
    }
    assert_raw_answers(&want["answers"], &got.answers, at);
    assert_eq!(
        want["usage"]["input_tokens"].as_u64().unwrap() as u32,
        got.usage.input_tokens,
        "{at}: usage.input_tokens"
    );
    for (id, p) in want["confidence"].as_object().unwrap() {
        assert_number(p, got.confidence[id], &format!("{at}.confidence[{id}]"));
    }
    for (id, p) in want["answer_confidence"].as_object().unwrap() {
        match (p, got.answer_confidence[id]) {
            (Value::Null, None) => {}
            (Value::Null, Some(got)) => {
                panic!("{at}.answer_confidence[{id}]: python none, rust {got}")
            }
            (_, None) => panic!("{at}.answer_confidence[{id}]: python {p}, rust none"),
            (p, Some(got)) => assert_number(p, got, &format!("{at}.answer_confidence[{id}]")),
        }
    }
    let probabilities = want["probabilities"].as_object().unwrap();
    assert_eq!(
        probabilities.keys().collect::<Vec<_>>(),
        got.probabilities.keys().collect::<Vec<_>>(),
        "{at}: probabilities by field"
    );
    for (id, per_field) in probabilities {
        let per_field = per_field.as_object().unwrap();
        assert_eq!(
            per_field.keys().collect::<Vec<_>>(),
            got.probabilities[id].keys().collect::<Vec<_>>(),
            "{at}.probabilities[{id}]: keys"
        );
        for (key, p) in per_field {
            assert_number(
                p,
                got.probabilities[id][key],
                &format!("{at}.probabilities[{id}][{key}]"),
            );
        }
    }
}

/// The recorded case's `schema` and `questions`, whichever it has.
pub fn decide_inputs(root: &Value) -> (Option<Value>, Option<QuestionSet>) {
    (
        root.get("schema").cloned(),
        root.get("questions").map(|questions| {
            golden_data::build_questions(questions).expect("recorded questions build")
        }),
    )
}

fn batch_options(root: &Value) -> BatchOptions {
    let options = &root["options"];
    let mut built = BatchOptions::new();
    // Python treats a batch_size that is zero or negative as unset.
    built.batch_size = options
        .get("batch_size")
        .and_then(Value::as_i64)
        .and_then(|size| usize::try_from(size).ok())
        .filter(|&size| size > 0);
    built.sort_by_length = options
        .get("sort_by_length")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    built.min_confidence = golden_data::recorded_min_confidence(options);
    built.lang = golden_data::recorded_lang(options);
    built.max_len = golden_data::recorded_budget(options, "max_len");
    built.head_max_len = golden_data::recorded_budget(options, "head_max_len");
    built
}

/// A recorded decide case that returns a result: `decide` or `decide_batch` on the engine, with
/// the options the case recorded, and what it returned against Python's own.
pub fn check_decide_case(engine: &LayaEngine, where_case: &str, root: &Value) {
    let (schema, questions) = decide_inputs(root);
    let details = root["details"].as_bool().expect("details");
    let want = &root["result"];
    let fail = |e: LayaError| -> ! { panic!("{where_case}: decide failed: {e}") };
    if root["kind"] == "decide" {
        let state = root["state"].clone();
        let options = golden_data::recorded_predict_options(root);
        if details {
            let got = engine
                .decide_detailed(state, schema.as_ref(), questions.as_ref(), &options)
                .unwrap_or_else(|e| fail(e));
            assert_decision(want, &got, schema.is_some(), where_case);
        } else if let Some(schema) = &schema {
            let got = engine
                .decide(state, schema, &options)
                .unwrap_or_else(|e| fail(e));
            assert_same(want, &Value::Object(got), where_case);
        } else {
            let got = engine
                .decide_questions(state, questions.as_ref().unwrap(), &options)
                .unwrap_or_else(|e| fail(e));
            assert_raw_answers(want, &got, where_case);
        }
    } else {
        let states = root["states"].as_array().expect("states");
        let options = batch_options(root);
        let expected = want.as_array().expect("one result per state");
        if details {
            let got = engine
                .decide_batch_detailed(states, schema.as_ref(), questions.as_ref(), &options)
                .unwrap_or_else(|e| fail(e));
            assert_eq!(expected.len(), got.len(), "{where_case}: result count");
            for (i, (want, got)) in expected.iter().zip(&got).enumerate() {
                assert_decision(want, got, schema.is_some(), &format!("{where_case}[{i}]"));
            }
        } else if let Some(schema) = &schema {
            let got = engine
                .decide_batch(states, schema, &options)
                .unwrap_or_else(|e| fail(e));
            assert_eq!(expected.len(), got.len(), "{where_case}: result count");
            for (i, (want, got)) in expected.iter().zip(got).enumerate() {
                assert_same(want, &Value::Object(got), &format!("{where_case}[{i}]"));
            }
        } else {
            let got = engine
                .decide_batch_questions(states, questions.as_ref().unwrap(), &options)
                .unwrap_or_else(|e| fail(e));
            assert_eq!(expected.len(), got.len(), "{where_case}: result count");
            for (i, (want, got)) in expected.iter().zip(&got).enumerate() {
                assert_raw_answers(want, got, &format!("{where_case}[{i}]"));
            }
        }
    }
}

/// What a recorded Python error is here, and that its text is Python's (the refusals
/// whole; a question whose options do not fit by its leading text, as `NoMarkers` carries more).
pub fn assert_recorded_error(root: &Value, error: &LayaError, where_case: &str) {
    let message = root["error_message"].as_str().unwrap();
    let kind = root["error_type"].as_str().unwrap();
    let ok = matches!(
        (kind, error),
        ("SchemaError", LayaError::SchemaError(_))
            | ("TypeError", LayaError::InvalidState(_))
            | (
                "ValueError",
                LayaError::InvalidQuestion(_)
                    | LayaError::InvalidMinConfidence(_)
                    | LayaError::NoMarkers { .. }
            )
    );
    assert!(ok, "{where_case}: python {kind}, rust {error:?}");
    if matches!(error, LayaError::NoMarkers { .. }) {
        assert!(
            error.to_string().starts_with(message),
            "{where_case}: python: {message}\n  rust:   {error}"
        );
    } else {
        assert_eq!(message, error.to_string(), "{where_case}");
    }
}

/// A recorded decide case that raises: the same call as [`check_decide_case`], with the details
/// form (which makes every check the plain forms make), must fail as Python's did.
pub fn check_decide_error_case(engine: &LayaEngine, where_case: &str, root: &Value) {
    let (schema, questions) = decide_inputs(root);
    let error = if root["kind"] == "decide" {
        let options = golden_data::recorded_predict_options(root);
        engine
            .decide_detailed(
                root["state"].clone(),
                schema.as_ref(),
                questions.as_ref(),
                &options,
            )
            .map(|_| ())
    } else {
        let states = root["states"].as_array().expect("states");
        engine
            .decide_batch_detailed(
                states,
                schema.as_ref(),
                questions.as_ref(),
                &batch_options(root),
            )
            .map(|_| ())
    }
    .expect_err(&format!("{where_case}: expected decide to fail"));
    assert_recorded_error(root, &error, where_case);
}

/// A threshold as the probe spells it: a number, `"nan"`/`"inf"`/`"-inf"`, or a map of them,
/// written as the variant itself, so an invalid one reaches the call's own validation.
pub fn recorded_threshold(args: &Value) -> Option<laya::confidence::MinConfidence> {
    use laya::confidence::MinConfidence;
    match args.get("min_confidence")? {
        Value::Null => None,
        Value::Object(map) => Some(MinConfidence::Map(
            map.iter()
                .map(|(key, value)| (key.clone(), num(value)))
                .collect(),
        )),
        value => Some(MinConfidence::Scalar(num(value))),
    }
}
