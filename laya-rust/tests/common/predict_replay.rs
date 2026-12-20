//! Replays one recorded plain (`system_one`) golden case on an engine, for the real-weights replay
//! (`predict_parity_tests.rs`) and the model-free stub replay (`parity_stub_tests.rs`) alike: the
//! same options, the same tolerances, the same error expectations.
//!
//! Recorded values are rounded to four decimals on both sides, which is why the tolerances sit a
//! little above 1e-4 rather than at zero.

use super::golden_data;
use super::result_compare;
use laya::answers::{Answer, ChoiceAnswer, NoulAnswer, ScoreAnswer};
use laya::error::LayaError;
use laya::laya_engine::LayaEngine;
use laya::sequence_builder::SequenceBuilder;
use serde_json::Value;
use std::sync::Mutex;

/// Tracks the worst absolute diff seen across every [`assert_close`] call, purely for the final
/// report's "max observed diff vs golden" figure, not a correctness check by itself.
pub static MAX_DIFF: Mutex<f64> = Mutex::new(0.0);

/// Probabilities and confidences: 4-dp recorded values, so a rounding boundary is 1e-4 wide.
pub const PROB_TOLERANCE: f64 = 2e-4;
/// A score is a weighted sum over level indices, so it carries several of those errors.
pub const SCORE_TOLERANCE: f64 = 2e-3;

pub fn assert_close(expected: f64, actual: f64, tolerance: f64, what: &str) {
    let diff = (expected - actual).abs();
    {
        let mut max_diff = MAX_DIFF.lock().unwrap();
        if diff > *max_diff {
            *max_diff = diff;
        }
    }
    assert!(
        diff <= tolerance,
        "{what}: python {expected}, rust {actual} (diff {diff}, tolerance {tolerance})"
    );
}

/// A recorded plain success case: `predict_with_options` must answer as Python's `system_one` did.
pub fn check_predict_case(engine: &LayaEngine, where_case: &str, root: &Value) {
    let state = root["state"].clone();
    let questions = golden_data::build_questions(&root["questions"])
        .unwrap_or_else(|e| panic!("{where_case}: {e}"));

    let result = engine
        .predict_with_options(
            state,
            &questions,
            &golden_data::recorded_predict_options(root),
        )
        .unwrap_or_else(|e| panic!("{where_case}: predict failed: {e}"));
    let expected = &root["result"];
    result_compare::assert_state_usage_matches(where_case, expected, &result);

    assert_eq!(
        expected["model"].as_str().unwrap(),
        result.model(),
        "{where_case}: model"
    );
    assert_eq!(
        expected["usage"]["input_tokens"].as_u64().unwrap() as u32,
        result.usage().input_tokens,
        "{where_case}: usage.input_tokens"
    );
    assert_eq!(
        expected["usage"]["output_tokens"].as_u64().unwrap() as u32,
        result.usage().output_tokens,
        "{where_case}: usage.output_tokens"
    );

    let answers = expected["answers"].as_object().unwrap();
    // Ids in order: a result that answered the right questions in the wrong order would
    // attach every answer to the wrong question, and per-id comparison alone would not
    // notice.
    let expected_ids: Vec<&str> = answers.keys().map(String::as_str).collect();
    assert_eq!(
        expected_ids,
        result.ids(),
        "{where_case}: answer ids in order"
    );

    for (id, want) in answers {
        let got = result
            .get(id)
            .unwrap_or_else(|| panic!("{where_case}/{id}: missing answer"));
        let where_q = format!("{where_case}/{id}");

        assert_eq!(
            want["type"].as_str().unwrap(),
            SequenceBuilder::type_name(got.question_type()),
            "{where_q}: type"
        );
        assert_close(
            want["confidence"].as_f64().unwrap(),
            got.confidence(),
            PROB_TOLERANCE,
            &format!("{where_q}.confidence"),
        );
        assert_close(
            want["answer_confidence"].as_f64().unwrap(),
            got.answer_confidence(),
            PROB_TOLERANCE,
            &format!("{where_q}.answer_confidence"),
        );
        assert_close(
            want["action"]["act_probability"].as_f64().unwrap(),
            got.action().act_probability,
            PROB_TOLERANCE,
            &format!("{where_q}.action.act_probability"),
        );

        result_compare::assert_gate_matches(want, got, &where_q);
        match got {
            Answer::Choice(choice) => assert_choice(want, choice, &where_q),
            Answer::Score(score) => assert_score(want, score, &where_q),
            Answer::Noul(noul) => assert_noul(want, noul, &where_q),
        }
    }
}

/// A recorded plain error case: `predict_with_options` must fail with Python's error.
pub fn check_predict_error_case(engine: &LayaEngine, where_case: &str, root: &Value) {
    let state = root["state"].clone();
    let questions = golden_data::build_questions(&root["questions"])
        .unwrap_or_else(|e| panic!("{where_case}: {e}"));

    let error = engine
        .predict_with_options(
            state,
            &questions,
            &golden_data::recorded_predict_options(root),
        )
        .expect_err(&format!("{where_case}: expected predict to fail"));
    let expected_message = root["error_message"].as_str().unwrap();
    let actual_message = error.to_string();
    // An invalid `option_order` is Python's ValueError text, whole, naming the question.
    if golden_data::is_question_check_error(expected_message) {
        assert!(
            matches!(error, LayaError::InvalidQuestion(_)),
            "{where_case}: expected LayaError::InvalidQuestion, got {error:?}"
        );
        assert_eq!(
            expected_message, actual_message,
            "{where_case}: error message"
        );
        return;
    }
    // A rejected threshold is Python's ValueError text, whole.
    if root
        .get("options")
        .is_some_and(|options| options.get("min_confidence").is_some())
    {
        assert!(
            matches!(error, LayaError::InvalidMinConfidence(_)),
            "{where_case}: expected LayaError::InvalidMinConfidence, got {error:?}"
        );
        assert_eq!(
            expected_message, actual_message,
            "{where_case}: error message"
        );
        return;
    }
    assert!(
        actual_message.starts_with(expected_message),
        "{where_case}: error message mismatch
  python: {expected_message}
  rust:   {actual_message}"
    );
    // The specific variant matters too: this failure mode is always a marker/head-budget
    // problem, never e.g. a missing question id.
    assert!(
        matches!(error, LayaError::NoMarkers { .. }),
        "{where_case}: expected LayaError::NoMarkers, got {error:?}"
    );
}

pub fn assert_choice(want: &Value, got: &ChoiceAnswer, where_q: &str) {
    let probabilities = want["probabilities"].as_object().unwrap();
    // Labels in order, because the entire marker layout rests on labels being positional.
    let expected_labels: Vec<&str> = probabilities.keys().map(String::as_str).collect();
    let actual_labels: Vec<&str> = got.probabilities.keys().map(String::as_str).collect();
    assert_eq!(
        expected_labels, actual_labels,
        "{where_q}: probability label order"
    );

    for (label, value) in probabilities {
        assert_close(
            value.as_f64().unwrap(),
            got.probability(label).unwrap(),
            PROB_TOLERANCE,
            &format!("{where_q}.probabilities[{label}]"),
        );
    }

    // Checked after the distribution: when the top two are close the argmax is the fragile part,
    // and the distribution mismatch is the more informative failure to report.
    assert_eq!(
        want["choice"].as_str().unwrap(),
        got.choice,
        "{where_q}: choice"
    );
    let sum: f64 = got.probabilities.values().sum();
    assert_close(1.0, sum, 1e-3, &format!("{where_q}: probabilities sum"));
}

pub fn assert_score(want: &Value, got: &ScoreAnswer, where_q: &str) {
    // Python's JSON keys both the legend and the distribution by the stringified level index.
    let legend = want["legend"].as_object().unwrap();
    assert_eq!(legend.len(), got.legend.len(), "{where_q}: legend length");
    for i in 0..got.legend.len() {
        let expected_level = &legend[&i.to_string()];
        assert_eq!(expected_level, &got.legend[i], "{where_q}: legend[{i}]");
    }

    let probabilities = want["probabilities"].as_object().unwrap();
    assert_eq!(
        probabilities.len(),
        got.probabilities.len(),
        "{where_q}: probabilities length"
    );
    for i in 0..got.probabilities.len() {
        assert_close(
            probabilities[&i.to_string()].as_f64().unwrap(),
            got.probabilities[i],
            PROB_TOLERANCE,
            &format!("{where_q}.probabilities[{i}]"),
        );
    }

    assert_close(
        want["score"].as_f64().unwrap(),
        got.score,
        SCORE_TOLERANCE,
        &format!("{where_q}.score"),
    );
}

pub fn assert_noul(want: &Value, got: &NoulAnswer, where_q: &str) {
    assert_close(
        want["noul"].as_f64().unwrap(),
        got.probability,
        PROB_TOLERANCE,
        &format!("{where_q}.noul"),
    );
}
