//! Replays one recorded `"kind": "batch"` golden case on an engine, for the real-weights replay
//! (`predict_batch_tests.rs`) and the model-free stub replay (`parity_stub_tests.rs`) alike: the
//! same options, the same tolerances, the same error expectations.

use super::golden_data;
use super::result_compare::{assert_result_matches, assert_state_usage_matches};
use laya::batch_prediction::BatchOptions;
use laya::error::LayaError;
use laya::laya_engine::LayaEngine;
use serde_json::{Value, json};

pub fn batch_options(options: &Value) -> BatchOptions {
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

pub fn check_batch_case(engine: &LayaEngine, where_case: &str, root: &Value) {
    let states = root["states"].as_array().expect("states");
    let questions = golden_data::build_questions(&root["questions"])
        .unwrap_or_else(|e| panic!("{where_case}: {e}"));
    let options = batch_options(&root["options"]);
    let got = engine
        .predict_batch(states, &questions, &options)
        .unwrap_or_else(|e| panic!("{where_case}: predict_batch failed: {e}"));
    let expected = root["results"].as_array().expect("results");
    assert_eq!(expected.len(), got.len(), "{where_case}: result count");

    for (index, (want, result)) in expected.iter().zip(&got).enumerate() {
        let where_state = format!("{where_case}[{index}]");
        // The SDK keeps its own model identifier instead of the ONNX agent's suffix.
        assert_eq!("laya-rl-agent-onnx", want["model"].as_str().unwrap());
        if questions.is_empty() {
            assert_eq!("laya-rl-agent", result.model(), "{where_state}: model");
            assert!(result.ids().is_empty(), "{where_state}: no answers");
            assert!(
                result.state_usage().is_none(),
                "{where_state}: no state usage"
            );
            assert_eq!(
                0,
                result.usage().input_tokens,
                "{where_state}: input_tokens"
            );
            assert_eq!(
                0,
                result.usage().output_tokens,
                "{where_state}: output_tokens"
            );
            assert_eq!(
                want["usage"].as_object().unwrap().len(),
                2,
                "{where_state}: usage keys"
            );
        } else {
            // The batch goldens come from Python's ONNXAgent, whose family tag is
            // "laya-rl-agent-onnx"; this crate keeps the tag of Python's Agent (and of the
            // plain goldens), "laya-rl-agent", for predict and predict_batch alike.
            assert_eq!(
                "laya-rl-agent-onnx", want["model"],
                "{where_state}: golden model"
            );
            assert_eq!("laya-rl-agent", result.model(), "{where_state}: model");
            let mut want = want.clone();
            want["model"] = json!("laya-rl-agent");
            assert_result_matches(&where_state, &want, result);
            assert_state_usage_matches(&where_state, &want, result);
        }
    }
}

/// A recorded `"kind": "batch"` error case: `predict_batch` must fail with Python's error.
pub fn check_batch_error_case(engine: &LayaEngine, where_case: &str, root: &Value) {
    let questions = golden_data::build_questions(&root["questions"])
        .unwrap_or_else(|e| panic!("{where_case}: {e}"));
    let states = root["states"].as_array().expect("states");
    let error = engine
        .predict_batch(states, &questions, &batch_options(&root["options"]))
        .expect_err(&format!("{where_case}: expected predict_batch to fail"));
    // Python's TypeError is the refused null state; its ValueError is a question whose
    // options do not fit, which Rust reports as NoMarkers with the same leading text.
    let message = root["error_message"].as_str().unwrap();
    match root["error_type"].as_str().unwrap() {
        "TypeError" => {
            assert!(
                matches!(error, LayaError::InvalidState(_)),
                "{where_case}: wrong error variant: {error:?}"
            );
            assert_eq!(message, error.to_string(), "{where_case}");
        }
        "ValueError" if root["options"].get("min_confidence").is_some() => {
            // A rejected threshold: Python's text, whole, checked before any state.
            assert!(
                matches!(error, LayaError::InvalidMinConfidence(_)),
                "{where_case}: wrong error variant: {error:?}"
            );
            assert_eq!(message, error.to_string(), "{where_case}");
        }
        "ValueError" if golden_data::is_question_check_error(message) => {
            // An invalid `option_order`: Python's text, whole, naming the question.
            assert!(
                matches!(error, LayaError::InvalidQuestion(_)),
                "{where_case}: wrong error variant: {error:?}"
            );
            assert_eq!(message, error.to_string(), "{where_case}");
        }
        "ValueError" => {
            assert!(
                matches!(error, LayaError::NoMarkers { .. }),
                "{where_case}: wrong error variant: {error:?}"
            );
            assert!(
                error.to_string().starts_with(message),
                "{where_case}: python: {message}\n  rust:   {error}"
            );
        }
        other => panic!("{where_case}: unexpected error type {other}"),
    }
}
