//! Replays one recorded `"kind": "long"` golden case on an engine, for the real-weights replay
//! (`predict_long_tests.rs`) and the model-free stub replay (`parity_stub_tests.rs`) alike: the
//! same options, the same checks of the windows and of the usage.

use super::golden_data;
use super::result_compare::assert_answers_match;
use laya::answers::{LayaResult, WindowInfo};
use laya::error::LayaError;
use laya::laya_engine::LayaEngine;
use laya::long_prediction::{LongOptions, window_budget};
use laya::python_json::PythonJson;
use laya::tokenization::{HfTokenizer, LayaTokenizer};
use serde_json::Value;

pub fn option_usize(options: &Value, name: &str) -> Option<usize> {
    options
        .get(name)
        .and_then(Value::as_u64)
        .map(|v| v as usize)
}

pub fn long_options(options: &Value) -> LongOptions {
    let mut built = LongOptions::new();
    built.window = option_usize(options, "window");
    built.stride = option_usize(options, "stride");
    built.batch_size = option_usize(options, "batch_size");
    built.aggregate = options
        .get("aggregate")
        .and_then(Value::as_str)
        .map(str::to_string);
    built.lang = golden_data::recorded_lang(options);
    built
}

pub fn expect_usize(value: &Value, what: &str) -> usize {
    value
        .as_u64()
        .unwrap_or_else(|| panic!("{what}: expected a non-negative integer, got {value}"))
        as usize
}

pub fn check_long_usage(where_case: &str, want: &Value, got: &LayaResult) {
    assert_eq!(
        expect_usize(&want["input_tokens"], "input_tokens") as u32,
        got.usage().input_tokens,
        "{where_case}: usage.input_tokens"
    );
    assert_eq!(
        expect_usize(&want["output_tokens"], "output_tokens") as u32,
        got.usage().output_tokens,
        "{where_case}: usage.output_tokens"
    );
    let scan = got
        .scan_usage()
        .unwrap_or_else(|| panic!("{where_case}: predict_long must report scan usage"));
    assert_eq!(
        expect_usize(&want["windows"], "windows"),
        scan.windows,
        "{where_case}: usage.windows"
    );

    let Some(state) = got.state_usage() else {
        // Only a call with no questions has no per-state diagnostics, and Python then omits them.
        for key in [
            "state_tokens",
            "state_tokens_dropped",
            "truncated",
            "truncated_questions",
        ] {
            assert!(
                want.get(key).is_none(),
                "{where_case}: usage.{key} missing from result"
            );
        }
        return;
    };
    assert_eq!(
        expect_usize(&want["state_tokens"], "state_tokens"),
        state.state_tokens,
        "{where_case}: usage.state_tokens"
    );
    assert_eq!(
        expect_usize(&want["state_tokens_dropped"], "state_tokens_dropped"),
        state.state_tokens_dropped,
        "{where_case}: usage.state_tokens_dropped"
    );
    // Python reports a bool for one pass and a count of truncated windows for a scan.
    let truncated = match &want["truncated"] {
        Value::Bool(b) => usize::from(*b),
        other => expect_usize(other, "truncated"),
    };
    assert_eq!(
        truncated, scan.truncated_windows,
        "{where_case}: usage.truncated"
    );
    assert_eq!(
        truncated > 0,
        state.truncated,
        "{where_case}: truncated flag"
    );
    let ids: Vec<&str> = want["truncated_questions"]
        .as_array()
        .unwrap()
        .iter()
        .map(|id| id.as_str().unwrap())
        .collect();
    let got_ids: Vec<&str> = state
        .truncated_questions
        .iter()
        .map(String::as_str)
        .collect();
    assert_eq!(ids, got_ids, "{where_case}: usage.truncated_questions");

    let want_options = want.get("options").and_then(Value::as_object);
    assert_eq!(
        want_options.map_or(0, |o| o.len()),
        state.options.len(),
        "{where_case}: usage.options count"
    );
    if let Some(want_options) = want_options {
        let want_ids: Vec<&str> = want_options.keys().map(String::as_str).collect();
        let got_ids: Vec<&str> = state.options.keys().map(String::as_str).collect();
        assert_eq!(want_ids, got_ids, "{where_case}: usage.options ids");
        for (id, expected) in want_options {
            let got = &state.options[id];
            assert_eq!(
                expect_usize(&expected["total"], "total"),
                got.total,
                "{where_case}/{id}: options.total"
            );
            assert_eq!(
                expect_usize(&expected["distinct"], "distinct"),
                got.distinct,
                "{where_case}/{id}: options.distinct"
            );
            assert_eq!(
                expected["tokens_per_option"].as_u64().map(|v| v as usize),
                got.tokens_per_option,
                "{where_case}/{id}: options.tokens_per_option"
            );
        }
    }
}

pub fn check_windows(where_case: &str, want: &Value, got: &LayaResult) {
    let answers = want["answers"].as_object().unwrap();
    for (id, expected) in answers {
        let answer = got
            .get(id)
            .unwrap_or_else(|| panic!("{where_case}/{id}: missing answer"));
        match expected.get("window") {
            Some(window) => assert_eq!(
                Some(WindowInfo {
                    index: expect_usize(&window["index"], "index"),
                    token_start: expect_usize(&window["token_start"], "token_start"),
                    token_end: expect_usize(&window["token_end"], "token_end"),
                    count: expect_usize(&window["count"], "count"),
                }),
                answer.window(),
                "{where_case}/{id}: window attribution"
            ),
            None => assert_eq!(
                None,
                answer.window(),
                "{where_case}/{id}: single-pass answer must carry no window"
            ),
        }
    }
}

/// A recorded long success case. `after_scan` runs right after `predict_long` returns, before the one-pass
/// check below makes its own `predict` call, so a caller that counts the engine's forward passes can read
/// the scan's alone.
pub fn check_long_case(
    engine: &LayaEngine,
    where_case: &str,
    root: &Value,
    after_scan: &mut dyn FnMut(),
) {
    let state = root["state"].clone();
    let questions = golden_data::build_questions(&root["questions"])
        .unwrap_or_else(|e| panic!("{where_case}: {e}"));
    let options = &root["options"];
    let got = engine
        .predict_long(state.clone(), &questions, &long_options(options))
        .unwrap_or_else(|e| panic!("{where_case}: predict_long failed: {e}"));
    after_scan();
    let expected = &root["result"];

    // The SDK keeps its own model identifier instead of the ONNX agent's suffix.
    assert_eq!("laya-rl-agent-onnx", expected["model"].as_str().unwrap());
    assert_eq!("laya-rl-agent", got.model(), "{where_case}: model");
    check_long_usage(where_case, &expected["usage"], &got);
    assert_answers_match(where_case, expected, &got);
    check_windows(where_case, expected, &got);

    // These comparisons pin token offsets, decoder cleanup and special-token retention
    // independently of model probabilities (a dropped token could otherwise round away).
    let artifacts = engine.artifacts();
    let tokenizer = HfTokenizer::from_file_with_config(
        &artifacts.tokenizer_path,
        artifacts.tokenizer_config_path.as_deref(),
    )
    .unwrap_or_else(|e| panic!("{where_case}: tokenizer: {e}"));
    let mask_token = tokenizer.special().mask_token.clone();
    let state_ids = tokenizer
        .encode(&PythonJson::state(&state).replace(&mask_token, " "))
        .unwrap();
    assert_eq!(
        expect_usize(&root["state_tokens"], "state_tokens"),
        state_ids.len(),
        "{where_case}: state token count"
    );
    let config = engine.config();
    let budget = window_budget(
        &tokenizer,
        &questions,
        config.max_len,
        config.head_max_len,
        option_usize(options, "window").unwrap_or(0),
        option_usize(options, "stride").unwrap_or(0),
    )
    .unwrap_or_else(|e| panic!("{where_case}: window_budget: {e}"));
    assert_eq!(
        expect_usize(&root["effective_window"], "effective_window"),
        budget.window,
        "{where_case}: effective window"
    );
    assert_eq!(
        expect_usize(&root["effective_stride"], "effective_stride"),
        budget.stride,
        "{where_case}: effective stride"
    );
    assert_eq!(
        expect_usize(&root["effective_room"], "effective_room"),
        budget.room,
        "{where_case}: effective room"
    );
    for window in root["windows"].as_array().unwrap() {
        let start = expect_usize(&window["token_start"], "token_start");
        let end = expect_usize(&window["token_end"], "token_end");
        assert_eq!(
            window["text"].as_str().unwrap(),
            tokenizer.decode(&state_ids[start..end]).unwrap(),
            "{where_case}: decoded window {start}..{end}"
        );
    }

    let windows = got.scan_usage().unwrap().windows;
    match root["name"].as_str().unwrap() {
        "long_exact_limit" => {
            assert_eq!(
                budget.window,
                state_ids.len(),
                "{where_case}: state at limit"
            );
            assert_eq!(1, windows, "{where_case}: exact-limit state is one pass");
        }
        "long_room_fast_path" => {
            assert!(
                state_ids.len() > budget.window,
                "{where_case}: state must exceed the default window"
            );
            assert_eq!(budget.room, state_ids.len(), "{where_case}: state at room");
            assert_eq!(1, windows, "{where_case}: room-sized state is one pass");
        }
        _ => {}
    }

    if windows == 1 && !questions.is_empty() {
        // The one-pass shortcut is the ordinary predict path, so it must agree with it exactly,
        // with the same language (Python's predict_long passes lang to system_one).
        let mut one_pass = laya::predict_options::PredictOptions::new();
        if let Some(lang) = root["options"]["lang"].as_str() {
            one_pass = one_pass.lang(lang);
        }
        let plain = engine
            .predict_with_options(state, &questions, &one_pass)
            .expect("plain predict");
        assert_eq!(plain.usage(), got.usage(), "{where_case}: one-pass usage");
        for id in questions.ids() {
            assert_eq!(
                plain[id].confidence(),
                got[id].confidence(),
                "{where_case}/{id}: one-pass confidence"
            );
            assert_eq!(
                plain[id].answer_confidence(),
                got[id].answer_confidence(),
                "{where_case}/{id}: one-pass answer_confidence"
            );
            assert_eq!(
                plain[id].action(),
                got[id].action(),
                "{where_case}/{id}: one-pass action"
            );
        }
    }
}

/// A recorded long error case: `predict_long` must fail with Python's error.
pub fn check_long_error_case(engine: &LayaEngine, where_case: &str, root: &Value) {
    let questions = golden_data::build_questions(&root["questions"])
        .unwrap_or_else(|e| panic!("{where_case}: {e}"));
    let error = engine
        .predict_long(
            root["state"].clone(),
            &questions,
            &long_options(&root["options"]),
        )
        .expect_err(&format!("{where_case}: expected predict_long to fail"));
    let expected_message = root["error_message"].as_str().unwrap();
    let actual_message = error.to_string();
    assert!(
        actual_message.starts_with(expected_message),
        "{where_case}: error message mismatch
  python: {expected_message}
  rust:   {actual_message}"
    );
    let name = root["name"].as_str().unwrap();
    let right_variant = match name {
        "long_invalid_aggregate" => matches!(error, LayaError::UnsupportedAggregate(_)),
        // Python's ValueError text, whole, raised before the window budget is planned.
        _ if golden_data::is_question_check_error(expected_message) => {
            assert_eq!(
                expected_message, actual_message,
                "{where_case}: error message"
            );
            matches!(error, LayaError::InvalidQuestion(_))
        }
        _ => matches!(error, LayaError::InvalidWindow(_)),
    };
    assert!(
        right_variant,
        "{where_case}: wrong error variant: {error:?}"
    );
}
