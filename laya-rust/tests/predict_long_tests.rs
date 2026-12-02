//! `predict_long`: the model-free pieces (router capability check, tokenizer trait default) and the
//! model-backed parity of the recorded `"kind": "long"` golden cases of the real-weights subset
//! (`common::split_subset`); the other long cases, and the refusals, run on the stub
//! (`parity_stub_tests`) through the same checks (`common::long_replay`).
//!
//! The goldens come from the genuine `ONNXAgent.predict_long` over the same ONNX graph. Besides the
//! answers, window attribution and usage, the cases record the tokenized state length, the
//! effective window/stride/room and each window's decoded text, which pin the token offsets, the
//! decoder's special-token retention and the budget arithmetic independently of rounded scores.
//!
//! Run with `LAYA_ONNX_ROOT` (and `LAYA_ONNX_SPLIT_ROOT` for the split layout) set and
//! `--test-threads=1`, as for the other model-backed tests.

mod common;

use common::engines;
use common::golden_data::CheckpointGoldenData;
use common::long_replay::check_long_case;
use common::stub_tokenizer::StubTokenizer;
use laya::answers::{LayaResult, Usage};
use laya::error::LayaError;
use laya::laya_engine::LayaEngine;
use laya::laya_options::LayaCheckpoint;
use laya::laya_router::{LayaPredictor, LayaRouter, LayaRouterOptions};
use laya::long_prediction::LongOptions;
use laya::questions::{Question, QuestionSet};
use laya::tokenization::LayaTokenizer;
use serde_json::Value;
use std::collections::HashMap;
use std::sync::Arc;

// ---------------------------------------------------------------------- model-free

#[test]
fn a_tokenizer_without_decode_reports_it_instead_of_breaking_the_trait() {
    // `StubTokenizer` implements only the required methods; `decode` is the trait's default.
    let error = StubTokenizer::new().decode(&[1, 2, 3]).unwrap_err();
    assert!(matches!(error, LayaError::Tokenizer(_)), "got {error:?}");
}

struct EncodeOnlyPredictor;

impl LayaPredictor for EncodeOnlyPredictor {
    fn predict(&self, _state: Value, questions: &QuestionSet) -> laya::Result<LayaResult> {
        Ok(LayaResult::new(
            "fake",
            questions.ids().map(String::from).collect(),
            HashMap::new(),
            Usage::default(),
        ))
    }
}

#[test]
fn a_router_never_silently_truncates_through_a_predictor_without_predict_long() {
    let router = LayaRouter::with_factory(LayaRouterOptions::default(), |_, _| {
        Ok(Arc::new(EncodeOnlyPredictor) as Arc<dyn LayaPredictor>)
    })
    .expect("router with a fake factory");
    let questions = QuestionSet::new()
        .with("flag", Question::noul("Is it?", Value::Null, Value::Null))
        .unwrap();

    let error = router
        .predict_long(
            "some state",
            &questions,
            &LongOptions::new(),
            Some("en"),
            None,
            None,
        )
        .unwrap_err();
    assert!(
        matches!(error, LayaError::NotSupported(_)),
        "expected NotSupported, got {error:?}"
    );
    assert!(error.to_string().contains("no predict_long"), "{error}");
}

#[test]
fn long_options_treat_zero_like_unset_and_take_chained_setters() {
    let options = LongOptions::new().window(64).stride(32).batch_size(2);
    assert_eq!(options.window, Some(64));
    assert_eq!(options.stride, Some(32));
    assert_eq!(options.batch_size, Some(2));
    assert_eq!(options.aggregate, None);
    assert_eq!(LongOptions::default(), LongOptions::new());
}

// ---------------------------------------------------------------------- model-backed parity

fn run_success_cases(
    load: fn(LayaCheckpoint) -> Option<LayaEngine>,
    only: fn(&common::golden_data::GoldenCaseInfo) -> bool,
    label: &str,
    unavailable: &str,
) {
    let mut checked_any = false;
    for checkpoint in engines::checkpoints() {
        let Some(engine) = load(checkpoint) else {
            continue;
        };
        let golden = CheckpointGoldenData::for_checkpoint(checkpoint.subdir());
        if !golden.available() {
            eprintln!("skip: no golden data for '{}'", checkpoint.subdir());
            continue;
        }
        for case in golden.long_cases().into_iter().filter(only) {
            checked_any = true;
            let root = golden.load_case(&case);
            check_long_case(
                &engine,
                &format!("{}/{case}{label}", checkpoint.subdir()),
                &root,
                &mut || {},
            );
        }
    }
    if !checked_any {
        eprintln!("skip: {unavailable}");
    }
}

#[test]
fn reproduces_the_recorded_long_predictions() {
    run_success_cases(
        engines::load,
        common::split_subset::contains,
        "",
        "no long golden data + artifacts found for any checkpoint",
    );
}

#[test]
fn reproduces_the_recorded_long_predictions_for_the_split_layout() {
    // The same subset as the fused test above (see `common::split_subset`).
    run_success_cases(
        engines::load_split,
        common::split_subset::contains,
        " (split layout)",
        "no split-layout ONNX artifacts + long golden data found for any checkpoint",
    );
}

// ---------------------------------------------------------------------- deferred config types

/// Hard-links every file under `from` into `to` (the weights are over a gigabyte), copying only
/// files small enough that a copy is harmless when linking is not possible.
fn link_tree(from: &std::path::Path, to: &std::path::Path) {
    std::fs::create_dir_all(to).unwrap();
    for entry in std::fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let (source, target) = (entry.path(), to.join(entry.file_name()));
        if source.is_dir() {
            link_tree(&source, &target);
        } else if std::fs::hard_link(&source, &target).is_err() {
            let size = std::fs::metadata(&source).unwrap().len();
            assert!(
                size < 64 * 1024 * 1024,
                "cannot hard-link {} ({size} bytes) into the scratch checkpoint",
                source.display()
            );
            std::fs::copy(&source, &target).unwrap();
        }
    }
}

struct ScratchDir(std::path::PathBuf);

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Checkpoint configs whose `max_len` / `head_max_len` / `temperature` Python reads loosely. A
/// wrongly typed or negative length is refused when the engine is created, with the `TypeError`
/// text Python raises at the first prediction; a `temperature` list shorter than three loads and
/// fails with Python's `IndexError` for a question type whose index it lacks; a longer one is
/// fine. The messages were produced by Python's `common.build_sequence` and `_decode_answers`.
#[test]
fn config_lengths_and_temperatures_are_refused_or_deferred_as_agreed() {
    if !common::test_artifacts::is_selected(LayaCheckpoint::English) {
        return;
    }
    let Some(source) = common::test_artifacts::locate(LayaCheckpoint::English).filter(|dir| {
        dir.join("model.onnx").is_file() && dir.join("tokenizer").join("tokenizer.json").is_file()
    }) else {
        eprintln!("skip: no ONNX artifacts for 'english'; set LAYA_ONNX_ROOT");
        return;
    };
    let config_text = std::fs::read_to_string(source.join("rl_agent_config.json")).unwrap();
    let questions = QuestionSet::new()
        .with(
            "flag",
            Question::noul("Is it urgent?", Value::Null, Value::Null),
        )
        .unwrap();
    let scratch = ScratchDir(
        std::env::temp_dir().join(format!("laya-deferred-length-{}", std::process::id())),
    );
    let operand =
        |kind: &str| format!("TypeError: unsupported operand type(s) for -: '{kind}' and 'int'");
    let make = |change: Option<(&str, Value)>| {
        let _ = std::fs::remove_dir_all(&scratch.0);
        link_tree(&source, &scratch.0);
        let config_path = scratch.0.join("rl_agent_config.json");
        std::fs::remove_file(&config_path).unwrap();
        let mut config: Value = serde_json::from_str(&config_text).unwrap();
        if let Some((key, value)) = change {
            config[key] = value;
        }
        std::fs::write(&config_path, serde_json::to_string(&config).unwrap()).unwrap();
        LayaEngine::from_directory(&scratch.0)
    };

    // Refused at create / from_directory.
    let refused = [
        (("max_len", Value::from("512")), operand("str")),
        (("head_max_len", Value::Null), operand("NoneType")),
        (
            ("max_len", Value::from(300.5)),
            "TypeError: slice indices must be integers or None or have an __index__ method"
                .to_string(),
        ),
        (
            ("max_len", Value::from(-5)),
            "max_len=-5: must be a non-negative integer".to_string(),
        ),
    ];
    for (change, expected) in refused {
        match make(Some(change)) {
            Err(LayaError::InvalidConfig(got)) => assert_eq!(expected, got),
            Err(other) => panic!("expected InvalidConfig({expected}), got {other:?}"),
            Ok(_) => panic!("expected InvalidConfig({expected}), but the engine loaded"),
        }
    }

    // Loads; the short temperature list fails predict and predict_long (a noul question needs
    // index 2); a longer list and the shipped config predict normally.
    let cases = [
        (
            Some(("temperature", serde_json::json!([1.0]))),
            Some("IndexError: list index out of range"),
        ),
        (
            Some(("temperature", serde_json::json!([1.0, 1.0, 1.0, 9.0]))),
            None,
        ),
        (None, None),
    ];
    for (change, expected) in cases {
        let engine = make(change).expect("these configs load");
        let predicted = engine.predict("Please refund my order.", &questions);
        let scanned =
            engine.predict_long("Please refund my order.", &questions, &LongOptions::new());
        match expected {
            Some(message) => {
                for outcome in [predicted, scanned] {
                    match outcome {
                        Err(LayaError::InvalidConfig(got)) => assert_eq!(message, got),
                        other => panic!("expected InvalidConfig({message}), got {other:?}"),
                    }
                }
            }
            None => {
                predicted.expect("predicts normally");
                scanned.expect("scans normally");
            }
        }
        drop(engine);
    }
}
