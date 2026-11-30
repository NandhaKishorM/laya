//! The shortlist driving an engine end to end, for all three checkpoints, on the model-free stub
//! (`laya::parity_stub`, see `parity_stub_tests`). Ports the `shortlist_many_options` golden case
//! (`"kind": "shortlist"` in each checkpoint's `index.json`, kept out of the ordinary predict-parity
//! cases by the `golden_data` fix described in the routing-port notes).
//!
//! The goldens in `tests/golden-stub` come from Python's `predict_shortlist` over the same stub, so
//! the reduction and the answer are compared exactly as they were with real weights, and the stub's
//! call log pins what the engine fed it.
//!
//! Run with `cargo test --features parity-stub --test shortlist_end_to_end_tests`.
#![cfg(feature = "parity-stub")]

mod common;

use common::golden_data::{CheckpointGoldenData, build_questions};
use common::shortlist_replay::check_shortlist_case;
use common::stub_calls::assert_stub_calls;
use common::{engines, hashing_embedder};
use laya::laya_options::LayaCheckpoint;
use laya::laya_shortlist::LayaShortlist;

#[test]
fn shortlist_predict_matches_the_recorded_result_for_every_checkpoint() {
    let mut checked_any = false;

    for checkpoint in engines::checkpoints() {
        let Some(engine) = engines::load_stub(checkpoint) else {
            continue;
        };
        let golden = CheckpointGoldenData::for_stub_checkpoint(checkpoint.subdir());
        if !golden.available() {
            eprintln!("skip: no stub golden data for '{}'", checkpoint.subdir());
            continue;
        }

        for case_info in golden.shortlist_cases() {
            checked_any = true;
            let root = golden.load_case(&case_info);
            let where_case = format!("{}/{case_info}", checkpoint.subdir());
            engine.clear_parity_stub_calls();
            check_shortlist_case(&engine, &where_case, &root);
            assert_stub_calls(&engine, &where_case, &root);
        }
    }

    if !checked_any {
        eprintln!(
            "skip: no shortlist stub golden data + checkpoint tokenizers found for any checkpoint"
        );
    }
}

/// Sanity check that every checkpoint's shortlist case actually reduced from 40 to 20 options
/// (the number the plan's combined-sample section names), not some other pair that happens to
/// still pass the assertions above.
#[test]
fn shortlist_many_options_case_shape_is_forty_reduced_to_twenty() {
    if !common::test_artifacts::is_selected(LayaCheckpoint::Multilingual) {
        return;
    }
    let Some(engine) = engines::load_stub(LayaCheckpoint::Multilingual) else {
        return;
    };
    let golden = CheckpointGoldenData::for_stub_checkpoint(LayaCheckpoint::Multilingual.subdir());
    if !golden.available() {
        eprintln!("skip: no stub golden data for 'multilingual'");
        return;
    }
    let Some(case_info) = golden.shortlist_cases().into_iter().next() else {
        eprintln!("skip: no shortlist case recorded");
        return;
    };
    let root = golden.load_case(&case_info);
    let full_questions = build_questions(&root["questions"]).expect("build questions");
    assert_eq!(root["shortlist_k"].as_u64().unwrap(), 20);
    let result = LayaShortlist::predict(
        &engine,
        root["state"].clone(),
        &full_questions,
        hashing_embedder::embed,
        20,
    )
    .expect("predict");
    let meta = &result.shortlist().unwrap()["intent"];
    assert_eq!(meta.n, 40);
    assert_eq!(meta.k, 20);
    assert_eq!(meta.labels.len(), 20);
}
