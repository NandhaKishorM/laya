//! The model-free parity lane: `predict_batch` over the stub session of `laya::parity_stub`, which
//! is Go's stub (`laya-go/scripts/gen_go_fixtures.py`, `_plan_session`) ported. Run with
//! `cargo test --features parity-stub --test parity_stub_tests`.
//!
//! The goldens in `tests/golden-stub` come from the genuine `ONNXAgent.predict_batch` over that same
//! stub (`tools/regen_golden.py --stub`), so every logit the engine feeds its post-processing is
//! bit-identical to the one Python got. What can differ is then only what the engine does around
//! the forward pass: tokenization, collation, chunking, ordering and the answers. The recorded call
//! log (rows, padded length, markers and per-row checksums of each run) pins that exactly.
//!
//! A run needs only each checkpoint's `rl_agent_config.json` and tokenizer (`LAYA_ONNX_ROOT`, or an
//! `onnx/<checkpoint>` directory found by walking up), never a graph.
#![cfg(feature = "parity-stub")]

mod common;

use common::batch_replay::{check_batch_case, check_batch_error_case};
use common::engines;
use common::golden_data::{CheckpointGoldenData, golden_stub_base_dir};
use laya::collator::CollatedBatch;
use laya::parity_stub::{ParityStub, StubCall};
use serde_json::Value;

fn numbers(value: &Value) -> Vec<i64> {
    value
        .as_array()
        .expect("an array")
        .iter()
        .map(|n| n.as_i64().expect("an integer"))
        .collect()
}

fn rows<T>(value: &Value, cell: impl Fn(&Value) -> T) -> Vec<Vec<T>> {
    value
        .as_array()
        .expect("an array of rows")
        .iter()
        .map(|row| row.as_array().expect("a row").iter().map(&cell).collect())
        .collect()
}

fn recorded_call(call: &Value) -> StubCall {
    let count = |key: &str| call[key].as_u64().expect(key) as usize;
    StubCall {
        rows: count("rows"),
        length: count("length"),
        markers: count("markers"),
        id_sums: numbers(&call["id_sums"]),
        tokens: numbers(&call["tokens"]),
        marker_sums: numbers(&call["marker_sums"]),
        qtypes: numbers(&call["qtypes"]),
    }
}

fn recorded_calls(root: &Value) -> Vec<StubCall> {
    root["stub_calls"]
        .as_array()
        .expect("stub_calls")
        .iter()
        .map(recorded_call)
        .collect()
}

fn flatten<T>(rows: Vec<Vec<T>>) -> Vec<T> {
    rows.into_iter().flatten().collect()
}

/// Feeds the stub fixed id, mask and marker rows and compares what it answers, and what it logs,
/// with what Go's stub (imported by the generator, not copied) answered.
#[test]
fn the_stub_answers_what_gos_stub_answered() {
    let path = golden_stub_base_dir().join("stub_port.json");
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
    let vectors: Value = serde_json::from_str(&text).expect("stub_port.json");
    let vectors = vectors.as_array().expect("an array of feeds");
    assert!(vectors.len() >= 5, "only {} recorded feeds", vectors.len());

    for vector in vectors {
        let name = vector["name"].as_str().expect("name");
        let ids = rows(&vector["input_ids"], |n| n.as_i64().unwrap());
        let batch = CollatedBatch {
            count: ids.len(),
            sequence_length: ids[0].len(),
            marker_count: vector["marker_pos"][0].as_array().unwrap().len(),
            input_ids: flatten(ids),
            attention_mask: flatten(rows(&vector["attention_mask"], |n| n.as_i64().unwrap())),
            marker_pos: flatten(rows(&vector["marker_pos"], |n| n.as_i64().unwrap())),
            marker_mask: flatten(rows(&vector["marker_mask"], |b| b.as_bool().unwrap())),
            qtype: numbers(&vector["qtype"]),
            marker_counts: Vec::new(),
            input_tokens: 0,
        };
        let mut stub = ParityStub::new();
        let output = stub.run(&batch);

        // Exact: both sides are an integer over 8 in f32, and the JSON holds the f32 value.
        let want_logits: Vec<f32> =
            flatten(rows(&vector["logits"], |n| n.as_f64().unwrap() as f32));
        let want_acts: Vec<f32> =
            flatten(rows(&vector["act_logits"], |n| n.as_f64().unwrap() as f32));
        assert_eq!(want_logits, output.logits, "{name}: logits");
        assert_eq!(want_acts, output.act_logits, "{name}: act_logits");
        assert_eq!(
            &[recorded_call(&vector["call"])],
            stub.calls(),
            "{name}: call log"
        );
    }
}

/// The cases the real-weights replay no longer runs are all recorded for every checkpoint, so
/// moving them to the stub drops none: the subset's batch cases, the min_confidence and the
/// per-language cases, and the refusals.
#[test]
fn the_stub_goldens_hold_every_batch_case_the_real_replay_does_not_run() {
    let subset: Vec<String> = common::split_subset::expected()
        .into_iter()
        .filter(|(family, _)| family == "batch")
        .map(|(_, name)| name)
        .collect();
    assert!(!subset.is_empty());
    for checkpoint in engines::checkpoints() {
        let golden = CheckpointGoldenData::for_stub_checkpoint(checkpoint.subdir());
        assert!(
            golden.available(),
            "no stub golden index for '{}'; run tools/regen_golden.py --stub",
            checkpoint.subdir()
        );
        let index = golden.index();
        let named = |name: &str| index.iter().any(|case| case.name == name);
        for name in subset.iter().map(String::as_str).chain([
            "batch_min_confidence_invalid",
            "batch_lang_region_tag",
            "batch_budget_max_len",
            "batch_options_exceed_head",
        ]) {
            assert!(named(name), "{}: no stub case {name}", checkpoint.subdir());
        }
        assert!(
            index
                .iter()
                .all(|case| case.kind.as_deref() == Some("batch"))
        );
        assert!(index.iter().any(|case| case.expects_error));
        assert!(
            !golden.lang_table().is_empty(),
            "{}: the recorded lang_temperatures",
            checkpoint.subdir()
        );
    }
}

/// Every recorded batch case, ok and error, for every checkpoint: the answers within the tolerance
/// of the real-weights replay (`common::batch_replay`), the error as Python raised it, and the
/// stub's call log exactly.
#[test]
fn replays_every_recorded_stub_batch_case() {
    let mut replayed = 0;
    for checkpoint in engines::checkpoints() {
        let Some(plain) = engines::load_stub(checkpoint) else {
            continue;
        };
        let mut calibrated: Option<laya::laya_engine::LayaEngine> = None;
        let golden = CheckpointGoldenData::for_stub_checkpoint(checkpoint.subdir());
        if !golden.available() {
            eprintln!("skip: no stub golden data for '{}'", checkpoint.subdir());
            continue;
        }
        for case in golden.index() {
            let root = golden.load_case(&case);
            let where_case = format!("{}/{case}", checkpoint.subdir());
            let engine = if engines::recorded_with_calibration(&root) {
                engines::assert_fixture_is_the_recorded_file(&root);
                calibrated.get_or_insert_with(|| {
                    engines::load_stub_with(checkpoint, true).expect("the plain stub engine loaded")
                })
            } else {
                &plain
            };
            engine.clear_parity_stub_calls();
            if case.expects_error {
                check_batch_error_case(engine, &where_case, &root);
            } else {
                check_batch_case(engine, &where_case, &root);
            }
            assert_eq!(
                recorded_calls(&root),
                engine.parity_stub_calls(),
                "{where_case}: the stub's call log"
            );
            replayed += 1;
        }
    }
    if replayed == 0 {
        eprintln!(
            "skip: no stub batch golden data + checkpoint tokenizers found for any checkpoint"
        );
    }
}
