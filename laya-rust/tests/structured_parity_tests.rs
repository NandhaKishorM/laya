//! Tier 2: `decide` and `decide_batch` on the real engine against what the genuine
//! `ONNXAgent.decide` / `decide_batch` recorded: the values and details of every case that
//! returns a result, and the refusals (with Python's text) of every case that raises.
//!
//! Run with `LAYA_ONNX_ROOT` set and `--test-threads=1`, as for the other model-backed tests.

mod common;

use common::engines;
use common::golden_data::CheckpointGoldenData;
use common::structured_replay::{check_decide_case, check_decide_error_case};

#[test]
fn reproduces_the_recorded_decisions() {
    let mut checked_any = false;
    for checkpoint in engines::checkpoints() {
        let Some(engine) = engines::load(checkpoint) else {
            continue;
        };
        let golden = CheckpointGoldenData::for_checkpoint(checkpoint.subdir());
        if !golden.available() {
            eprintln!("skip: no golden data for '{}'", checkpoint.subdir());
            continue;
        }
        for case in golden.decide_cases() {
            checked_any = true;
            let root = golden.load_case(&case);
            check_decide_case(&engine, &format!("{}/{case}", checkpoint.subdir()), &root);
        }
    }
    if !checked_any {
        eprintln!("skip: no decide golden data + artifacts found for any checkpoint");
    }
}

#[test]
fn refuses_the_decisions_python_refuses() {
    let mut checked_any = false;
    for checkpoint in engines::checkpoints() {
        let Some(engine) = engines::load(checkpoint) else {
            continue;
        };
        let golden = CheckpointGoldenData::for_checkpoint(checkpoint.subdir());
        if !golden.available() {
            continue;
        }
        for case in golden.decide_error_cases() {
            checked_any = true;
            let root = golden.load_case(&case);
            check_decide_error_case(&engine, &format!("{}/{case}", checkpoint.subdir()), &root);
        }
    }
    if !checked_any {
        eprintln!("skip: no decide error golden data + artifacts found for any checkpoint");
    }
}
