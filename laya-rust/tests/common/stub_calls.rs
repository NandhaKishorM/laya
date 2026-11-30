//! The forward passes the stub made, as Python's stub recorded them under `stub_calls`.

use laya::laya_engine::LayaEngine;
use laya::parity_stub::StubCall;
use serde_json::Value;

pub fn numbers(value: &Value) -> Vec<i64> {
    value
        .as_array()
        .expect("an array")
        .iter()
        .map(|n| n.as_i64().expect("an integer"))
        .collect()
}

/// One recorded call (the keys of Python's `_plan_session` log).
pub fn recorded_call(call: &Value) -> StubCall {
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

/// The calls a recorded case made, in order (none for a case refused before any forward pass).
pub fn recorded_calls(root: &Value) -> Vec<StubCall> {
    root["stub_calls"]
        .as_array()
        .expect("stub_calls")
        .iter()
        .map(recorded_call)
        .collect()
}

/// The calls the engine's stub made since [`LayaEngine::clear_parity_stub_calls`] are the recorded ones, exactly.
pub fn assert_stub_calls(engine: &LayaEngine, where_case: &str, root: &Value) {
    assert_eq!(
        recorded_calls(root),
        engine.parity_stub_calls(),
        "{where_case}: the stub's call log"
    );
}
