//! The named subset of golden cases replayed with real weights. The split ONNX layout
//! (`encoder.onnx` + `head.onnx`) replays only the subset; the fused layout replays every case,
//! except the batch family, which replays only the subset on both layouts (the rest of the batch
//! cases run on the model-free stub, see `parity_stub_tests.rs`).
//!
//! The names live in `real_weights_subset.json`, the one source this module and
//! `tools/dump_golden.py` (which records only the subset's batch cases with real weights) both read.
//!
//! Rationale: the split replay re-ran every golden a second time for a property that is about
//! artifact loading rather than batch semantics (maintainer's remark on PR #1359,
//! <https://github.com/NandhaKishorM/laya/pull/1359#issuecomment-6400726102>). What is specific to
//! the split layout is the encoder-to-head handoff (hidden states, marker positions, masks), so
//! the subset keeps every question type (choice, score, noul), both batch shapes (one row, and a
//! padded multi-row batch of states of different widths), a max_len-truncated row, the marker axis
//! at its smallest and largest, and long-document windows. Every checkpoint replays all of them,
//! with the same tolerances as the fused replay.
//!
//! Cases outside the subset are left out of the split loops, never skipped, so the skip guard keeps
//! its meaning; a subset case whose split artifacts are missing still prints the `skip:` line from
//! [`super::engines::load_split`] and so still fails the guard. The .NET SDK keeps the identical
//! list in `laya-dotnet/tests/Laya.Tests/SplitLayoutSubset.cs`.

use super::golden_data::GoldenCaseInfo;
use serde_json::Value;

/// Every subset case as (golden family, case name), in the file's order. The family is the one the
/// case is recorded in (`--family` of tools/dump_golden.py).
pub fn expected() -> Vec<(String, String)> {
    let doc: Value = serde_json::from_str(include_str!("../real_weights_subset.json"))
        .expect("real_weights_subset.json is valid JSON");
    doc["cases"]
        .as_array()
        .expect("real_weights_subset.json holds a `cases` array")
        .iter()
        .map(|case| {
            let text = |key: &str| {
                case[key]
                    .as_str()
                    .unwrap_or_else(|| panic!("a subset case without `{key}`"))
                    .to_string()
            };
            (text("family"), text("name"))
        })
        .collect()
}

/// The subset's case names.
pub fn names() -> Vec<String> {
    expected().into_iter().map(|(_, name)| name).collect()
}

/// Whether `case` is in the subset.
pub fn contains(case: &GoldenCaseInfo) -> bool {
    names().contains(&case.name)
}

/// Every case: the fused layout's replay of the families that are not cut to the subset.
pub fn all(_case: &GoldenCaseInfo) -> bool {
    true
}
