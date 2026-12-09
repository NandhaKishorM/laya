//! Replays one recorded `"kind": "shortlist"` golden case (`shortlist_many_options`) on an engine: the
//! hashing-embedder shortlist reduces a 40-option choice question, then the engine answers it.

use super::{golden_data, hashing_embedder, result_compare};
use laya::laya_engine::LayaEngine;
use laya::laya_shortlist::LayaShortlist;
use serde_json::Value;

pub fn check_shortlist_case(engine: &LayaEngine, where_case: &str, root: &Value) {
    let state = root["state"].clone();
    let full_questions = golden_data::build_questions(&root["questions"])
        .unwrap_or_else(|e| panic!("{where_case}: build full questions: {e}"));
    let k = root["shortlist_k"]
        .as_u64()
        .unwrap_or_else(|| panic!("{where_case}: missing 'shortlist_k'")) as usize;

    let result = LayaShortlist::predict(engine, state, &full_questions, hashing_embedder::embed, k)
        .unwrap_or_else(|e| panic!("{where_case}: LayaShortlist::predict failed: {e}"));

    // The kept, rank-ordered labels for "intent" must match Python's recorded reduction
    // exactly (`reduced_questions.intent.criteria`'s key order).
    let expected_labels: Vec<&str> = root["reduced_questions"]["intent"]["criteria"]
        .as_object()
        .unwrap_or_else(|| {
            panic!("{where_case}: 'reduced_questions.intent.criteria' must be an object")
        })
        .keys()
        .map(String::as_str)
        .collect();
    let shortlist_meta = result
        .shortlist()
        .unwrap_or_else(|| panic!("{where_case}: LayaResult::shortlist() must be populated"));
    let intent_meta = shortlist_meta
        .get("intent")
        .unwrap_or_else(|| panic!("{where_case}: no shortlist metadata for 'intent'"));
    assert_eq!(
        intent_meta.labels, expected_labels,
        "{where_case}: shortlisted labels vs reduced_questions"
    );
    assert!(
        !intent_meta.passthrough,
        "{where_case}: 40 options with k={k} must not pass through"
    );
    assert_eq!(intent_meta.n, 40, "{where_case}: option count");

    // The answer itself (kept labels' probabilities, chosen answer, confidence) must
    // match the recorded predict-on-the-reduced-question result.
    result_compare::assert_result_matches(where_case, &root["result"], &result);
}
