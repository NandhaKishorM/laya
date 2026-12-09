//! Tier 1: `LanguageDetection::analyse_explained` and `LanguageAnalysis::diagnostic` against every
//! runnable entry of the routing golden's `lang_explain_probe.json`, recorded from Python's
//! `lang.analyse(state, explain=True)`. Model-free.
//!
//! The golden is committed, so a missing file fails the test: it never skips.

mod common;

use common::explain_golden::{assert_analysis, assert_diagnostic, assert_skips_are_the_map_cases};
use common::routing_golden;
use laya::{LanguageDetection, PathKey};
use serde_json::{Value, json};

/// The probe's entry count; a regenerated probe with more or fewer cases must be looked at.
const RECORDED_CASES: usize = 320;

/// Cases left out on purpose. Python's state there is a dict with an int or bool key, written in
/// the probe as `{"$map": [[key, value], ...]}`; a `serde_json::Value` object only has string
/// keys, so Rust cannot build that state. Every other case runs, and the test below pins this
/// list to exactly the probe's `$map` cases.
const UNREPRESENTABLE_STATES: &[&str] = &[
    "explain/key_int",
    "explain/key_int_negative",
    "explain/key_int_zero",
    "explain/key_int_max_63_bits",
    "explain/key_int_min_63_bits",
    "explain/key_int_64_bits",
    "explain/key_int_negative_64_bits",
    "explain/key_bool_is_not_int",
    "explain/key_int_segment",
    "explain/key_int_and_string_digits_are_distinct",
    "explain/key_mixed_int_and_string",
];

fn probe() -> Vec<Value> {
    routing_golden::load_array("lang_explain_probe.json")
        .expect("tests/golden/routing/lang_explain_probe.json is committed and must be readable")
}

/// The probe's cases that Rust can build a state for.
fn runnable(cases: &[Value]) -> Vec<&Value> {
    cases
        .iter()
        .filter(|case| !UNREPRESENTABLE_STATES.contains(&case["label"].as_str().unwrap()))
        .collect()
}

fn find<'a>(cases: &'a [Value], label: &str) -> &'a Value {
    cases
        .iter()
        .find(|case| case["label"] == label)
        .unwrap_or_else(|| panic!("no lang_explain_probe.json entry labelled '{label}'"))
}

#[test]
fn probe_has_every_recorded_case_and_the_left_out_ones_are_exactly_the_map_cases() {
    let cases = probe();
    assert_eq!(RECORDED_CASES, cases.len());
    let mut labels: Vec<&str> = cases.iter().map(|c| c["label"].as_str().unwrap()).collect();
    labels.sort_unstable();
    labels.dedup();
    assert_eq!(cases.len(), labels.len(), "labels are unique");

    assert_skips_are_the_map_cases(
        "lang_explain_probe.json",
        &cases,
        |case| &case["state"],
        UNREPRESENTABLE_STATES,
    );
    assert_eq!(
        RECORDED_CASES - UNREPRESENTABLE_STATES.len(),
        runnable(&cases).len()
    );
}

#[test]
fn explained_analysis_matches_python_for_every_runnable_case() {
    let cases = probe();
    for case in runnable(&cases) {
        let label = case["label"].as_str().unwrap();
        let want = &case["analyse"];

        let got = LanguageDetection::analyse_explained(&case["state"]);

        assert_analysis(label, want, &got);
        assert_diagnostic(label, &want["diagnostic"], got.diagnostic.as_ref());
    }
}

#[test]
fn analyse_has_no_diagnostic_and_the_same_analysis_for_every_runnable_case() {
    let cases = probe();
    for case in runnable(&cases) {
        let label = case["label"].as_str().unwrap();
        let state = &case["state"];

        let plain = LanguageDetection::analyse(state);
        let explained = LanguageDetection::analyse_explained(state);

        assert!(
            plain.diagnostic.is_none(),
            "{label}: analyse reported a diagnostic"
        );
        assert_analysis(label, &case["analyse"], &plain);
        // Explaining changes nothing but the diagnostic.
        let mut without = explained.clone();
        without.diagnostic = None;
        assert_eq!(
            plain, without,
            "{label}: explained analysis differs from the plain one"
        );
        assert!(
            explained.diagnostic.is_some(),
            "{label}: no diagnostic when explained"
        );
    }
}

#[test]
fn byte_states_are_analysed_without_a_diagnostic() {
    for case in runnable(&probe()) {
        let label = case["label"].as_str().unwrap();
        if let Some(text) = case["state"].as_str() {
            let got = LanguageDetection::analyse_bytes(text.as_bytes());
            assert!(got.diagnostic.is_none(), "{label}: analyse_bytes explained");
            assert_analysis(label, &case["analyse"], &got);
        }
    }
}

// The path rules the corpus pins, spelt out so a failure names the rule and not only a label.

#[test]
fn keys_past_128_characters_drop_the_path_but_keep_the_leaf_and_line() {
    let cases = probe();
    for label in [
        "explain/key_129_chars",
        "explain/key_129_astral_chars",
        "explain/key_nested_beyond_limit_stays_none",
        "explain/key_none_then_list_index_stays_none",
    ] {
        let got = LanguageDetection::analyse_explained(&find(&cases, label)["state"]);
        let source = got
            .diagnostic
            .and_then(|d| d.source)
            .unwrap_or_else(|| panic!("{label}: no source"));
        assert!(source.path.is_none(), "{label}: path should be None");
        assert!(source.leaf_index >= 1, "{label}: leaf_index");
        assert!(source.line >= 1, "{label}: line");
    }
}

#[test]
fn keys_of_exactly_128_characters_stay_in_the_path() {
    let cases = probe();
    for label in ["explain/key_128_chars", "explain/key_128_astral_chars"] {
        let got = LanguageDetection::analyse_explained(&find(&cases, label)["state"]);
        let path = got
            .diagnostic
            .and_then(|d| d.source)
            .and_then(|s| s.path)
            .unwrap_or_else(|| panic!("{label}: the path should be kept"));
        match path.as_slice() {
            [PathKey::Key(key)] => assert_eq!(128, key.chars().count(), "{label}"),
            other => panic!("{label}: unexpected path {other:?}"),
        }
    }
}

#[test]
fn a_list_index_is_kept_apart_from_a_key() {
    let state = json!({"items": [
        "Please review the error and send me the details of this and what you would like to do.",
        {"body": "Por favor, envie-me os detalhes deste erro e diga o que pretende fazer."}
    ]});
    let got = LanguageDetection::analyse_explained(&state);
    let diagnostic = got.diagnostic.expect("a diagnostic");
    assert_ne!(diagnostic.stage, "whole_state");
    let path = diagnostic.source.expect("a source").path.expect("a path");
    assert_eq!(
        vec![
            PathKey::Key("items".into()),
            PathKey::Index(1),
            PathKey::Key("body".into())
        ],
        path
    );
}

#[test]
fn an_explained_null_state_reports_the_whole_state_stage() {
    let got = LanguageDetection::analyse_explained(&Value::Null);
    let diagnostic = got.diagnostic.expect("a diagnostic");
    assert_eq!("whole_state", diagnostic.stage);
    assert!(diagnostic.source.is_none());
    assert!(
        LanguageDetection::analyse(&Value::Null)
            .diagnostic
            .is_none()
    );
}
