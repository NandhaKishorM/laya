//! Shared by the explain tests (`language_diagnostics_tests`, `route_explain_tests`): reading a
//! recorded analysis and diagnostic back against what the SDK returned.
//!
//! The probes write a state whose mapping has a non-string key as `{"$map": [[key, value], ...]}`
//! (see `tools/explain_cases.py`). A Rust state is a `serde_json::Value`, whose objects only have
//! string keys, so such a case cannot be built and each test names the cases it leaves out.

use laya::{LanguageAnalysis, LanguageDiagnostic, PathKey};
use serde_json::Value;

/// Whether `value` holds a `{"$map": ...}` object at any depth.
pub fn has_map(value: &Value) -> bool {
    match value {
        Value::Object(map) => map.contains_key("$map") || map.values().any(has_map),
        Value::Array(items) => items.iter().any(has_map),
        _ => false,
    }
}

/// Assert that `skipped` (the deliberate exclusions, sorted) is exactly the set of `labels` whose
/// state uses a `$map`, so a new `$map` case cannot be left out unnoticed and a listed case that
/// no longer needs it cannot stay out.
pub fn assert_skips_are_the_map_cases(
    file: &str,
    cases: &[Value],
    state_of: impl Fn(&Value) -> &Value,
    skipped: &[&str],
) {
    let mut want: Vec<&str> = cases
        .iter()
        .filter(|case| has_map(state_of(case)))
        .map(|case| case["label"].as_str().expect("a case label"))
        .collect();
    want.sort_unstable();
    let mut got = skipped.to_vec();
    got.sort_unstable();
    assert_eq!(
        want, got,
        "{file}: the cases left out must be exactly those whose state uses a $map"
    );
}

fn nullable(want: &Value, key: &str) -> Option<String> {
    want[key].as_str().map(String::from)
}

/// Every recorded field of an analysis except its diagnostic.
pub fn assert_analysis(label: &str, want: &Value, got: &LanguageAnalysis) {
    assert_eq!(
        want["script"].as_str(),
        Some(got.script.as_str()),
        "{label}: script"
    );
    assert_eq!(
        nullable(want, "language"),
        got.language,
        "{label}: language"
    );
    assert_eq!(
        want["is_english"].as_bool(),
        Some(got.is_english),
        "{label}: is_english"
    );
    assert_eq!(
        want["language_undecided"].as_bool(),
        Some(got.language_undecided),
        "{label}: language_undecided"
    );
    for (key, actual) in [
        ("diacritic_rate", got.diacritic_rate),
        ("non_latin_fraction", got.non_latin_fraction),
    ] {
        let expected = want[key].as_f64().expect(key);
        assert!(
            (expected - actual).abs() < 1e-9,
            "{label}: {key}: want {expected}, got {actual}"
        );
    }
    assert_eq!(
        nullable(want, "mixed_segment"),
        got.mixed_segment,
        "{label}: mixed_segment"
    );

    let profile = want["script_profile"].as_object().expect("script_profile");
    assert_eq!(
        profile.len(),
        got.script_profile.len(),
        "{label}: script_profile size"
    );
    for (script, fraction) in profile {
        let actual = got
            .script_profile
            .get(script)
            .unwrap_or_else(|| panic!("{label}: missing script '{script}'"));
        let expected = fraction.as_f64().expect("a fraction");
        assert!(
            (expected - actual).abs() < 1e-9,
            "{label}: script_profile[{script}]: want {expected}, got {actual}"
        );
    }
}

/// Stage, reason, and the source's leaf index, path (element kinds and values) and 1-based line.
pub fn assert_diagnostic(label: &str, want: &Value, got: Option<&LanguageDiagnostic>) {
    let got = got.unwrap_or_else(|| panic!("{label}: the explained analysis has no diagnostic"));
    assert_eq!(
        want["stage"].as_str(),
        Some(got.stage.as_str()),
        "{label}: stage"
    );
    assert_eq!(nullable(want, "reason"), got.reason, "{label}: reason");

    let want_source = &want["source"];
    if want_source.is_null() {
        assert!(got.source.is_none(), "{label}: source should be None");
        return;
    }
    let source = got
        .source
        .as_ref()
        .unwrap_or_else(|| panic!("{label}: source is missing"));
    assert_eq!(
        want_source["leaf_index"].as_u64(),
        Some(source.leaf_index as u64),
        "{label}: leaf_index"
    );
    assert_eq!(
        want_source["line"].as_u64(),
        Some(source.line as u64),
        "{label}: line"
    );

    if want_source["path"].is_null() {
        assert!(source.path.is_none(), "{label}: path should be None");
        return;
    }
    let want_path: Vec<PathKey> = want_source["path"]
        .as_array()
        .expect("a path array")
        .iter()
        .map(|element| match element {
            Value::String(key) => PathKey::Key(key.clone()),
            other => PathKey::Index(other.as_i64().expect("an integer path index")),
        })
        .collect();
    assert_eq!(Some(&want_path), source.path.as_ref(), "{label}: path");
}
