//! Replays `tests/golden/routing/option_stability_probe.json`, which Python's own `laya.hooks` recorded
//! (`tools/option_stability_cases.py`, through `tools/dump_routing_golden.py`), against
//! `OptionStabilityHook` with no model: the CPython `random.Random` and CRC32 port, `make_variants`,
//! `decide_reliability`, `calibrate_reliability`, every constructor refusal, and full
//! `on_predict_start` -> `on_predict_end` runs over hand-built results.
//!
//! Inputs an SDK with typed arguments cannot state are marked `python_only` in the probe (a string
//! threshold, a boolean count, a list-form `criteria`). They are skipped here and their number is
//! pinned, so a new one cannot slip in unnoticed.

mod common;

use indexmap::IndexMap;
use laya::answers::{
    ActionInfo, Answer, ChoiceAnswer, LayaResult, NoulAnswer, OptionUsage, ScoreAnswer, StateUsage,
    Usage,
};
use laya::hook_harness::{HookedFake, with_state_usage};
use laya::hooks::{Hook, HookSettings, PredictContext};
use laya::questions::{Question, QuestionSet};
use laya::{
    BatchOptions, LayaError, OptionLayout, OptionStabilityHook, OptionStabilityOptions, ProbesSpec,
    PythonRandom, VariantsSpec, calibrate_reliability, crc32, decide_reliability, make_variants,
};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::sync::Arc;

fn probe() -> Value {
    common::routing_golden::load("option_stability_probe.json")
        .expect("tests/golden/routing/option_stability_probe.json is missing; run tools/regen_golden.py --checkpoint routing")
}

fn section(name: &str) -> Vec<Value> {
    probe()[name]
        .as_array()
        .unwrap_or_else(|| panic!("{name} is a list"))
        .clone()
}

/// A number, or the `{"$float": "nan" | "inf" | "-inf"}` marker for one JSON cannot state.
fn float_of(value: &Value) -> f64 {
    if let Some(n) = value.as_f64() {
        return n;
    }
    match value["$float"].as_str() {
        Some("nan") => f64::NAN,
        Some("inf") => f64::INFINITY,
        Some("-inf") => f64::NEG_INFINITY,
        _ => panic!("not a float: {value}"),
    }
}

fn is_number(value: &Value) -> bool {
    value.is_number() || value.get("$float").is_some()
}

fn opt_float(value: &Value) -> Option<f64> {
    (!value.is_null()).then(|| float_of(value))
}

fn strings(value: &Value) -> Vec<String> {
    value
        .as_array()
        .unwrap_or_else(|| panic!("{value} is a list"))
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect()
}

fn seed_of(value: &Value) -> u64 {
    value
        .as_u64()
        .or_else(|| value["$int"].as_str().map(|s| s.parse().unwrap()))
        .unwrap_or_else(|| panic!("not a seed: {value}"))
}

// ---- SHA-256 (the probe pins a digest of 1500 generator words) ------------------------------------

fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let mut message = data.to_vec();
    message.push(0x80);
    while message.len() % 64 != 56 {
        message.push(0);
    }
    message.extend_from_slice(&((data.len() as u64) * 8).to_be_bytes());
    for block in message.chunks(64) {
        let mut w = [0u32; 64];
        for (i, word) in block.chunks(4).enumerate() {
            w[i] = u32::from_be_bytes([word[0], word[1], word[2], word[3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        h = sha256_block(h, &w, &K);
    }
    h.iter().map(|x| format!("{x:08x}")).collect()
}

/// One compression round over the message schedule `w`.
fn sha256_block(h: [u32; 8], w: &[u32; 64], k: &[u32; 64]) -> [u32; 8] {
    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
    for i in 0..64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ (!e & g);
        let t1 = hh
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(k[i])
            .wrapping_add(w[i]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let t2 = s0.wrapping_add(maj);
        hh = g;
        g = f;
        f = e;
        e = d.wrapping_add(t1);
        d = c;
        c = b;
        b = a;
        a = t1.wrapping_add(t2);
    }
    [
        h[0].wrapping_add(a),
        h[1].wrapping_add(b),
        h[2].wrapping_add(c),
        h[3].wrapping_add(d),
        h[4].wrapping_add(e),
        h[5].wrapping_add(f),
        h[6].wrapping_add(g),
        h[7].wrapping_add(hh),
    ]
}

#[test]
fn sha256_matches_the_known_vectors() {
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(
        sha256_hex(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
}

// ---- random.Random and CRC32 ----------------------------------------------------------------------

#[test]
fn the_constants_are_pythons() {
    let probe = probe();
    let constants = &probe["constants"];
    assert_eq!(
        strings(&constants["all_variants"]),
        [
            "reversed",
            "shuffle1",
            "shuffle2",
            "shuffle3",
            "letters",
            "letters_reversed",
            "letters_shuffle"
        ]
    );
    assert_eq!(constants["separator"], "::rel");
    // The presets are what the constructor keeps for them.
    for (preset, include) in constants["presets"].as_object().unwrap() {
        let mut options = OptionStabilityOptions::new(None, None);
        options.variants = Some(VariantsSpec::Preset(preset.clone()));
        let hook = OptionStabilityHook::new(options).unwrap();
        let expected = (!include.is_null()).then(|| strings(include));
        assert_eq!(hook.include().map(<[String]>::to_vec), expected, "{preset}");
    }
}

#[test]
fn crc32_matches_zlib() {
    let probe = probe();
    let cases = probe["random"]["crc32"].as_array().unwrap();
    assert!(cases.len() >= 9);
    for case in cases {
        let text = case["text"].as_str().unwrap();
        assert_eq!(
            u64::from(crc32(text.as_bytes())),
            case["crc32"].as_u64().unwrap(),
            "{text:?}"
        );
    }
}

#[test]
fn the_generator_matches_cpythons_for_every_seed() {
    let probe = probe();
    let random = &probe["random"];
    let count = random["digest_count"].as_u64().unwrap() as usize;
    let seeds = random["seeds"].as_array().unwrap();
    assert!(seeds.len() >= 13, "{} seeds", seeds.len());
    for case in seeds {
        let seed = seed_of(&case["seed"]);
        let mut rng = PythonRandom::new(seed);
        let first: Vec<u64> = (0..8).map(|_| u64::from(rng.next_u32())).collect();
        let expected: Vec<u64> = case["first"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap())
            .collect();
        assert_eq!(first, expected, "seed {seed}: first words");

        // Past 1500 words the state has been refilled twice (624 words each).
        let mut rng = PythonRandom::new(seed);
        let stream: Vec<String> = (0..count).map(|_| rng.next_u32().to_string()).collect();
        assert_eq!(
            sha256_hex(stream.join(",").as_bytes()),
            case["digest"].as_str().unwrap(),
            "seed {seed}: digest of {count} words"
        );

        for shuffle in case["shuffles"].as_array().unwrap() {
            let n = shuffle["n"].as_u64().unwrap() as usize;
            let mut order: Vec<u64> = (0..n as u64).collect();
            PythonRandom::new(seed).shuffle(&mut order);
            let expected: Vec<u64> = shuffle["order"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap())
                .collect();
            assert_eq!(order, expected, "seed {seed}: shuffle of {n}");
        }
    }
}

// ---- make_variants, decide_reliability, calibrate_reliability -------------------------------------

#[test]
fn make_variants_matches_python_for_every_case() {
    let cases = section("variants");
    assert!(cases.len() >= 30, "{} cases", cases.len());
    for case in &cases {
        let label = case["label"].as_str().unwrap();
        let kwargs = &case["kwargs"];
        let labels = strings(&case["labels"]);
        let include = kwargs.get("include").map(strings);
        let got = make_variants(
            &labels,
            case["seed"].as_str().unwrap(),
            kwargs
                .get("n_shuffles")
                .map_or(3, |v| v.as_u64().unwrap() as usize),
            kwargs.get("relabel").is_none_or(|v| v.as_bool().unwrap()),
            include.as_deref(),
            kwargs.get("reorder").is_none_or(|v| v.as_bool().unwrap()),
        );
        let got: Vec<Value> = got
            .iter()
            .map(|v| json!([v.name, v.order, v.relabel]))
            .collect();
        assert_eq!(Value::Array(got), case["variants"], "{label}");
    }
}

#[test]
fn decide_reliability_matches_python() {
    let cases = section("decide");
    assert!(cases.len() >= 80, "{} cases", cases.len());
    for case in &cases {
        let got = decide_reliability(
            float_of(&case["soft"]),
            opt_float(&case["accept"]),
            opt_float(&case["escalate"]),
        );
        assert_eq!(got, case["result"].as_str(), "{case}");
    }
}

/// Whether the case states only what `calibrate_reliability`'s typed arguments can: numbers and booleans.
fn calibrate_is_typed(case: &Value) -> bool {
    case["scores"].as_array().unwrap().iter().all(is_number)
        && case["correct"]
            .as_array()
            .unwrap()
            .iter()
            .all(Value::is_boolean)
        && case["kwargs"].as_object().unwrap().values().all(is_number)
}

#[test]
fn calibrate_reliability_matches_python() {
    let cases = section("calibrate");
    assert!(cases.len() >= 20, "{} cases", cases.len());
    let mut skipped = 0;
    for case in &cases {
        let label = case["label"].as_str().unwrap();
        if !calibrate_is_typed(case) {
            assert!(
                label.contains("python only"),
                "{label} is untyped but not marked python only"
            );
            skipped += 1;
            continue;
        }
        let scores: Vec<f64> = case["scores"]
            .as_array()
            .unwrap()
            .iter()
            .map(float_of)
            .collect();
        let correct: Vec<bool> = case["correct"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_bool().unwrap())
            .collect();
        let kwargs = case["kwargs"].as_object().unwrap();
        let target = kwargs.get("target_accuracy").map_or(0.9, float_of);
        let max_escalate = kwargs
            .get("max_escalate_accuracy")
            .map_or(1.0 / 3.0, float_of);
        let got = calibrate_reliability(&scores, &correct, target, max_escalate);
        if let Some(error) = case.get("error") {
            let error = error["text"].as_str().unwrap();
            let got = got.expect_err(label);
            assert!(
                matches!(got, LayaError::InvalidHookArgument(_)),
                "{label}: {got:?}"
            );
            // An integer argument prints as `2` in Python's text and `2.0` here.
            let integer_argument = kwargs.values().any(|v| v.is_i64() || v.is_u64())
                || case["scores"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|v| v.is_i64() || v.is_u64());
            if integer_argument {
                assert_eq!(
                    got.to_string().replace(".0", ""),
                    error.replace(".0", ""),
                    "{label}"
                );
            } else {
                assert_eq!(got.to_string(), error, "{label}");
            }
        } else {
            let (accept, escalate) = got.unwrap_or_else(|e| panic!("{label}: {e}"));
            assert_eq!(json!([accept, escalate]), case["result"], "{label}");
        }
    }
    assert_eq!(
        skipped, 11,
        "the python-only calibrate cases changed; re-read them"
    );
}

// ---- the constructor ---------------------------------------------------------------------------------

fn options_of(kwargs: &Value) -> OptionStabilityOptions {
    let kwargs = kwargs.as_object().unwrap();
    let mut options = OptionStabilityOptions::new(
        kwargs.get("accept").and_then(opt_float),
        kwargs.get("escalate").and_then(opt_float),
    );
    if let Some(probes) = kwargs.get("probes") {
        options.probes = Some(match probes {
            Value::String(name) => ProbesSpec::Name(name.clone()),
            list => ProbesSpec::List(strings(list)),
        });
    }
    if let Some(n) = kwargs.get("n_shuffles") {
        options.n_shuffles = n.as_i64().unwrap();
    }
    if let Some(relabel) = kwargs.get("relabel") {
        options.relabel = relabel.as_bool().unwrap();
    }
    if let Some(n) = kwargs.get("rename_max_options") {
        options.rename_max_options = n.as_i64().unwrap();
    }
    if let Some(variants) = kwargs.get("variants") {
        options.variants = match variants {
            Value::Null => None,
            Value::String(name) => Some(VariantsSpec::Preset(name.clone())),
            list => Some(VariantsSpec::Names(strings(list))),
        };
    }
    if let Some(seed) = kwargs.get("seed") {
        options.seed = seed.as_str().map(str::to_string);
    }
    options
}

#[test]
fn the_constructor_refuses_and_keeps_what_python_does() {
    let cases = section("constructor");
    assert!(cases.len() >= 90, "{} cases", cases.len());
    let mut skipped = 0;
    for case in &cases {
        let label = case["label"].as_str().unwrap();
        if case["python_only"].as_bool().unwrap() {
            skipped += 1;
            continue;
        }
        let built = OptionStabilityHook::new(options_of(&case["kwargs"]));
        if let Some(error) = case.get("error") {
            assert_eq!(error["type"], "ValueError", "{label}");
            let got = built.expect_err(label);
            assert!(
                matches!(got, LayaError::InvalidHookArgument(_)),
                "{label}: {got:?}"
            );
            assert_eq!(got.to_string(), error["text"].as_str().unwrap(), "{label}");
        } else {
            let hook = built.unwrap_or_else(|e| panic!("{label}: {e}"));
            let kept = &case["kept"];
            assert_eq!(hook.accept(), opt_float(&kept["accept"]), "{label}: accept");
            assert_eq!(
                hook.escalate(),
                opt_float(&kept["escalate"]),
                "{label}: escalate"
            );
            let probes = hook.probes().map_or(Value::Null, |p| json!(p));
            assert_eq!(probes, kept["probes"], "{label}: probes");
            assert_eq!(json!(hook.n_shuffles()), kept["n_shuffles"], "{label}");
            assert_eq!(json!(hook.relabel()), kept["relabel"], "{label}");
            assert_eq!(
                json!(hook.rename_max_options()),
                kept["rename_max_options"],
                "{label}"
            );
            let variants = match hook.variants() {
                None => Value::Null,
                Some(VariantsSpec::Preset(name)) => json!(name),
                Some(VariantsSpec::Names(names)) => json!(names),
            };
            assert_eq!(variants, kept["variants"], "{label}: variants");
            let include = hook.include().map_or(Value::Null, |i| json!(i));
            assert_eq!(include, kept["include"], "{label}: include");
            assert_eq!(
                hook.seed().map(str::to_string),
                kept["seed"].as_str().map(str::to_string),
                "{label}: seed"
            );
        }
    }
    assert_eq!(
        skipped, 28,
        "the python-only constructor cases changed; re-read them"
    );
}

// ---- full runs ----------------------------------------------------------------------------------------

fn has_nan(value: &Value) -> bool {
    match value {
        Value::Object(map) => map.contains_key("$float") || map.values().any(has_nan),
        Value::Array(items) => items.iter().any(has_nan),
        _ => false,
    }
}

fn strings_of(values: &[Value]) -> Vec<String> {
    values
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect()
}

fn question_of(spec: &Value) -> Question {
    let instructions = spec["instructions"].clone();
    match spec["type"].as_str().unwrap() {
        "choice" => {
            match &spec["criteria"] {
                // List-form criteria: bare labels, the same as a dict of undescribed options here.
                Value::Array(labels) => {
                    Question::choice_labels(instructions, strings_of(labels)).unwrap()
                }
                criteria => Question::choice(
                    instructions,
                    criteria
                        .as_object()
                        .unwrap()
                        .iter()
                        .map(|(k, v)| (k.clone(), v.clone())),
                )
                .unwrap(),
            }
        }
        "score" => {
            Question::score(instructions, spec["criteria"].as_array().unwrap().clone()).unwrap()
        }
        "noul" => Question::noul(instructions, Value::Null, Value::Null),
        other => panic!("unknown question type {other}"),
    }
}

fn question_set(spec: &Value) -> QuestionSet {
    let mut set = QuestionSet::new();
    for (id, question) in spec.as_object().unwrap() {
        set.insert(id.clone(), question_of(question)).unwrap();
    }
    set
}

/// The question set as the probe states it: type, instructions and, for a choice, its options in order.
fn question_view(question: &Question) -> Value {
    match question {
        Question::Choice(c) => json!({
            "type": "choice",
            "instructions": c.instructions(),
            "criteria": c.options().iter().map(|(l, d)| (l.clone(), d.clone())).collect::<serde_json::Map<_, _>>(),
        }),
        Question::Score(s) => {
            json!({"type": "score", "instructions": s.instructions(), "criteria": s.levels()})
        }
        Question::Noul(n) => json!({"type": "noul", "instructions": n.instructions()}),
    }
}

fn questions_view(set: &QuestionSet) -> Value {
    Value::Object(
        set.iter()
            .map(|(id, q)| (id.to_string(), question_view(q)))
            .collect(),
    )
}

fn answer_of(spec: &Value) -> Answer {
    let confidence = spec["confidence"].as_f64().unwrap();
    let answer_confidence = spec["answer_confidence"].as_f64().unwrap();
    let action = ActionInfo::default();
    match spec["type"].as_str().unwrap() {
        "choice" => {
            let probabilities: IndexMap<String, f64> = spec["probabilities"]
                .as_object()
                .unwrap()
                .iter()
                .map(|(k, v)| (k.clone(), v.as_f64().unwrap()))
                .collect();
            Answer::Choice(ChoiceAnswer::new(
                spec["choice"].as_str().unwrap(),
                probabilities,
                confidence,
                answer_confidence,
                action,
            ))
        }
        "score" => Answer::Score(ScoreAnswer::new(
            spec["score"].as_f64().unwrap(),
            Vec::new(),
            Vec::new(),
            confidence,
            answer_confidence,
            action,
        )),
        "noul" => Answer::Noul(NoulAnswer::new(
            spec["noul"].as_f64().unwrap(),
            confidence,
            answer_confidence,
            action,
        )),
        other => panic!("unknown answer type {other}"),
    }
}

fn result_of(spec: &Value) -> LayaResult {
    let answers = spec["answers"].as_object().unwrap();
    let order: Vec<String> = answers.keys().cloned().collect();
    let by_id: HashMap<String, Answer> = answers
        .iter()
        .map(|(k, v)| (k.clone(), answer_of(v)))
        .collect();
    let usage = &spec["usage"];
    let tokens = |key: &str| usage.get(key).and_then(Value::as_u64).unwrap_or(0) as u32;
    let result = LayaResult::new(
        "fake",
        order,
        by_id,
        Usage {
            input_tokens: tokens("input_tokens"),
            output_tokens: tokens("output_tokens"),
        },
    );
    let Some(truncated) = usage.get("truncated_questions") else {
        return result;
    };
    let options: IndexMap<String, OptionUsage> = usage
        .get("options")
        .and_then(Value::as_object)
        .map(|map| {
            map.iter()
                .map(|(k, v)| {
                    (
                        k.clone(),
                        OptionUsage {
                            total: v["total"].as_u64().unwrap() as usize,
                            distinct: v["distinct"].as_u64().unwrap() as usize,
                            tokens_per_option: v["tokens_per_option"].as_u64().map(|n| n as usize),
                        },
                    )
                })
                .collect()
        })
        .unwrap_or_default();
    let truncated = strings(truncated);
    with_state_usage(
        result,
        StateUsage {
            state_tokens: 0,
            state_tokens_dropped: 0,
            truncated: !truncated.is_empty(),
            truncated_questions: truncated,
            options,
        },
    )
}

/// What the end hook should have left: the same answers in the same order, each choice answer with its
/// reliability, and the diagnostics without the variant keys.
fn assert_result_matches(got: &LayaResult, expected: &Value, label: &str) {
    let answers = expected["answers"].as_object().unwrap();
    assert_eq!(
        got.ids().to_vec(),
        answers.keys().cloned().collect::<Vec<_>>(),
        "{label}: answer ids"
    );
    for (id, want) in answers {
        let answer = got
            .get(id)
            .unwrap_or_else(|| panic!("{label}: no answer {id}"));
        match answer {
            Answer::Choice(c) => {
                assert_eq!(want["type"], "choice", "{label}/{id}");
                assert_eq!(c.choice, want["choice"].as_str().unwrap(), "{label}/{id}");
                let probabilities: Vec<(String, f64)> = c
                    .probabilities
                    .iter()
                    .map(|(k, v)| (k.clone(), *v))
                    .collect();
                let wanted: Vec<(String, f64)> = want["probabilities"]
                    .as_object()
                    .unwrap()
                    .iter()
                    .map(|(k, v)| (k.clone(), v.as_f64().unwrap()))
                    .collect();
                assert_eq!(probabilities, wanted, "{label}/{id}: probabilities");
                match want.get("reliability") {
                    // Compared as text: the keys' order is part of the dict.
                    Some(want) => assert_eq!(
                        c.reliability()
                            .unwrap_or_else(|| panic!("{label}/{id}: no reliability"))
                            .to_value()
                            .to_string(),
                        want.to_string(),
                        "{label}/{id}: reliability"
                    ),
                    None => assert!(
                        c.reliability().is_none(),
                        "{label}/{id}: unexpected reliability"
                    ),
                }
            }
            Answer::Score(_) => assert_eq!(want["type"], "score", "{label}/{id}"),
            Answer::Noul(_) => assert_eq!(want["type"], "noul", "{label}/{id}"),
        }
    }
    let usage = &expected["usage"];
    match usage.get("truncated_questions") {
        Some(truncated) => {
            let got = got
                .state_usage()
                .unwrap_or_else(|| panic!("{label}: no state usage"));
            assert_eq!(
                got.truncated_questions,
                strings(truncated),
                "{label}: truncated_questions"
            );
            let options: Value = Value::Object(
                got.options
                    .iter()
                    .map(|(k, o)| {
                        (k.clone(), json!({"total": o.total, "distinct": o.distinct, "tokens_per_option": o.tokens_per_option}))
                    })
                    .collect(),
            );
            assert_eq!(
                options,
                usage.get("options").cloned().unwrap_or_else(|| json!({})),
                "{label}: options"
            );
        }
        None => assert!(
            got.state_usage().is_none(),
            "{label}: unexpected state usage"
        ),
    }
}

/// The agent's `option_layout` as Python's `_detect_layout` reads it (stripped, lowered, else sequential).
fn layout_of(case: &Value) -> OptionLayout {
    match case["layout"]
        .as_str()
        .map(|s| s.trim().to_lowercase())
        .as_deref()
    {
        Some("parallel") => OptionLayout::Parallel,
        _ => OptionLayout::Sequential,
    }
}

fn hook_of(case: &Value) -> Arc<OptionStabilityHook> {
    let mut options = options_of(&case["ctor"]);
    options.option_layout = Some(layout_of(case));
    Arc::new(OptionStabilityHook::new(options).unwrap())
}

/// The hook's methods called directly, as `tests/test_option_stability.py` does.
fn replay_directly(case: &Value) {
    let label = case["label"].as_str().unwrap();
    let hook = hook_of(case);
    let mut ctx = PredictContext::new(
        case["states"].as_array().unwrap().clone(),
        question_set(&case["questions"]),
    );
    let started = hook.on_predict_start(&mut ctx);
    if let Some(error) = case.get("start_error") {
        assert_eq!(
            started.expect_err(label).to_string(),
            error["text"].as_str().unwrap(),
            "{label}"
        );
        assert_eq!(
            hook.pending_runs() as u64,
            case["plans_after"].as_u64().unwrap(),
            "{label}: plans after a refusal"
        );
        return;
    }
    started.unwrap_or_else(|e| panic!("{label}: {e}"));
    // A list-form question reads back as a dict of undescribed options, which Python's does not.
    if !case["python_only"].as_bool().unwrap() {
        assert_eq!(
            questions_view(&ctx.questions),
            case["start_questions"],
            "{label}: questions after start"
        );
    }

    let flow = case["flow"].as_str().unwrap();
    if flow != "none" {
        let mut results: Vec<LayaResult> = match &case["results_in"] {
            Value::Array(list) => list.iter().map(result_of).collect(),
            single => vec![result_of(single)],
        };
        if flow == "empty" {
            results.clear();
        }
        ctx.results = Some(results);
    }
    if flow == "error" {
        hook.on_error(&mut ctx).unwrap();
        assert_eq!(
            hook.pending_runs() as u64,
            case["plans_after_error"].as_u64().unwrap(),
            "{label}: plans after on_error"
        );
    }
    hook.on_predict_end(&mut ctx).unwrap();
    assert_eq!(
        hook.pending_runs() as u64,
        case["plans_after"].as_u64().unwrap(),
        "{label}: plans after the end"
    );
    let out = case["results_out"]
        .as_array()
        .cloned()
        .unwrap_or_else(|| vec![case["results_out"].clone()]);
    let got = ctx.results.unwrap_or_default();
    if flow == "none" {
        assert!(got.is_empty());
        return;
    }
    assert_eq!(got.len(), out.len(), "{label}: results");
    for (got, want) in got.iter().zip(&out) {
        assert_result_matches(got, want, label);
    }
}

#[test]
fn full_runs_match_python_called_directly() {
    let runs = section("runs");
    assert_eq!(runs.len(), 89, "{} runs", runs.len());
    // The one python-only run is the list-form question: replayed as bare labels, and only its
    // answers compared, since its questions read back in dict form.
    let list_form = runs
        .iter()
        .filter(|c| c["python_only"].as_bool().unwrap())
        .count();
    assert_eq!(list_form, 1, "the python-only runs changed; re-read them");
    // serde_json cannot hold NaN, so the runs with NaN descriptions (compared by identity in
    // Python) cannot be stated; they are skipped and pinned.
    let nan_runs = runs.iter().filter(|c| has_nan(&c["questions"])).count();
    assert_eq!(nan_runs, 2, "the NaN runs changed; re-read them");
    for case in runs.iter().filter(|c| !has_nan(&c["questions"])) {
        replay_directly(case);
    }
}

/// The ordinary flow (one or more states, answered normally) through the engine's hook flow over a
/// fake inference: the start hook rewrites the questions the fake is given, and the end hook sees the
/// results after the engine has aggregated their usage.
#[test]
fn ordinary_runs_match_python_through_the_engines_hook_flow() {
    let mut replayed = 0;
    for case in section("runs") {
        let label = case["label"].as_str().unwrap().to_string();
        let states = case["states"].as_array().unwrap().clone();
        let ordinary = !case["python_only"].as_bool().unwrap()
            && !has_nan(&case["questions"])
            && case["flow"] == "normal"
            && case["shape"] == "list"
            && !states.is_empty()
            && !states.iter().any(Value::is_null)
            && case.get("start_error").is_none();
        if !ordinary {
            continue;
        }
        let hook = hook_of(&case);
        let fake = HookedFake::new(HookSettings {
            hooks: vec![hook.clone()],
            ..HookSettings::default()
        })
        .unwrap();
        let expected_questions = case["start_questions"].clone();
        let results_in: Vec<Value> = case["results_in"].as_array().unwrap().clone();
        let results = fake
            .predict_batch(
                "stub-checkpoint",
                states,
                &question_set(&case["questions"]),
                &BatchOptions::new(),
                false,
                Box::new(move |_, questions, _, _| {
                    assert_eq!(
                        questions_view(questions),
                        expected_questions,
                        "{label}: questions the model is given"
                    );
                    Ok(results_in.iter().map(result_of).collect())
                }),
            )
            .unwrap_or_else(|e| panic!("{}: {e}", case["label"]));
        let want = case["results_out"].as_array().unwrap();
        assert_eq!(results.len(), want.len(), "{}", case["label"]);
        for (got, want) in results.iter().zip(want) {
            assert_result_matches(got, want, case["label"].as_str().unwrap());
        }
        assert_eq!(hook.pending_runs(), 0);
        replayed += 1;
    }
    assert!(
        replayed >= 55,
        "only {replayed} runs went through the engine's flow"
    );
}

// ---- text with code points ------------------------------------------------------------------------------

fn text_of(points: &Value) -> String {
    points
        .as_array()
        .unwrap()
        .iter()
        .map(|p| char::from_u32(p.as_u64().unwrap() as u32).expect("a scalar value"))
        .collect()
}

/// Lone surrogates make Python's `encode("utf-8")` raise; a Rust `String` cannot hold one, so those
/// cases are skipped (and pinned). The astral controls must replay and must not raise.
#[test]
fn astral_text_seeds_like_python_and_lone_surrogates_are_unrepresentable() {
    let cases = section("surrogates");
    let python_only = cases
        .iter()
        .filter(|c| c["python_only"].as_bool().unwrap())
        .count();
    assert_eq!(
        (cases.len(), python_only),
        (16, 13),
        "the surrogate cases changed; re-read them"
    );
    let labels: Vec<String> = ["north", "south", "east", "west"]
        .map(String::from)
        .to_vec();
    for case in cases
        .iter()
        .filter(|c| !c["python_only"].as_bool().unwrap())
    {
        let label = case["label"].as_str().unwrap();
        let text = text_of(&case["points"]);
        match case["kind"].as_str().unwrap() {
            "make_variants" => {
                let got = make_variants(&labels, &text, 3, true, None, true);
                let got: Vec<Value> = got
                    .iter()
                    .map(|v| json!([v.name, v.order, v.relabel]))
                    .collect();
                assert_eq!(Value::Array(got), case["variants"], "{label}");
            }
            kind => {
                let mut options = OptionStabilityOptions::new(None, None);
                let state = if kind == "hook_seed" {
                    options.seed = Some(text);
                    json!("a fixed state")
                } else {
                    json!(text)
                };
                let hook = OptionStabilityHook::new(options).unwrap();
                let questions = QuestionSet::new()
                    .with(
                        "ask",
                        Question::choice_labels("Where?", labels.clone()).unwrap(),
                    )
                    .unwrap();
                let mut ctx = PredictContext::new(vec![state], questions);
                hook.on_predict_start(&mut ctx).unwrap();
                let ids: Vec<String> = ctx.questions.ids().map(str::to_string).collect();
                assert_eq!(ids, strings(&case["questions"]), "{label}");
            }
        }
    }
}

/// `distinct_choices` is Python's `sorted(set(...))` of the labels: code point order, which is what
/// a Rust `String` compares by (UTF-8 bytes order like code points, where UTF-16 would not).
#[test]
fn distinct_choices_sort_by_code_point() {
    let cases = section("distinct_sort");
    let python_only = cases
        .iter()
        .filter(|c| c["python_only"].as_bool().unwrap())
        .count();
    assert_eq!(
        (cases.len(), python_only),
        (11, 5),
        "the distinct_sort cases changed; re-read them"
    );
    for case in cases
        .iter()
        .filter(|c| !c["python_only"].as_bool().unwrap())
    {
        let label = case["label"].as_str().unwrap();
        let text = |points: &Value| -> String { text_of(points) };
        let mut got: Vec<String> = case["labels"]
            .as_array()
            .unwrap()
            .iter()
            .map(text)
            .collect();
        got.sort();
        got.dedup();
        let expected: Vec<String> = case["sorted"]
            .as_array()
            .unwrap()
            .iter()
            .map(text)
            .collect();
        assert_eq!(got, expected, "{label}");
    }
}
