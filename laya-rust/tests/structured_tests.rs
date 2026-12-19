//! Structured decisions (`laya/structured.py`): schema planning and its error texts, projection,
//! details, and `decide` / `decide_batch` on a router over fake predictors. Model-free: the error
//! texts and renderings below were taken from Python's own `questions_from_json_schema`.

use indexmap::IndexMap;
use laya::answers::{ActionInfo, Answer, ChoiceAnswer, LayaResult, NoulAnswer, ScoreAnswer, Usage};
use laya::batch_prediction::BatchOptions;
use laya::confidence::MinConfidence;
use laya::error::{LayaError, Result};
use laya::hooks::{CallHooks, end_hook, start_hook};
use laya::laya_options::LayaCheckpoint;
use laya::laya_router::{LayaBatchPredictor, LayaPredictor, LayaRouter, LayaRouterOptions};
use laya::predict_options::PredictOptions;
use laya::questions::{Question, QuestionSet, QuestionType};
use laya::structured::{answers_to_json, questions_from_json_schema};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

fn plan(schema: Value) -> QuestionSet {
    questions_from_json_schema(&schema).unwrap_or_else(|e| panic!("{e}"))
}

fn schema_error(schema: Value) -> String {
    match questions_from_json_schema(&schema) {
        Err(LayaError::SchemaError(text)) => text,
        other => panic!("expected a SchemaError, got {other:?}"),
    }
}

fn labels(question: &Question) -> Vec<&str> {
    question.as_choice().unwrap().labels().collect()
}

// ---------------------------------------------------------------------------- planning

#[test]
fn a_choice_labels_every_value_as_python_str() {
    let set = plan(json!({"properties": {"d": {
        "enum": ["a", "b", null, true, 1.5, 2, [1, "x"], {"k": null}], "description": "Pick"}}}));
    let q = &set["d"];
    assert_eq!(q.question_type(), QuestionType::Choice);
    assert_eq!(q.instructions(), &json!("Pick"));
    assert_eq!(
        labels(q),
        [
            "a",
            "b",
            "null",
            "true",
            "1.5",
            "2",
            "[1, 'x']",
            "{'k': None}"
        ]
    );
}

#[test]
fn const_enum_booleans_and_nullable_types_map_as_python_does() {
    let set = plan(json!({"properties": {
        "c": {"const": 7},
        "n": {"enum": [true, false]},
        "s": {"type": "integer", "minimum": 2, "maximum": 4},
        "b": {"type": ["boolean", "null"]},
    }}));
    assert_eq!(set.ids().collect::<Vec<_>>(), ["c", "n", "s", "b"]);
    assert_eq!(labels(&set["c"]), ["7"]);
    assert_eq!(set["c"].instructions(), &json!("What is `c`?"));
    assert_eq!(set["n"].question_type(), QuestionType::Noul);
    assert_eq!(set["n"].instructions(), &json!("Is `n` true?"));
    assert_eq!(set["b"].question_type(), QuestionType::Noul);
    let score = set["s"].as_score().unwrap();
    assert_eq!(score.levels(), [json!("2"), json!("3"), json!("4")]);
    assert_eq!(set["s"].instructions(), &json!("Score `s` from 2 to 4"));
}

#[test]
fn optionals_one_item_all_of_and_local_refs_unwrap() {
    let set = plan(json!({
        "properties": {
            "o": {"anyOf": [{"enum": ["x", "y"]}, {"type": "null"}], "description": "D"},
            "r": {"$ref": "#/$defs/E", "description": "own"},
            "w": {"allOf": [{"$ref": "#/definitions/F"}], "description": "w"},
            "t": {"$ref": "#/$defs/E"},
        },
        "$defs": {"E": {"enum": ["p", "q"], "description": "type"}},
        "definitions": {"F": {"enum": ["p", "q"]}},
    }));
    assert_eq!(labels(&set["o"]), ["x", "y"]);
    assert_eq!(set["o"].instructions(), &json!("D"));
    assert_eq!(set["r"].instructions(), &json!("own"));
    assert_eq!(set["w"].instructions(), &json!("w"));
    // The definition's own description is dropped, so the default wording stays the field's.
    assert_eq!(set["t"].instructions(), &json!("What is `t`?"));
}

#[test]
fn a_falsy_description_falls_back_to_the_default_and_a_truthy_one_is_kept_as_is() {
    let set = plan(json!({"properties": {
        "a": {"type": "boolean", "description": ""},
        "b": {"type": "boolean", "description": 5},
    }}));
    assert_eq!(set["a"].instructions(), &json!("Is `a` true?"));
    assert_eq!(set["b"].instructions(), &json!(5));
}

#[test]
fn every_rejection_has_pythons_text() {
    let cases: Vec<(Value, &str)> = vec![
        (
            json!({"properties": {"s": {"type": "string"}}}),
            "properties.s: a free string cannot be a fixed option set; use 'enum' or a boolean",
        ),
        (
            json!({"properties": {"s": {"type": "array"}}}),
            "properties.s: arrays are not supported; ask one field per element",
        ),
        (
            json!({"properties": {"s": {"type": "object"}}}),
            "properties.s: nested objects are not supported; flatten the schema",
        ),
        (
            json!({"properties": {"s": {"title": "x", "default": 1.0, "k": [null, true, "it's"]}}}),
            "properties.s: unsupported schema {'title': 'x', 'default': 1.0, 'k': [None, True, \"it's\"]}",
        ),
        (
            json!({"properties": {"s": {"type": ["string", "integer"]}}}),
            "properties.s: 'type' has multiple non-null types; unions are not supported",
        ),
        (
            json!({"properties": {"s": {"anyOf": [{"type": "string"}, {"type": "integer"}]}}}),
            "properties.s: only 'Optional[...]' unions (one non-null branch) are supported, got 2",
        ),
        (
            json!({"properties": {"s": {"enum": "abc"}}}),
            "properties.s: 'enum' must be an array of values, got str",
        ),
        (
            json!({"properties": {"s": {"enum": []}}}),
            "properties.s: 'enum' must not be empty",
        ),
        (
            json!({"properties": {"s": {"enum": [1, "1"]}}}),
            "properties.s: enum values produce duplicate choice labels",
        ),
        (
            json!({"properties": {"s": {"type": "integer", "minimum": true, "maximum": 3}}}),
            "properties.s: a numeric field needs integer 'minimum' and 'maximum' to become a score",
        ),
        (
            json!({"properties": {"s": {"type": "number", "minimum": 0, "maximum": 3.0}}}),
            "properties.s: a numeric field needs integer 'minimum' and 'maximum' to become a score",
        ),
        (
            json!({"properties": {"s": {"type": "integer", "minimum": 5, "maximum": 3}}}),
            "properties.s: 'maximum' 3 is below 'minimum' 5",
        ),
        (
            json!({"properties": {"s": {"type": "integer", "minimum": 0, "maximum": 10}}}),
            "properties.s: 11 levels exceeds MAX_SCORE_LEVELS=10; narrow the range or use an enum",
        ),
        (
            json!({"properties": {"s": {"$ref": "#/$defs/Z"}}}),
            "properties.s: $ref '#/$defs/Z' does not resolve to an entry of this schema's '$defs' or 'definitions'",
        ),
        (
            json!({"properties": {"s": {"$ref": "#/$defs/A"}}, "$defs": {"A": {"$ref": "#/$defs/A"}}}),
            "properties.s: $ref '#/$defs/A' is recursive; flatten the schema",
        ),
        (
            json!({"properties": {"s": {"$ref": 5}}}),
            "properties.s: $ref 5 does not resolve to an entry of this schema's '$defs' or 'definitions'",
        ),
        (
            json!({"properties": {"s": 3}}),
            "properties.s: property must be an object, got int",
        ),
        (
            json!({"type": "array", "properties": {"s": {}}}),
            "the top level must be an object with 'properties'",
        ),
        (
            json!({"properties": {}}),
            "'properties' must be a non-empty object",
        ),
        (
            json!({"properties": []}),
            "'properties' must be a non-empty object",
        ),
        (json!([1]), "expected a JSON schema object, got list"),
    ];
    for (schema, expected) in cases {
        assert_eq!(schema_error(schema.clone()), expected, "{schema}");
    }
}

#[test]
fn the_limits_are_pythons() {
    let many: serde_json::Map<String, Value> = (0..33)
        .map(|i| (format!("f{i}"), json!({"type": "boolean"})))
        .collect();
    assert_eq!(
        schema_error(json!({"properties": many})),
        "33 properties exceeds MAX_PROPERTIES=32"
    );
    let options: Vec<Value> = (0..33).map(|i| json!(i)).collect();
    assert_eq!(
        schema_error(json!({"properties": {"s": {"enum": options}}})),
        "properties.s: 33 options exceeds MAX_OPTIONS=32"
    );
    assert_eq!(laya::structured::MAX_SCORE_LEVELS, 10);
}

#[test]
fn a_non_array_union_is_an_unsupported_schema() {
    // Python 0.5.10: only an array of object schemas is an `Optional[...]` wrapper, anything else
    // reaches the path-qualified rejection, and so does an array with a member that is no schema.
    for (union, shown) in [
        (json!(5), "5"),
        (json!(true), "True"),
        (json!({"a": 1}), "{'a': 1}"),
        (json!("x"), "'x'"),
    ] {
        assert_eq!(
            schema_error(json!({"properties": {"s": {"anyOf": union}}})),
            format!("properties.s: unsupported schema {{'anyOf': {shown}}}")
        );
    }
    assert_eq!(
        schema_error(json!({"properties": {"s": {"oneOf": [{"enum": ["a"]}, 3]}}})),
        "properties.s: unsupported schema {'oneOf': [{'enum': ['a']}, 3]}"
    );
}

// ---------------------------------------------------------------------------- projection

fn answer_set(entries: Vec<(&str, Answer)>) -> LayaResult {
    LayaResult::new(
        "fake",
        entries.iter().map(|(id, _)| id.to_string()).collect(),
        entries
            .into_iter()
            .map(|(id, a)| (id.to_string(), a))
            .collect::<HashMap<_, _>>(),
        Usage::default(),
    )
}

fn score(score: f64, probabilities: Vec<f64>) -> Answer {
    Answer::Score(ScoreAnswer::new(
        score,
        Vec::new(),
        probabilities,
        0.5,
        0.5,
        ActionInfo::default(),
    ))
}

fn choice(label: &str, labels: &[&str]) -> Answer {
    let probabilities: IndexMap<String, f64> =
        labels.iter().map(|l| (l.to_string(), 0.5)).collect();
    Answer::Choice(ChoiceAnswer::new(
        label,
        probabilities,
        0.5,
        0.5,
        ActionInfo::default(),
    ))
}

fn noul(p: f64, confidence: f64, answer_confidence: f64) -> Answer {
    Answer::Noul(NoulAnswer::new(
        p,
        confidence,
        answer_confidence,
        ActionInfo::default(),
    ))
}

#[test]
fn projection_maps_choice_values_levels_and_booleans() {
    let schema = json!({"properties": {
        "d": {"enum": ["a", 2, null]},
        "s": {"type": "integer", "minimum": 10, "maximum": 12},
        "n": {"type": "boolean"},
        "missing": {"type": "boolean"},
    }});
    let answers = answer_set(vec![
        ("d", choice("2", &["a", "2", "null"])),
        // The first of equal maxima wins.
        ("s", score(1.0, vec![0.4, 0.4, 0.2])),
        ("n", noul(0.5, 0.5, 0.5)),
        ("extra", noul(0.9, 0.9, 0.9)),
    ]);
    let values = answers_to_json(&answers, &schema).unwrap();
    assert_eq!(
        Value::Object(values),
        json!({"d": 2, "s": 10, "n": true}),
        "the choice is the schema's own value, the level carries the minimum, 0.5 is true, \
         a property with no answer is omitted"
    );
}

#[test]
fn an_answer_that_names_nothing_the_field_has_is_omitted() {
    // A choice naming none of the options, a score level past the field's own, and an answer of
    // another type than the field's carry nothing to project (Python 0.5.12 `_project`).
    let schema = json!({"properties": {
        "d": {"enum": ["a", "b"]},
        "s": {"type": "integer", "minimum": 1, "maximum": 3},
        "n": {"type": "boolean"},
    }});
    let answers = answer_set(vec![
        ("d", choice("zzz", &["a"])),
        ("s", score(99.0, vec![])),
        ("n", choice("a", &["a"])),
    ]);
    let values = answers_to_json(&answers, &schema).unwrap();
    assert_eq!(Value::Object(values), json!({}));
    let answers = answer_set(vec![("d", noul(0.9, 0.9, 0.9)), ("s", noul(0.9, 0.9, 0.9))]);
    let values = answers_to_json(&answers, &schema).unwrap();
    assert_eq!(Value::Object(values), json!({}));
}

/// A choice answer to a score field: `reported` are its label probabilities, in the order given.
fn choice_reporting(reported: &[(&str, f64)]) -> Answer {
    Answer::Choice(ChoiceAnswer::new(
        reported[0].0,
        reported.iter().map(|(l, p)| (l.to_string(), *p)).collect(),
        0.5,
        0.5,
        ActionInfo::default(),
    ))
}

/// Python 0.6.0 `_project` (b01d0a13): the level is the argmax over the reported keys that are
/// canonical integers, not over `range(len(probs))`. Python's own checks are the first three
/// (`{"2": 0.1, "4": 0.9}`, `{4: 0.5, 2: 0.5}` and `{"5": 1.0}` on a five-level field); integer
/// keys cannot occur here (a choice answer's labels are strings).
#[test]
fn a_score_field_reads_the_reported_level_indices() {
    let schema = json!({"properties": {"x": {"type": "integer", "minimum": 3, "maximum": 7}}});
    let project = |reported: &[(&str, f64)]| {
        let answers = answer_set(vec![("x", choice_reporting(reported))]);
        Value::Object(answers_to_json(&answers, &schema).unwrap())
    };
    assert_eq!(project(&[("2", 0.1), ("4", 0.9)]), json!({"x": 7}));
    // Equal weights: the lowest index wins, whatever the order they were reported in.
    assert_eq!(project(&[("4", 0.5), ("2", 0.5)]), json!({"x": 5}));
    assert_eq!(project(&[("2", 0.5), ("4", 0.5)]), json!({"x": 5}));
    // The highest reported index is past the five levels, so there is no usable answer.
    assert_eq!(project(&[("5", 1.0)]), json!({}));
    assert_eq!(project(&[("1", 0.1), ("5", 0.9)]), json!({}));
    // Labels that name no level (a choice answer's own labels): nothing to project.
    assert_eq!(project(&[("billing", 0.9), ("sales", 0.1)]), json!({}));
    // Only a canonical integer is a level: `int(key)` must succeed and `key == str(int(key))`.
    for spelled in [
        "02", " 2", "2 ", "+2", "2.0", "-0", "0x2", "1_0", "\u{663}", "",
    ] {
        assert_eq!(project(&[(spelled, 1.0)]), json!({}), "{spelled:?}");
        assert_eq!(
            project(&[(spelled, 0.9), ("1", 0.1)]),
            json!({"x": 4}),
            "{spelled:?} is skipped, not read"
        );
    }
    // A negative index is canonical, and a level below the first is no answer.
    assert_eq!(project(&[("-1", 0.9), ("0", 0.1)]), json!({}));
    assert_eq!(project(&[("-1", 0.1), ("0", 0.9)]), json!({"x": 3}));
    // An index beyond 64 bits is canonical too, and past the levels.
    assert_eq!(
        project(&[("99999999999999999999999", 0.9), ("0", 0.1)]),
        json!({})
    );
}

const NON_FINITE: [f64; 3] = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY];

/// Python 0.6.0 (#1697): a `noul`, a `score` or a probability weight that is not a finite number
/// is no usable answer, and the field is omitted (`_answer_number`). The null, list, mapping and
/// string payloads Python's checks also use are typed away; non-finite doubles are the payloads a
/// typed answer can hold (its constructors are public and check nothing).
#[test]
fn a_non_finite_noul_score_or_weight_omits_the_field() {
    let schema = json!({"properties": {
        "flag": {"type": "boolean"},
        "level": {"type": "integer", "minimum": 1, "maximum": 5},
    }});
    let project = |answer: (&str, Answer)| {
        Value::Object(answers_to_json(&answer_set(vec![answer]), &schema).unwrap())
    };
    for bad in NON_FINITE {
        assert_eq!(
            project(("flag", noul(bad, 0.5, 0.5))),
            json!({}),
            "noul {bad}"
        );
        assert_eq!(
            project(("level", score(bad, vec![]))),
            json!({}),
            "score {bad}"
        );
        assert_eq!(
            project(("level", score(1.0, vec![bad]))),
            json!({}),
            "weight {bad}"
        );
    }
    // Controls: the finite values project as before, an integer-valued score included.
    assert_eq!(
        project(("flag", noul(0.5, 0.5, 0.5))),
        json!({"flag": true})
    );
    assert_eq!(
        project(("flag", noul(0.49, 0.5, 0.5))),
        json!({"flag": false})
    );
    assert_eq!(project(("level", score(1.0, vec![]))), json!({"level": 2}));
    assert_eq!(
        project(("level", score(0.0, vec![0.0]))),
        json!({"level": 1})
    );
}

#[test]
fn one_non_finite_weight_omits_the_whole_score_field() {
    let schema = json!({"properties": {"level": {"type": "integer", "minimum": 1, "maximum": 5}}});
    for bad in NON_FINITE {
        // At any position, and even when another weight would have won; the score is ignored.
        for weights in [
            vec![bad, 0.7, 0.3],
            vec![0.2, bad, 0.8],
            vec![0.1, 0.2, bad],
        ] {
            let answers = answer_set(vec![("level", score(1.0, weights.clone()))]);
            let values = answers_to_json(&answers, &schema).unwrap();
            assert_eq!(Value::Object(values), json!({}), "{weights:?}");
        }
        // A choice answer's weights on a score field are read the same way, but only the ones
        // behind a level index count: an unreadable weight on a label that names no level is
        // not a candidate.
        let answers = answer_set(vec![("level", choice_reporting(&[("1", 0.3), ("2", bad)]))]);
        let values = answers_to_json(&answers, &schema).unwrap();
        assert_eq!(Value::Object(values), json!({}), "choice, level 2 is {bad}");
        let answers = answer_set(vec![(
            "level",
            choice_reporting(&[("1", 0.3), ("other", bad)]),
        )]);
        let values = answers_to_json(&answers, &schema).unwrap();
        assert_eq!(
            Value::Object(values),
            json!({"level": 2}),
            "choice, a label is {bad}"
        );
    }
    let answers = answer_set(vec![("level", score(1.0, vec![0.2, 0.5, 0.3]))]);
    let values = answers_to_json(&answers, &schema).unwrap();
    assert_eq!(Value::Object(values), json!({"level": 2}));
}

/// A predictor that answers with one fixed result.
struct Fixed(LayaResult);

impl LayaPredictor for Fixed {
    fn predict(&self, _: Value, _: &QuestionSet) -> Result<LayaResult> {
        Ok(self.0.clone())
    }
}

fn decide_fixed(answers: Vec<(&str, Answer)>, schema: &Value) -> laya::DecisionResult {
    let result = answer_set(answers);
    let router = LayaRouter::with_factory(LayaRouterOptions::default(), move |_, _| {
        Ok(Arc::new(Fixed(result.clone())) as Arc<dyn LayaPredictor>)
    })
    .unwrap();
    router
        .decide_detailed(
            "some state",
            Some(schema),
            None,
            None,
            None,
            None,
            None,
            &PredictOptions::new(),
        )
        .unwrap()
}

/// Python `_details`: an unreadable `confidence` reports 0.0, and an unreadable `noul` reports a
/// missing payload's pair, `{"false": 1.0, "true": 0.0}`.
#[test]
fn details_report_zero_for_a_non_finite_confidence_or_noul() {
    let schema = json!({"properties": {"flag": {"type": "boolean"}}});
    for bad in NON_FINITE {
        let detailed = decide_fixed(vec![("flag", noul(bad, bad, 0.5))], &schema);
        assert_eq!(
            Value::Object(detailed.values.clone()),
            json!({}),
            "noul {bad}"
        );
        assert_eq!(detailed.confidence["flag"], 0.0, "confidence {bad}");
        let pair: Vec<(&str, f64)> = detailed.probabilities["flag"]
            .iter()
            .map(|(k, v)| (k.as_str(), *v))
            .collect();
        assert_eq!(pair, [("false", 1.0), ("true", 0.0)], "noul {bad}");
        // The unreadable `noul` is the only thing replaced.
        assert_eq!(detailed.answer_confidence["flag"], Some(0.5));
    }
    // A readable noul beside an unreadable confidence, and the other way round.
    let detailed = decide_fixed(vec![("flag", noul(0.7, f64::NAN, 0.7))], &schema);
    assert_eq!(detailed.confidence["flag"], 0.0);
    assert_eq!(detailed.probabilities["flag"]["true"], 0.7);
    assert_eq!(Value::Object(detailed.values), json!({"flag": true}));
    let detailed = decide_fixed(vec![("flag", noul(f64::NAN, 0.6, 0.6))], &schema);
    assert_eq!(detailed.confidence["flag"], 0.6);
    // Controls: finite values are as before.
    let detailed = decide_fixed(vec![("flag", noul(0.25, 0.75, 0.75))], &schema);
    assert_eq!(detailed.confidence["flag"], 0.75);
    assert_eq!(detailed.probabilities["flag"]["false"], 0.75);
    assert_eq!(detailed.probabilities["flag"]["true"], 0.25);
}

#[test]
fn an_empty_score_falls_back_to_the_rounded_score_half_even_plus_the_minimum() {
    let schema = json!({"properties": {"s": {"type": "integer", "minimum": 10, "maximum": 19}}});
    for (value, expected) in [(0.5, 10), (1.5, 12), (2.5, 12), (3.5, 14), (-0.5, 10)] {
        let values =
            answers_to_json(&answer_set(vec![("s", score(value, vec![]))]), &schema).unwrap();
        assert_eq!(values["s"], json!(expected), "round({value})");
    }
}

#[test]
fn answers_to_json_validates_the_schema_as_python_does() {
    let error = answers_to_json(&answer_set(vec![]), &json!([1])).unwrap_err();
    assert_eq!(error.to_string(), "expected a JSON schema object, got list");
}

// ---------------------------------------------------------------------------- decide

type Seen = Arc<Mutex<Vec<(Vec<Value>, BatchOptions)>>>;

/// Answers every question of the set it is given, with the confidence its state names: the state
/// `"0.8"` gives each answer an `answer_confidence` of 0.8 and a noul probability of 0.8. A choice
/// answers its last label, a score puts its mass on the top level.
struct Fake {
    seen: Seen,
}

fn answers_for(state: &Value, questions: &QuestionSet) -> LayaResult {
    let c: f64 = state.as_str().and_then(|s| s.parse().ok()).unwrap_or(0.5);
    let mut order = Vec::new();
    let mut by_id = HashMap::new();
    for (id, question) in questions.iter() {
        let answer = match question {
            Question::Choice(q) => {
                let labels: Vec<&str> = q.labels().collect();
                let probabilities: IndexMap<String, f64> =
                    labels.iter().map(|l| (l.to_string(), 0.25)).collect();
                Answer::Choice(ChoiceAnswer::new(
                    labels[labels.len() - 1],
                    probabilities,
                    0.1,
                    c,
                    ActionInfo::default(),
                ))
            }
            Question::Score(q) => {
                let n = q.levels().len();
                let mut p = vec![0.1; n];
                p[n - 1] = 0.7;
                Answer::Score(ScoreAnswer::new(
                    1.6,
                    Vec::new(),
                    p,
                    0.1,
                    c,
                    ActionInfo::default(),
                ))
            }
            Question::Noul(_) => noul(c, 0.1, c),
        };
        order.push(id.to_string());
        by_id.insert(id.to_string(), answer);
    }
    LayaResult::new("fake", order, by_id, Usage::default())
}

impl LayaPredictor for Fake {
    fn predict(&self, state: Value, questions: &QuestionSet) -> Result<LayaResult> {
        Ok(answers_for(&state, questions))
    }

    fn as_batch_predictor(&self) -> Option<&dyn LayaBatchPredictor> {
        Some(self)
    }
}

impl LayaBatchPredictor for Fake {
    fn predict_batch(
        &self,
        states: &[Value],
        questions: &QuestionSet,
        options: &BatchOptions,
    ) -> Result<Vec<LayaResult>> {
        self.seen
            .lock()
            .unwrap()
            .push((states.to_vec(), options.clone()));
        Ok(states.iter().map(|s| answers_for(s, questions)).collect())
    }
}

type Builds = Arc<Mutex<Vec<LayaCheckpoint>>>;

fn fixture() -> (LayaRouter, Builds, Seen) {
    let builds: Builds = Arc::default();
    let seen: Seen = Arc::default();
    let (factory_builds, factory_seen) = (Arc::clone(&builds), Arc::clone(&seen));
    let router = LayaRouter::with_factory(LayaRouterOptions::default(), move |checkpoint, _| {
        factory_builds.lock().unwrap().push(checkpoint);
        Ok(Arc::new(Fake {
            seen: Arc::clone(&factory_seen),
        }) as Arc<dyn LayaPredictor>)
    })
    .expect("a fake router never fails to construct");
    (router, builds, seen)
}

fn ticket() -> Value {
    json!({"properties": {
        "dept": {"enum": ["billing", "support", 3]},
        "urgency": {"type": "integer", "minimum": 2, "maximum": 4},
        "human": {"type": "boolean"},
    }})
}

fn scalar(threshold: f64) -> PredictOptions {
    PredictOptions::new().min_confidence(MinConfidence::scalar(threshold).unwrap())
}

fn decide(
    router: &LayaRouter,
    state: &str,
    schema: Option<&Value>,
    questions: Option<&QuestionSet>,
    options: &PredictOptions,
) -> Result<laya::DecisionResult> {
    router.decide_detailed(
        state,
        schema,
        questions,
        Some("en"),
        None,
        None,
        None,
        options,
    )
}

#[test]
fn decide_returns_schema_shaped_values_with_details() {
    let (router, _, _) = fixture();
    let schema = ticket();
    let decided = decide(&router, "0.8", Some(&schema), None, &PredictOptions::new()).unwrap();
    let values = decided.values.clone();
    assert_eq!(
        Value::Object(values.clone()),
        json!({"dept": 3, "urgency": 4, "human": true})
    );
    assert_eq!(
        values.keys().collect::<Vec<_>>(),
        ["dept", "urgency", "human"]
    );
    assert_eq!(decided.confidence["dept"], 0.1);
    assert_eq!(decided.answer_confidence["dept"], Some(0.8));
    assert_eq!(decided.probabilities["dept"]["billing"], 0.25);
    assert_eq!(decided.probabilities["urgency"]["0"], 0.1);
    assert_eq!(decided.probabilities["urgency"]["2"], 0.7);
    assert_eq!(decided.answers.len(), 3);
    assert_eq!(
        decided.answers.keys().collect::<Vec<_>>(),
        ["dept", "urgency", "human"]
    );
    assert!(decided.routing.is_some(), "the router's decision is kept");
}

#[test]
fn noul_probabilities_are_rounded_to_four_as_python_rounds() {
    let (router, _, _) = fixture();
    let schema = json!({"properties": {"human": {"type": "boolean"}}});
    for (state, no, yes) in [
        ("0.12345", 0.8765, 0.1235),
        ("0.00625", 0.9938, 0.0063),
        ("0.03125", 0.9688, 0.0312),
        ("0.5", 0.5, 0.5),
    ] {
        let decided = decide(&router, state, Some(&schema), None, &PredictOptions::new()).unwrap();
        let probabilities = &decided.probabilities["human"];
        assert_eq!(probabilities.keys().collect::<Vec<_>>(), ["false", "true"]);
        assert_eq!(probabilities["false"], no, "{state}");
        assert_eq!(probabilities["true"], yes, "{state}");
    }
}

#[test]
fn the_gate_turns_a_flagged_field_into_null_and_keeps_the_answer() {
    let (router, _, _) = fixture();
    let schema = ticket();
    let decided = decide(&router, "0.8", Some(&schema), None, &scalar(0.9)).unwrap();
    assert_eq!(
        Value::Object(decided.values),
        json!({"dept": null, "urgency": null, "human": null})
    );
    assert!(decided.answers["dept"].low_confidence());
    assert_eq!(decided.answers["dept"].abstention(), Some("abstained"));
    let passed = decide(&router, "0.8", Some(&schema), None, &scalar(0.5)).unwrap();
    assert_eq!(passed.values["human"], json!(true));
}

#[test]
fn questions_mode_returns_the_raw_answers() {
    let (router, _, _) = fixture();
    let questions = QuestionSet::new()
        .with(
            "pick",
            Question::choice_labels("Which?", ["a", "b"]).unwrap(),
        )
        .unwrap();
    let decided = decide(&router, "0.8", None, Some(&questions), &scalar(0.5)).unwrap();
    // Python's `values` is `dict(answers)`: the raw answers, as the answer dicts.
    assert_eq!(
        decided.values.keys().collect::<Vec<_>>(),
        decided.answers.keys().collect::<Vec<_>>()
    );
    assert_eq!(decided.values["pick"]["type"], json!("choice"));
    assert_eq!(decided.values["pick"]["choice"], json!("b"));
    assert_eq!(decided.answers["pick"].as_choice().unwrap().choice, "b");
    assert_eq!(decided.answers["pick"].abstention(), Some("passed"));
}

#[test]
fn exactly_one_of_schema_and_questions_is_checked_first() {
    let (router, builds, _) = fixture();
    let schema = ticket();
    let questions = QuestionSet::new();
    for (s, q) in [(Some(&schema), Some(&questions)), (None, None)] {
        let error = decide(
            &router,
            "0.8",
            s,
            q,
            &PredictOptions::new().min_confidence(MinConfidence::Scalar(1.5)),
        )
        .unwrap_err();
        assert!(matches!(error, LayaError::InvalidQuestion(_)), "{error}");
        assert_eq!(
            error.to_string(),
            "pass exactly one of schema= or questions="
        );
    }
    // A JSON null schema is Python's None.
    let null = Value::Null;
    assert!(decide(&router, "0.8", Some(&null), None, &PredictOptions::new()).is_err());
    assert!(builds.lock().unwrap().is_empty());
}

#[test]
fn min_confidence_is_validated_before_the_schema_is_planned_and_nothing_loads() {
    let (router, builds, _) = fixture();
    let bad_schema = json!({"properties": {"s": {"type": "string"}}});
    let bad = PredictOptions::new().min_confidence(MinConfidence::Scalar(1.5));
    let error = decide(&router, "0.8", Some(&bad_schema), None, &bad).unwrap_err();
    assert!(
        matches!(error, LayaError::InvalidMinConfidence(_)),
        "{error}"
    );
    let error = decide(
        &router,
        "0.8",
        Some(&bad_schema),
        None,
        &PredictOptions::new(),
    )
    .unwrap_err();
    assert!(matches!(error, LayaError::SchemaError(_)), "{error}");
    let not_an_object = json!([1]);
    let error = decide(
        &router,
        "0.8",
        Some(&not_an_object),
        None,
        &PredictOptions::new(),
    )
    .unwrap_err();
    assert_eq!(
        error.to_string(),
        "expected a JSON schema dict or a pydantic model, got list"
    );
    assert!(
        builds.lock().unwrap().is_empty(),
        "a bad request loads nothing"
    );
}

#[test]
fn decide_batch_copies_the_request_keys_and_gates_after_predict_batch() {
    let (router, _, seen) = fixture();
    let schema = ticket();
    let states = [json!("0.95"), json!("0.2"), json!("0.8")];
    let options = BatchOptions::new()
        .min_confidence(MinConfidence::scalar(0.9).unwrap())
        .batch_size(2)
        .sort_by_length(true)
        .lang("fr")
        .max_len(300)
        .head_max_len(100);
    let results = router
        .decide_batch_detailed(
            &states,
            Some(&schema),
            None,
            Some("en"),
            None,
            None,
            &options,
        )
        .unwrap();
    let human: Vec<&Value> = results.iter().map(|r| &r.values["human"]).collect();
    assert_eq!(human, [&json!(true), &Value::Null, &Value::Null]);
    assert!(results.iter().all(|r| r.routing.is_some()));

    let seen = seen.lock().unwrap();
    assert_eq!(seen.len(), 1);
    let (seen_states, seen_options) = &seen[0];
    assert_eq!(seen_states.len(), 3);
    // The token budget rides on the requests (it is also what groups them); the rest is
    // call-level, and the gate is applied by the caller, not handed down.
    assert_eq!(seen_options.max_len, Some(300));
    assert_eq!(seen_options.head_max_len, Some(100));
    assert_eq!(seen_options.batch_size, Some(2));
    assert!(seen_options.sort_by_length);
    assert!(seen_options.min_confidence.is_none());
}

#[test]
fn decide_batch_checks_like_decide_and_accepts_no_states() {
    let (router, builds, _) = fixture();
    let schema = ticket();
    let bad = BatchOptions::new().min_confidence(MinConfidence::Scalar(-1.0));
    let error = router
        .decide_batch_detailed(&[], Some(&schema), None, None, None, None, &bad)
        .unwrap_err();
    assert!(
        matches!(error, LayaError::InvalidMinConfidence(_)),
        "{error}"
    );
    let error = router
        .decide_batch_detailed(&[], None, None, None, None, None, &BatchOptions::new())
        .unwrap_err();
    assert_eq!(
        error.to_string(),
        "pass exactly one of schema= or questions="
    );
    let none = router
        .decide_batch_detailed(
            &[],
            Some(&schema),
            None,
            None,
            None,
            None,
            &BatchOptions::new(),
        )
        .unwrap();
    assert!(none.is_empty());
    assert!(builds.lock().unwrap().is_empty());
}

#[test]
fn the_plain_forms_return_values_or_the_raw_answers() {
    let (router, _, seen) = fixture();
    let schema = ticket();
    let values = router
        .decide(
            "0.8",
            &schema,
            Some("en"),
            None,
            None,
            None,
            &PredictOptions::new(),
        )
        .unwrap();
    assert_eq!(
        Value::Object(values),
        json!({"dept": 3, "urgency": 4, "human": true})
    );
    let questions = QuestionSet::new()
        .with(
            "pick",
            Question::choice_labels("Which?", ["a", "b"]).unwrap(),
        )
        .unwrap();
    let answers = router
        .decide_questions(
            "0.8",
            &questions,
            Some("en"),
            None,
            None,
            None,
            &scalar(0.9),
        )
        .unwrap();
    assert_eq!(answers.keys().collect::<Vec<_>>(), ["pick"]);
    assert_eq!(answers["pick"].abstention(), Some("abstained"));

    let states = [json!("0.95"), json!("0.2")];
    let options = BatchOptions::new().min_confidence(MinConfidence::scalar(0.9).unwrap());
    let batch = router
        .decide_batch(&states, &schema, Some("en"), None, None, &options)
        .unwrap();
    assert_eq!(batch[0]["human"], json!(true));
    assert_eq!(batch[1]["human"], Value::Null);
    let raw = router
        .decide_batch_questions(&states, &questions, Some("en"), None, None, &options)
        .unwrap();
    assert_eq!(raw.len(), 2);
    assert_eq!(raw[1]["pick"].abstention(), Some("abstained"));
    assert!(seen.lock().unwrap().len() >= 2);
}

/// Python's `decide` calls `runner.predict(state, questions, **predict_kwargs)` and `decide_batch`
/// `runner.predict_batch(...)`, so the runner's installed hooks and the call's `hooks=` fire for
/// them as for a plain predict: one start and one end per state, nothing of their own.
#[test]
fn decide_fires_the_hooks_of_the_predict_it_makes() {
    let (router, _, _) = fixture();
    let (starts, ends) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
    let (on_start, on_end) = (Arc::clone(&starts), Arc::clone(&ends));
    router.add_hook(start_hook(move |_| {
        on_start.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }));
    router.add_hook(end_hook(move |_| {
        on_end.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }));
    let counts = || (starts.load(Ordering::SeqCst), ends.load(Ordering::SeqCst));
    let schema = ticket();
    assert_eq!(counts(), (0, 0));
    router
        .decide(
            "0.8",
            &schema,
            None,
            None,
            Some("en"),
            None,
            &PredictOptions::new(),
        )
        .unwrap();
    assert_eq!(counts(), (1, 1), "installed hooks, decide");
    let states = [json!("0.8"), json!("0.2"), json!("0.5")];
    router
        .decide_batch(
            &states,
            &schema,
            Some("en"),
            None,
            None,
            &BatchOptions::new(),
        )
        .unwrap();
    assert_eq!(
        counts(),
        (4, 4),
        "installed hooks, decide_batch: one per state"
    );

    // A hook passed to the call is appended to the installed ones.
    let called = Arc::new(AtomicUsize::new(0));
    let seen_by_call = Arc::clone(&called);
    let per_call = CallHooks::new().on_predict_start(move |_| {
        seen_by_call.fetch_add(1, Ordering::SeqCst);
        Ok(())
    });
    router
        .decide_detailed(
            "0.8",
            Some(&schema),
            None,
            Some("en"),
            None,
            None,
            None,
            &PredictOptions::new().hooks(per_call),
        )
        .unwrap();
    assert_eq!((called.load(Ordering::SeqCst), counts()), (1, (5, 5)));
}
