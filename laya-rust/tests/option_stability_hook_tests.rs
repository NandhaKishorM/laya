//! `OptionStabilityHook` behaviour the recorded probe (`option_stability_tests.rs`) does not state:
//! concurrent calls, the failure path through the engine's hook flow, a scorer that answers the
//! variant questions the hook wrote, and the public surface. No model.

use indexmap::IndexMap;
use laya::answers::{ActionInfo, Answer, ChoiceAnswer, LayaResult, Usage};
use laya::hook_harness::HookedFake;
use laya::hooks::{Hook, HookEvent, HookSettings, PredictContext};
use laya::questions::{Question, QuestionSet};
use laya::{BatchOptions, LayaError, OptionStabilityHook, OptionStabilityOptions};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::sync::Arc;

fn team_questions() -> QuestionSet {
    QuestionSet::new()
        .with(
            "ask",
            Question::choice(
                "Which team?",
                [
                    ("refund", "money back"),
                    ("tech", "bug fix"),
                    ("sales", "pricing"),
                ],
            )
            .unwrap(),
        )
        .unwrap()
}

fn hook(seed: &str) -> Arc<OptionStabilityHook> {
    let mut options = OptionStabilityOptions::new(Some(0.77), Some(0.61));
    options.seed = Some(seed.to_string());
    Arc::new(OptionStabilityHook::new(options).unwrap())
}

/// A scorer that answers every choice question from the option text, as a model that reads the
/// descriptions would: the option whose description is "money back" always wins (0.8), the rest share
/// the remainder. Whatever label or position the variant shows it under.
fn score(questions: &QuestionSet, states: usize) -> Vec<LayaResult> {
    (0..states)
        .map(|_| {
            let mut order = Vec::new();
            let mut by_id = HashMap::new();
            for (id, question) in questions.iter() {
                let Question::Choice(choice) = question else {
                    continue;
                };
                let options = choice.options();
                let winner = options
                    .iter()
                    .position(|(_, desc)| desc == "money back")
                    .unwrap_or(0);
                let rest = 0.2 / (options.len() - 1) as f64;
                let probabilities: IndexMap<String, f64> = options
                    .iter()
                    .enumerate()
                    .map(|(i, (label, _))| (label.clone(), if i == winner { 0.8 } else { rest }))
                    .collect();
                by_id.insert(
                    id.to_string(),
                    Answer::Choice(ChoiceAnswer::new(
                        options[winner].0.clone(),
                        probabilities,
                        0.5,
                        0.8,
                        ActionInfo::default(),
                    )),
                );
                order.push(id.to_string());
            }
            LayaResult::new(
                "fake",
                order,
                by_id,
                Usage {
                    input_tokens: 10,
                    output_tokens: 0,
                },
            )
        })
        .collect()
}

#[test]
fn a_scorer_that_reads_the_descriptions_is_fully_stable_and_the_variants_are_removed() {
    let hook = hook("s");
    let fake = HookedFake::new(HookSettings {
        hooks: vec![hook.clone()],
        ..HookSettings::default()
    })
    .unwrap();
    let mut seen_questions = 0;
    let results = fake
        .predict_batch(
            "stub",
            vec![json!("I want my money back")],
            &team_questions(),
            &BatchOptions::new(),
            false,
            Box::new(|_, questions, _, _| {
                seen_questions = questions.len();
                Ok(score(questions, 1))
            }),
        )
        .unwrap();
    assert!(
        seen_questions > 1,
        "the model was given the variant rows ({seen_questions})"
    );
    let result = &results[0];
    assert_eq!(result.ids(), ["ask"]);
    let reliability = result["ask"]
        .reliability()
        .expect("reliability on the original");
    assert_eq!(reliability.stability, Some(1.0));
    assert_eq!(reliability.decision.as_deref(), Some("ACCEPT"));
    assert_eq!(reliability.distinct_choices, ["refund"]);
    assert_eq!(reliability.n_variants as u64, seen_questions as u64);
    assert_eq!(hook.pending_runs(), 0);
}

#[test]
fn a_failed_call_forgets_its_plan() {
    let hook = hook("s");
    let fake = HookedFake::new(HookSettings {
        hooks: vec![hook.clone()],
        ..HookSettings::default()
    })
    .unwrap();
    let error = fake
        .predict_batch(
            "stub",
            vec![json!("x")],
            &team_questions(),
            &BatchOptions::new(),
            false,
            Box::new(|_, _, _, _| Err(LayaError::Onnx("boom".to_string()))),
        )
        .unwrap_err();
    assert_eq!(error.to_string(), "boom");
    assert_eq!(hook.pending_runs(), 0);
}

#[test]
fn a_reserved_question_id_fails_the_call_with_pythons_text() {
    let hook = hook("s");
    let fake = HookedFake::new(HookSettings {
        hooks: vec![hook.clone()],
        ..HookSettings::default()
    })
    .unwrap();
    let questions = QuestionSet::new()
        .with(
            "a::rel1",
            Question::choice_labels("Pick", ["x", "y"]).unwrap(),
        )
        .unwrap();
    let error = fake
        .predict_batch(
            "stub",
            vec![json!("x")],
            &questions,
            &BatchOptions::new(),
            false,
            Box::new(|_, _, _, _| panic!("inference must not run")),
        )
        .unwrap_err();
    assert!(matches!(error, LayaError::HookFailed(_)), "{error:?}");
    assert_eq!(
        error.to_string(),
        "question id 'a::rel1' must not contain '::rel'"
    );
    assert_eq!(hook.pending_runs(), 0);
}

#[test]
fn concurrent_calls_keep_their_own_plans() {
    let hook = hook("s");
    let mut first = PredictContext::new(vec![json!("one")], team_questions());
    let mut second = PredictContext::new(vec![json!("two")], team_questions());
    hook.on_predict_start(&mut first).unwrap();
    hook.on_predict_start(&mut second).unwrap();
    assert_eq!(hook.pending_runs(), 2);
    assert!(
        first.questions.len() > 1 && second.questions.len() > 1,
        "both calls got variant rows"
    );

    first.results = Some(score(&first.questions, 1));
    hook.on_predict_end(&mut first).unwrap();
    assert_eq!(
        hook.pending_runs(),
        1,
        "ending one call leaves the other's plan"
    );
    assert!(
        first.results.as_ref().unwrap()[0]["ask"]
            .reliability()
            .is_some()
    );

    second.results = Some(score(&second.questions, 1));
    hook.on_error(&mut second).unwrap();
    assert_eq!(hook.pending_runs(), 0);
    hook.on_predict_end(&mut second).unwrap();
    assert!(
        second.results.as_ref().unwrap()[0]["ask"]
            .reliability()
            .is_none(),
        "a call whose plan was dropped by on_error is left as the model answered it"
    );
}

#[test]
fn the_state_seeds_the_shuffles_unless_a_seed_is_given() {
    let questions = Question::choice_labels("Pick", ["a", "b", "c", "d", "e", "f"]).unwrap();
    let ids_after = |hook: &OptionStabilityHook, state: Value| -> Vec<String> {
        let set = QuestionSet::new().with("q", questions.clone()).unwrap();
        let mut ctx = PredictContext::new(vec![state], set);
        hook.on_predict_start(&mut ctx).unwrap();
        let view: Vec<String> = ctx
            .questions
            .iter()
            .map(|(id, q)| {
                let labels: Vec<&str> = q.as_choice().unwrap().labels().collect();
                format!("{id}={}", labels.join(""))
            })
            .collect();
        view
    };
    let unseeded =
        Arc::new(OptionStabilityHook::new(OptionStabilityOptions::new(None, None)).unwrap());
    let same = ids_after(&unseeded, json!("the same text"));
    assert_eq!(same, ids_after(&unseeded, json!("the same text")));
    // A seed given to the hook is the seed whatever the state says.
    let seeded = hook("fixed");
    assert_eq!(
        ids_after(&seeded, json!("one")),
        ids_after(&seeded, json!("another"))
    );
}

#[test]
fn the_hook_handles_the_start_end_and_error_events_only() {
    let hook = hook("s");
    assert_eq!(hook.name(), "OptionStabilityHook");
    for event in [
        HookEvent::PredictStart,
        HookEvent::PredictEnd,
        HookEvent::Error,
    ] {
        assert!(hook.handles(event), "{event:?}");
    }
    for event in [HookEvent::Route, HookEvent::Load, HookEvent::Evict] {
        assert!(!hook.handles(event), "{event:?}");
    }
}

/// Recorded from Python's `OptionStabilityHook` (seed "s"): a variant whose descriptions are equal to
/// the original's under Python's `==` (`1 == 1.0 == True`) is the same probe and is dropped (#1493), so
/// `q::rel2` is a gap. Only the last case differs.
#[test]
fn numeric_descriptions_dedupe_with_pythons_equality() {
    let cases = [
        (json!([["A", 1], ["B", 1.0]]), vec!["q", "q::rel1"]),
        (json!([["A", 1], ["B", true]]), vec!["q", "q::rel1"]),
        (json!([["A", 0], ["B", false]]), vec!["q", "q::rel1"]),
        (json!([["A", 1], ["B", 2]]), vec!["q", "q::rel1", "q::rel3"]),
    ];
    for (options, expected) in cases {
        let pairs = options
            .as_array()
            .unwrap()
            .iter()
            .map(|p| (p[0].as_str().unwrap().to_string(), p[1].clone()));
        let questions = QuestionSet::new()
            .with("q", Question::choice("i", pairs).unwrap())
            .unwrap();
        let hook = hook("s");
        let mut ctx = PredictContext::new(vec![json!("x")], questions);
        hook.on_predict_start(&mut ctx).unwrap();
        let ids: Vec<&str> = ctx.questions.ids().collect();
        assert_eq!(ids, expected, "{options}");
    }
}
