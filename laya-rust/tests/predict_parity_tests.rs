//! Tier 2: full answers against the ones Python recorded, which needs the model weights, for the
//! real-weights subset (`common::split_subset`). The other plain cases, and every refusal, run on
//! the stub (`parity_stub_tests`) through the same checks (`common::predict_replay`).
//!
//! The goldens come from the real `laya.Agent.system_one` running over the same ONNX graph, so any
//! gap here is this port's, not the model's. Recorded values are rounded to four decimals on both
//! sides, which is why the tolerances sit a little above 1e-4 rather than at zero.
//!
//! Run the full suite (all three checkpoints) with:
//! `LAYA_ONNX_ROOT=<parent-of-checkpoints> cargo test --release -- --test-threads=1`
//! `--test-threads=1` bounds memory: each test below loads one ~1.3-1.7 GB engine per checkpoint
//! into a local variable and drops it before moving to the next, so at most one is ever resident
//! *within* a test, but cargo's default parallel test scheduling could otherwise still run two of
//! these `#[test]` functions — each holding its own engine — at the same time.

mod common;

use common::engines;
use common::golden_data::{self, CheckpointGoldenData};
use common::predict_replay::{
    MAX_DIFF, PROB_TOLERANCE, assert_choice, assert_close, assert_noul, assert_score,
    check_predict_case,
};
use laya::answers::Answer;
use laya::laya_options::LayaCheckpoint;
use laya::questions::QuestionSet;
use std::sync::Arc;
use std::time::Instant;

#[test]
fn reproduces_the_recorded_answers() {
    let mut checked_any = false;

    for checkpoint in engines::checkpoints() {
        let Some(mut engines) = engines::CaseEngines::fused(checkpoint) else {
            continue;
        };
        let golden = CheckpointGoldenData::for_checkpoint(checkpoint.subdir());
        if !golden.available() {
            eprintln!("skip: no golden data for '{}'", checkpoint.subdir());
            continue;
        }

        for case in golden
            .success_cases()
            .into_iter()
            .filter(common::split_subset::contains)
        {
            checked_any = true;
            let root = golden.load_case(&case);
            let engine = engines.for_case(&root);
            let where_case = format!("{}/{case}", checkpoint.subdir());
            check_predict_case(engine, &where_case, &root);
        }
    }

    if !checked_any {
        eprintln!("skip: no golden data + artifacts found for any checkpoint");
    } else {
        eprintln!(
            "reproduces_the_recorded_answers: max abs diff across probability/confidence/action/score assertions = {}",
            *MAX_DIFF.lock().unwrap()
        );
    }
}

#[test]
fn reproduces_the_recorded_answers_for_the_split_layout() {
    // Same golden data, fewer assertions than `reproduces_the_recorded_answers` (the cases of
    // `common::split_subset`, which says why only those), but against
    // `<repo>/onnx-split/<ckpt>` (the layout laya-ts's exporter produces: `encoder.onnx` +
    // `head.onnx`) instead of the fused `model.onnx`. Skips per checkpoint exactly like the fused
    // test does when that checkpoint's split-layout export is not present locally — most
    // machines will not have one, and that is expected, not a failure.
    let mut checked_any = false;

    for checkpoint in engines::checkpoints() {
        let Some(mut engines) = engines::CaseEngines::split(checkpoint) else {
            continue;
        };
        let golden = CheckpointGoldenData::for_checkpoint(checkpoint.subdir());
        if !golden.available() {
            eprintln!("skip: no golden data for '{}'", checkpoint.subdir());
            continue;
        }

        // Only the subset (see `common::split_subset`); the router's cases are recorded too.
        for case in golden
            .success_cases()
            .into_iter()
            .filter(common::split_subset::contains)
        {
            checked_any = true;
            let root = golden.load_case(&case);
            let engine = engines.for_case(&root);
            let state = root["state"].clone();
            let questions = golden_data::build_questions(&root["questions"])
                .unwrap_or_else(|e| panic!("{}/{case}: {e}", checkpoint.subdir()));

            let result = engine
                .predict_with_options(
                    state,
                    &questions,
                    &golden_data::recorded_predict_options(&root),
                )
                .unwrap_or_else(|e| panic!("{}/{case}: predict failed: {e}", checkpoint.subdir()));
            let expected = &root["result"];
            let where_case = format!("{}/{case} (split layout)", checkpoint.subdir());
            common::result_compare::assert_state_usage_matches(&where_case, expected, &result);

            assert_eq!(
                expected["model"].as_str().unwrap(),
                result.model(),
                "{where_case}: model"
            );

            let answers = expected["answers"].as_object().unwrap();
            let expected_ids: Vec<&str> = answers.keys().map(String::as_str).collect();
            assert_eq!(
                expected_ids,
                result.ids(),
                "{where_case}: answer ids in order"
            );

            for (id, want) in answers {
                let got = result
                    .get(id)
                    .unwrap_or_else(|| panic!("{where_case}/{id}: missing answer"));
                let where_q = format!("{where_case}/{id}");

                assert_close(
                    want["confidence"].as_f64().unwrap(),
                    got.confidence(),
                    PROB_TOLERANCE,
                    &format!("{where_q}.confidence"),
                );

                assert_close(
                    want["answer_confidence"].as_f64().unwrap(),
                    got.answer_confidence(),
                    PROB_TOLERANCE,
                    &format!("{where_q}.answer_confidence"),
                );
                common::result_compare::assert_gate_matches(want, got, &where_q);
                match got {
                    Answer::Choice(choice) => assert_choice(want, choice, &where_q),
                    Answer::Score(score) => assert_score(want, score, &where_q),
                    Answer::Noul(noul) => assert_noul(want, noul, &where_q),
                }
            }
        }
    }

    if !checked_any {
        eprintln!(
            "skip: no split-layout ONNX artifacts + golden data found for any checkpoint under \
             <repo>/onnx-split/"
        );
    }
}

#[test]
fn answers_the_same_way_when_questions_are_asked_one_at_a_time() {
    // Every question rides in one batch, so a padding or masking mistake could let a question be
    // influenced by its neighbours. Asking them singly has to give the same answers.
    let Some(engine) = engines::load_selected(LayaCheckpoint::Multilingual) else {
        return;
    };
    let golden = CheckpointGoldenData::for_checkpoint(LayaCheckpoint::Multilingual.subdir());
    if !golden.available() {
        eprintln!("skip: no golden data for 'multilingual'");
        return;
    }
    let root = golden.load("case_quickstart.json");
    let state = root["state"].clone();
    let questions = golden_data::build_questions(&root["questions"]).expect("build_questions");

    let batched = engine
        .predict(state.clone(), &questions)
        .expect("batched predict");

    for id in questions.ids() {
        let single_set = QuestionSet::new()
            .with(id, questions.get(id).unwrap().clone())
            .expect("single-question set");
        let single = engine
            .predict(state.clone(), &single_set)
            .expect("single predict");
        assert_close(
            batched[id].confidence(),
            single[id].confidence(),
            PROB_TOLERANCE,
            &format!("{id}.confidence"),
        );
    }
}

#[test]
fn is_safe_to_call_from_several_threads_at_once() {
    // The engine is documented as shareable and a caller will hold it as a singleton, so the ONNX
    // session mutex and the tokenizer both have to tolerate concurrent use.
    let Some(engine) = engines::load_selected(LayaCheckpoint::Multilingual) else {
        return;
    };
    let golden = CheckpointGoldenData::for_checkpoint(LayaCheckpoint::Multilingual.subdir());
    if !golden.available() {
        eprintln!("skip: no golden data for 'multilingual'");
        return;
    }
    let root = golden.load("case_quickstart.json");
    let state = root["state"].clone();
    let questions = golden_data::build_questions(&root["questions"]).expect("build_questions");

    let engine = Arc::new(engine);
    let want = engine
        .predict(state.clone(), &questions)
        .expect("warm-up predict")
        .get("department")
        .unwrap()
        .as_choice()
        .unwrap()
        .choice
        .clone();

    let handles: Vec<_> = (0..8)
        .map(|_| {
            let engine = Arc::clone(&engine);
            let state = state.clone();
            let questions = questions.clone();
            std::thread::spawn(move || {
                engine
                    .predict(state, &questions)
                    .expect("concurrent predict")
                    .get("department")
                    .unwrap()
                    .as_choice()
                    .unwrap()
                    .choice
                    .clone()
            })
        })
        .collect();

    for handle in handles {
        let choice = handle.join().expect("thread panicked");
        assert_eq!(want, choice);
    }
}

#[test]
fn warm_predict_latency_is_reported() {
    // Not a parity check: reports the warm (post-warm-up) predict latency for the final report,
    // the way samples/Laya.Sample's Program.cs does with a Stopwatch. Run with `--nocapture` to
    // see the printed line.
    let Some(engine) = engines::load_selected(LayaCheckpoint::Multilingual) else {
        return;
    };
    let golden = CheckpointGoldenData::for_checkpoint(LayaCheckpoint::Multilingual.subdir());
    if !golden.available() {
        eprintln!("skip: no golden data for 'multilingual'");
        return;
    }
    let root = golden.load("case_quickstart.json");
    let state = root["state"].clone();
    let questions = golden_data::build_questions(&root["questions"]).expect("build_questions");

    // First call pays for ONNX Runtime session warm-up.
    let cold_start = Instant::now();
    engine
        .predict(state.clone(), &questions)
        .expect("cold predict");
    let cold = cold_start.elapsed();

    let warm_start = Instant::now();
    engine.predict(state, &questions).expect("warm predict");
    let warm = warm_start.elapsed();

    eprintln!(
        "warm_predict_latency_is_reported: multilingual cold={cold:?} warm={warm:?} (quickstart, {} questions)",
        questions.len()
    );
}
