//! Hooks on a real engine: the engine paths of `tests/test_hooks.py` and `tests/test_hooks_api.py`, run on the
//! first selected checkpoint's real weights. Skips (with a `skip:` line) when its artifacts are absent.
//!
//! Default hooks and the `log` capture are process-wide, so every test here takes the lock `serial` returns.
//! Each hook that must finish has at least 0.5 s to do it, and a hook that must overrun its timeout sleeps at
//! least a second past it, so a slow runner cannot turn either into a flake.

// Hook closures end in `Ok(vec.push(..))`; the unit is the point of the call.
#![allow(clippy::unit_arg)]

mod common;

/// One module, so the CI cells that skip these tests do it by the prefix `engine_hooks::`.
mod engine_hooks {

    use super::common::engines;

    struct Capture;
    static SEEN: Mutex<Vec<(ThreadId, String, log::Level, String)>> = Mutex::new(Vec::new());
    static INSTALL: Once = Once::new();

    impl log::Log for Capture {
        fn enabled(&self, _: &log::Metadata) -> bool {
            true
        }
        fn log(&self, record: &log::Record) {
            SEEN.lock().unwrap().push((
                std::thread::current().id(),
                record.target().to_string(),
                record.level(),
                record.args().to_string(),
            ));
        }
        fn flush(&self) {}
    }
    static LOGGER: Capture = Capture;

    /// Routes the `log` records of this process into the capture [`take_warnings`] reads.
    pub fn install_logger() {
        INSTALL.call_once(|| {
            log::set_logger(&LOGGER).expect("no other logger in the hooks test binary");
            log::set_max_level(log::LevelFilter::Warn);
        });
    }

    /// The warnings this thread's `laya` target raised since the last call.
    pub fn take_warnings() -> Vec<String> {
        let me = std::thread::current().id();
        let mut seen = SEEN.lock().unwrap();
        let mine = seen
            .iter()
            .filter(|(thread, target, level, _)| {
                *thread == me && target == "laya" && *level == log::Level::Warn
            })
            .map(|(_, _, _, message)| message.clone())
            .collect();
        seen.retain(|(thread, ..)| *thread != me);
        mine
    }

    /// The warnings of this thread, less the checkpoint's own notices a first call may add: the language
    /// override and, for a checkpoint that ships out-of-range temperatures, the clamp.
    fn hook_warnings() -> Vec<String> {
        take_warnings()
            .into_iter()
            .filter(|w| !w.starts_with("laya: language override") && !w.starts_with("laya ONNX:"))
            .collect()
    }
    use laya::answers::{ActionInfo, Answer, LayaResult, NoulAnswer, Usage};
    use laya::hooks::{
        CallHooks, Hook, HookError, HookEvent, HookRef, HookSettings, PredictContext,
        add_default_hook, clear_default_hooks, set_default_hooks, start_hook,
    };
    use laya::laya_engine::LayaEngine;
    use laya::questions::{Question, QuestionSet};
    use laya::{BatchOptions, LayaError, LongOptions, MinConfidence, PredictOptions};
    use serde_json::{Value, json};
    use std::collections::HashMap;
    use std::sync::Once;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex, MutexGuard};
    use std::thread::ThreadId;
    use std::time::{Duration, Instant};

    static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

    /// The test lock, with no default hooks left over from another test and a clean warning capture.
    struct Serial(#[allow(dead_code)] MutexGuard<'static, ()>);

    fn serial() -> Serial {
        let guard = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        clear_default_hooks();
        install_logger();
        laya::long_prediction::reset_warnings_shown();
        hook_warnings();
        Serial(guard)
    }

    impl Drop for Serial {
        fn drop(&mut self) {
            clear_default_hooks();
        }
    }

    type Action = Box<dyn Fn(&mut PredictContext) -> Result<(), HookError> + Send + Sync>;

    /// A hook made of closures, one per event it has.
    struct Scripted {
        name: &'static str,
        start: Option<Action>,
        end: Option<Action>,
        error: Option<Action>,
    }

    fn scripted(name: &'static str) -> Scripted {
        Scripted {
            name,
            start: None,
            end: None,
            error: None,
        }
    }

    impl Scripted {
        fn start(
            mut self,
            f: impl Fn(&mut PredictContext) -> Result<(), HookError> + Send + Sync + 'static,
        ) -> Self {
            self.start = Some(Box::new(f));
            self
        }
        fn end(
            mut self,
            f: impl Fn(&mut PredictContext) -> Result<(), HookError> + Send + Sync + 'static,
        ) -> Self {
            self.end = Some(Box::new(f));
            self
        }
        fn error(
            mut self,
            f: impl Fn(&mut PredictContext) -> Result<(), HookError> + Send + Sync + 'static,
        ) -> Self {
            self.error = Some(Box::new(f));
            self
        }
        fn build(self) -> HookRef {
            Arc::new(self)
        }
    }

    impl Hook for Scripted {
        fn name(&self) -> String {
            self.name.to_string()
        }
        fn handles(&self, event: HookEvent) -> bool {
            match event {
                HookEvent::PredictStart => self.start.is_some(),
                HookEvent::PredictEnd => self.end.is_some(),
                HookEvent::Error => self.error.is_some(),
                _ => false,
            }
        }
        fn on_predict_start(&self, ctx: &mut PredictContext) -> Result<(), HookError> {
            self.start.as_ref().map_or(Ok(()), |f| f(ctx))
        }
        fn on_predict_end(&self, ctx: &mut PredictContext) -> Result<(), HookError> {
            self.end.as_ref().map_or(Ok(()), |f| f(ctx))
        }
        fn on_error(&self, ctx: &mut PredictContext) -> Result<(), HookError> {
            self.error.as_ref().map_or(Ok(()), |f| f(ctx))
        }
    }

    type Events = Arc<Mutex<Vec<String>>>;

    /// A hook that appends `"<name>.<event>"` to `events` for each event it has.
    fn tracing(name: &'static str, events: &Events) -> HookRef {
        let (a, b, c) = (events.clone(), events.clone(), events.clone());
        scripted(name)
            .start(move |_| Ok(a.lock().unwrap().push(format!("{name}.start"))))
            .end(move |_| Ok(b.lock().unwrap().push(format!("{name}.end"))))
            .error(move |_| Ok(c.lock().unwrap().push(format!("{name}.error"))))
            .build()
    }

    fn events() -> Events {
        Events::default()
    }

    fn seen(events: &Events) -> Vec<String> {
        events.lock().unwrap().clone()
    }

    /// A real engine for the first selected checkpoint with this hook policy. Loading one costs seconds and
    /// about a gigabyte of weights, so the last one built is kept for the next test with the same policy and
    /// replaced (the old one freed) when the policy changes; it is handed out with no hooks installed (the
    /// caller holds `serial`, so nobody else is using it).
    fn engine_with(settings: HookSettings) -> Option<Arc<LayaEngine>> {
        assert!(
            settings.hooks.is_empty(),
            "install hooks on the shared engine, or use fresh_engine"
        );
        type Key = (bool, bool, Option<u64>);
        static LAST: Mutex<Option<(Key, Arc<LayaEngine>)>> = Mutex::new(None);
        let key = (
            settings.hooks_raise,
            settings.hooks_concurrent,
            settings.hooks_timeout.map(f64::to_bits),
        );
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        let engine = match last.as_ref() {
            Some((have, engine)) if *have == key => engine.clone(),
            _ => {
                // The hooks of a test capture their engine; drop them so the old one can be freed.
                if let Some((_, old)) = last.take() {
                    for hook in old.hooks() {
                        old.remove_hook(&hook);
                    }
                }
                let built = Arc::new(fresh_engine(settings)?);
                *last = Some((key, built.clone()));
                built
            }
        };
        for hook in engine.hooks() {
            engine.remove_hook(&hook);
        }
        Some(engine)
    }

    fn fresh_engine(settings: HookSettings) -> Option<LayaEngine> {
        let checkpoint = *engines::checkpoints().first()?;
        engines::load_with_hooks(checkpoint, settings)
    }

    fn engine() -> Option<Arc<LayaEngine>> {
        engine_with(HookSettings::default())
    }

    fn warn_only() -> HookSettings {
        HookSettings {
            hooks_raise: false,
            ..HookSettings::default()
        }
    }

    fn questions() -> QuestionSet {
        QuestionSet::new()
            .with(
                "a",
                Question::noul(json!("Is it urgent?"), Value::Null, Value::Null),
            )
            .unwrap()
            .with(
                "b",
                Question::noul(json!("Is it a refund?"), Value::Null, Value::Null),
            )
            .unwrap()
    }

    fn states(count: usize) -> Vec<Value> {
        (0..count)
            .map(|i| json!(format!("state number {i}")))
            .collect()
    }

    fn cached(model: &str, p: f64) -> LayaResult {
        let confidence = p.max(1.0 - p);
        LayaResult::new(
            model,
            vec!["a".to_string()],
            HashMap::from([(
                "a".to_string(),
                Answer::Noul(NoulAnswer::new(
                    p,
                    confidence,
                    confidence,
                    ActionInfo {
                        act_probability: 0.5,
                    },
                )),
            )]),
            Usage {
                input_tokens: 7,
                output_tokens: 0,
            },
        )
    }

    fn batch_with(hooks: CallHooks) -> BatchOptions {
        BatchOptions::new().hooks(hooks)
    }

    fn predict_with(hooks: CallHooks) -> PredictOptions {
        PredictOptions::new().hooks(hooks)
    }

    fn fail(
        message: &'static str,
    ) -> impl Fn(&mut PredictContext) -> Result<(), HookError> + Send + Sync {
        move |_| Err(HookError::new(message))
    }

    macro_rules! engine_or_skip {
        ($engine:expr) => {
            match $engine {
                Some(engine) => engine,
                None => {
                    eprintln!("skip: no ONNX artifacts available for the hook tests");
                    return;
                }
            }
        };
    }

    // ---- order, context, mutation ---------------------------------------------------------------------

    #[test]
    fn start_then_end_fire_once_each_in_order() {
        let _one = serial();
        let engine = engine_or_skip!(engine());
        let log = events();
        engine.add_hook(tracing("t", &log));
        engine
            .predict_batch(&states(2), &questions(), &BatchOptions::new())
            .unwrap();
        assert_eq!(["t.start", "t.end"], seen(&log).as_slice());
    }

    #[test]
    fn the_context_carries_what_python_gives_a_hook() {
        let _one = serial();
        let engine = engine_or_skip!(engine());
        type Start = (usize, usize, bool, String, Option<String>);
        type End = (usize, bool, Option<Usage>, bool, String);
        #[derive(Default)]
        struct Seen {
            start: Option<Start>,
            end: Option<End>,
        }
        let record = Arc::new(Mutex::new(Seen::default()));
        let (s, e) = (record.clone(), record.clone());
        engine.add_hook(
            scripted("t")
                .start(move |ctx| {
                    s.lock().unwrap().start = Some((
                        ctx.states.len(),
                        ctx.questions.len(),
                        ctx.results.is_none(),
                        ctx.run_id.clone(),
                        ctx.model.clone(),
                    ));
                    Ok(())
                })
                .end(move |ctx| {
                    e.lock().unwrap().end = Some((
                        ctx.results.as_ref().map_or(0, Vec::len),
                        ctx.elapsed_ms.is_some(),
                        ctx.usage,
                        ctx.error.is_none(),
                        ctx.run_id.clone(),
                    ));
                    Ok(())
                })
                .build(),
        );
        let results = engine
            .predict_batch(&states(2), &questions(), &BatchOptions::new())
            .unwrap();
        let seen = record.lock().unwrap();
        let (n_states, n_questions, no_results, start_id, model) = seen.start.clone().unwrap();
        assert_eq!((2, 2, true), (n_states, n_questions, no_results));
        assert_eq!(32, start_id.len());
        assert_eq!(
            engine.artifacts().directory.display().to_string(),
            model.unwrap()
        );
        let (n_results, elapsed, usage, no_error, end_id) = seen.end.clone().unwrap();
        assert_eq!((2, true, true), (n_results, elapsed, no_error));
        assert_eq!(start_id, end_id, "one run id for the whole call");
        let total: u32 = results.iter().map(|r| r.usage().input_tokens).sum();
        assert_eq!(total, usage.unwrap().input_tokens);
        assert_eq!(0, usage.unwrap().output_tokens);
    }

    #[test]
    fn every_call_has_its_own_run_id() {
        let _one = serial();
        let engine = engine_or_skip!(engine());
        let ids = Arc::new(Mutex::new(Vec::new()));
        let sink = ids.clone();
        engine.add_hook(
            scripted("t")
                .start(move |ctx| Ok(sink.lock().unwrap().push(ctx.run_id.clone())))
                .build(),
        );
        engine.predict(json!("a"), &questions()).unwrap();
        engine.predict(json!("a"), &questions()).unwrap();
        let ids = ids.lock().unwrap();
        assert_eq!(2, ids.len());
        assert_ne!(ids[0], ids[1]);
    }

    #[test]
    fn a_start_hook_rewrite_is_what_gets_scored() {
        let _one = serial();
        let engine = engine_or_skip!(engine());
        engine.add_hook(
            scripted("cut")
                .start(|ctx| Ok(ctx.states.truncate(1)))
                .build(),
        );
        let results = engine
            .predict_batch(&states(3), &questions(), &BatchOptions::new())
            .unwrap();
        assert_eq!(1, results.len());
    }

    #[test]
    fn an_end_hook_rewrite_is_what_is_returned() {
        let _one = serial();
        let engine = engine_or_skip!(engine());
        engine.add_hook(
            scripted("swap")
                .end(|ctx| Ok(ctx.results = Some(vec![cached("replaced", 0.3)])))
                .build(),
        );
        let results = engine
            .predict_batch(&states(3), &questions(), &BatchOptions::new())
            .unwrap();
        assert_eq!(1, results.len());
        assert_eq!("replaced", results[0].model());
    }

    #[test]
    fn a_start_hook_sets_the_token_budget_the_call_uses() {
        let _one = serial();
        let engine = engine_or_skip!(engine());
        let state = json!("a long enough state ".repeat(40));
        let plain = engine.predict(state.clone(), &questions()).unwrap();
        engine.add_hook(
            scripted("budget")
                .start(|ctx| Ok(ctx.max_len = Some(60)))
                .build(),
        );
        let narrowed = engine.predict(state, &questions()).unwrap();
        assert!(narrowed.usage().input_tokens < plain.usage().input_tokens);
    }

    #[test]
    fn predict_fires_the_hooks_with_the_one_state() {
        let _one = serial();
        let engine = engine_or_skip!(engine());
        let seen_states = Arc::new(Mutex::new(Vec::new()));
        let sink = seen_states.clone();
        engine.add_hook(
            scripted("t")
                .start(move |ctx| Ok(sink.lock().unwrap().push(ctx.states.clone())))
                .build(),
        );
        let result = engine.predict(json!("state"), &questions()).unwrap();
        assert_eq!(vec![vec![json!("state")]], *seen_states.lock().unwrap());
        assert_eq!(2, result.len());
    }

    #[test]
    fn a_start_hook_runs_before_the_null_state_check() {
        let _one = serial();
        let engine = engine_or_skip!(engine());
        let log = events();
        engine.add_hook(tracing("t", &log));
        let refused = engine
            .predict_batch(
                &[json!("ok"), Value::Null],
                &questions(),
                &BatchOptions::new(),
            )
            .unwrap_err();
        assert!(matches!(refused, LayaError::InvalidState(_)));
        assert_eq!(["t.start", "t.error", "t.end"], seen(&log).as_slice());
        // A start hook that repairs the state is never refused.
        let _repair = engine.hooks_installed([scripted("fix")
            .start(|ctx| Ok(ctx.states = states(2)))
            .build()]);
        assert!(
            engine
                .predict_batch(&[Value::Null], &questions(), &BatchOptions::new())
                .is_ok()
        );
    }

    // ---- skip -----------------------------------------------------------------------------------------

    #[test]
    fn skip_returns_the_cached_results_and_the_end_hooks_still_run() {
        let _one = serial();
        let engine = engine_or_skip!(engine());
        let log = events();
        engine.add_hook(
            scripted("cache")
                .start(|ctx| ctx.skip(vec![cached("cached", 0.9)]))
                .build(),
        );
        engine.add_hook(tracing("t", &log));
        let results = engine
            .predict_batch(&states(3), &questions(), &BatchOptions::new())
            .unwrap();
        assert_eq!("cached", results[0].model());
        assert_eq!(["t.start", "t.end"], seen(&log).as_slice());
    }

    #[test]
    fn skip_takes_one_result_per_state_or_one_for_the_call() {
        let _one = serial();
        let engine = engine_or_skip!(engine());
        let _scope = engine.hooks_installed([scripted("cache")
            .start(|ctx| {
                ctx.skip(vec![
                    cached("one", 0.1),
                    cached("two", 0.5),
                    cached("three", 0.9),
                ])
            })
            .build()]);
        let results = engine
            .predict_batch(&states(3), &questions(), &BatchOptions::new())
            .unwrap();
        let models: Vec<&str> = results.iter().map(LayaResult::model).collect();
        assert_eq!(["one", "two", "three"], models.as_slice());
    }

    #[test]
    fn a_wrong_skip_count_fails_inside_the_hook_under_the_hooks_raise_policy() {
        let _one = serial();
        let engine = engine_or_skip!(engine());
        let wrong = || {
            scripted("cache")
                .start(|ctx| ctx.skip(vec![cached("x", 0.5), cached("y", 0.5)]))
                .build()
        };
        let error = engine
            .predict_batch(
                &states(3),
                &questions(),
                &batch_with(CallHooks::new().hook(wrong())),
            )
            .unwrap_err();
        assert!(matches!(error, LayaError::HookFailed(_)));
        assert_eq!(
            "ctx.skip() takes one result for the whole call or one per state in ctx.states (3); got 2",
            error.to_string()
        );
        // Warned about instead, the call is then answered by the model.
        let results = engine
            .predict_batch(
                &states(3),
                &questions(),
                &batch_with(CallHooks::new().hook(wrong()).hooks_raise(false)),
            )
            .unwrap();
        assert_eq!(3, results.len());
        assert_eq!(
            [
                "laya: hook cache.on_predict_start failed: ctx.skip() takes one result for the whole call or one per state in ctx.states (3); got 2"
            ],
            hook_warnings().as_slice()
        );
    }

    // ---- composition ------------------------------------------------------------------------------------

    #[test]
    fn defaults_run_before_installed_before_per_call_and_the_end_callable_last() {
        let _one = serial();
        let engine = engine_or_skip!(engine());
        let log = events();
        add_default_hook(tracing("default", &log));
        engine.add_hook(tracing("installed", &log));
        let end_log = log.clone();
        let hooks = CallHooks::new()
            .hook(tracing("call", &log))
            .on_predict_end(move |_| Ok(end_log.lock().unwrap().push("callable.end".to_string())));
        engine
            .predict_batch(&states(1), &questions(), &batch_with(hooks))
            .unwrap();
        assert_eq!(
            [
                "default.start",
                "installed.start",
                "call.start",
                "default.end",
                "installed.end",
                "call.end",
                "callable.end"
            ],
            seen(&log).as_slice()
        );
    }

    #[test]
    fn default_hooks_set_after_the_engine_was_built_still_apply() {
        let _one = serial();
        let engine = engine_or_skip!(engine());
        let log = events();
        engine.predict(json!("a"), &questions()).unwrap();
        assert!(seen(&log).is_empty());
        set_default_hooks([tracing("late", &log)]);
        engine.predict(json!("a"), &questions()).unwrap();
        assert_eq!(["late.start", "late.end"], seen(&log).as_slice());
    }

    #[test]
    fn installed_hooks_are_removed_by_identity() {
        let _one = serial();
        let engine = engine_or_skip!(engine());
        let log = events();
        let first = tracing("first", &log);
        engine.add_hook(first.clone());
        engine.predict(json!("a"), &questions()).unwrap();
        assert_eq!(["first.start", "first.end"], seen(&log).as_slice());
        assert!(
            !engine.remove_hook(&tracing("first", &log)),
            "an equal-looking hook is another hook"
        );
        assert!(engine.remove_hook(&first));
        assert!(!engine.remove_hook(&first));
        assert!(engine.hooks().is_empty());
        engine.predict(json!("a"), &questions()).unwrap();
        assert_eq!(2, seen(&log).len());
    }

    #[test]
    fn a_hook_added_during_a_call_applies_from_the_next_call() {
        let _one = serial();
        let engine = engine_or_skip!(engine());
        let log = events();
        let late = tracing("late", &log);
        let added = Arc::new(AtomicUsize::new(0));
        let inner = engine.clone();
        engine.add_hook(
            scripted("adder")
                .start(move |_| {
                    if added.fetch_add(1, Ordering::SeqCst) == 0 {
                        inner.add_hook(late.clone());
                    }
                    Ok(())
                })
                .build(),
        );
        engine.predict(json!("a"), &questions()).unwrap();
        assert!(
            seen(&log).is_empty(),
            "the call in flight read its snapshot"
        );
        engine.predict(json!("a"), &questions()).unwrap();
        assert_eq!(["late.start", "late.end"], seen(&log).as_slice());
    }

    #[test]
    fn the_engine_reports_its_hook_settings() {
        let _one = serial();
        let engine = engine_or_skip!(engine());
        assert!(engine.hooks_raise() && engine.hooks_concurrent());
        assert_eq!(None, engine.hooks_timeout());
        let set = engine_or_skip!(engine_with(HookSettings {
            hooks_raise: false,
            hooks_concurrent: false,
            hooks_timeout: Some(1.5),
            ..HookSettings::default()
        }));
        assert!(!set.hooks_raise() && !set.hooks_concurrent());
        assert_eq!(Some(1.5), set.hooks_timeout());
    }

    #[test]
    fn hooks_given_at_construction_are_installed() {
        let _one = serial();
        let log = events();
        let engine = engine_or_skip!(fresh_engine(HookSettings {
            hooks: vec![tracing("built-in", &log)],
            ..HookSettings::default()
        }));
        assert_eq!(1, engine.hooks().len());
        engine.predict(json!("a"), &questions()).unwrap();
        assert_eq!(["built-in.start", "built-in.end"], seen(&log).as_slice());
    }

    #[test]
    fn an_invalid_engine_timeout_is_refused_when_the_engine_is_built() {
        let _one = serial();
        let Some(checkpoint) = engines::checkpoints().first().copied() else {
            return;
        };
        for (timeout, shown) in [
            (0.0, "0.0"),
            (-2.0, "-2.0"),
            (f64::NAN, "nan"),
            (f64::INFINITY, "inf"),
        ] {
            let built = engines::load_with_hooks_result(
                checkpoint,
                HookSettings {
                    hooks_timeout: Some(timeout),
                    ..HookSettings::default()
                },
            );
            let error = match built {
                // The loader printed the skip line: no artifacts for this checkpoint.
                None => return,
                Some(Ok(_)) => panic!("an engine with hooks_timeout={timeout} must not build"),
                Some(Err(error)) => error,
            };
            assert!(matches!(error, LayaError::InvalidHooksTimeout(_)));
            assert_eq!(
                format!("hooks_timeout must be a positive finite number or None; got {shown}"),
                error.to_string()
            );
        }
    }

    // ---- failures ----------------------------------------------------------------------------------------

    #[test]
    fn a_failing_hook_fails_the_call_when_hooks_raise_is_on() {
        let _one = serial();
        let engine = engine_or_skip!(engine());
        engine.add_hook(scripted("bad").start(fail("boom")).build());
        let error = engine.predict(json!("a"), &questions()).unwrap_err();
        assert!(matches!(error, LayaError::HookFailed(_)));
        assert_eq!("boom", error.to_string());
    }

    #[test]
    fn a_failing_hook_is_warned_about_and_skipped_when_hooks_raise_is_off() {
        let _one = serial();
        let engine = engine_or_skip!(engine_with(warn_only()));
        engine.add_hook(scripted("bad").start(fail("boom")).build());
        let result = engine.predict(json!("a"), &questions()).unwrap();
        assert_eq!(2, result.len());
        assert_eq!(
            ["laya: hook bad.on_predict_start failed: boom"],
            hook_warnings().as_slice()
        );
    }

    #[test]
    fn the_per_call_policy_overrides_the_engines_and_none_inherits_it() {
        let _one = serial();
        let lenient = engine_or_skip!(engine_with(warn_only()));
        lenient.add_hook(scripted("bad").start(fail("boom")).build());
        assert!(
            lenient
                .predict_with_options(json!("a"), &questions(), &predict_with(CallHooks::new()))
                .is_ok()
        );
        assert!(
            lenient
                .predict_with_options(
                    json!("a"),
                    &questions(),
                    &predict_with(CallHooks::new().hooks_raise(true))
                )
                .is_err()
        );
        let strict = engine_or_skip!(engine());
        strict.add_hook(scripted("bad").start(fail("boom")).build());
        assert!(
            strict
                .predict_with_options(json!("a"), &questions(), &predict_with(CallHooks::new()))
                .is_err()
        );
        assert!(
            strict
                .predict_with_options(
                    json!("a"),
                    &questions(),
                    &predict_with(CallHooks::new().hooks_raise(false))
                )
                .is_ok()
        );
    }

    #[test]
    fn a_failing_hook_does_not_stop_the_hooks_after_it_when_hooks_raise_is_off() {
        let _one = serial();
        let engine = engine_or_skip!(engine_with(warn_only()));
        let log = events();
        engine.add_hook(
            scripted("bad")
                .start(fail("boom"))
                .end(fail("bang"))
                .build(),
        );
        engine.add_hook(tracing("after", &log));
        engine.predict(json!("a"), &questions()).unwrap();
        assert_eq!(["after.start", "after.end"], seen(&log).as_slice());
        assert_eq!(
            [
                "laya: hook bad.on_predict_start failed: boom",
                "laya: hook bad.on_predict_end failed: bang"
            ],
            hook_warnings().as_slice()
        );
    }

    #[test]
    fn identical_warnings_print_once_and_distinct_texts_print_each() {
        let _one = serial();
        let engine = engine_or_skip!(engine_with(warn_only()));
        let counter = Arc::new(AtomicUsize::new(0));
        let c = counter.clone();
        engine.add_hook(
            scripted("drifting")
                .start(move |_| {
                    Err(HookError::new(format!(
                        "hook attempt {}",
                        c.fetch_add(1, Ordering::SeqCst) + 1
                    )))
                })
                .build(),
        );
        for _ in 0..3 {
            engine.predict(json!("a"), &questions()).unwrap();
        }
        assert_eq!(
            [
                "laya: hook drifting.on_predict_start failed: hook attempt 1",
                "laya: hook drifting.on_predict_start failed: hook attempt 2",
                "laya: hook drifting.on_predict_start failed: hook attempt 3"
            ],
            hook_warnings().as_slice()
        );
        let steady = engine_or_skip!(engine_with(warn_only()));
        steady.add_hook(scripted("steady").start(fail("same")).build());
        for _ in 0..3 {
            steady.predict(json!("a"), &questions()).unwrap();
        }
        assert_eq!(
            1,
            hook_warnings().len(),
            "the default filter shows an identical repeat once"
        );
    }

    #[test]
    fn two_instances_of_one_class_share_a_line_and_two_classes_do_not() {
        let _one = serial();
        let engine = engine_or_skip!(engine_with(warn_only()));
        engine.add_hook(scripted("A").start(fail("hook boom")).build());
        engine.add_hook(scripted("A").start(fail("hook boom")).build());
        engine.predict(json!("a"), &questions()).unwrap();
        assert_eq!(1, hook_warnings().len());
        laya::long_prediction::reset_warnings_shown();
        engine.add_hook(scripted("B").start(fail("hook boom")).build());
        engine.predict(json!("a"), &questions()).unwrap();
        assert_eq!(2, hook_warnings().len(), "A (once) and B");
    }

    #[test]
    fn a_closure_hook_is_named_by_its_adapter_in_the_warning() {
        let _one = serial();
        let engine = engine_or_skip!(engine());
        let hooks = CallHooks::new()
            .on_predict_start(fail("start boom"))
            .on_predict_end(fail("end boom"))
            .hooks_raise(false);
        engine
            .predict_batch(&states(1), &questions(), &batch_with(hooks))
            .unwrap();
        assert_eq!(
            [
                "laya: hook _StartAdapter.on_predict_start failed: start boom",
                "laya: hook _EndAdapter.on_predict_end failed: end boom"
            ],
            hook_warnings().as_slice()
        );
    }

    #[test]
    fn a_panicking_hook_unwinds_into_the_caller_and_fires_no_error_event() {
        let _one = serial();
        let engine = engine_or_skip!(engine());
        let log = events();
        engine.add_hook(scripted("panics").start(|_| panic!("hook panic")).build());
        engine.add_hook(tracing("t", &log));
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            engine.predict(json!("a"), &questions())
        }));
        assert!(outcome.is_err(), "a panic is not a hook failure");
        assert!(seen(&log).is_empty(), "no on_error, no on_predict_end");
    }

    #[test]
    fn on_error_fires_with_the_error_text_and_the_end_hooks_still_run() {
        let _one = serial();
        let engine = engine_or_skip!(engine());
        let log = events();
        let texts = Arc::new(Mutex::new(Vec::new()));
        let (t1, t2) = (texts.clone(), texts.clone());
        engine.add_hook(
            scripted("watch")
                .error(move |ctx| {
                    t1.lock()
                        .unwrap()
                        .push(("error", ctx.error.clone(), ctx.results.is_none()));
                    Ok(())
                })
                .end(move |ctx| {
                    t2.lock()
                        .unwrap()
                        .push(("end", ctx.error.clone(), ctx.results.is_none()));
                    Ok(())
                })
                .build(),
        );
        engine.add_hook(tracing("t", &log));
        let error = engine
            .predict_batch(&[Value::Null], &questions(), &BatchOptions::new())
            .unwrap_err();
        let text = error.to_string();
        assert_eq!(
            vec![
                ("error", Some(text.clone()), true),
                ("end", Some(text), true)
            ],
            *texts.lock().unwrap()
        );
        assert_eq!(["t.start", "t.error", "t.end"], seen(&log).as_slice());
    }

    #[test]
    fn a_hook_failing_in_on_error_rides_on_the_original_error() {
        let _one = serial();
        let engine = engine_or_skip!(engine());
        engine.add_hook(scripted("bad").error(fail("error boom")).build());
        let error = engine
            .predict_batch(&[Value::Null], &questions(), &BatchOptions::new())
            .unwrap_err();
        assert!(matches!(error.original(), LayaError::InvalidState(_)));
        assert_eq!(
            "state must not be None; pass a string, dict, or list",
            error.to_string()
        );
        assert_eq!("error boom", error.hook_error().unwrap().to_string());
    }

    #[test]
    fn a_hook_failing_in_the_end_event_after_an_error_does_not_replace_it() {
        let _one = serial();
        let engine = engine_or_skip!(engine());
        engine.add_hook(scripted("bad").end(fail("end boom")).build());
        let error = engine
            .predict_batch(&[Value::Null], &questions(), &BatchOptions::new())
            .unwrap_err();
        assert!(matches!(error.original(), LayaError::InvalidState(_)));
        assert_eq!("end boom", error.hook_error().unwrap().to_string());
    }

    #[test]
    fn a_hook_failing_in_the_end_event_of_a_good_call_fails_it() {
        let _one = serial();
        let engine = engine_or_skip!(engine());
        engine.add_hook(scripted("bad").end(fail("end boom")).build());
        let error = engine.predict(json!("a"), &questions()).unwrap_err();
        assert!(matches!(error, LayaError::HookFailed(_)));
        assert_eq!("end boom", error.to_string());
        assert!(error.hook_error().is_none());
    }

    #[test]
    fn the_confidence_gate_has_run_when_the_end_hook_fires() {
        let _one = serial();
        let engine = engine_or_skip!(engine());
        let gated = Arc::new(Mutex::new(Vec::new()));
        let sink = gated.clone();
        engine.add_hook(
            scripted("t")
                .end(move |ctx| {
                    for result in ctx.results.iter().flatten() {
                        for (_, answer) in result.iter() {
                            sink.lock().unwrap().push(answer.abstention().is_some());
                        }
                    }
                    Ok(())
                })
                .build(),
        );
        let options = BatchOptions::new().min_confidence(MinConfidence::scalar(0.99).unwrap());
        engine
            .predict_batch(&states(2), &questions(), &options)
            .unwrap();
        assert_eq!(vec![true; 4], *gated.lock().unwrap());
    }

    #[test]
    fn an_invalid_threshold_is_refused_before_any_hook_runs() {
        let _one = serial();
        let engine = engine_or_skip!(engine());
        let log = events();
        engine.add_hook(tracing("t", &log));
        let options = BatchOptions::new().min_confidence(MinConfidence::Scalar(2.0));
        let error = engine
            .predict_batch(&states(1), &questions(), &options)
            .unwrap_err();
        assert!(matches!(error, LayaError::InvalidMinConfidence(_)));
        assert!(seen(&log).is_empty());
    }

    // ---- timeouts ----------------------------------------------------------------------------------------

    fn sleeper(name: &'static str, seconds: f64) -> HookRef {
        scripted(name)
            .start(move |_| {
                std::thread::sleep(Duration::from_secs_f64(seconds));
                Ok(())
            })
            .build()
    }

    #[test]
    fn an_overrunning_hook_times_out_with_pythons_text_and_is_abandoned() {
        let _one = serial();
        let engine = engine_or_skip!(engine());
        engine.add_hook(sleeper("Slow", 1.5));
        let hooks = CallHooks::new().hooks_timeout(0.5);
        let began = Instant::now();
        let error = engine
            .predict_with_options(json!("a"), &questions(), &predict_with(hooks))
            .unwrap_err();
        assert!(
            began.elapsed() < Duration::from_millis(1400),
            "the caller did not wait for the hook"
        );
        assert!(matches!(error, LayaError::HookTimeout(_)));
        assert_eq!(
            "laya: hook Slow.on_predict_start exceeded 0.5s",
            error.to_string()
        );
    }

    #[test]
    fn the_timeout_text_formats_the_seconds_as_percent_g() {
        let _one = serial();
        let engine = engine_or_skip!(engine());
        engine.add_hook(sleeper("Slow", 1.5));
        for (seconds, shown) in [
            (0.001, "0.001"),
            (0.25, "0.25"),
            (0.000_01, "1e-05"),
            (0.1 + 0.2, "0.3"),
        ] {
            let hooks = CallHooks::new().hooks_timeout(seconds);
            let error = engine
                .predict_with_options(json!("a"), &questions(), &predict_with(hooks))
                .unwrap_err();
            assert_eq!(
                format!("laya: hook Slow.on_predict_start exceeded {shown}s"),
                error.to_string()
            );
        }
    }

    #[test]
    fn a_timeout_warns_under_hooks_raise_off_and_the_call_goes_on() {
        let _one = serial();
        let engine = engine_or_skip!(engine());
        engine.add_hook(sleeper("Slow", 1.5));
        let hooks = CallHooks::new().hooks_timeout(0.5).hooks_raise(false);
        let result = engine
            .predict_with_options(json!("a"), &questions(), &predict_with(hooks))
            .unwrap();
        assert_eq!(2, result.len());
        assert_eq!(
            [
                "laya: hook Slow.on_predict_start failed: laya: hook Slow.on_predict_start exceeded 0.5s"
            ],
            hook_warnings().as_slice()
        );
    }

    #[test]
    fn the_per_call_timeout_overrides_the_engines_and_none_inherits_it() {
        let _one = serial();
        let engine = engine_or_skip!(engine_with(HookSettings {
            hooks_timeout: Some(0.5),
            ..HookSettings::default()
        }));
        engine.add_hook(sleeper("Nap", 1.5));
        assert!(matches!(
            engine.predict(json!("a"), &questions()).unwrap_err(),
            LayaError::HookTimeout(_)
        ));
        let roomy = predict_with(CallHooks::new().hooks_timeout(5.0));
        assert!(
            engine
                .predict_with_options(json!("a"), &questions(), &roomy)
                .is_ok()
        );
    }

    #[test]
    fn an_invalid_per_call_timeout_is_refused_before_any_hook_runs() {
        let _one = serial();
        let engine = engine_or_skip!(engine());
        let log = events();
        engine.add_hook(tracing("t", &log));
        for (timeout, shown) in [
            (0.0, "0.0"),
            (-1.5, "-1.5"),
            (f64::NAN, "nan"),
            (f64::INFINITY, "inf"),
        ] {
            let hooks = CallHooks::new().hooks_timeout(timeout);
            let error = engine
                .predict_with_options(json!("a"), &questions(), &predict_with(hooks))
                .unwrap_err();
            assert!(matches!(error, LayaError::InvalidHooksTimeout(_)));
            assert_eq!(
                format!("hooks_timeout must be a positive finite number or None; got {shown}"),
                error.to_string()
            );
        }
        assert!(seen(&log).is_empty());
    }

    #[test]
    fn a_hook_under_a_timeout_changes_the_context_it_is_given_back() {
        let _one = serial();
        let engine = engine_or_skip!(engine());
        engine.add_hook(
            scripted("cut")
                .start(|ctx| Ok(ctx.states.truncate(1)))
                .build(),
        );
        let hooks = CallHooks::new().hooks_timeout(5.0);
        let results = engine
            .predict_batch(&states(3), &questions(), &batch_with(hooks))
            .unwrap();
        assert_eq!(1, results.len());
    }

    #[test]
    fn a_hook_under_a_timeout_that_fails_or_panics_reaches_the_caller_the_same_way() {
        let _one = serial();
        let engine = engine_or_skip!(engine());
        let hooks = || CallHooks::new().hooks_timeout(5.0);
        let failing = engine
            .predict_batch(
                &states(1),
                &questions(),
                &batch_with(hooks().on_predict_start(fail("boom"))),
            )
            .unwrap_err();
        assert_eq!("boom", failing.to_string());
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            engine.predict_batch(
                &states(1),
                &questions(),
                &batch_with(hooks().on_predict_start(|_| panic!("hook panic"))),
            )
        }));
        assert!(outcome.is_err());
    }

    #[test]
    fn what_an_abandoned_hook_does_later_is_lost() {
        let _one = serial();
        let engine = engine_or_skip!(engine());
        let late = Arc::new(Mutex::new(false));
        let flag = late.clone();
        engine.add_hook(
            scripted("Slow")
                .start(move |ctx| {
                    std::thread::sleep(Duration::from_millis(1500));
                    ctx.states.clear();
                    *flag.lock().unwrap() = true;
                    Ok(())
                })
                .build(),
        );
        let hooks = CallHooks::new().hooks_timeout(0.5).hooks_raise(false);
        let results = engine
            .predict_batch(&states(2), &questions(), &batch_with(hooks))
            .unwrap();
        assert_eq!(2, results.len(), "the call kept its states");
        std::thread::sleep(Duration::from_millis(2000));
        assert!(*late.lock().unwrap(), "the abandoned thread ran to its end");
    }

    // ---- concurrency -------------------------------------------------------------------------------------

    fn overlap_probe(live: &Arc<AtomicUsize>, peak: &Arc<AtomicUsize>) -> HookRef {
        let (live, peak) = (live.clone(), peak.clone());
        scripted("probe")
            .start(move |_| {
                let now = live.fetch_add(1, Ordering::SeqCst) + 1;
                peak.fetch_max(now, Ordering::SeqCst);
                std::thread::sleep(Duration::from_millis(150));
                live.fetch_sub(1, Ordering::SeqCst);
                Ok(())
            })
            .build()
    }

    fn run_two_calls_at_once(engine: &LayaEngine) {
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..2)
                .map(|_| scope.spawn(|| engine.predict(json!("a"), &questions()).unwrap()))
                .collect();
            for handle in handles {
                handle.join().unwrap();
            }
        });
    }

    #[test]
    fn hooks_of_concurrent_calls_overlap_unless_hooks_concurrent_is_off() {
        let _one = serial();
        for (concurrent, peak_wanted) in [(true, 2), (false, 1)] {
            let engine = engine_or_skip!(engine_with(HookSettings {
                hooks_concurrent: concurrent,
                ..HookSettings::default()
            }));
            let (live, peak) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
            engine.add_hook(overlap_probe(&live, &peak));
            run_two_calls_at_once(&engine);
            assert_eq!(
                peak_wanted,
                peak.load(Ordering::SeqCst),
                "hooks_concurrent={concurrent}"
            );
        }
    }

    #[test]
    fn the_lock_is_re_entrant_so_a_hook_may_call_the_engine() {
        let _one = serial();
        let engine = engine_or_skip!(engine_with(HookSettings {
            hooks_concurrent: false,
            ..HookSettings::default()
        }));
        let inner = engine.clone();
        let nested = Arc::new(AtomicUsize::new(0));
        let count = nested.clone();
        engine.add_hook(
            scripted("nest")
                .start(move |_| {
                    // One level only: the nested call fires this hook again.
                    if count.fetch_add(1, Ordering::SeqCst) == 0 {
                        inner.predict(json!("inner"), &questions())?;
                    }
                    Ok(())
                })
                .build(),
        );
        engine.predict(json!("outer"), &questions()).unwrap();
        assert_eq!(2, nested.load(Ordering::SeqCst));
    }

    // ---- predict_long ---------------------------------------------------------------------------------------

    fn long_state() -> Value {
        json!(format!(
            "{} {}",
            "Normal account activity. ".repeat(1200),
            "I want a refund today."
        ))
    }

    #[test]
    fn predict_long_hooks_see_the_windows_as_the_states() {
        let _one = serial();
        let engine = engine_or_skip!(engine());
        let counts = Arc::new(Mutex::new(Vec::new()));
        let (a, b) = (counts.clone(), counts.clone());
        engine.add_hook(
            scripted("t")
                .start(move |ctx| Ok(a.lock().unwrap().push(("start", ctx.states.len()))))
                .end(move |ctx| {
                    Ok(b.lock()
                        .unwrap()
                        .push(("end", ctx.results.as_ref().map_or(0, Vec::len))))
                })
                .build(),
        );
        let result = engine
            .predict_long(long_state(), &questions(), &LongOptions::new())
            .unwrap();
        let windows = result.scan_usage().unwrap().windows;
        assert!(windows > 1);
        assert_eq!(
            vec![("start", windows), ("end", windows)],
            *counts.lock().unwrap()
        );
        assert!(result.get("a").unwrap().window().is_some());
    }

    #[test]
    fn predict_long_of_a_state_that_fits_is_one_call_over_the_state() {
        let _one = serial();
        let engine = engine_or_skip!(engine());
        let counts = Arc::new(Mutex::new(Vec::new()));
        let sink = counts.clone();
        engine.add_hook(
            scripted("t")
                .start(move |ctx| Ok(sink.lock().unwrap().push(ctx.states.len())))
                .build(),
        );
        let result = engine
            .predict_long(json!("short"), &questions(), &LongOptions::new())
            .unwrap();
        assert_eq!(vec![1], *counts.lock().unwrap());
        assert_eq!(1, result.scan_usage().unwrap().windows);
    }

    #[test]
    fn a_start_hook_answering_a_long_state_passes_through_unattributed_with_a_warning() {
        let _one = serial();
        let engine = engine_or_skip!(engine());
        engine.add_hook(
            scripted("cache")
                .start(|ctx| ctx.skip(vec![cached("cached", 0.8)]))
                .build(),
        );
        let result = engine
            .predict_long(long_state(), &questions(), &LongOptions::new())
            .unwrap();
        assert_eq!("cached", result.model());
        assert_eq!(0, result.scan_usage().unwrap().windows);
        assert!(result.get("a").unwrap().window().is_none());
        assert_eq!(
            [
                "laya: predict_long: a hook answered the state before it was scanned, so no window decided the result and none is reported"
            ],
            hook_warnings().as_slice()
        );
    }

    #[test]
    fn a_hook_answering_a_long_state_per_window_is_refused() {
        let _one = serial();
        let engine = engine_or_skip!(engine());
        engine.add_hook(
            scripted("cache")
                .start(|ctx| {
                    let per_window = (0..ctx.states.len())
                        .map(|_| cached("cached", 0.5))
                        .collect();
                    ctx.skip(per_window)
                })
                .build(),
        );
        let error = engine
            .predict_long(long_state(), &questions(), &LongOptions::new())
            .unwrap_err();
        assert!(
            error
                .to_string()
                .starts_with("predict_long: a start hook answered this state with ")
        );
        assert!(error.to_string().ends_with(
            "results; ctx.skip() takes one result for the document, not one per window"
        ));
    }

    #[test]
    fn an_end_hook_that_reorders_the_windows_keeps_each_answers_window() {
        let _one = serial();
        let engine = engine_or_skip!(engine());
        let plain = engine
            .predict_long(long_state(), &questions(), &LongOptions::new())
            .unwrap();
        // Each window's answers as the scan produced them, before the hook reverses them.
        let seen: Arc<Mutex<Vec<LayaResult>>> = Arc::default();
        let record = Arc::clone(&seen);
        engine.add_hook(
            scripted("flip")
                .end(move |ctx| {
                    let results = ctx.results.as_mut().unwrap();
                    *record.lock().unwrap() = results.clone();
                    results.reverse();
                    Ok(())
                })
                .build(),
        );
        let flipped = engine
            .predict_long(long_state(), &questions(), &LongOptions::new())
            .unwrap();
        // Reordering the windows does not change how much evidence wins, and each answer names the
        // window it came from, not its position after the reversal. Windows tied on evidence may
        // trade places (Python's `max` keeps the first), so the test checks the named window's own
        // answer rather than expecting the same index.
        let seen = seen.lock().unwrap();
        for id in ["a", "b"] {
            let (before, after) = (plain.get(id).unwrap(), flipped.get(id).unwrap());
            assert!(before.window().is_some(), "{id}");
            assert_eq!(
                before.answer_confidence(),
                after.answer_confidence(),
                "{id}"
            );
            let named = after.window().expect(id).index;
            let origin = seen[named].get(id).unwrap();
            assert_eq!(
                origin.answer_confidence(),
                after.answer_confidence(),
                "{id}"
            );
            assert_eq!(origin.confidence(), after.confidence(), "{id}");
        }
    }

    #[test]
    fn an_end_hook_that_clones_the_results_leaves_the_answers_unattributed() {
        // Python tracks answer objects by id(); a copy is a different object, so it names no window.
        let _one = serial();
        let engine = engine_or_skip!(engine());
        engine.add_hook(
            scripted("copy")
                .end(|ctx| {
                    ctx.results = ctx.results.clone();
                    Ok(())
                })
                .build(),
        );
        let result = engine
            .predict_long(long_state(), &questions(), &LongOptions::new())
            .unwrap();
        for id in ["a", "b"] {
            assert!(result.get(id).unwrap().window().is_none(), "{id}");
        }
    }

    #[test]
    fn a_hook_timeout_does_not_cost_the_answers_their_window() {
        // The timeout path runs the hook on a copy of the context; that copy is the engine's own.
        let _one = serial();
        let engine = engine_or_skip!(engine_with(HookSettings {
            hooks_timeout: Some(30.0),
            ..HookSettings::default()
        }));
        engine.add_hook(scripted("w").end(|_| Ok(())).build());
        let result = engine
            .predict_long(long_state(), &questions(), &LongOptions::new())
            .unwrap();
        for id in ["a", "b"] {
            assert!(result.get(id).unwrap().window().is_some(), "{id}");
        }
    }

    #[test]
    fn an_end_hook_that_replaces_the_windows_leaves_the_answers_unattributed() {
        let _one = serial();
        let engine = engine_or_skip!(engine());
        engine.add_hook(
            scripted("swap")
                .end(|ctx| {
                    let n = ctx.results.as_ref().map_or(0, Vec::len);
                    ctx.results = Some(
                        (0..n)
                            .map(|i| cached("swapped", 0.1 + i as f64 / 100.0))
                            .collect(),
                    );
                    Ok(())
                })
                .build(),
        );
        let one_question = QuestionSet::new()
            .with(
                "a",
                Question::noul(json!("Is it urgent?"), Value::Null, Value::Null),
            )
            .unwrap();
        let result = engine
            .predict_long(long_state(), &one_question, &LongOptions::new())
            .unwrap();
        assert!(result.get("a").unwrap().window().is_none());
    }

    #[test]
    fn a_start_hook_that_rewrites_the_windows_leaves_the_answers_unattributed() {
        let _one = serial();
        let engine = engine_or_skip!(engine());
        engine.add_hook(
            scripted("cut")
                .start(|ctx| Ok(ctx.states = vec![json!("one"), json!("two")]))
                .build(),
        );
        let result = engine
            .predict_long(long_state(), &questions(), &LongOptions::new())
            .unwrap();
        assert_eq!(2, result.scan_usage().unwrap().windows);
        assert!(result.get("a").unwrap().window().is_none());
    }

    #[test]
    fn a_start_hook_that_leaves_no_windows_aggregates_nothing_and_warns() {
        let _one = serial();
        let engine = engine_or_skip!(engine());
        engine.add_hook(
            scripted("empty")
                .start(|ctx| Ok(ctx.states.clear()))
                .build(),
        );
        let result = engine
            .predict_long(long_state(), &questions(), &LongOptions::new())
            .unwrap();
        assert!(result.is_empty());
        assert_eq!(0, result.scan_usage().unwrap().windows);
        assert_eq!(
            [
                "laya: predict_long: a start hook left no states to score, so the call aggregated nothing and returns no answers"
            ],
            hook_warnings().as_slice()
        );
    }

    #[test]
    fn an_end_hook_that_drops_a_window_without_rewriting_the_scan_is_refused() {
        let _one = serial();
        let engine = engine_or_skip!(engine());
        engine.add_hook(
            scripted("trim")
                .end(|ctx| Ok(drop(ctx.results.as_mut().unwrap().pop())))
                .build(),
        );
        let error = engine
            .predict_long(long_state(), &questions(), &LongOptions::new())
            .unwrap_err();
        assert!(
            error
                .to_string()
                .starts_with("predict_long: the state was split into ")
        );
        assert!(
            error
                .to_string()
                .contains(" windows and the call returned ")
        );
    }

    #[test]
    fn a_start_hook_that_narrows_the_budget_below_what_the_scan_was_sized_for_is_refused() {
        let _one = serial();
        let engine = engine_or_skip!(engine());
        engine.add_hook(
            scripted("budget")
                .start(|ctx| Ok(ctx.max_len = Some(160)))
                .build(),
        );
        let error = engine
            .predict_long(long_state(), &questions(), &LongOptions::new())
            .unwrap_err();
        assert!(error.to_string().starts_with(
        "predict_long: after the start hooks ran, the questions and token budget (max_len=160 head_max_len="
    ));
        assert!(error.to_string().ends_with(
        "Pass window=/stride= explicitly, or call predict_batch directly, if you need a start hook to change either."
    ));
    }

    #[test]
    fn a_start_hook_failure_in_predict_long_fails_the_call() {
        let _one = serial();
        let engine = engine_or_skip!(engine());
        engine.add_hook(scripted("bad").start(fail("start boom")).build());
        let error = engine
            .predict_long(long_state(), &questions(), &LongOptions::new())
            .unwrap_err();
        assert_eq!("start boom", error.to_string());
    }

    #[test]
    fn per_call_hooks_on_predict_long_wrap_the_scan_once() {
        let _one = serial();
        let engine = engine_or_skip!(engine());
        let log = events();
        let options = LongOptions::new().hooks(CallHooks::new().hook(tracing("call", &log)));
        engine
            .predict_long(long_state(), &questions(), &options)
            .unwrap();
        assert_eq!(["call.start", "call.end"], seen(&log).as_slice());
    }

    #[test]
    fn start_hook_closures_work_through_the_free_function() {
        let _one = serial();
        let engine = engine_or_skip!(engine());
        let hit = Arc::new(AtomicUsize::new(0));
        let count = hit.clone();
        engine.add_hook(start_hook(move |_| {
            count.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }));
        engine.predict(json!("a"), &questions()).unwrap();
        assert_eq!(1, hit.load(Ordering::SeqCst));
    }
}
