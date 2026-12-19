//! The hook types, registry and defaults of `laya::hooks`, without an engine: the parts of
//! `tests/test_hooks.py` and `tests/test_hooks_api.py` that are about the objects themselves. The
//! default hooks are process-wide, so every test that touches them takes `DEFAULTS`.

use laya::answers::{LayaResult, Usage};
use laya::hooks::{
    CallHooks, HOOK_EVENTS, Hook, HookError, HookEvent, HookRef, HookRegistry, HookSettings,
    PredictContext, add_default_hook, aggregate_usage, clear_default_hooks, compose_hooks,
    default_hooks, end_hook, set_default_hooks, start_hook, validate_timeout, validate_timeout_opt,
};
use laya::questions::QuestionSet;
use laya::{BatchOptions, LayaError, LongOptions, PredictOptions};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::error::Error;
use std::sync::{Arc, Mutex, MutexGuard};

static DEFAULTS: Mutex<()> = Mutex::new(());

/// Holds the defaults lock and starts from none; clears them again when dropped.
struct Defaults(#[allow(dead_code)] MutexGuard<'static, ()>);

fn defaults() -> Defaults {
    let guard = DEFAULTS.lock().unwrap_or_else(|e| e.into_inner());
    clear_default_hooks();
    Defaults(guard)
}

impl Drop for Defaults {
    fn drop(&mut self) {
        clear_default_hooks();
    }
}

struct Named(&'static str);

impl Hook for Named {
    fn name(&self) -> String {
        self.0.to_string()
    }
}

#[derive(Default)]
struct Unnamed;

impl Hook for Unnamed {}

fn hook(name: &'static str) -> HookRef {
    Arc::new(Named(name))
}

fn names(hooks: &[HookRef]) -> Vec<String> {
    hooks.iter().map(|h| h.name()).collect()
}

fn context(states: usize) -> PredictContext {
    PredictContext::new(vec![json!("s"); states], QuestionSet::new())
}

fn result(model: &str, input: u32, output: u32) -> LayaResult {
    LayaResult::new(
        model,
        Vec::new(),
        HashMap::new(),
        Usage {
            input_tokens: input,
            output_tokens: output,
        },
    )
}

#[test]
fn a_context_starts_empty_with_a_fresh_run_id() {
    let a = context(2);
    let b = context(2);
    assert_eq!(2, a.states.len());
    assert!(a.results.is_none() && a.decision.is_none() && a.model.is_none());
    assert!(a.max_len.is_none() && a.head_max_len.is_none());
    assert!(a.usage.is_none() && a.elapsed_ms.is_none() && a.error.is_none());
    assert_eq!(32, a.run_id.len());
    assert!(
        a.run_id
            .bytes()
            .all(|c| matches!(c, b'0'..=b'9' | b'a'..=b'f'))
    );
    assert_ne!(a.run_id, b.run_id);
}

#[test]
fn skip_takes_one_result_for_the_call_or_one_per_state() {
    let mut ctx = context(3);
    assert!(ctx.skip(vec![result("m", 1, 0)]).is_ok());
    assert_eq!(1, ctx.results.as_ref().unwrap().len());
    assert!(ctx.skip(vec![result("m", 1, 0); 3]).is_ok());
    assert_eq!(3, ctx.results.as_ref().unwrap().len());
}

#[test]
fn skip_refuses_any_other_count_with_pythons_text_and_leaves_the_results_alone() {
    let mut ctx = context(3);
    let error = ctx.skip(vec![result("m", 1, 0); 2]).unwrap_err();
    assert_eq!(
        "ctx.skip() takes one result for the whole call or one per state in ctx.states (3); got 2",
        error.to_string()
    );
    assert!(ctx.results.is_none());
    let error = ctx.skip(Vec::new()).unwrap_err();
    assert_eq!(
        "ctx.skip() takes one result for the whole call or one per state in ctx.states (3); got 0",
        error.to_string()
    );
}

#[test]
fn skip_accepts_no_results_for_no_states_and_two_for_two() {
    assert!(context(0).skip(Vec::new()).is_ok());
    assert!(context(2).skip(vec![result("m", 0, 0); 2]).is_ok());
    assert!(context(1).skip(vec![result("m", 0, 0); 2]).is_err());
}

#[test]
fn a_cloned_context_is_independent() {
    let mut ctx = context(1);
    let copy = ctx.clone();
    ctx.states.push(json!("more"));
    ctx.max_len = Some(10);
    assert_eq!(1, copy.states.len());
    assert_eq!(None, copy.max_len);
    assert_eq!(ctx.run_id, copy.run_id);
}

#[test]
fn hook_error_carries_a_message_or_an_error() {
    assert_eq!("boom", HookError::new("boom").to_string());
    assert_eq!("boom", HookError::from("boom").to_string());
    assert_eq!("boom", HookError::from(String::from("boom")).to_string());
    let io = std::io::Error::other("disk");
    assert_eq!("disk", HookError::from_error(io).to_string());
    let from_laya = HookError::from(LayaError::InvalidState("no".to_string()));
    assert_eq!("no", from_laya.to_string());
}

#[test]
fn a_hook_failure_reaches_the_caller_as_a_layaerror_that_names_it() {
    let error = LayaError::from(HookError::new("boom"));
    assert!(matches!(error, LayaError::HookFailed(_)));
    assert_eq!("boom", error.to_string());
    assert_eq!("boom", error.original().to_string());
    assert!(error.hook_error().is_none());
}

#[test]
fn the_default_hook_name_is_the_type_without_its_path() {
    assert_eq!("Unnamed", Unnamed.name());
    assert!(Unnamed.handles(HookEvent::Route));
    assert_eq!("_StartAdapter", start_hook(|_| Ok(())).name());
    assert_eq!("_EndAdapter", end_hook(|_| Ok(())).name());
}

#[test]
fn the_closure_adapters_handle_only_their_event() {
    let start = start_hook(|_| Ok(()));
    let end = end_hook(|_| Ok(()));
    for event in HOOK_EVENTS {
        assert_eq!(
            event == HookEvent::PredictStart,
            start.handles(event),
            "{event:?}"
        );
        assert_eq!(
            event == HookEvent::PredictEnd,
            end.handles(event),
            "{event:?}"
        );
    }
}

#[test]
fn the_six_events_have_pythons_names_in_order() {
    let names: Vec<&str> = HOOK_EVENTS.iter().map(|e| e.as_str()).collect();
    assert_eq!(
        [
            "on_predict_start",
            "on_predict_end",
            "on_route",
            "on_load",
            "on_evict",
            "on_error"
        ]
        .as_slice(),
        names.as_slice()
    );
}

#[test]
fn a_default_hook_does_nothing_for_every_event() {
    let mut ctx = context(1);
    let h = Unnamed;
    assert!(h.on_predict_start(&mut ctx).is_ok());
    assert!(h.on_predict_end(&mut ctx).is_ok());
    assert!(h.on_route(&mut ctx).is_ok());
    assert!(h.on_load(&mut ctx).is_ok());
    assert!(h.on_evict(&mut ctx).is_ok());
    assert!(h.on_error(&mut ctx).is_ok());
    assert_eq!(1, ctx.states.len());
}

#[test]
fn validate_timeout_accepts_a_positive_finite_number() {
    assert_eq!(0.5, validate_timeout(0.5).unwrap());
    assert_eq!(Some(2.0), validate_timeout_opt(Some(2.0)).unwrap());
    assert_eq!(None, validate_timeout_opt(None).unwrap());
    assert!(validate_timeout(f64::MIN_POSITIVE).is_ok());
}

#[test]
fn validate_timeout_refuses_the_rest_with_pythons_text() {
    for (value, shown) in [
        (0.0, "0.0"),
        (-1.0, "-1.0"),
        (-0.0, "-0.0"),
        (f64::NAN, "nan"),
        (f64::INFINITY, "inf"),
        (f64::NEG_INFINITY, "-inf"),
        (-1e-7, "-1e-07"),
    ] {
        let error = validate_timeout(value).unwrap_err();
        assert!(matches!(error, LayaError::InvalidHooksTimeout(_)));
        assert_eq!(
            format!("hooks_timeout must be a positive finite number or None; got {shown}"),
            error.to_string(),
            "{value}"
        );
    }
}

#[test]
fn aggregate_usage_sums_input_and_output_tokens() {
    let total = aggregate_usage(&[result("a", 5, 1), result("b", 7, 2), result("c", 0, 0)]);
    assert_eq!((12, 3), (total.input_tokens, total.output_tokens));
    let none = aggregate_usage(&[]);
    assert_eq!((0, 0), (none.input_tokens, none.output_tokens));
}

#[test]
fn the_registry_adds_and_removes_by_identity() {
    let registry = HookRegistry::new();
    let (a, b) = (hook("a"), hook("b"));
    registry.add_hook(Arc::clone(&a));
    registry.add_hooks([Arc::clone(&b), Arc::clone(&a)]);
    assert_eq!(["a", "b", "a"], names(&registry.hooks()).as_slice());
    // An equal-looking hook is a different hook.
    assert!(!registry.remove_hook(&hook("a")));
    // Removing takes every installed copy.
    assert!(registry.remove_hook(&a));
    assert_eq!(["b"], names(&registry.hooks()).as_slice());
    assert!(!registry.remove_hook(&a));
}

#[test]
fn a_snapshot_is_not_disturbed_by_later_changes() {
    let registry = HookRegistry::with_hooks(vec![hook("a")]);
    let snapshot = registry.hooks();
    registry.add_hook(hook("b"));
    assert_eq!(1, snapshot.len());
    assert_eq!(2, registry.hooks().len());
}

#[test]
fn a_scoped_install_restores_the_previous_list() {
    let registry = HookRegistry::new();
    let (a, b) = (hook("a"), hook("b"));
    registry.add_hook(Arc::clone(&a));
    {
        let _scope = registry.hooks_installed([Arc::clone(&b), Arc::clone(&a)]);
        assert_eq!(["a", "b", "a"], names(&registry.hooks()).as_slice());
    }
    // The hook that was already installed stays; only the block's own copy goes.
    assert_eq!(["a"], names(&registry.hooks()).as_slice());
}

#[test]
fn overlapping_scopes_and_hooks_added_inside_one_survive_the_other_exit() {
    let registry = HookRegistry::new();
    let (a, b, c) = (hook("a"), hook("b"), hook("c"));
    let first = registry.hooks_installed([Arc::clone(&a)]);
    let second = registry.hooks_installed([Arc::clone(&b)]);
    registry.add_hook(Arc::clone(&c));
    drop(first);
    assert_eq!(["b", "c"], names(&registry.hooks()).as_slice());
    drop(second);
    assert_eq!(["c"], names(&registry.hooks()).as_slice());
}

#[test]
fn the_scope_removes_the_most_recent_copy() {
    let registry = HookRegistry::new();
    let (a, b) = (hook("a"), hook("b"));
    registry.add_hook(Arc::clone(&a));
    registry.add_hook(Arc::clone(&b));
    let scope = registry.hooks_installed([Arc::clone(&a)]);
    registry.add_hook(Arc::clone(&b));
    drop(scope);
    assert_eq!(["a", "b", "b"], names(&registry.hooks()).as_slice());
}

#[test]
fn the_defaults_are_set_added_copied_and_cleared() {
    let _guard = defaults();
    assert!(default_hooks().is_empty());
    set_default_hooks([hook("a"), hook("b")]);
    add_default_hook(hook("c"));
    assert_eq!(["a", "b", "c"], names(&default_hooks()).as_slice());
    // A copy: changing it changes nothing.
    let mut copy = default_hooks();
    copy.clear();
    assert_eq!(3, default_hooks().len());
    set_default_hooks([hook("x")]);
    assert_eq!(["x"], names(&default_hooks()).as_slice());
    clear_default_hooks();
    assert!(default_hooks().is_empty());
}

#[test]
fn a_call_composes_defaults_then_installed_then_per_call_hooks() {
    let _guard = defaults();
    set_default_hooks([hook("default")]);
    let call = CallHooks::new()
        .hook(hook("call"))
        .hooks([hook("call2")])
        .on_predict_end(|_| Ok(()))
        .on_predict_start(|_| Ok(()));
    let installed = [hook("installed")];
    assert_eq!(
        [
            "default",
            "installed",
            "call",
            "call2",
            "_StartAdapter",
            "_EndAdapter"
        ],
        names(&compose_hooks(&installed, &call)).as_slice(),
        "defaults, installed, hooks, start callables, end callables"
    );
}

#[test]
fn the_defaults_are_read_when_the_call_is_composed() {
    let _guard = defaults();
    let installed = [hook("installed")];
    let call = CallHooks::new();
    assert_eq!(
        ["installed"],
        names(&compose_hooks(&installed, &call)).as_slice()
    );
    add_default_hook(hook("late"));
    assert_eq!(
        ["late", "installed"],
        names(&compose_hooks(&installed, &call)).as_slice()
    );
}

#[test]
fn call_hooks_compare_by_hook_identity() {
    let a = hook("a");
    let one = CallHooks::new().hook(Arc::clone(&a)).hooks_raise(false);
    let same = CallHooks::new().hook(Arc::clone(&a)).hooks_raise(false);
    let other = CallHooks::new().hook(hook("a")).hooks_raise(false);
    assert_eq!(one, same);
    assert_ne!(one, other);
    assert_ne!(one, CallHooks::new().hook(Arc::clone(&a)));
    assert_eq!(
        CallHooks::new().hooks_timeout(f64::NAN),
        CallHooks::new().hooks_timeout(f64::NAN)
    );
    assert_ne!(
        CallHooks::new().hooks_timeout(1.0),
        CallHooks::new().hooks_timeout(2.0)
    );
}

#[test]
fn call_hooks_report_what_they_override() {
    assert!(CallHooks::new().is_empty());
    assert!(CallHooks::new().raise_override().is_none());
    assert!(CallHooks::new().timeout_override().is_none());
    let call = CallHooks::new().hooks_raise(false).hooks_timeout(0.5);
    assert!(!call.is_empty());
    assert_eq!(Some(false), call.raise_override());
    assert_eq!(Some(0.5), call.timeout_override());
    assert!(!CallHooks::new().on_predict_start(|_| Ok(())).is_empty());
    assert!(format!("{call:?}").contains("hooks_raise"));
}

#[test]
fn the_call_options_carry_hooks_and_default_to_none() {
    assert!(PredictOptions::new().hooks.is_empty());
    assert!(BatchOptions::new().hooks.is_empty());
    assert!(LongOptions::new().hooks.is_empty());
    let call = CallHooks::new().hooks_raise(false);
    assert_eq!(call, PredictOptions::new().hooks(call.clone()).hooks);
    assert_eq!(call, BatchOptions::new().hooks(call.clone()).hooks);
    assert_eq!(call, LongOptions::new().hooks(call.clone()).hooks);
    // LongOptions is still Eq, so a hook set compares by identity too.
    let h = CallHooks::new().hook(hook("a"));
    assert_eq!(
        LongOptions::new().hooks(h.clone()),
        LongOptions::new().hooks(h)
    );
}

#[test]
fn the_engine_settings_default_to_python_defaults() {
    let settings = HookSettings::default();
    assert!(settings.hooks.is_empty());
    assert!(settings.hooks_raise);
    assert!(settings.hooks_concurrent);
    assert!(settings.hooks_timeout.is_none());
    assert!(format!("{settings:?}").contains("hooks_concurrent"));
}

#[test]
fn hooks_and_contexts_cross_threads() {
    fn send_sync<T: Send + Sync>() {}
    fn send<T: Send>() {}
    send_sync::<HookRef>();
    send_sync::<CallHooks>();
    send_sync::<HookSettings>();
    send_sync::<HookRegistry>();
    send::<PredictContext>();
    send::<HookError>();
}

#[test]
fn a_hook_can_hold_state_behind_a_mutex() {
    struct Counter(Mutex<u32>);
    impl Hook for Counter {
        fn on_predict_start(&self, _ctx: &mut PredictContext) -> Result<(), HookError> {
            *self.0.lock().unwrap() += 1;
            Ok(())
        }
    }
    let counter = Arc::new(Counter(Mutex::new(0)));
    let as_hook: HookRef = counter.clone();
    let mut ctx = context(1);
    as_hook.on_predict_start(&mut ctx).unwrap();
    as_hook.on_predict_start(&mut ctx).unwrap();
    assert_eq!(2, *counter.0.lock().unwrap());
}

#[test]
fn a_chained_error_displays_as_the_original_and_names_the_hook_error_as_its_source() {
    let original =
        LayaError::InvalidState("state must not be None; pass a string, dict, or list".to_string());
    let chained = LayaError::HookErrorChained {
        error: Box::new(original),
        hook_error: Box::new(LayaError::from(HookError::new("error boom"))),
    };
    assert_eq!(
        "state must not be None; pass a string, dict, or list",
        chained.to_string()
    );
    assert!(matches!(chained.original(), LayaError::InvalidState(_)));
    assert_eq!("error boom", chained.hook_error().unwrap().to_string());
    assert_eq!("error boom", chained.source().unwrap().to_string());
}

#[test]
fn json_in_a_context_is_kept_as_given() {
    let mut ctx = context(0);
    ctx.states = vec![Value::Null, json!({"a": 1}), json!([1, 2])];
    assert_eq!(3, ctx.states.len());
    assert!(ctx.states[0].is_null());
}
