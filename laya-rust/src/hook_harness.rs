//! A test seam: the engine's hook flow over fake inference, so the recorded hook cases replay
//! without a model. Not part of the supported API.

use crate::answers::{LayaResult, StateUsage};
use crate::batch_prediction::BatchOptions;
use crate::error::Result;
use crate::hooks::{
    DispatchPolicy, EngineHooks, HookEvent, HookRef, HookRegistry, HookSettings, PredictContext,
    SkipDefaults, dispatch,
};
use crate::laya_engine::run_hooked_with;
use crate::questions::QuestionSet;
use serde_json::Value;

/// What a fake inference is given: the states, the questions and the two length overrides that
/// survived the start hooks.
pub type FakeInference<'a> =
    dyn FnOnce(&[Value], &QuestionSet, Option<i64>, Option<i64>) -> Result<Vec<LayaResult>> + 'a;

/// An engine with no model: the hooks and policy of an engine, and a `predict_batch` whose
/// inference the caller supplies.
pub struct HookedFake {
    hooks: EngineHooks,
}

impl HookedFake {
    /// The engine's hook setup: the installed hooks and the policy of `settings`.
    pub fn new(settings: HookSettings) -> Result<Self> {
        Ok(Self {
            hooks: EngineHooks::new(settings)?,
        })
    }

    /// The registry behind the engine's `add_hook`, `remove_hook` and `hooks_installed`.
    pub fn registry(&self) -> &HookRegistry {
        &self.hooks.registry
    }

    /// `LayaEngine::predict_batch` with `infer` in place of the model; `model` is what hooks see
    /// as `ctx.model`. `skip_defaults` is what the router does around the engine calls it makes:
    /// the process-wide default hooks are left out of this call.
    pub fn predict_batch(
        &self,
        model: &str,
        states: Vec<Value>,
        questions: &QuestionSet,
        options: &BatchOptions,
        skip_defaults: bool,
        infer: Box<FakeInference<'_>>,
    ) -> Result<Vec<LayaResult>> {
        let _suppressed = skip_defaults.then(SkipDefaults::enter);
        run_hooked_with(
            &self.hooks,
            Some(model.to_string()),
            states,
            questions,
            options,
            None,
            infer,
        )
    }
}

/// Python's `dispatch` over `hooks` for `event`, with the caller's `raise` and no timeout or lock.
pub fn dispatch_event(
    hooks: &[HookRef],
    event: HookEvent,
    ctx: &mut PredictContext,
    raise: bool,
) -> Result<()> {
    let policy = DispatchPolicy {
        raise,
        timeout: None,
        lock: None,
        site: "hook_harness::dispatch_event",
    };
    dispatch(hooks, event, ctx, &policy)
}

/// The seconds as a timeout message prints them: Python's `'%g' % seconds`.
pub fn timeout_text(seconds: f64) -> String {
    crate::hooks::format_g(seconds)
}

/// `result` with the state-budget diagnostics a real engine call carries (`LayaResult::state_usage`),
/// which a hand-built result cannot set otherwise.
pub fn with_state_usage(result: LayaResult, usage: StateUsage) -> LayaResult {
    result.with_state_usage(usage)
}
