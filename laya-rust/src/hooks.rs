//! Opt-in prediction hooks: observe or shape every decision without forking. Ports
//! `laya/hooks.py`.
//!
//! A [`Hook`] implements any subset of six lifecycle methods (the rest do nothing), and every
//! method takes a `&mut` [`PredictContext`] it may rewrite: `states` / `questions` in
//! `on_predict_start`, `results` in `on_predict_end`, or [`PredictContext::skip`] to answer from a
//! cache. Hooks are held as [`HookRef`] (`Arc<dyn Hook + Send + Sync>`), so one hook object can be
//! installed on an engine, in the process-wide defaults and on a call at once, and is removed by
//! identity (`Arc::ptr_eq`). For the single-event case [`start_hook`] and [`end_hook`] wrap a
//! closure, as Python's `on_predict_start=` / `on_predict_end=` do.
//!
//! A call runs, in this order, the process-wide defaults ([`set_default_hooks`]), the hooks installed
//! on the engine ([`crate::LayaEngine::add_hook`]) and the per-call hooks ([`CallHooks`]).
//!
//! A [`crate::LayaRouter`] has its own installed hooks and policy ([`crate::LayaRouterOptions::hooks`])
//! and fires the same events around a routed call, plus `on_route`, `on_load` and `on_evict`. The
//! engine it serves runs its own installed hooks for the nested call, without the defaults.
//!
//! ## What differs from Python
//!
//! * No `AsyncHook`: the crate has no async runtime. A hook that needs a future blocks on its own.
//! * A hook fails by returning `Err(`[`HookError`]`)`; a panic is not caught (Python lets a
//!   `BaseException` through the same way) and unwinds into the caller.
//! * With a `hooks_timeout` the hook runs on its own thread over a *copy* of the context, which
//!   replaces the caller's when the hook returns in time. A hook that overruns is abandoned, and
//!   whatever it changes afterwards is lost (Python shares one object, so the late changes land
//!   on it).
//! * `PredictContext` carries no `agent` or `router` reference, and `error` is the error's text.
//! * A hook entry cannot be a class, lack every event, or hold a non-callable event, so
//!   `normalise_hooks`'s `TypeError`s have no counterpart.

use crate::answers::{Answer, LayaResult, Usage};
use crate::error::{LayaError, Result};
use crate::laya_router::RouteDecision;
use crate::questions::{QuestionSet, QuestionType};
use serde_json::Value;
use std::cell::Cell;
use std::collections::HashMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::RecvTimeoutError;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::ThreadId;
use std::time::{Duration, Instant};

/// A hook as the engine holds it: shared, thread-safe, compared by identity.
pub type HookRef = Arc<dyn Hook + Send + Sync>;

/// Python's `HOOK_EVENTS`: the six lifecycle events, in its order.
pub const HOOK_EVENTS: [HookEvent; 6] = [
    HookEvent::PredictStart,
    HookEvent::PredictEnd,
    HookEvent::Route,
    HookEvent::Load,
    HookEvent::Evict,
    HookEvent::Error,
];

/// One of the six lifecycle events a [`Hook`] can handle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HookEvent {
    /// Before the inputs are checked and inference runs.
    PredictStart,
    /// After inference (or after a failure), always.
    PredictEnd,
    /// After the router chose a checkpoint.
    Route,
    /// After the router loaded a checkpoint.
    Load,
    /// After the router evicted a checkpoint.
    Evict,
    /// When the call failed, before `PredictEnd`.
    Error,
}

impl HookEvent {
    /// Python's method name for the event, as it appears in warnings and timeouts.
    pub fn as_str(self) -> &'static str {
        match self {
            HookEvent::PredictStart => "on_predict_start",
            HookEvent::PredictEnd => "on_predict_end",
            HookEvent::Route => "on_route",
            HookEvent::Load => "on_load",
            HookEvent::Evict => "on_evict",
            HookEvent::Error => "on_error",
        }
    }
}

/// Why a hook failed. Any message or error converts into it; it is what a hook method returns in
/// `Err`, and what the caller gets back as [`LayaError::HookFailed`] when `hooks_raise` is on.
#[derive(Debug)]
pub struct HookError {
    inner: Box<dyn std::error::Error + Send + Sync + 'static>,
    /// Built by [`HookError::from_error`]: `inner` is the caller's error, returned as the source.
    wraps: bool,
}

#[derive(Debug)]
struct Message(String);

impl std::fmt::Display for Message {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Message {}

impl HookError {
    /// A hook failure with this message.
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            inner: Box::new(Message(message.into())),
            wraps: false,
        }
    }

    /// A hook failure that wraps `error`, kept as the [`std::error::Error::source`] chain.
    pub fn from_error(error: impl std::error::Error + Send + Sync + 'static) -> Self {
        Self {
            inner: Box::new(error),
            wraps: true,
        }
    }
}

impl std::fmt::Display for HookError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.inner.fmt(f)
    }
}

impl std::error::Error for HookError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        // The wrapped error itself, so a caller can downcast it; a message has no source.
        if self.wraps { Some(&*self.inner) } else { None }
    }
}

impl From<&str> for HookError {
    fn from(message: &str) -> Self {
        Self::new(message)
    }
}

impl From<String> for HookError {
    fn from(message: String) -> Self {
        Self::new(message)
    }
}

impl From<LayaError> for HookError {
    fn from(error: LayaError) -> Self {
        Self::from_error(error)
    }
}

/// Mutable state passed to every hook for one call. Ports Python's `PredictContext`.
///
/// `states` / `questions` may be rewritten by `on_predict_start`; `results` may be rewritten by
/// `on_predict_end`. A start hook can call [`Self::skip`] to short-circuit inference with a cached
/// result. `#[non_exhaustive]`: build one with [`Self::new`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct PredictContext {
    /// The call's states. `predict` and `predict_long` pass the state as a one-element list; a
    /// `predict_long` scan passes every window as a state.
    pub states: Vec<Value>,
    /// The call's questions.
    pub questions: QuestionSet,
    /// 32 lowercase hex digits shared by every hook of one call.
    pub run_id: String,
    /// The results: `None` until inference or [`Self::skip`] sets them.
    pub results: Option<Vec<LayaResult>>,
    /// Router: the route decision.
    pub decision: Option<RouteDecision>,
    /// The resolved checkpoint: the engine's artifact directory.
    pub model: Option<String>,
    /// Per-call override of the checkpoint's `max_len`; `None` keeps it. A start hook may set it.
    pub max_len: Option<i64>,
    /// Per-call override of the checkpoint's `head_max_len`; `None` keeps it.
    pub head_max_len: Option<i64>,
    /// Input and output tokens summed over `results`; set before `on_predict_end`.
    pub usage: Option<Usage>,
    /// When the call began.
    pub started_at: Instant,
    /// Milliseconds since `started_at`; set before `on_predict_end`.
    pub elapsed_ms: Option<f64>,
    /// The text of the error the call failed with, for `on_error` and `on_predict_end`.
    pub error: Option<String>,
    /// What `predict_long` records of the call; see [`ScanEvidence`].
    pub(crate) scan: Option<Arc<Mutex<ScanEvidence>>>,
}

impl PredictContext {
    /// A context for `states` and `questions`, started now, with a fresh `run_id`.
    pub fn new(states: Vec<Value>, questions: QuestionSet) -> Self {
        Self {
            states,
            questions,
            run_id: new_run_id(),
            results: None,
            decision: None,
            model: None,
            max_len: None,
            head_max_len: None,
            usage: None,
            started_at: Instant::now(),
            elapsed_ms: None,
            error: None,
            scan: None,
        }
    }

    /// Set cached results from a start hook; inference is skipped, end hooks still run.
    ///
    /// `results` replaces the whole call, so it carries one entry per state in `ctx.states` (the
    /// shape `predict_batch` returns), in that order. The one other accepted shape is a single
    /// entry for the whole call, which is what `predict_long` takes as the document's answer.
    /// The count is checked here, so a wrong one fails inside the hook under the caller's
    /// `hooks_raise` policy instead of downstream.
    pub fn skip(&mut self, results: Vec<LayaResult>) -> std::result::Result<(), HookError> {
        if results.len() != 1 && results.len() != self.states.len() {
            return Err(HookError::new(format!(
                "ctx.skip() takes one result for the whole call or one per state in \
                 ctx.states ({}); got {}",
                self.states.len(),
                results.len()
            )));
        }
        self.results = Some(results);
        Ok(())
    }
}

/// A run id in the shape of Python's `uuid.uuid4().hex`: 32 lowercase hex digits with the version-4
/// and variant bits set. The bits come from std's randomly keyed hasher mixed with a counter and the
/// clock, so every call differs, but they are not a cryptographic random source (std has no
/// dependency-free OS random function; `getrandom` would be the one to add if that is wanted).
fn new_run_id() -> String {
    use std::collections::hash_map::RandomState;
    use std::hash::{BuildHasher, Hasher};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let mut bytes = [0u8; 16];
    for half in 0..2 {
        let mut hasher = RandomState::new().build_hasher();
        hasher.write_u64(COUNTER.fetch_add(1, Ordering::Relaxed));
        hasher.write_u128(nanos);
        bytes[half * 8..half * 8 + 8].copy_from_slice(&hasher.finish().to_le_bytes());
    }
    bytes[6] = (bytes[6] & 0x0f) | 0x40;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Optional lifecycle methods. Implement any subset; the rest do nothing. Ports `Hook` and
/// `BaseHook`.
///
/// Methods take `&self` because one hook object is shared (`Arc`) between calls and threads; keep
/// mutable state behind a `Mutex` or an atomic. A method returns `Err` to fail the call (see
/// [`CallHooks::hooks_raise`]).
pub trait Hook {
    /// The name Python would give the class: shown in the warning for a failing hook and in the
    /// text of a timeout. The default is the implementing type's name without its path.
    fn name(&self) -> String {
        short_type_name(std::any::type_name::<Self>())
    }

    /// Whether this hook has a method for `event`. The default is `true`, so every event is
    /// delivered. Return `false` for events the hook ignores to spare them a call (and, under a
    /// `hooks_timeout`, a thread); the router reads it to skip `on_route` work nobody wants.
    fn handles(&self, _event: HookEvent) -> bool {
        true
    }

    /// Before the inputs are checked and inference runs.
    fn on_predict_start(&self, _ctx: &mut PredictContext) -> std::result::Result<(), HookError> {
        Ok(())
    }

    /// After inference, or after a failure, once `elapsed_ms`, `usage` and the confidence gate are set.
    fn on_predict_end(&self, _ctx: &mut PredictContext) -> std::result::Result<(), HookError> {
        Ok(())
    }

    /// After the router chose a checkpoint.
    fn on_route(&self, _ctx: &mut PredictContext) -> std::result::Result<(), HookError> {
        Ok(())
    }

    /// After the router loaded a checkpoint.
    fn on_load(&self, _ctx: &mut PredictContext) -> std::result::Result<(), HookError> {
        Ok(())
    }

    /// After the router evicted a checkpoint.
    fn on_evict(&self, _ctx: &mut PredictContext) -> std::result::Result<(), HookError> {
        Ok(())
    }

    /// When the call failed, with `ctx.error` set, before `on_predict_end`.
    fn on_error(&self, _ctx: &mut PredictContext) -> std::result::Result<(), HookError> {
        Ok(())
    }
}

fn short_type_name(full: &str) -> String {
    let base = full.split('<').next().unwrap_or(full);
    base.rsplit("::").next().unwrap_or(base).to_string()
}

fn invoke(
    hook: &(dyn Hook + Send + Sync),
    event: HookEvent,
    ctx: &mut PredictContext,
) -> std::result::Result<(), HookError> {
    match event {
        HookEvent::PredictStart => hook.on_predict_start(ctx),
        HookEvent::PredictEnd => hook.on_predict_end(ctx),
        HookEvent::Route => hook.on_route(ctx),
        HookEvent::Load => hook.on_load(ctx),
        HookEvent::Evict => hook.on_evict(ctx),
        HookEvent::Error => hook.on_error(ctx),
    }
}

type HookFn = dyn Fn(&mut PredictContext) -> std::result::Result<(), HookError> + Send + Sync;

struct StartAdapter(Box<HookFn>);
struct EndAdapter(Box<HookFn>);

impl Hook for StartAdapter {
    fn name(&self) -> String {
        "_StartAdapter".to_string()
    }
    fn handles(&self, event: HookEvent) -> bool {
        event == HookEvent::PredictStart
    }
    fn on_predict_start(&self, ctx: &mut PredictContext) -> std::result::Result<(), HookError> {
        (self.0)(ctx)
    }
}

impl Hook for EndAdapter {
    fn name(&self) -> String {
        "_EndAdapter".to_string()
    }
    fn handles(&self, event: HookEvent) -> bool {
        event == HookEvent::PredictEnd
    }
    fn on_predict_end(&self, ctx: &mut PredictContext) -> std::result::Result<(), HookError> {
        (self.0)(ctx)
    }
}

/// Wraps a closure as a hook for `on_predict_start` only. Python's `on_predict_start=` callable.
pub fn start_hook(
    f: impl Fn(&mut PredictContext) -> std::result::Result<(), HookError> + Send + Sync + 'static,
) -> HookRef {
    Arc::new(StartAdapter(Box::new(f)))
}

/// Wraps a closure as a hook for `on_predict_end` only. Python's `on_predict_end=` callable.
pub fn end_hook(
    f: impl Fn(&mut PredictContext) -> std::result::Result<(), HookError> + Send + Sync + 'static,
) -> HookRef {
    Arc::new(EndAdapter(Box::new(f)))
}

/// The hooks and hook policy of one call, the Rust form of Python's per-call `hooks=`,
/// `on_predict_start=`, `on_predict_end=`, `hooks_raise=` and `hooks_timeout=` arguments. They are
/// appended after the engine's own hooks, in Python's order: `hooks`, then the start closures, then
/// the end closures. `hooks_raise` and `hooks_timeout` left unset inherit the engine's.
#[derive(Clone, Default)]
pub struct CallHooks {
    hooks: Vec<HookRef>,
    start: Vec<HookRef>,
    end: Vec<HookRef>,
    hooks_raise: Option<bool>,
    hooks_timeout: Option<f64>,
}

impl CallHooks {
    /// No per-call hooks, nothing overridden.
    pub fn new() -> Self {
        Self::default()
    }

    /// Append one hook. Python's `hooks=`.
    #[must_use]
    pub fn hook(mut self, hook: HookRef) -> Self {
        self.hooks.push(hook);
        self
    }

    /// Append several hooks, in order. Python's `hooks=[...]`.
    #[must_use]
    pub fn hooks(mut self, hooks: impl IntoIterator<Item = HookRef>) -> Self {
        self.hooks.extend(hooks);
        self
    }

    /// Append a start closure. Python's `on_predict_start=`.
    #[must_use]
    pub fn on_predict_start(
        mut self,
        f: impl Fn(&mut PredictContext) -> std::result::Result<(), HookError> + Send + Sync + 'static,
    ) -> Self {
        self.start.push(start_hook(f));
        self
    }

    /// Append an end closure. Python's `on_predict_end=`.
    #[must_use]
    pub fn on_predict_end(
        mut self,
        f: impl Fn(&mut PredictContext) -> std::result::Result<(), HookError> + Send + Sync + 'static,
    ) -> Self {
        self.end.push(end_hook(f));
        self
    }

    /// Override the engine's `hooks_raise` for this call: `false` warns about a failing hook and
    /// carries on instead of failing the call.
    #[must_use]
    pub fn hooks_raise(mut self, hooks_raise: bool) -> Self {
        self.hooks_raise = Some(hooks_raise);
        self
    }

    /// Override the engine's `hooks_timeout` for this call, in seconds. A value Python's
    /// `validate_timeout` refuses (not positive, or not finite) is
    /// [`LayaError::InvalidHooksTimeout`] when the call starts. As in Python, each hook call under a
    /// timeout runs on its own new thread, and a hook that overruns keeps running after the timeout
    /// fires: the timeout bounds the request, not the hook.
    #[must_use]
    pub fn hooks_timeout(mut self, seconds: f64) -> Self {
        self.hooks_timeout = Some(seconds);
        self
    }

    /// The per-call `hooks_raise` override, if set.
    pub fn raise_override(&self) -> Option<bool> {
        self.hooks_raise
    }

    /// The per-call `hooks_timeout` override as given, if set.
    pub fn timeout_override(&self) -> Option<f64> {
        self.hooks_timeout
    }

    /// Whether the call adds no hooks and overrides nothing.
    pub fn is_empty(&self) -> bool {
        self.hooks.is_empty()
            && self.start.is_empty()
            && self.end.is_empty()
            && self.hooks_raise.is_none()
            && self.hooks_timeout.is_none()
    }

    /// The per-call hooks in dispatch order, the probe (a start hook) after the start closures.
    fn ordered(&self, probe: Option<HookRef>) -> Vec<HookRef> {
        let mut all = self.hooks.clone();
        all.extend(self.start.iter().cloned());
        all.extend(probe);
        all.extend(self.end.iter().cloned());
        all
    }
}

fn same_hooks(a: &[HookRef], b: &[HookRef]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| Arc::ptr_eq(x, y))
}

impl PartialEq for CallHooks {
    /// Hooks compare by identity (`Arc::ptr_eq`), the timeout by its bits.
    fn eq(&self, other: &Self) -> bool {
        same_hooks(&self.hooks, &other.hooks)
            && same_hooks(&self.start, &other.start)
            && same_hooks(&self.end, &other.end)
            && self.hooks_raise == other.hooks_raise
            && self.hooks_timeout.map(f64::to_bits) == other.hooks_timeout.map(f64::to_bits)
    }
}

impl Eq for CallHooks {}

impl std::fmt::Debug for CallHooks {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CallHooks")
            .field("hooks", &self.hooks.len())
            .field("on_predict_start", &self.start.len())
            .field("on_predict_end", &self.end.len())
            .field("hooks_raise", &self.hooks_raise)
            .field("hooks_timeout", &self.hooks_timeout)
            .finish()
    }
}

/// How an engine is configured for hooks at construction: Python's `hooks=`, `hooks_raise=`,
/// `hooks_concurrent=` and `hooks_timeout=` constructor arguments, as [`crate::LayaOptions::hooks`].
#[derive(Clone)]
pub struct HookSettings {
    /// Hooks installed at construction.
    pub hooks: Vec<HookRef>,
    /// `true` (the default): a failing hook fails the call. `false`: it is warned about and the
    /// call carries on.
    pub hooks_raise: bool,
    /// `true` (the default): hooks of concurrent calls may run at the same time. `false`: hook calls
    /// are serialised by one re-entrant lock.
    pub hooks_concurrent: bool,
    /// Bounds each hook call, in seconds; `None` means no limit. Validated when the engine is
    /// built (see [`validate_timeout`]). As in Python, each hook call under a timeout runs on its
    /// own new thread, and a hook that overruns keeps running after the timeout fires: the timeout
    /// bounds the request, not the hook.
    pub hooks_timeout: Option<f64>,
}

impl Default for HookSettings {
    fn default() -> Self {
        Self {
            hooks: Vec::new(),
            hooks_raise: true,
            hooks_concurrent: true,
            hooks_timeout: None,
        }
    }
}

impl std::fmt::Debug for HookSettings {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HookSettings")
            .field("hooks", &self.hooks.len())
            .field("hooks_raise", &self.hooks_raise)
            .field("hooks_concurrent", &self.hooks_concurrent)
            .field("hooks_timeout", &self.hooks_timeout)
            .finish()
    }
}

fn locked<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// A runtime-mutable hook list. Ports `HookRegistry`: a call reads a snapshot, so adding or
/// removing a hook never disturbs a call in flight.
#[derive(Default)]
pub struct HookRegistry {
    hooks: Mutex<Vec<HookRef>>,
}

impl HookRegistry {
    /// An empty registry.
    pub fn new() -> Self {
        Self::default()
    }

    /// A registry holding `hooks`, in order.
    pub fn with_hooks(hooks: Vec<HookRef>) -> Self {
        Self {
            hooks: Mutex::new(hooks),
        }
    }

    /// Install one hook.
    pub fn add_hook(&self, hook: HookRef) {
        locked(&self.hooks).push(hook);
    }

    /// Install several hooks, in order.
    pub fn add_hooks(&self, hooks: impl IntoIterator<Item = HookRef>) {
        locked(&self.hooks).extend(hooks);
    }

    /// Remove a hook by identity, every installed copy of it. `true` if it was installed.
    pub fn remove_hook(&self, hook: &HookRef) -> bool {
        let mut hooks = locked(&self.hooks);
        let before = hooks.len();
        hooks.retain(|installed| !Arc::ptr_eq(installed, hook));
        hooks.len() < before
    }

    /// Install `hooks` until the returned guard drops, then remove them again. Each hook is removed
    /// once, the most recent copy, so a hook that was already installed stays installed, an
    /// overlapping block's hooks are untouched, and a hook added inside the block stays.
    #[must_use = "the hooks are removed when the guard is dropped"]
    pub fn hooks_installed(&self, hooks: impl IntoIterator<Item = HookRef>) -> HooksInstalled<'_> {
        let added: Vec<HookRef> = hooks.into_iter().collect();
        self.add_hooks(added.iter().cloned());
        HooksInstalled {
            registry: self,
            added,
        }
    }

    /// The installed hooks, in order: a copy.
    pub fn hooks(&self) -> Vec<HookRef> {
        locked(&self.hooks).clone()
    }
}

/// The guard of [`HookRegistry::hooks_installed`]: removes what the block installed on drop.
pub struct HooksInstalled<'a> {
    registry: &'a HookRegistry,
    added: Vec<HookRef>,
}

impl Drop for HooksInstalled<'_> {
    fn drop(&mut self) {
        let mut hooks = locked(&self.registry.hooks);
        for hook in &self.added {
            if let Some(index) = hooks.iter().rposition(|h| Arc::ptr_eq(h, hook)) {
                hooks.remove(index);
            }
        }
    }
}

static DEFAULT_HOOKS: Mutex<Vec<HookRef>> = Mutex::new(Vec::new());

thread_local! {
    static SKIP_DEFAULTS: Cell<bool> = const { Cell::new(false) };
}

/// The process-wide hooks, a copy, in order. Empty unless set via [`set_default_hooks`].
pub fn default_hooks() -> Vec<HookRef> {
    locked(&DEFAULT_HOOKS).clone()
}

/// Replace the process-wide default hooks. Defaults run before installed and per-call hooks for
/// every engine in the process, so a tracer or metrics hook does not have to be threaded through
/// every construction.
pub fn set_default_hooks(hooks: impl IntoIterator<Item = HookRef>) {
    *locked(&DEFAULT_HOOKS) = hooks.into_iter().collect();
}

/// Append one hook to the process-wide defaults.
pub fn add_default_hook(hook: HookRef) {
    locked(&DEFAULT_HOOKS).push(hook);
}

/// Remove every process-wide default hook.
pub fn clear_default_hooks() {
    locked(&DEFAULT_HOOKS).clear();
}

/// While alive, calls on this thread compose without the process-wide defaults: an outer call
/// that already ran them (the router) makes the engine calls it issues skip them, so they run
/// once. Python's `_SKIP_DEFAULTS` context variable; the hook thread of a timeout inherits it.
pub(crate) struct SkipDefaults {
    previous: bool,
}

impl SkipDefaults {
    pub(crate) fn enter() -> Self {
        Self::set(true)
    }

    fn set(value: bool) -> Self {
        Self {
            previous: SKIP_DEFAULTS.with(|flag| flag.replace(value)),
        }
    }
}

impl Drop for SkipDefaults {
    fn drop(&mut self) {
        SKIP_DEFAULTS.with(|flag| flag.set(self.previous));
    }
}

fn skip_defaults() -> bool {
    SKIP_DEFAULTS.with(Cell::get)
}

/// The effective hook list for one call: defaults (unless suppressed on this thread), then
/// `installed`, then the per-call hooks. Reads the defaults at call time, so hooks set after
/// construction still apply.
pub fn compose_hooks(installed: &[HookRef], call: &CallHooks) -> Vec<HookRef> {
    compose_with_probe(installed, call, None)
}

pub(crate) fn compose_with_probe(
    installed: &[HookRef],
    call: &CallHooks,
    probe: Option<HookRef>,
) -> Vec<HookRef> {
    let mut all = if skip_defaults() {
        Vec::new()
    } else {
        default_hooks()
    };
    all.extend(installed.iter().cloned());
    all.extend(call.ordered(probe));
    all
}

/// Python's `repr(float)` for the values `validate_timeout` refuses.
fn float_repr(value: f64) -> String {
    if value.is_nan() {
        "nan".to_string()
    } else if value.is_infinite() {
        if value > 0.0 { "inf" } else { "-inf" }.to_string()
    } else {
        crate::python_json::PythonJson::repr(value)
    }
}

/// Python's `validate_timeout`: `seconds` as a positive finite number, else
/// [`LayaError::InvalidHooksTimeout`]. A non-positive timeout is refused rather than left to a
/// join that returns before the hook has started, so the outcome of a fast hook would be a race.
pub fn validate_timeout(seconds: f64) -> Result<f64> {
    if !seconds.is_finite() || seconds <= 0.0 {
        return Err(LayaError::InvalidHooksTimeout(format!(
            "hooks_timeout must be a positive finite number or None; got {}",
            float_repr(seconds)
        )));
    }
    Ok(seconds)
}

/// [`validate_timeout`] for an optional value: `None` is no limit.
pub fn validate_timeout_opt(seconds: Option<f64>) -> Result<Option<f64>> {
    seconds.map(validate_timeout).transpose()
}

/// Python's `aggregate_usage`: the per-state token usage summed, so a hook sees one total.
pub fn aggregate_usage(results: &[LayaResult]) -> Usage {
    Usage {
        input_tokens: results
            .iter()
            .fold(0u32, |sum, r| sum.saturating_add(r.usage().input_tokens)),
        output_tokens: results
            .iter()
            .fold(0u32, |sum, r| sum.saturating_add(r.usage().output_tokens)),
    }
}

/// Python's `'%g' % value` for a positive finite number: six significant digits, no trailing
/// zeros, exponent form below 1e-4 and from 1e6.
pub(crate) fn format_g(value: f64) -> String {
    fn trim(text: &str) -> String {
        if text.contains('.') {
            text.trim_end_matches('0').trim_end_matches('.').to_string()
        } else {
            text.to_string()
        }
    }
    if value == 0.0 {
        return "0".to_string();
    }
    let scientific = format!("{value:.5e}");
    let (mantissa, exponent) = scientific.split_once('e').unwrap_or((&scientific, "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    if !(-4..6).contains(&exponent) {
        let sign = if exponent < 0 { '-' } else { '+' };
        return format!("{}e{sign}{:02}", trim(mantissa), exponent.abs());
    }
    let decimals = usize::try_from(5 - exponent).unwrap_or(0);
    trim(&format!("{value:.decimals$}"))
}

/// A lock one thread can take again while it holds it: Python's `threading.RLock`, used to
/// serialise hook calls when `hooks_concurrent` is off.
#[derive(Default)]
pub(crate) struct ReentrantLock {
    state: Mutex<(Option<ThreadId>, usize)>,
    released: Condvar,
}

pub(crate) struct ReentrantGuard<'a>(&'a ReentrantLock);

impl ReentrantLock {
    pub(crate) fn lock(&self) -> ReentrantGuard<'_> {
        let me = std::thread::current().id();
        let mut state = locked(&self.state);
        loop {
            match state.0 {
                None => {
                    *state = (Some(me), 1);
                    break;
                }
                Some(owner) if owner == me => {
                    state.1 += 1;
                    break;
                }
                Some(_) => {
                    state = self.released.wait(state).unwrap_or_else(|e| e.into_inner());
                }
            }
        }
        ReentrantGuard(self)
    }
}

impl Drop for ReentrantGuard<'_> {
    fn drop(&mut self) {
        let mut state = locked(&self.0.state);
        state.1 -= 1;
        if state.1 == 0 {
            state.0 = None;
            self.0.released.notify_one();
        }
    }
}

/// How one dispatch behaves: Python's `raise_errors`, `lock` and `timeout`, plus the call site a
/// warning is remembered under (Python's warning registry is keyed by the line that warns).
pub(crate) struct DispatchPolicy<'a> {
    pub(crate) raise: bool,
    pub(crate) timeout: Option<f64>,
    pub(crate) lock: Option<&'a ReentrantLock>,
    pub(crate) site: &'static str,
}

/// Calls one hook method, on its own thread when there is a timeout.
fn call_hook(
    hook: &HookRef,
    event: HookEvent,
    ctx: &mut PredictContext,
    timeout: Option<f64>,
) -> Result<()> {
    let Some(seconds) = validate_timeout_opt(timeout)? else {
        return invoke(&**hook, event, ctx).map_err(LayaError::HookFailed);
    };
    let (sender, receiver) = std::sync::mpsc::channel();
    let worker = Arc::clone(hook);
    let mut copy = ctx.clone();
    // A clone names no scan window; this copy is the engine's own, so it keeps them.
    if let (Some(from), Some(to)) = (ctx.results.as_ref(), copy.results.as_mut()) {
        for (to, from) in to.iter_mut().zip(from) {
            to.copy_scan_origin_from(from);
        }
    }
    let skip = skip_defaults();
    std::thread::Builder::new()
        .name("laya-hook-timeout".to_string())
        .spawn(move || {
            let _inherit = SkipDefaults::set(skip);
            let outcome = catch_unwind(AssertUnwindSafe(|| {
                let result = invoke(&*worker, event, &mut copy);
                (result, copy)
            }));
            let _ = sender.send(outcome);
        })
        .map_err(|e| {
            LayaError::HookFailed(HookError::new(format!(
                "could not start the hook thread: {e}"
            )))
        })?;
    let received = match Duration::try_from_secs_f64(seconds) {
        Ok(wait) => receiver.recv_timeout(wait),
        Err(_) => receiver.recv().map_err(|_| RecvTimeoutError::Disconnected),
    };
    match received {
        Ok(Ok((result, copy))) => {
            *ctx = copy;
            result.map_err(LayaError::HookFailed)
        }
        Ok(Err(payload)) => std::panic::resume_unwind(payload),
        Err(RecvTimeoutError::Timeout) => Err(LayaError::HookTimeout(format!(
            "laya: hook {}.{} exceeded {}s",
            hook.name(),
            event.as_str(),
            format_g(seconds)
        ))),
        Err(RecvTimeoutError::Disconnected) => Err(LayaError::HookFailed(HookError::new(
            "the hook thread ended without a result",
        ))),
    }
}

/// Python's `dispatch`: calls `event` on every hook that handles it, in order. A failing hook
/// returns its error, or with `raise` off is warned about (once per text and site) and skipped.
pub(crate) fn dispatch(
    hooks: &[HookRef],
    event: HookEvent,
    ctx: &mut PredictContext,
    policy: &DispatchPolicy<'_>,
) -> Result<()> {
    for hook in hooks {
        if !hook.handles(event) {
            continue;
        }
        let outcome = match policy.lock {
            Some(lock) => {
                let _held = lock.lock();
                call_hook(hook, event, ctx, policy.timeout)
            }
            None => call_hook(hook, event, ctx, policy.timeout),
        };
        if let Err(error) = outcome {
            if policy.raise {
                return Err(error);
            }
            crate::long_prediction::emit_once(
                &format!(
                    "laya: hook {}.{} failed: {}",
                    hook.name(),
                    event.as_str(),
                    error
                ),
                policy.site,
                0,
            );
        }
    }
    Ok(())
}

/// What `predict_long` learns about a call from the hooks it ran: Python's `_start_evidence`
/// dict. `ctx.skip()` only assigns `ctx.results`, so the only account of what the start hooks did
/// is the context they were handed; a probe start hook, last of the chain, records it.
#[derive(Debug, Default)]
pub(crate) struct ScanEvidence {
    /// Whether a hook answered the call before inference.
    pub(crate) answered: bool,
    /// The states that reached inference; `None` if the probe never ran.
    pub(crate) states: Option<Vec<Value>>,
    /// Each question's type, in the order the questions reached inference.
    pub(crate) question_types: Option<Vec<(String, QuestionType)>>,
    /// The budget overrides in force once the chain ran.
    pub(crate) max_len: Option<i64>,
    pub(crate) head_max_len: Option<i64>,
    /// The questions in force once the chain ran.
    pub(crate) questions: Option<QuestionSet>,
    /// Whether to record each window's answers before any end hook can rewrite them.
    pub(crate) track_answers: bool,
    /// Per result position, each answer's prediction fields as the model gave them.
    pub(crate) recorded: Option<Vec<HashMap<String, String>>>,
}

/// An answer's prediction fields as text (Python's `_scan_answer_values`): reliability and action
/// annotations do not change which prediction the model made, so they are left out.
pub(crate) fn scan_answer_values(answer: &Answer) -> String {
    let body = match answer {
        Answer::Choice(c) => format!("{:?}|{:?}", c.choice, c.probabilities),
        Answer::Score(s) => format!("{:?}|{:?}|{:?}", s.score, s.legend, s.probabilities),
        Answer::Noul(n) => format!("{:?}", n.probability),
    };
    format!(
        "{:?}|{body}|{:?}|{:?}",
        answer.question_type(),
        answer.confidence(),
        answer.answer_confidence()
    )
}

impl ScanEvidence {
    /// Python's `record_results`: remembers each window's answers and tags each result with its
    /// window, so a result an end hook reorders, drops or duplicates can be told from one it left
    /// alone. Run by the engine before any end hook.
    pub(crate) fn record(&mut self, results: &mut [LayaResult]) {
        if self.answered {
            return;
        }
        let mut recorded = Vec::with_capacity(results.len());
        for (index, result) in results.iter_mut().enumerate() {
            result.set_scan_origin(index);
            recorded.push(
                result
                    .iter()
                    .map(|(id, answer)| (id.to_string(), scan_answer_values(answer)))
                    .collect(),
            );
        }
        self.recorded = Some(recorded);
    }

    /// Python's `_scan_answer_index`: the window an answer came from, `None` once an end hook
    /// replaced, edited or duplicated it. `results` are the results as they stand after the hooks.
    pub(crate) fn answer_index(
        &self,
        results: &[LayaResult],
        at: usize,
        id: &str,
        answer: &Answer,
    ) -> Option<usize> {
        let recorded = self.recorded.as_ref()?;
        let origin = results[at].scan_origin(id)?;
        (recorded.get(origin)?.get(id)? == &scan_answer_values(answer)).then_some(origin)
    }
}

/// The start hook `predict_long` appends after the caller's own: records what reached inference.
pub(crate) struct ScanProbe(pub(crate) Arc<Mutex<ScanEvidence>>);

impl Hook for ScanProbe {
    fn name(&self) -> String {
        "_StartAdapter".to_string()
    }

    fn handles(&self, event: HookEvent) -> bool {
        event == HookEvent::PredictStart
    }

    fn on_predict_start(&self, ctx: &mut PredictContext) -> std::result::Result<(), HookError> {
        let mut evidence = locked(&self.0);
        evidence.answered = ctx.results.is_some();
        evidence.states = Some(ctx.states.clone());
        // Snapshot only the inference schema, and none when a hook has already answered the call.
        if ctx.results.is_none() {
            evidence.question_types = Some(
                ctx.questions
                    .iter()
                    .map(|(id, question)| (id.to_string(), question.question_type()))
                    .collect(),
            );
        }
        // Recorded, never judged here: a hook that fails is governed by the caller's
        // `hooks_raise`/`hooks_timeout`, which a correctness check must not be switched off by.
        evidence.max_len = ctx.max_len;
        evidence.head_max_len = ctx.head_max_len;
        evidence.questions = Some(ctx.questions.clone());
        if evidence.track_answers {
            ctx.scan = Some(Arc::clone(&self.0));
        }
        Ok(())
    }
}

/// What an engine keeps for hooks: the installed list and the policy it was built with.
pub(crate) struct EngineHooks {
    pub(crate) registry: HookRegistry,
    raise: bool,
    concurrent: bool,
    timeout: Option<f64>,
    lock: Option<ReentrantLock>,
}

impl EngineHooks {
    /// Python's `ONNXAgent.__init__` hook setup; a `hooks_timeout` it refuses is an error.
    pub(crate) fn new(settings: HookSettings) -> Result<Self> {
        Ok(Self {
            timeout: validate_timeout_opt(settings.hooks_timeout)?,
            raise: settings.hooks_raise,
            concurrent: settings.hooks_concurrent,
            lock: (!settings.hooks_concurrent).then(ReentrantLock::default),
            registry: HookRegistry::with_hooks(settings.hooks),
        })
    }

    pub(crate) fn raise(&self) -> bool {
        self.raise
    }

    pub(crate) fn concurrent(&self) -> bool {
        self.concurrent
    }

    pub(crate) fn timeout(&self) -> Option<f64> {
        self.timeout
    }

    /// The policy of one call: the engine's, with the call's `hooks_raise` and `hooks_timeout`
    /// over it. A per-call timeout is validated here, before any hook has run.
    pub(crate) fn policy(
        &self,
        call: &CallHooks,
        site: &'static str,
    ) -> Result<DispatchPolicy<'_>> {
        Ok(DispatchPolicy {
            raise: call.hooks_raise.unwrap_or(self.raise),
            timeout: match call.hooks_timeout {
                Some(seconds) => Some(validate_timeout(seconds)?),
                None => self.timeout,
            },
            lock: self.lock.as_ref(),
            site,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_g_matches_pythons_percent_g() {
        assert_eq!("0.05", format_g(0.05));
        assert_eq!("1", format_g(1.0));
        assert_eq!("2.5", format_g(2.5));
        assert_eq!("0.0001", format_g(0.0001));
        assert_eq!("1e-05", format_g(0.00001));
        assert_eq!("100000", format_g(100000.0));
        assert_eq!("1e+06", format_g(1_000_000.0));
        assert_eq!("123457", format_g(123456.7));
        assert_eq!("1.23457e+06", format_g(1_234_567.0));
        assert_eq!("0.333333", format_g(1.0 / 3.0));
    }

    #[test]
    fn short_type_names_drop_paths_and_generics() {
        assert_eq!("Tracer", short_type_name("my_app::hooks::Tracer"));
        assert_eq!(
            "Tracer",
            short_type_name("my_app::Tracer<alloc::string::String>")
        );
    }

    #[test]
    fn from_error_keeps_the_wrapped_error_as_the_source() {
        use std::error::Error;
        let wrapped = HookError::from_error(LayaError::InvalidState("bad".to_string()));
        let source = wrapped.source().expect("a wrapped error has a source");
        assert!(matches!(
            source.downcast_ref::<LayaError>(),
            Some(LayaError::InvalidState(_))
        ));
        assert!(HookError::new("message").source().is_none());
        assert!(HookError::from("message").source().is_none());
        assert!(HookError::from(String::from("message")).source().is_none());
        assert!(
            HookError::from(LayaError::InvalidState("x".to_string()))
                .source()
                .is_some()
        );
    }

    #[test]
    fn run_ids_are_32_hex_digits_and_distinct() {
        let a = new_run_id();
        let b = new_run_id();
        assert_eq!(32, a.len());
        assert!(
            a.bytes()
                .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
        );
        assert_ne!(a, b);
        assert_eq!(Some('4'), a.chars().nth(12));
    }

    #[test]
    fn the_reentrant_lock_can_be_taken_twice_by_one_thread() {
        let lock = ReentrantLock::default();
        let _outer = lock.lock();
        let _inner = lock.lock();
    }
}
