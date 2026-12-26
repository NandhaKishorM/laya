//! Routes a request to the Laya checkpoint best suited to it. Ports `laya/router.py`.
//!
//! Three checkpoints, measured on a shared benchmark (17,416 questions, one T4, identical
//! questions per model):
//!
//! ```text
//! english          convaiinnovations/laya                421M  ModernBERT-large, 512 tokens
//! multilingual     convaiinnovations/laya-multilingual   322M  mmBERT-base, 1024 tokens, 100+ langs
//! typed-decisions  convaiinnovations/laya-typed-decisions 421M  ModernBERT-large, 1024 tokens,
//!                                                                fine-tuned on the typed-decisions
//!                                                                workflows
//! ```
//!
//! The English checkpoint does not gently degrade off English, it collapses: on 20-option
//! MASSIVE intent it scores 0.100 on Hindi and 0.103 on Korean, against 0.050 for random
//! guessing -- and it reports high confidence while doing so. Script detection is therefore the
//! primary routing signal; see [`crate::language_detection`].
//!
//! `typed-decisions` is never selected automatically unless the caller opts in with
//! [`LayaRouterOptions::auto_task_detection`] or passes `task = Some("typed_decisions")`: it is
//! fine-tuned on four specific synthetic workflows and should not be a silent default.
//!
//! ## Eviction safety
//!
//! Python relies on garbage collection: an evicted `Agent` is simply dropped from `self._agents`
//! and freed once nothing else references it, including an in-flight `system_one` call. Rust has
//! no GC, so every loaded engine here is held as `Arc<dyn LayaPredictor>`: [`Self::predict`]
//! clones the `Arc` out from under the router lock before running inference, so an eviction that
//! happens mid-predict only drops the router's own reference — the engine itself is freed only
//! once that in-flight predict's clone is also dropped. Inference therefore never runs while
//! holding the router's lock, matching Python's `Agent.system_one` being called outside
//! `self._lock`.
//!
//! Building an engine does not hold the router's lock either, as in Python's `load()`: the name
//! goes into an in-flight registry (`_loading`), and builds run one at a time under a separate
//! build lock (`_build_lock`). Concurrent `load` of the same checkpoint therefore builds the
//! engine exactly once (every later caller waits for the first build, then sees the checkpoint
//! resident), and `unregister`, a replaced source and `unload` wait for a build of their name
//! instead of racing it.
//!
//! `unregister` and a replaced source also *retire* that build, as in Python: the resident engine
//! is dropped under the same lock as the registry change, the retired build answers the callers
//! already waiting for it but is never cached and fires no `on_load`/`on_evict`, and a later
//! caller queues a build of its own from the registration as it is then.
//!
//! ## Registered checkpoints
//!
//! Names are strings inside the router, the canonical lowercase form Python keys everything by.
//! [`LayaCheckpoint`] stays the type of the three built-ins; [`LayaRouter::register`] adds names
//! of the caller's own, served beside them (`model=`, `task=`, `default`, `load`, `preload`,
//! `unload`), and automatic routing never picks one.

use crate::answers::{Answer, LayaResult};
use crate::batch_prediction::BatchOptions;
use crate::confidence::apply_confidence_gate;
use crate::error::{LayaError, Result};
use crate::hooks::{
    CallHooks, DispatchPolicy, EngineHooks, HookEvent, HookRef, HookSettings, PredictContext,
    SkipDefaults, aggregate_usage, compose_hooks, dispatch,
};
use crate::language_detection::{LanguageAnalysis, LanguageDetection, prefix_chars, py_strip};
use crate::laya_engine::LayaEngine;
use crate::laya_options::{LayaCheckpoint, LayaOptions};
use crate::long_prediction::{LongOptions, emit_warnings};
use crate::predict_options::PredictOptions;
use crate::python_json_reader::PyJson;
use crate::questions::QuestionSet;
use crate::revisions::digest_map_from_entries;
use crate::structured::{self, DecisionResult};
use indexmap::IndexMap;
use serde_json::{Map, Value};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};

/// Answers typed questions about a piece of state in one forward pass. Implemented by
/// [`LayaEngine`] and [`LayaRouter`] so `laya_shortlist` (and any other caller) can work over
/// either without knowing which one it has — the Rust equivalent of Python's `_call_predict`
/// duck-typing (`getattr(agent, "predict", None) or getattr(agent, "system_one", None)`).
///
/// Takes `state: Value` rather than `impl Into<Value>` (unlike [`LayaEngine::predict`]) so the
/// trait stays object-safe: `LayaRouter` stores its loaded checkpoints as `Arc<dyn
/// LayaPredictor>`, and a generic method cannot be part of a trait object's vtable. Callers with
/// an `impl Into<Value>` state can convert with `.into()` at the call site.
pub trait LayaPredictor: Send + Sync {
    /// Answer every question in `questions` about `state`.
    fn predict(&self, state: Value, questions: &QuestionSet) -> Result<LayaResult>;

    /// [`Self::predict`] with the per-call `lang`, `max_len` and `head_max_len` the router
    /// forwards. The default drops `lang`, as Python's router does for an attached agent whose
    /// `system_one` takes none, and refuses a token-budget override, which Python passes on and
    /// such an agent rejects with a `TypeError`; [`LayaEngine`] and [`LayaRouter`] honour all
    /// three. `options.min_confidence` is never set: the router applies the gate itself.
    fn predict_with_options(
        &self,
        state: Value,
        questions: &QuestionSet,
        options: &PredictOptions,
    ) -> Result<LayaResult> {
        if options.max_len.is_some() || options.head_max_len.is_some() {
            return Err(LayaError::NotSupported(
                "this predictor does not accept max_len or head_max_len".to_string(),
            ));
        }
        self.predict(state, questions)
    }

    /// Whether this predictor carries per-language temperatures, which is when the router groups
    /// a batch by language (Python's `getattr(agent, "lang_temperatures", None)`). The default is
    /// `false`.
    fn has_lang_temperatures(&self) -> bool {
        false
    }

    /// This predictor's scan capability, if it has one. The default is `None`, so implementing
    /// [`LayaPredictor`] elsewhere keeps compiling; [`LayaEngine`] and [`LayaRouter`] return
    /// themselves. [`LayaRouter::predict_long`] needs it: Rust has no run-time interface check on
    /// a `dyn LayaPredictor`, and a predictor without it must fail loudly rather than silently
    /// truncate a long state.
    fn as_long_predictor(&self) -> Option<&dyn LayaLongPredictor> {
        None
    }

    /// This predictor's batch capability, if it has one. The default is `None`, so implementing
    /// [`LayaPredictor`] elsewhere keeps compiling; [`LayaEngine`] and [`LayaRouter`] return
    /// themselves. [`LayaRouter::predict_batch`] needs it.
    fn as_batch_predictor(&self) -> Option<&dyn LayaBatchPredictor> {
        None
    }

    /// The Hub revision this predictor was loaded for, if it knows one. The default is `None`;
    /// [`LayaEngine`] reports the pin it was resolved with. [`LayaRouter::loaded_revisions`] reads
    /// it, as Python's reads `getattr(agent, "revision", None)`.
    fn revision(&self) -> Option<String> {
        None
    }
}

/// A [`LayaPredictor`] that can score many states against the same questions in shared forward
/// passes. The Rust counterpart of Python's router calling `agent.predict_batch`.
pub trait LayaBatchPredictor: LayaPredictor {
    /// Answer `questions` about every state, in input order. See [`LayaEngine::predict_batch`].
    fn predict_batch(
        &self,
        states: &[Value],
        questions: &QuestionSet,
        options: &BatchOptions,
    ) -> Result<Vec<LayaResult>>;
}

/// A [`LayaPredictor`] that can also scan a state longer than one sequence. The Rust counterpart
/// of Python's router checking `getattr(agent, "predict_long", None)`.
pub trait LayaLongPredictor: LayaPredictor {
    /// Scan overlapping state-token windows and select one answer per question. See
    /// [`LayaEngine::predict_long`].
    fn predict_long(
        &self,
        state: Value,
        questions: &QuestionSet,
        options: &LongOptions,
    ) -> Result<LayaResult>;
}

impl LayaPredictor for LayaEngine {
    fn predict(&self, state: Value, questions: &QuestionSet) -> Result<LayaResult> {
        LayaEngine::predict(self, state, questions)
    }

    fn predict_with_options(
        &self,
        state: Value,
        questions: &QuestionSet,
        options: &PredictOptions,
    ) -> Result<LayaResult> {
        LayaEngine::predict_with_options(self, state, questions, options)
    }

    fn has_lang_temperatures(&self) -> bool {
        !self.lang_temperatures().is_empty()
    }

    fn as_long_predictor(&self) -> Option<&dyn LayaLongPredictor> {
        Some(self)
    }

    fn as_batch_predictor(&self) -> Option<&dyn LayaBatchPredictor> {
        Some(self)
    }

    fn revision(&self) -> Option<String> {
        LayaEngine::revision(self).map(str::to_string)
    }
}

impl LayaBatchPredictor for LayaEngine {
    fn predict_batch(
        &self,
        states: &[Value],
        questions: &QuestionSet,
        options: &BatchOptions,
    ) -> Result<Vec<LayaResult>> {
        LayaEngine::predict_batch(self, states, questions, options)
    }
}

impl LayaLongPredictor for LayaEngine {
    fn predict_long(
        &self,
        state: Value,
        questions: &QuestionSet,
        options: &LongOptions,
    ) -> Result<LayaResult> {
        LayaEngine::predict_long(self, state, questions, options)
    }
}

/// Question-id signatures of the four typed-decisions workflows, used only when
/// [`LayaRouterOptions::auto_task_detection`] is enabled.
const TYPED_DECISION_WORKFLOWS: &[(&str, &[&str])] = &[
    (
        "agent_trace_observability",
        &["action", "needs_review", "outcome", "risk", "urgency"],
    ),
    (
        "customer_service",
        &["action", "category", "churn_risk", "needs_human", "urgency"],
    ),
    (
        "invoice_processing",
        &[
            "discrepancy_severity",
            "disposition",
            "duplicate",
            "matches_order",
            "urgency",
        ],
    ),
    (
        "security_incidents",
        &[
            "credential_compromise",
            "disposition",
            "severity",
            "true_positive",
            "urgency",
        ],
    ),
];

/// The state a [`LangGuess`] callback is handed, exactly as the caller gave it to the router: a
/// JSON value from `route`, `predict` and `predict_long`, the original bytes from `route_bytes`
/// (Python passes the `bytes` object itself, invalid UTF-8 included).
#[derive(Debug, Clone, Copy)]
pub enum GuessInput<'a> {
    /// A JSON state.
    Value(&'a Value),
    /// A `bytes` state, untouched.
    Bytes(&'a [u8]),
}

/// The callback form of [`LangGuess`]: reads the state, answers with a language code or `None`.
type GuessFn = dyn Fn(GuessInput<'_>) -> Option<String> + Send + Sync;

/// A caller-supplied answer to "can the English checkpoint read this state?", Python's
/// `lang_guess`: a language code, or a callback taking the state. Any code that is not English
/// routes to the multilingual checkpoint; a code that names no language (blank, `C`, `POSIX`,
/// `C.UTF-8`, `und`, `zxx`, `mul`) or a callback returning `None` abstains, and routing falls
/// through to detection.
#[derive(Clone)]
#[non_exhaustive]
pub enum LangGuess {
    /// A language code such as `"en"`, `"en-US"`, `"en_US.UTF-8"` or `"pt-BR"`.
    Code(String),
    /// A function of the state that returns a language code, or `None` to abstain (for example
    /// a language-identification model that is not confident).
    Callback(Arc<GuessFn>),
}

impl LangGuess {
    /// A hint that reads the state and answers with a code, or `None` to abstain.
    pub fn callback(f: impl Fn(GuessInput<'_>) -> Option<String> + Send + Sync + 'static) -> Self {
        Self::Callback(Arc::new(f))
    }

    /// `_resolve_hint`: `Some(true)` when the hint says English, `Some(false)` when it names
    /// another language, `None` when it identifies nothing.
    fn resolve(&self, state: GuessInput<'_>) -> Option<bool> {
        match self {
            Self::Code(code) => english_from_code(code),
            Self::Callback(f) => f(state).and_then(|code| english_from_code(&code)),
        }
    }
}

impl std::fmt::Debug for LangGuess {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Code(code) => f.debug_tuple("Code").field(code).finish(),
            Self::Callback(_) => f.write_str("Callback(..)"),
        }
    }
}

impl From<&str> for LangGuess {
    fn from(code: &str) -> Self {
        Self::Code(code.to_string())
    }
}

impl From<String> for LangGuess {
    fn from(code: String) -> Self {
        Self::Code(code)
    }
}

/// Codes that are valid `$LANG` values but name no language, so they answer nothing about the
/// state: `C`, `POSIX` and `C.UTF-8` (what minimal images ship) and the ISO 639-2 special codes
/// `und` (undetermined), `zxx` (no linguistic content) and `mul` (multiple languages).
const LANGUAGE_AGNOSTIC_CODES: [&str; 5] = ["c", "posix", "und", "zxx", "mul"];

/// `_english_from_code`: `Some(true)` for an English code, `Some(false)` for any other language
/// code, `None` when the code identifies nothing.
///
/// Accepts the forms a caller is likely to have to hand: `"en"`, `"EN"`, `"en-US"`, the POSIX
/// `"en_US"` (which `$LANG` holds), and `"en_US.UTF-8"`.
pub(crate) fn english_from_code(value: &str) -> Option<bool> {
    let code = py_strip(value).to_lowercase();
    if code.is_empty() {
        return None;
    }
    let code = code.split('.').next().unwrap_or("");
    let primary = code.replace('_', "-");
    let primary = primary.split('-').next().unwrap_or("");
    if primary.is_empty() || LANGUAGE_AGNOSTIC_CODES.contains(&primary) {
        return None;
    }
    Some(matches!(primary, "en" | "eng" | "english"))
}

/// The routing outcome: which checkpoint, why, and what was detected. Serializes into
/// `LayaResult::routing` (`answers.rs`). Python's `RouteDecision` also carries a `repo` field
/// (the resolved HuggingFace repo/subfolder string); it is intentionally not ported, since this
/// crate's [`LayaRouterOptions`] already resolves artifacts per checkpoint through the same
/// [`crate::model_artifacts::ModelArtifacts`] path every other engine uses, so there is no
/// separate "which repo string" question to answer here.
#[derive(Debug, Clone, PartialEq)]
pub struct RouteDecision {
    /// The chosen built-in checkpoint. For a registered name, which is not a [`LayaCheckpoint`],
    /// this is [`LayaCheckpoint::TypedDecisions`] and means nothing: [`Self::name`] is the truth.
    /// After an `on_route` hook, the router reads the fields the hook changed: `name` wins when
    /// both changed; a changed `model` alone sets `name` to that built-in; a changed `name` alone
    /// sets `model` when it is a built-in. A hook that sets `model` to the very value a registered
    /// decision already holds changes nothing, so it must set `name`.
    pub model: LayaCheckpoint,
    /// The canonical name of the chosen checkpoint (Python's `decision["model"]`): a built-in's
    /// name, or a name registered with [`LayaRouter::register`]. A hook that replaces a decision
    /// with a registered checkpoint sets this; see [`Self::target`] for what the router loads.
    pub name: String,
    /// Human-readable reason, byte-identical to Python's (including `%r`-style quoting and
    /// `%.0f%%` percentages) so the two are directly comparable in logs.
    pub reason: String,
    /// The script/language detection this decision was based on, or `None` when the model was
    /// chosen without looking at the state at all (an explicit `model`/`task`, or an opted-in
    /// typed-decisions workflow match).
    pub detection: Option<LanguageAnalysis>,
    /// The typed-decisions workflow the question ids matched, if any — populated whenever a
    /// match exists, even if [`LayaRouterOptions::auto_task_detection`] was off and the match
    /// therefore did not decide the routing.
    pub workflow: Option<String>,
}

impl std::fmt::Display for RouteDecision {
    /// Matches Python's `RouteDecision.__repr__`.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "RouteDecision(model={}, reason={})",
            python_repr_str(&self.name),
            python_repr_str(&self.reason)
        )
    }
}

/// Per-call options for [`LayaRouter::route_with_options`] and
/// [`LayaRouter::route_batch_with_options`]. `Default` gives what [`LayaRouter::route`] does.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct RouteOptions {
    /// Python's `explain=True`: add language diagnostics, as
    /// [`crate::LanguageDetection::analyse_explained`] does, to the decision's `detection` when
    /// the built-in detection runs. An explicit model or task, an explicit language that names a
    /// usable one (a blank value, or a code that names no language such as `C`, `POSIX` or `und`, falls through to detection), a hint that
    /// answers, and a typed-decisions workflow match with `auto_task_detection` on skip detection,
    /// so they have no `detection` to explain. For [`LayaRouter::route_batch_with_options`] it
    /// applies to the whole batch.
    pub explain: bool,
}

impl RouteOptions {
    /// Python's defaults: no diagnostics.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set [`Self::explain`].
    #[must_use]
    pub fn explain(mut self, explain: bool) -> Self {
        self.explain = explain;
        self
    }
}

/// What [`LayaRouter::predict_batch_with_diagnostics`] reports about `sort_by_length`: Python's
/// `diagnostics["sort_by_length"]` dict.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct SortByLengthReport {
    /// How many question groups reached a predictor.
    pub groups: usize,
    /// How many of those groups could reorder (`1 < batch_size < group size`).
    pub reordered: usize,
    /// The smallest group size, or `None` when no group ran.
    pub smallest: Option<usize>,
    /// The largest group size, or `None` when no group ran.
    pub largest: Option<usize>,
}

/// The sink of [`LayaRouter::predict_batch_with_diagnostics`], Python's `diagnostics=` dict.
/// Left untouched unless the call answered every request with `sort_by_length` set.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct BatchDiagnostics {
    /// What the call did with `sort_by_length`; see [`SortByLengthReport`].
    pub sort_by_length: Option<SortByLengthReport>,
}

/// One request of [`LayaRouter::route_batch`] / [`LayaRouter::predict_batch`]: a state, its
/// questions and the same optional routing overrides [`LayaRouter::route_with_lang_guess`] takes.
/// Python passes these as a request dict with the keys `state`, `questions`, `model`, `task`,
/// `lang` and `lang_guess`.
///
/// A request may also carry its own `max_len` and `head_max_len`, which override the checkpoint's
/// token budget for that request alone (requests that ask for different budgets, or different
/// languages when the engine has per-language temperatures, do not share a forward pass). Build
/// one with [`Self::new`] and the chained setters.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct BatchRequest {
    /// What to decide about. A `null` state is refused, as Python's `TypeError`.
    pub state: Value,
    /// The questions to answer. Shared by `Arc`, so requests that ask the same questions need not
    /// each hold a copy; requests with equal question schemas share a forward pass either way.
    pub questions: Arc<QuestionSet>,
    /// Route to this checkpoint (a name or alias), skipping detection.
    pub model: Option<String>,
    /// Route by task, such as `"typed_decisions"`.
    pub task: Option<String>,
    /// A language code that decides English or not, ahead of detection. It also selects the
    /// per-language temperatures when the engine has any, falling back to the detected language.
    pub lang: Option<String>,
    /// A per-request language hint; see [`LayaRouter::route_with_lang_guess`].
    pub lang_guess: Option<LangGuess>,
    /// Override the checkpoint's `max_len` for this request; see [`PredictOptions::max_len`].
    pub max_len: Option<i64>,
    /// Override the checkpoint's `head_max_len` for this request; see
    /// [`PredictOptions::head_max_len`].
    pub head_max_len: Option<i64>,
}

impl BatchRequest {
    /// A request with no routing overrides.
    pub fn new(state: impl Into<Value>, questions: impl Into<Arc<QuestionSet>>) -> Self {
        Self {
            state: state.into(),
            questions: questions.into(),
            model: None,
            task: None,
            lang: None,
            lang_guess: None,
            max_len: None,
            head_max_len: None,
        }
    }

    /// Set [`Self::model`].
    #[must_use]
    pub fn model(mut self, model: impl Into<String>) -> Self {
        self.model = Some(model.into());
        self
    }

    /// Set [`Self::task`].
    #[must_use]
    pub fn task(mut self, task: impl Into<String>) -> Self {
        self.task = Some(task.into());
        self
    }

    /// Set [`Self::lang`].
    #[must_use]
    pub fn lang(mut self, lang: impl Into<String>) -> Self {
        self.lang = Some(lang.into());
        self
    }

    /// Set [`Self::lang_guess`].
    #[must_use]
    pub fn lang_guess(mut self, lang_guess: impl Into<LangGuess>) -> Self {
        self.lang_guess = Some(lang_guess.into());
        self
    }

    /// Set [`Self::max_len`].
    #[must_use]
    pub fn max_len(mut self, max_len: i64) -> Self {
        self.max_len = Some(max_len);
        self
    }

    /// Set [`Self::head_max_len`].
    #[must_use]
    pub fn head_max_len(mut self, head_max_len: i64) -> Self {
        self.head_max_len = Some(head_max_len);
        self
    }
}

/// Configuration for [`LayaRouter`]. `engine_options` is the template every loaded checkpoint's
/// [`LayaOptions`] is built from (provider, threads, download settings, cache, HF token); its own
/// `checkpoint` field is ignored, since each load overrides it with the checkpoint being built.
pub struct LayaRouterOptions {
    /// Template engine options shared by every checkpoint the router loads. Only the
    /// `checkpoint` field varies per load; every other field (execution provider, thread counts,
    /// `allow_download`, cache directory, HF token) is copied as-is.
    pub engine_options: LayaOptions,
    /// How many checkpoints may stay resident at once before the least-recently-used one is
    /// evicted. Always at least 1. Defaults to 2, as Python's `Router(max_loaded=2)` does, so
    /// alternating two languages does not reload a checkpoint on every request.
    pub max_loaded: usize,
    /// Checkpoint used when [`LayaRouter::route`] cannot find any letters in the state at all.
    /// Also used for undecided Latin text. Multilingual by default, matching Python 0.4.0;
    /// mostly-English deployments may explicitly select English.
    pub default: LayaCheckpoint,
    /// The default checkpoint by name, for one that is not a built-in: Python's `default=` taking
    /// a registered name. When set it wins over [`Self::default`]; an alias works, and a name
    /// the router does not know (after [`Self::models`] is applied) is an error.
    pub default_name: Option<String>,
    /// Checkpoints to register at construction (Python's `Router(models=)`): a built-in name or
    /// alias re-points that checkpoint, any other valid name adds one of the caller's own. Each
    /// goes through the checks and the near-typo warning of [`LayaRouter::register`].
    pub models: IndexMap<String, CheckpointSource>,
    /// Python's `standalone_repos`: the built-ins come from their own repos (`laya`,
    /// `laya-multilingual`, `laya-typed-decisions`, no subfolder) instead of the bundle repo's
    /// subfolders. [`Self::models`] still overrides either.
    pub standalone_repos: bool,
    /// Whether a question-id set that exactly matches one of the four typed-decisions workflow
    /// signatures should automatically route to `TypedDecisions`. Off by default: that checkpoint
    /// is fine-tuned on four specific synthetic workflows and should never be a silent default.
    pub auto_task_detection: bool,
    /// Build and load every checkpoint immediately, so no request ever pays a cold load. See
    /// [`LayaRouter::preload`].
    pub preload: bool,
    /// Hooks installed on the router and the hook policy: Python's `Router(hooks=, hooks_raise=,
    /// hooks_concurrent=, hooks_timeout=)`. They fire for the router's own calls and lifecycle
    /// events, not for the engines it builds (those take [`LayaOptions::hooks`] through
    /// `engine_options`). An invalid `hooks_timeout` is [`LayaError::InvalidHooksTimeout`] when the
    /// router is built. See [`crate::hooks`].
    pub hooks: HookSettings,
    /// Per-checkpoint Hub revisions (Python's `Router(revisions=)`), keyed by any name
    /// [`LayaRouter::normalise_name`] accepts. A `None` or blank entry means "no pin of its own":
    /// the checkpoint inherits `engine_options.revision` (Python's `Router(revision=)`), and with
    /// neither it falls back to `LAYA_REVISION`.
    pub revisions: IndexMap<String, Option<String>>,
    /// Per-checkpoint SHA-256 maps (Python's `Router(sha256_digests=)`), keyed like `revisions`
    /// and overriding, checkpoint by checkpoint, what a model-keyed `LAYA_SHA256_DIGESTS` seeds. A
    /// `None` or empty entry loads that checkpoint unverified by this channel and masks a flat
    /// `LAYA_SHA256_DIGESTS`. `engine_options.expected_sha256` plays the part of Python's
    /// `agent_kwargs["expected_sha256"]`: it reaches every checkpoint and is merged file by file
    /// with the per-checkpoint entry, which wins for a file both name.
    pub sha256_digests: IndexMap<String, Option<IndexMap<String, String>>>,
}

impl Default for LayaRouterOptions {
    fn default() -> Self {
        Self {
            engine_options: LayaOptions::default(),
            max_loaded: 2,
            default: LayaCheckpoint::Multilingual,
            default_name: None,
            models: IndexMap::new(),
            standalone_repos: false,
            auto_task_detection: false,
            preload: false,
            hooks: HookSettings::default(),
            revisions: IndexMap::new(),
            sha256_digests: IndexMap::new(),
        }
    }
}

/// The revision `value` asks for, or `None` when it asks for nothing: unset and blank are the same
/// answer. Ports `_revision_pin`.
pub fn revision_pin(value: Option<&str>) -> Option<&str> {
    value.filter(|v| !py_strip(v).is_empty())
}

/// Turns `LAYA_SHA256_DIGESTS` into per-checkpoint digest maps when it names models. Ports
/// `_digests_from_env`.
///
/// A flat `{artifact: digest}` map is `verify_digests`'s own reading and is returned as an empty
/// result here, so that path stays untouched. A nested `{model: {artifact: digest}}` map pins each
/// checkpoint with its own files; a checkpoint in `models` it does not name gets an empty map
/// ("not covered by this variable", which also keeps `verify_digests` from reading the nested map
/// as an artifact map). Keys are normalised by [`LayaRouter::normalise_name`], so an unknown name
/// is an error rather than a checkpoint left quietly unverified. Unset, empty or unparseable
/// input names nothing: `verify_digests` reports a malformed value in its own words.
pub fn digests_from_env(
    models: &[LayaCheckpoint],
) -> Result<HashMap<LayaCheckpoint, IndexMap<String, String>>> {
    let names: Vec<String> = models.iter().map(|m| m.subdir().to_string()).collect();
    let named = digests_from_env_named(&names, |name| {
        LayaRouter::normalise_name(name).map(|checkpoint| checkpoint.subdir().to_string())
    })?;
    Ok(named
        .into_iter()
        .filter_map(|(name, digests)| Some((builtin(&name)?, digests)))
        .collect())
}

/// [`digests_from_env`] over names: `models` are the checkpoints the router knows, and `resolve`
/// turns each key of the variable (and each of `models`) into a canonical name, or refuses it.
/// A router resolves through its registry, so a nested variable may name a registered
/// checkpoint; [`LayaRouter::register`] resolves with [`LayaRouter::canonical_name`] alone, so a
/// name it does not know is not an error there. Ports `_digests_from_env(models, resolve)`.
pub fn digests_from_env_named(
    models: &[String],
    resolve: impl Fn(&str) -> Result<String>,
) -> Result<HashMap<String, IndexMap<String, String>>> {
    let raw = std::env::var("LAYA_SHA256_DIGESTS").unwrap_or_default();
    let raw = py_strip(&raw);
    if raw.is_empty() {
        return Ok(HashMap::new());
    }
    let Ok(PyJson::Object(data)) = PyJson::parse(raw) else {
        return Ok(HashMap::new());
    };
    if data.is_empty() || data.iter().all(|(_, v)| matches!(v, PyJson::Str(_))) {
        return Ok(HashMap::new()); // flat: verify_digests already applies it
    }
    if !data.iter().all(|(_, v)| matches!(v, PyJson::Object(_))) {
        let mut keys: Vec<&str> = data.iter().map(|(k, _)| k.as_str()).collect();
        keys.sort_unstable();
        let listed: Vec<String> = keys.iter().map(|k| python_repr_str(k)).collect();
        return Err(LayaError::InvalidDigests(format!(
            "LAYA_SHA256_DIGESTS must be either {{artifact: digest}} for every checkpoint or \
             {{model: {{artifact: digest}}}} per checkpoint; [{}] mixes the two or holds a value \
             that is neither",
            listed.join(", ")
        )));
    }
    let mut per_model = HashMap::new();
    for (name, value) in &data {
        if let PyJson::Object(entries) = value {
            per_model.insert(resolve(name)?, digest_map_from_entries(entries));
        }
    }
    for model in models {
        per_model.entry(resolve(model)?).or_default();
    }
    Ok(per_model)
}

/// The `expected_sha256` one checkpoint is built with, out of the two channels that pin it: the
/// `shared` map (`LayaOptions::expected_sha256`, reaching every checkpoint) and the
/// checkpoint's own entry. Ports `_merge_expected_digests`.
///
/// `None` means both channels are silent: pass no map, which leaves `verify_digests` its own
/// `LAYA_SHA256_DIGESTS` fallback. An empty map is not the same thing: it masks that fallback. The
/// two are merged file by file, and for a file both name the per-checkpoint entry wins. (Python
/// also hands a non-mapping straight through to `verify_digests`; the typed maps here cannot be
/// one.)
pub fn merge_expected_digests(
    shared: Option<&IndexMap<String, String>>,
    per_model: Option<&IndexMap<String, String>>,
) -> Option<IndexMap<String, String>> {
    if shared.is_none() && per_model.is_none() {
        return None;
    }
    let mut merged = shared.cloned().unwrap_or_default();
    for (file, digest) in per_model.into_iter().flatten() {
        merged.insert(file.clone(), digest.clone());
    }
    Some(merged)
}

/// The Hub repo that bundles the three checkpoints, Python's `BUNDLE_REPO`.
const BUNDLE_REPO: &str = "convaiinnovations/laya";

/// The built-in names, in Python's `DEFAULT_MODELS` order.
const BUILT_INS: [&str; 3] = ["english", "multilingual", "typed-decisions"];

/// Every alias [`LayaRouter::canonical_name`] resolves, for the unknown-name message.
const ALIAS_NAMES: [&str; 10] = [
    "en",
    "laya",
    "default",
    "multi",
    "ml",
    "laya-multilingual",
    "typed",
    "typed_decisions",
    "laya-typed-decisions",
    "decisions",
];

/// The name Python reserves for the vega lane. These SDKs have no such lane, but a router refuses
/// to register a checkpoint of that name all the same.
const VEGA_MODEL: &str = "vega";

/// The built-in a canonical name is, if it is one.
fn builtin(name: &str) -> Option<LayaCheckpoint> {
    match name {
        "english" => Some(LayaCheckpoint::English),
        "multilingual" => Some(LayaCheckpoint::Multilingual),
        "typed-decisions" => Some(LayaCheckpoint::TypedDecisions),
        _ => None,
    }
}

/// Python's `DEFAULT_MODELS` entry for a built-in: the bundle repo, and its subfolder (none for
/// English, which sits at the bundle root).
fn default_source(name: &str) -> CheckpointSource {
    CheckpointSource::Subfolder {
        repo: BUNDLE_REPO.to_string(),
        subfolder: (name != "english").then(|| name.to_string()),
    }
}

/// Python's `STANDALONE_MODELS` entry for a built-in: the checkpoint's own repo, no subfolder.
fn standalone_source(name: &str) -> CheckpointSource {
    CheckpointSource::Repo(
        match name {
            "english" => "convaiinnovations/laya",
            "multilingual" => "convaiinnovations/laya-multilingual",
            _ => "convaiinnovations/laya-typed-decisions",
        }
        .to_string(),
    )
}

/// Whether `repo` and `subfolder` are where the built-in `name` already lives by default, which
/// is what the router's template options (cache, `LAYA_ONNX_ROOT`, download) already describe.
fn is_stock_source(name: &str, repo: &str, subfolder: &str) -> bool {
    repo == BUNDLE_REPO && subfolder == if name == "english" { "" } else { name }
}

/// The folder under the cache root that holds the artifacts of a Hub source of its own.
fn cache_folder(repo: &str, subfolder: &str) -> String {
    let safe = |part: &str| -> String {
        part.chars()
            .map(|c| match c {
                '/' => "--".to_string(),
                c if c.is_alphanumeric() || matches!(c, '-' | '_' | '.') => c.to_string(),
                _ => "_".to_string(),
            })
            .collect()
    };
    if subfolder.is_empty() {
        format!("repo--{}", safe(repo))
    } else {
        format!("repo--{}--{}", safe(repo), safe(subfolder))
    }
}

/// Python's `_NAME_RE`, `^[a-z0-9][a-z0-9._-]*$`, on an already trimmed and lowercased name.
fn valid_checkpoint_name(key: &str) -> bool {
    let mut chars = key.chars();
    chars
        .next()
        .is_some_and(|c| c.is_ascii_lowercase() || c.is_ascii_digit())
        && chars
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, '.' | '_' | '-'))
}

/// Python's `_edit_distance`: insert, delete, substitute, and an adjacent swap as one edit.
fn edit_distance(left: &str, right: &str) -> usize {
    if left == right {
        return 0;
    }
    let left: Vec<char> = left.chars().collect();
    let right: Vec<char> = right.chars().collect();
    let (n, m) = (left.len(), right.len());
    // `prev2` is the row two steps back, which is what an adjacent swap reads.
    let mut prev2: Option<Vec<usize>> = None;
    let mut prev: Vec<usize> = (0..=m).collect();
    for i in 1..=n {
        let mut cur = vec![i];
        let lc = left[i - 1];
        for j in 1..=m {
            let rc = right[j - 1];
            let cost = usize::from(lc != rc);
            let mut best = (cur[j - 1] + 1).min(prev[j] + 1).min(prev[j - 1] + cost);
            if let Some(prev2) = &prev2
                && j > 1
                && lc == right[j - 2]
                && left[i - 2] == rc
            {
                best = best.min(prev2[j - 2] + 1);
            }
            cur.push(best);
        }
        prev2 = Some(prev);
        prev = cur;
    }
    prev[m]
}

/// Python's `_near_builtin`: the built-in name within one edit of `key`, compared with the names
/// only, not their aliases.
fn near_builtin(key: &str) -> Option<&'static str> {
    let length = key.chars().count();
    BUILT_INS
        .into_iter()
        .find(|name| length.abs_diff(name.chars().count()) <= 1 && edit_distance(key, name) == 1)
}

/// Where a checkpoint registered with [`LayaRouter::register`] (or named in
/// [`LayaRouterOptions::models`]) comes from. Python's `source` takes a Hub repo id, a
/// `(repo, subfolder)` pair or a local directory; each is one form here, so Python's type errors
/// for a source of the wrong kind or a malformed pair cannot occur.
///
/// The revision stays per router (`revisions`, as in Python), not per source.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CheckpointSource {
    /// A Hub repo id (`org/name`), whose files sit at the repo root.
    Repo(String),
    /// A Hub repo id and the subfolder of it that holds the checkpoint. `None` (or an empty
    /// string) is the repo root, as for [`Self::Repo`].
    Subfolder {
        /// The Hub repo id.
        repo: String,
        /// The folder inside the repo.
        subfolder: Option<String>,
    },
    /// A local directory that holds the exported checkpoint (`model.onnx` and its config).
    Directory(PathBuf),
}

impl CheckpointSource {
    /// A Hub repo id.
    pub fn repo(repo: impl Into<String>) -> Self {
        Self::Repo(repo.into())
    }

    /// A Hub repo id with a subfolder.
    pub fn subfolder(repo: impl Into<String>, subfolder: impl Into<String>) -> Self {
        Self::Subfolder {
            repo: repo.into(),
            subfolder: Some(subfolder.into()),
        }
    }

    /// A local directory.
    pub fn directory(path: impl Into<PathBuf>) -> Self {
        Self::Directory(path.into())
    }

    /// Python's `_repo_str`: `repo`, or `repo/subfolder`; the path of a directory.
    pub fn describe(&self) -> String {
        match self {
            Self::Repo(repo) => repo.clone(),
            Self::Subfolder { repo, subfolder } => match subfolder.as_deref() {
                Some(sub) if !sub.is_empty() => format!("{repo}/{sub}"),
                _ => repo.clone(),
            },
            Self::Directory(path) => path.to_string_lossy().into_owned(),
        }
    }

    /// The Hub repo and subfolder (empty for the root), or `None` for a directory.
    fn hub_parts(&self) -> Option<(&str, &str)> {
        match self {
            Self::Repo(repo) => Some((repo, "")),
            Self::Subfolder { repo, subfolder } => Some((repo, subfolder.as_deref().unwrap_or(""))),
            Self::Directory(_) => None,
        }
    }

    /// Python's `os.path.expanduser` on a source that starts with `~`, which is a local path and
    /// never a Hub repo id. A `~user` form is left as it is.
    fn expand_user(self) -> Self {
        let text = match &self {
            Self::Repo(text) => text.clone(),
            Self::Directory(path) => path.to_string_lossy().into_owned(),
            Self::Subfolder { .. } => return self,
        };
        let Some(rest) = text.strip_prefix('~') else {
            return self;
        };
        if !(rest.is_empty() || rest.starts_with('/') || rest.starts_with('\\')) {
            return self;
        }
        let home = if cfg!(windows) {
            std::env::var("USERPROFILE").ok().or_else(|| {
                let drive = std::env::var("HOMEDRIVE").ok()?;
                let path = std::env::var("HOMEPATH").ok()?;
                Some(format!("{drive}{path}"))
            })
        } else {
            std::env::var("HOME").ok()
        };
        let Some(home) = home.filter(|home| !home.is_empty()) else {
            return self;
        };
        let home = if cfg!(windows) {
            home
        } else {
            home.trim_end_matches('/').to_string()
        };
        let expanded = format!("{home}{rest}");
        let expanded = if expanded.is_empty() {
            "/".to_string()
        } else {
            expanded
        };
        match self {
            Self::Directory(_) => Self::Directory(PathBuf::from(expanded)),
            _ => Self::Repo(expanded),
        }
    }
}

/// One entry of [`LayaRouter::registered`]: Python's `{"source": ..., "description": ...}`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegisteredCheckpoint {
    /// The source as Python reports it (`repo`, `repo/subfolder` or a path); `None` for a name
    /// that was attached with no source.
    pub source: Option<String>,
    /// The free text given to [`LayaRouter::register`], if any.
    pub description: Option<String>,
}

/// Builds the [`LayaPredictor`] for one checkpoint, by canonical name. The production path
/// ([`LayaRouter::new`]) always builds a real [`LayaEngine`]; tests substitute a factory that
/// returns a fake predictor with no ONNX weights via [`LayaRouter::with_factory`] or
/// [`LayaRouter::with_named_factory`].
type Factory = Box<dyn Fn(&str, &LayaOptions) -> Result<Arc<dyn LayaPredictor>> + Send + Sync>;

/// A checkpoint build that is queued or running: Python's `_InFlightBuild`. Callers asking for
/// the same name wait on it and share its engine or its failure instead of building a second
/// copy, and `unregister`, a replaced source and `unload` wait on it before they return.
struct InFlight {
    /// `None` until the build has finished.
    outcome: Mutex<Option<Result<Arc<dyn LayaPredictor>>>>,
    finished: Condvar,
    /// Set when the name is re-pointed or removed: the build may no longer be cached or joined.
    /// Only written and, to decide what to do with a build, read under the router's state lock.
    retired: AtomicBool,
    #[cfg(test)]
    seam: inflight_tests::Seam,
}

impl InFlight {
    fn new() -> Self {
        Self {
            outcome: Mutex::new(None),
            finished: Condvar::new(),
            retired: AtomicBool::new(false),
            #[cfg(test)]
            seam: Default::default(),
        }
    }

    fn is_retired(&self) -> bool {
        self.retired.load(Ordering::SeqCst)
    }

    fn wait(&self) -> Result<Arc<dyn LayaPredictor>> {
        #[cfg(test)]
        self.seam.arrive();
        let mut outcome = self.outcome.lock().unwrap_or_else(|e| e.into_inner());
        let shared = loop {
            match outcome.as_ref() {
                Some(Ok(engine)) => break Ok(Arc::clone(engine)),
                Some(Err(error)) => break Err(error.duplicate()),
                None => {
                    outcome = self
                        .finished
                        .wait(outcome)
                        .unwrap_or_else(|e| e.into_inner());
                }
            }
        };
        drop(outcome);
        #[cfg(test)]
        self.seam.resume();
        shared
    }

    fn finish(&self, outcome: Result<Arc<dyn LayaPredictor>>) {
        *self.outcome.lock().unwrap_or_else(|e| e.into_inner()) = Some(outcome);
        self.finished.notify_all();
    }
}

struct RouterState {
    loaded: HashMap<String, Arc<dyn LayaPredictor>>,
    /// Least-recently-used first.
    order: Vec<String>,
    max_loaded: usize,
    /// The registry (Python's `Router.models`): the built-in names first, then what was
    /// registered. `None` is a name with no source (an `attach`ed predictor).
    models: IndexMap<String, Option<CheckpointSource>>,
    /// Free text per registered checkpoint (Python's `Router.descriptions`).
    descriptions: HashMap<String, String>,
    /// Per-checkpoint pins, keyed by canonical name (Python's `Router.revisions`).
    revisions: HashMap<String, Option<String>>,
    /// Per-checkpoint digest entries (Python's `Router.sha256_digests`): a key present with `None`
    /// is an entry that names no files.
    sha256_digests: HashMap<String, Option<IndexMap<String, String>>>,
    /// The newest build in flight of each name (Python's `_loading`).
    loading: HashMap<String, Arc<InFlight>>,
}

/// Ends a build, however it ends: takes the name out of the in-flight registry, unless a newer
/// build has taken its place, and wakes every caller waiting on it, an unwinding factory
/// included.
struct BuildGuard<'a> {
    router: &'a LayaRouter,
    key: &'a str,
    inflight: Arc<InFlight>,
    /// What the waiting callers get; still `None` only if the build panicked.
    outcome: Option<Result<Arc<dyn LayaPredictor>>>,
}

impl Drop for BuildGuard<'_> {
    fn drop(&mut self) {
        {
            let mut state = self.router.lock_state();
            if state
                .loading
                .get(self.key)
                .is_some_and(|current| Arc::ptr_eq(current, &self.inflight))
            {
                state.loading.remove(self.key);
            }
        }
        let outcome = self.outcome.take().unwrap_or_else(|| {
            Err(LayaError::Onnx(format!(
                "laya: the build of checkpoint {} panicked",
                python_repr_str(self.key)
            )))
        });
        self.inflight.finish(outcome);
    }
}

/// Lazily loads Laya checkpoints and sends each request to the right one. See the module docs.
///
/// ```no_run
/// use laya::laya_router::{LayaRouter, LayaRouterOptions};
///
/// let router = LayaRouter::new(LayaRouterOptions::default())?;
/// // router.predict(state, &questions, None, None, None)?;  // routes, then answers
/// # Ok::<(), laya::error::LayaError>(())
/// ```
pub struct LayaRouter {
    engine_options: LayaOptions,
    /// The canonical name of the default checkpoint (Python's `Router.default`).
    default: String,
    auto_task_detection: bool,
    lang_guess: Option<LangGuess>,
    factory: Factory,
    state: Mutex<RouterState>,
    /// Serialises the expensive builds, one at a time across every checkpoint (Python's
    /// `_build_lock`). Taken outside `state`, never inside it.
    build_lock: Mutex<()>,
    /// The hooks installed on the router and its hook policy.
    hooks: EngineHooks,
}

impl LayaRouter {
    /// Build a router whose checkpoints are real [`LayaEngine`]s, built with
    /// [`LayaEngine::create`] on first use.
    ///
    /// A name in [`LayaRouterOptions::models`] that is one edit from a built-in sends Python's
    /// warning to the `log` facade, attributed to this call.
    #[track_caller]
    pub fn new(options: LayaRouterOptions) -> Result<Self> {
        Self::with_named_factory(options, |_, opts| {
            let engine = LayaEngine::create_routed(opts.clone())?;
            Ok(Arc::new(engine) as Arc<dyn LayaPredictor>)
        })
    }

    /// A test-only engine-factory seam: builds a router whose checkpoints come from `factory`
    /// instead of a real [`LayaEngine`], so LRU/attach/preload/unload tests can run with fake
    /// predictors and no ~1.3-1.7 GB weights. `factory` receives the built-in checkpoint being
    /// loaded and the engine options built for it (the template with that checkpoint's source,
    /// pin and digests applied). A registered name that is not a built-in reaches `factory` as
    /// [`LayaCheckpoint::default`]; use [`Self::with_named_factory`] to see the name.
    ///
    /// `#[doc(hidden)]` rather than crate-private: Rust has no visibility scoped to "this crate's
    /// own integration tests", and the integration test suite is a separate crate that links
    /// against this one, so the seam must be `pub` to reach it.
    #[doc(hidden)]
    #[track_caller]
    pub fn with_factory(
        options: LayaRouterOptions,
        factory: impl Fn(LayaCheckpoint, &LayaOptions) -> Result<Arc<dyn LayaPredictor>>
        + Send
        + Sync
        + 'static,
    ) -> Result<Self> {
        Self::with_named_factory(options, move |name, opts| {
            factory(builtin(name).unwrap_or_default(), opts)
        })
    }

    /// [`Self::with_factory`] for a factory that is told the canonical name being built, which is
    /// what a registered checkpoint needs. The same test seam.
    #[doc(hidden)]
    #[track_caller]
    pub fn with_named_factory(
        options: LayaRouterOptions,
        factory: impl Fn(&str, &LayaOptions) -> Result<Arc<dyn LayaPredictor>> + Send + Sync + 'static,
    ) -> Result<Self> {
        let at = std::panic::Location::caller();
        // Python's `Router.__init__` order (router.py:795-835), so the first error is the same
        // when several arguments are wrong: hooks and their timeout, the models, revisions, then
        // digests, then the default.
        let hooks = EngineHooks::new(options.hooks)?;
        let mut models: IndexMap<String, Option<CheckpointSource>> = BUILT_INS
            .iter()
            .map(|name| {
                let source = if options.standalone_repos {
                    standalone_source(name)
                } else {
                    default_source(name)
                };
                ((*name).to_string(), Some(source))
            })
            .collect();
        for (name, source) in options.models {
            let (key, source, warning) = Self::validate_add(&name, Some(source))?;
            emit_warnings(&warning.into_iter().collect::<Vec<_>>(), at);
            models.insert(key, source);
        }
        let mut revisions = HashMap::new();
        for (name, revision) in options.revisions {
            revisions.insert(Self::resolve_in(&models, &name)?, revision);
        }
        // Seeded from a model-keyed `LAYA_SHA256_DIGESTS`, then overridden checkpoint by
        // checkpoint by the argument, keyed and normalised the same way.
        let names: Vec<String> = models.keys().cloned().collect();
        let mut sha256_digests: HashMap<_, _> =
            digests_from_env_named(&names, |name| Self::resolve_in(&models, name))?
                .into_iter()
                .map(|(key, map)| (key, Some(map)))
                .collect();
        for (name, digests) in options.sha256_digests {
            sha256_digests.insert(Self::resolve_in(&models, &name)?, digests);
        }
        let default = match &options.default_name {
            Some(name) => Self::resolve_in(&models, name)?,
            None => options.default.subdir().to_string(),
        };
        let router = Self {
            engine_options: options.engine_options,
            default,
            auto_task_detection: options.auto_task_detection,
            lang_guess: None,
            hooks,
            factory: Box::new(factory),
            state: Mutex::new(RouterState {
                loaded: HashMap::new(),
                order: Vec::new(),
                max_loaded: options.max_loaded.max(1),
                models,
                descriptions: HashMap::new(),
                revisions,
                sha256_digests,
                loading: HashMap::new(),
            }),
            build_lock: Mutex::new(()),
        };
        if options.preload {
            router.preload(None)?;
        }
        Ok(router)
    }

    /// Install a language hint that applies to every request, as Python's
    /// `Router(lang_guess=...)` does: checked after an explicit `lang` and a per-call hint, and
    /// before the built-in detection. See [`Self::route_with_lang_guess`].
    #[must_use]
    pub fn with_lang_guess(mut self, lang_guess: impl Into<LangGuess>) -> Self {
        self.lang_guess = Some(lang_guess.into());
        self
    }

    fn lock_state(&self) -> MutexGuard<'_, RouterState> {
        // Nothing user-supplied runs while this lock is held, so a poisoned lock holds a state
        // that is still consistent.
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    // ------------------------------------------------------------------ name resolution

    /// Aliases people are likely to type, resolved to the canonical checkpoint name before
    /// matching. Mirrors Python's `_ALIASES`.
    fn alias(key: &str) -> Option<&'static str> {
        match key {
            "en" | "laya" | "default" => Some("english"),
            "multi" | "ml" | "laya-multilingual" => Some("multilingual"),
            "typed" | "typed_decisions" | "laya-typed-decisions" | "decisions" => {
                Some("typed-decisions")
            }
            _ => None,
        }
    }

    /// Python's `canonical_name`: trim, lowercase and resolve an alias, without asking whether
    /// the result names a checkpoint.
    pub fn canonical_name(name: &str) -> String {
        let key = py_strip(name).to_lowercase();
        match Self::alias(&key) {
            Some(canonical) => canonical.to_string(),
            None => key,
        }
    }

    /// The error for a name that is not in `known`, in Python's words.
    fn unknown_model(name: &str, known: &[&str]) -> LayaError {
        let mut known: Vec<&str> = known.to_vec();
        known.sort_unstable();
        let mut aliases = ALIAS_NAMES.to_vec();
        aliases.sort_unstable();
        let list = |names: &[&str]| {
            let parts: Vec<String> = names.iter().map(|n| python_repr_str(n)).collect();
            format!("[{}]", parts.join(", "))
        };
        LayaError::InvalidConfig(format!(
            "unknown model {}; choose one of {} (or an alias: {})",
            python_repr_str(name),
            list(&known),
            list(&aliases)
        ))
    }

    /// Normalise a model name (case-insensitive, whitespace-trimmed, with aliases resolved) to a
    /// built-in [`LayaCheckpoint`]. Ports `normalise_name`, which knows the built-ins only; a
    /// router resolves its own registered names through [`Self::resolve`].
    pub fn normalise_name(name: &str) -> Result<LayaCheckpoint> {
        builtin(&Self::canonical_name(name)).ok_or_else(|| Self::unknown_model(name, &BUILT_INS))
    }

    /// `Router.resolve` over a registry.
    fn resolve_in(
        models: &IndexMap<String, Option<CheckpointSource>>,
        name: &str,
    ) -> Result<String> {
        let key = Self::canonical_name(name);
        if models.contains_key(&key) {
            return Ok(key);
        }
        let known: Vec<&str> = models.keys().map(String::as_str).collect();
        Err(Self::unknown_model(name, &known))
    }

    /// Ports `Router.resolve`: the canonical name of a checkpoint this router knows, built-in,
    /// aliased or registered. Every name-taking method goes through it; an unknown name is
    /// [`LayaError::InvalidConfig`] listing the names the router does know.
    pub fn resolve(&self, name: &str) -> Result<String> {
        Self::resolve_in(&self.lock_state().models, name)
    }

    /// Name of the typed-decisions workflow whose question ids these are, else `None`. Requires
    /// an exact id-set match, so an unrelated schema that happens to contain `"urgency"` is never
    /// captured. Ports `match_typed_decisions_workflow`.
    pub fn match_typed_decisions_workflow(questions: &QuestionSet) -> Option<String> {
        let ids: HashSet<&str> = questions.ids().collect();
        for (workflow, signature) in TYPED_DECISION_WORKFLOWS {
            let sig: HashSet<&str> = signature.iter().copied().collect();
            if ids == sig {
                return Some((*workflow).to_string());
            }
        }
        None
    }

    // ------------------------------------------------------------------ registry

    /// Ports `Router._add` without the write: the checks, in Python's order, and the canonical
    /// name, the source with a leading `~` expanded and the near-typo warning, if one is due.
    fn validate_add(
        name: &str,
        source: Option<CheckpointSource>,
    ) -> Result<(String, Option<CheckpointSource>, Option<String>)> {
        let key = Self::canonical_name(name);
        let is_builtin = builtin(&key).is_some();
        if !is_builtin {
            if !valid_checkpoint_name(&key) {
                return Err(LayaError::InvalidConfig(format!(
                    "invalid checkpoint name {}: use lowercase letters, digits, '.', '_' or '-', \
                     starting with a letter or digit",
                    python_repr_str(name)
                )));
            }
            if key == "auto" {
                return Err(LayaError::InvalidConfig(format!(
                    "invalid checkpoint name {}: 'auto' means automatic routing in every model= \
                     argument",
                    python_repr_str(name)
                )));
            }
            if key == VEGA_MODEL {
                return Err(LayaError::InvalidConfig(format!(
                    "invalid checkpoint name {}: it names the vega lane; pass Router(vega=...) to \
                     configure it",
                    python_repr_str(name)
                )));
            }
        }
        let source = source.map(CheckpointSource::expand_user);
        let warning = if is_builtin {
            None
        } else {
            near_builtin(&key).map(|near| {
                format!(
                    "laya: checkpoint name {} is one edit from the built-in {}; it is registered \
                     as a separate checkpoint and {} is unchanged.",
                    python_repr_str(&key),
                    python_repr_str(near),
                    python_repr_str(near)
                )
            })
        };
        Ok((key, source, warning))
    }

    /// Ports `Router.register`: add a checkpoint under `name`, to be served beside the built-in
    /// ones, and return its canonical name (`name` trimmed and lowercased, an alias resolved).
    ///
    /// Nothing is downloaded or built here: the checkpoint loads on first use like the built-ins,
    /// is evicted and unloaded like them, and counts toward `max_loaded` like them. A built-in
    /// name, or an alias of one, re-points that checkpoint at `source` for this router.
    /// `description` is free text for whoever reads [`Self::registered`].
    ///
    /// The checks run in Python's order and leave the router as it was when one refuses: the name
    /// (letters, digits, `.`, `_` and `-`, starting with a letter or digit, so no `/`), then
    /// `auto` and `vega`, which are reserved. A name one edit from a built-in is registered, with
    /// a warning to the `log` facade that names both, attributed to this call. A nested
    /// `LAYA_SHA256_DIGESTS` entry for the name is picked up; one that mixes shapes is refused.
    ///
    /// Registering a name again replaces its source, and a changed source unloads the resident
    /// checkpoint (waiting for a build of the old source) and fires `on_evict`; the same source
    /// keeps it. The description of a replaced name is kept unless a new one is given.
    ///
    /// Python's type errors for a source of the wrong type or a malformed pair cannot happen
    /// here: [`CheckpointSource`] has no such value.
    #[track_caller]
    pub fn register(
        &self,
        name: &str,
        source: CheckpointSource,
        description: Option<&str>,
    ) -> Result<String> {
        self.register_with(
            name,
            Some(source),
            description,
            std::panic::Location::caller(),
        )
    }

    /// [`Self::register`] with no source, which Python accepts as `register(name, None)`: the name
    /// is known, and loading it fails until a call to [`Self::register`] gives it one. Replacing a
    /// source by none counts as a changed source, so a resident predictor is unloaded.
    #[track_caller]
    pub fn register_without_source(&self, name: &str, description: Option<&str>) -> Result<String> {
        self.register_with(name, None, description, std::panic::Location::caller())
    }

    fn register_with(
        &self,
        name: &str,
        source: Option<CheckpointSource>,
        description: Option<&str>,
        at: &std::panic::Location<'_>,
    ) -> Result<String> {
        let (key, retired) = {
            let mut state = self.lock_state();
            let (key, source, warning) = Self::validate_add(name, source)?;
            // Before the write, as in Python, so a refusal below leaves the name unregistered.
            emit_warnings(&warning.into_iter().collect::<Vec<_>>(), at);
            // A nested `LAYA_SHA256_DIGESTS` names no file of this checkpoint when it has no
            // entry for it: the `{}` placeholder the constructor gives every model keeps
            // `verify_digests` off the nested map.
            let from_env = if state.sha256_digests.contains_key(&key) {
                None
            } else {
                digests_from_env_named(std::slice::from_ref(&key), |n| Ok(Self::canonical_name(n)))?
                    .remove(&key)
            };
            let replaced = state.models.get(&key).is_some_and(|old| *old != source);
            state.models.insert(key.clone(), source);
            if let Some(digests) = from_env {
                state.sha256_digests.insert(key.clone(), Some(digests));
            }
            if let Some(description) = description {
                state
                    .descriptions
                    .insert(key.clone(), description.to_string());
            }
            // Under the same lock as the change, so no later caller can reach the old source.
            let retired = replaced.then(|| Self::retire(&mut state, &key));
            (key, retired)
        };
        if let Some((pending, freed)) = retired {
            // Outside the lock, waiting for a build of the old source.
            if let Some(build) = pending {
                // Its failure belongs to the callers of the old source.
                let _ = build.wait();
            }
            if !freed.is_empty() {
                self.dispatch_lifecycle(HookEvent::Evict, &freed, "LayaRouter::register")?;
            }
        }
        Ok(key)
    }

    /// Ports `Router.unregister`: remove a registered checkpoint, its source, description,
    /// revision and digest entries, and its resident predictor.
    ///
    /// A built-in name is refused (re-point it with [`Self::register`]; it cannot be removed), and
    /// so is the router's default and a name the router does not know. A resident predictor is
    /// unloaded first, waiting for an in-flight build of it, so a request that already holds it
    /// finishes; a request that names it afterwards gets the usual unknown-model error. `on_evict`
    /// fires for what was freed.
    pub fn unregister(&self, name: &str) -> Result<()> {
        let (pending, freed) = {
            let mut state = self.lock_state();
            let key = Self::resolve_in(&state.models, name)?;
            if builtin(&key).is_some() {
                return Err(LayaError::InvalidConfig(format!(
                    "{} is a built-in checkpoint and cannot be unregistered",
                    python_repr_str(&key)
                )));
            }
            if key == self.default {
                return Err(LayaError::InvalidConfig(format!(
                    "{} is this Router's default checkpoint; set another default before unregistering it",
                    python_repr_str(&key)
                )));
            }
            state.models.shift_remove(&key);
            state.descriptions.remove(&key);
            state.sha256_digests.remove(&key);
            state.revisions.remove(&key);
            Self::retire(&mut state, &key)
        };
        // A build that had already captured the source finishes for the callers waiting on it.
        if let Some(build) = pending {
            let _ = build.wait();
        }
        self.dispatch_lifecycle(HookEvent::Evict, &freed, "LayaRouter::unregister")
    }

    /// Ports `Router.registered`: the checkpoints registered beside the built-ins, in the order
    /// they were added, with their source and description. A built-in name re-pointed with
    /// [`Self::register`] is still a built-in and is not listed; see [`Self::models`] for it.
    pub fn registered(&self) -> IndexMap<String, RegisteredCheckpoint> {
        let state = self.lock_state();
        state
            .models
            .iter()
            .filter(|(name, _)| builtin(name).is_none())
            .map(|(name, source)| {
                (
                    name.clone(),
                    RegisteredCheckpoint {
                        source: source.as_ref().map(CheckpointSource::describe),
                        description: state.descriptions.get(name).cloned(),
                    },
                )
            })
            .collect()
    }

    /// Python's `Router.models`: every name this router knows, the built-ins first, with its
    /// source. `None` is a name with no source, which only an [`Self::attach`] leaves.
    pub fn models(&self) -> IndexMap<String, Option<CheckpointSource>> {
        self.lock_state().models.clone()
    }

    /// Python's `Router.revisions`: the pin of each checkpoint that has an entry, by canonical
    /// name.
    pub fn revisions(&self) -> IndexMap<String, Option<String>> {
        let state = self.lock_state();
        state
            .models
            .keys()
            .filter_map(|name| {
                state
                    .revisions
                    .get(name)
                    .map(|revision| (name.clone(), revision.clone()))
            })
            .collect()
    }

    /// Python's `Router.sha256_digests`: the digest entry of each checkpoint that has one, by
    /// canonical name. An entry that is `None` names no files and masks the environment.
    pub fn sha256_digests(&self) -> IndexMap<String, Option<IndexMap<String, String>>> {
        let state = self.lock_state();
        state
            .models
            .keys()
            .filter_map(|name| {
                state
                    .sha256_digests
                    .get(name)
                    .map(|digests| (name.clone(), digests.clone()))
            })
            .collect()
    }

    /// The canonical name of this router's default checkpoint, a registered one included.
    pub fn default_name(&self) -> &str {
        &self.default
    }

    // ------------------------------------------------------------------ loading

    /// Return the predictor for `name`, downloading and building it on first use. Concurrent
    /// callers requesting the same checkpoint share a single build (see the module docs).
    pub fn load(&self, name: &str) -> Result<Arc<dyn LayaPredictor>> {
        let key = self.resolve(name)?;
        self.load_checkpoint(&key)
    }

    /// Ports `Router.load` for a canonical name: a resident checkpoint is touched and returned;
    /// a built one fires `on_evict` for each checkpoint it pushed out, then `on_load`, once the
    /// router's lock is released (so a hook can call the router) and to the defaults and
    /// installed hooks only.
    ///
    /// The router's lock is not held while the engine is built. The name is entered in the
    /// in-flight registry instead, so a second caller for it waits for this build and shares its
    /// engine or its failure. A build retired by `unregister` or a replaced source is not joined:
    /// the next caller captures the registration as it is now, queues its own build and starts it
    /// once the retired one has finished.
    fn load_checkpoint(&self, key: &str) -> Result<Arc<dyn LayaPredictor>> {
        let (inflight, previous, options) = {
            let mut state = self.lock_state();
            // Again under this lock: the name may have been unregistered since it was resolved.
            Self::resolve_in(&state.models, key)?;
            if let Some(engine) = state.loaded.get(key) {
                let engine = Arc::clone(engine);
                Self::touch(&mut state, key);
                return Ok(engine);
            }
            match state.loading.get(key).cloned() {
                Some(running) if !running.is_retired() => {
                    drop(state);
                    return running.wait();
                }
                previous => {
                    // Captured before waiting: a later `register` must not change the source or
                    // pins of a caller already queued. A refusal is raised when the build starts.
                    let options = self.options_for(&state, key);
                    let mine = Arc::new(InFlight::new());
                    state.loading.insert(key.to_string(), Arc::clone(&mine));
                    (mine, previous, options)
                }
            }
        };
        let mut guard = BuildGuard {
            router: self,
            key,
            inflight,
            outcome: None,
        };
        let built = self.build(key, &guard.inflight, previous, options);
        guard.outcome = Some(match &built {
            Ok((engine, _)) => Ok(Arc::clone(engine)),
            Err(error) => Err(error.duplicate()),
        });
        drop(guard);
        let (engine, cached) = built?;
        if let Some(evicted) = cached {
            self.dispatch_lifecycle(HookEvent::Evict, &evicted, "LayaRouter::load")?;
            self.dispatch_lifecycle(HookEvent::Load, &[key.to_string()], "LayaRouter::load")?;
        }
        Ok(engine)
    }

    /// The queued half of [`Self::load_checkpoint`]: waits for the retired build before this one,
    /// then builds under the build lock. Returns the engine and, only when it was newly cached,
    /// the names it pushed out.
    #[allow(clippy::type_complexity)]
    fn build(
        &self,
        key: &str,
        inflight: &InFlight,
        previous: Option<Arc<InFlight>>,
        options: Result<LayaOptions>,
    ) -> Result<(Arc<dyn LayaPredictor>, Option<Vec<String>>)> {
        if let Some(previous) = previous {
            // So that `unload`, waiting on the newest build, waits for the whole chain.
            let _ = previous.wait();
        }
        let _build = self.build_lock.lock().unwrap_or_else(|e| e.into_inner());
        {
            // Attached while this caller waited.
            let mut state = self.lock_state();
            if !inflight.is_retired()
                && let Some(engine) = state.loaded.get(key)
            {
                let engine = Arc::clone(engine);
                Self::touch(&mut state, key);
                return Ok((engine, None));
            }
        }
        let built = (self.factory)(key, &options?)?;
        let mut state = self.lock_state();
        if inflight.is_retired() {
            return Ok((built, None));
        }
        if let Some(engine) = state.loaded.get(key) {
            // Attached while it was building: keep that one.
            let engine = Arc::clone(engine);
            Self::touch(&mut state, key);
            return Ok((engine, None));
        }
        state.loaded.insert(key.to_string(), built.clone());
        state.order.push(key.to_string());
        Ok((built, Some(Self::evict(&mut state))))
    }

    /// Ports `Router._dispatch_lifecycle`: one context per name (no states or questions, `model`
    /// the checkpoint), seen by the process-wide defaults and the installed hooks only, under the
    /// router's own `hooks_raise`, lock and `hooks_timeout`.
    fn dispatch_lifecycle(
        &self,
        event: HookEvent,
        names: &[String],
        site: &'static str,
    ) -> Result<()> {
        if names.is_empty() {
            return Ok(());
        }
        let policy = self.hooks.policy(&CallHooks::new(), site)?;
        let active = compose_hooks(&self.hooks.registry.hooks(), &CallHooks::new());
        for name in names {
            let mut ctx = PredictContext::new(Vec::new(), QuestionSet::new());
            ctx.model = Some(name.clone());
            dispatch(&active, event, &mut ctx, &policy)?;
        }
        Ok(())
    }

    /// The options one checkpoint is built with: the shared template, with this checkpoint's
    /// source, pin and merged digests (Python's `_checkpoint_config` and `_build`). The source is
    /// the registry's, read when the load is queued, as Python reads it: a built-in still on its
    /// stock source builds from the template's own location (cache, `LAYA_ONNX_ROOT`, download),
    /// anything else from where the registry says.
    /// A name with no source is [`LayaError::InvalidConfig`]. A blank or missing entry in
    /// `revisions` is "no pin of its own", so the checkpoint inherits the template's `revision`,
    /// and with neither `LAYA_REVISION` applies in the loader.
    fn options_for(&self, state: &RouterState, key: &str) -> Result<LayaOptions> {
        let Some(Some(source)) = state.models.get(key) else {
            return Err(LayaError::InvalidConfig(format!(
                "checkpoint {} has no source to load from: it was attached as a built Agent and \
                 is no longer resident; attach it again, or register a path or repo",
                python_repr_str(key)
            )));
        };
        let mut opts = self.engine_options.clone();
        let own_checkpoint = builtin(key);
        opts.checkpoint = own_checkpoint.unwrap_or_default();
        match source {
            CheckpointSource::Directory(directory) => {
                opts.model_directory = Some(directory.clone());
            }
            _ => {
                if let Some((repo, subfolder)) = source.hub_parts()
                    && !(own_checkpoint.is_some() && is_stock_source(key, repo, subfolder))
                {
                    // An artifact of its own: its own repo, and a cache folder that is not the
                    // checkpoint's, so two sources never share one.
                    opts.model_directory = None;
                    opts.hugging_face_repo = repo.to_string();
                    opts.hugging_face_subfolder = Some(subfolder.to_string());
                    opts.cache_subdirectory = Some(cache_folder(repo, subfolder));
                }
            }
        }
        let own = state.revisions.get(key).and_then(|r| r.as_deref());
        opts.revision = revision_pin(own)
            .or_else(|| revision_pin(self.engine_options.revision.as_deref()))
            .map(str::to_string);
        // Python's `_digest_entry`: no entry at all stays `None` (the loader's own env fallback
        // applies); an entry that is `None` counts as one that names no files.
        let empty = IndexMap::new();
        let entry = state
            .sha256_digests
            .get(key)
            .map(|e| e.as_ref().unwrap_or(&empty));
        opts.expected_sha256 =
            merge_expected_digests(self.engine_options.expected_sha256.as_ref(), entry);
        Ok(opts)
    }

    fn touch(state: &mut RouterState, key: &str) {
        state.order.retain(|k| k != key);
        state.order.push(key.to_string());
    }

    /// Drops least-recently-used checkpoints until `max_loaded` holds; returns the ones dropped,
    /// in the order they went.
    fn evict(state: &mut RouterState) -> Vec<String> {
        let mut evicted = Vec::new();
        while state.order.len() > state.max_loaded {
            let victim = state.order.remove(0);
            if state.loaded.remove(&victim).is_some() {
                evicted.push(victim);
            }
        }
        evicted
    }

    /// Register an already-built predictor under `name` instead of loading a second copy. Raises
    /// `max_loaded` to fit it if needed, so attaching never immediately evicts what was just
    /// attached.
    ///
    /// A name the router does not know yet is registered on the spot, with no source (and with
    /// the checks and the near-typo warning of [`Self::register`]): the predictor serves under
    /// that name while resident, and loading it again after an unload needs [`Self::register`]
    /// first.
    #[track_caller]
    pub fn attach(
        &self,
        name: &str,
        predictor: Arc<dyn LayaPredictor>,
    ) -> Result<Arc<dyn LayaPredictor>> {
        let at = std::panic::Location::caller();
        let mut state = self.lock_state();
        let key = match Self::resolve_in(&state.models, name) {
            Ok(key) => key,
            Err(_) => {
                let (key, _, warning) = Self::validate_add(name, None)?;
                emit_warnings(&warning.into_iter().collect::<Vec<_>>(), at);
                state.models.insert(key.clone(), None);
                key
            }
        };
        state.loaded.insert(key.clone(), Arc::clone(&predictor));
        Self::touch(&mut state, &key);
        state.max_loaded = state.max_loaded.max(state.loaded.len());
        Ok(predictor)
    }

    /// Download and build checkpoints up front so no request ever pays a model load. `names`
    /// defaults to every checkpoint that has a source (`english`, `multilingual`,
    /// `typed-decisions`, then the registered ones, in the order they were added; an attached
    /// predictor with no source is skipped). `max_loaded` is raised first, before any of the
    /// loads run, to fit the requested checkpoints and everything already resident, so the loop's
    /// own incremental loads never trigger a premature eviction of what preload is about to
    /// build. A checkpoint that is already resident is left as it is.
    ///
    /// Unlike Python (whose single re-entrant lock covers the whole preload call), each
    /// checkpoint's load here takes and releases the router's lock separately, so a preload
    /// racing another thread's load/attach interleaves more finely than Python's. It converges
    /// to the same end state: `load_checkpoint` treats a checkpoint that became resident in the
    /// meantime as a touch rather than a rebuild.
    pub fn preload(&self, names: Option<&[&str]>) -> Result<()> {
        let keys: Vec<String> = match names {
            Some(names) => names
                .iter()
                .map(|n| self.resolve(n))
                .collect::<Result<_>>()?,
            None => {
                let state = self.lock_state();
                state
                    .models
                    .iter()
                    .filter(|(_, source)| source.is_some())
                    .map(|(name, _)| name.clone())
                    .collect()
            }
        };
        {
            let mut state = self.lock_state();
            let mut wanted: HashSet<&str> = keys.iter().map(String::as_str).collect();
            wanted.extend(state.loaded.keys().map(String::as_str));
            let fit = wanted.len();
            state.max_loaded = state.max_loaded.max(fit);
        }
        for key in keys {
            // An attached predictor is already built.
            let already = self.lock_state().loaded.contains_key(&key);
            if !already {
                self.load_checkpoint(&key)?;
            }
        }
        Ok(())
    }

    /// Drops the resident engine of `key`, if any, and returns the name if there was one.
    fn drop_resident(state: &mut RouterState, key: &str) -> Vec<String> {
        let was_loaded = state.loaded.remove(key).is_some();
        state.order.retain(|k| k != key);
        if was_loaded {
            vec![key.to_string()]
        } else {
            Vec::new()
        }
    }

    /// Ports `Router._retire_locked`: detaches the resident engine before the name can be reused.
    /// A pending build stays visible to `unload`, but can no longer be cached or joined; it is
    /// returned for the caller to wait on once the lock is released.
    fn retire(state: &mut RouterState, key: &str) -> (Option<Arc<InFlight>>, Vec<String>) {
        let pending = state
            .loading
            .get(key)
            .filter(|build| !build.is_retired())
            .cloned();
        if let Some(build) = &pending {
            build.retired.store(true, Ordering::SeqCst);
        }
        (pending, Self::drop_resident(state, key))
    }

    /// Ports `Router._unload_key`: frees one canonical name, waiting for a build of it that is in
    /// flight, and returns what it freed. A retired build is not waited for, and if the build
    /// waited for was retired meanwhile, what is resident belongs to the new registration.
    fn unload_key(&self, key: &str) -> Vec<String> {
        loop {
            let running = {
                let mut state = self.lock_state();
                match state.loading.get(key) {
                    Some(running) if !running.is_retired() => Arc::clone(running),
                    _ => return Self::drop_resident(&mut state, key),
                }
            };
            let _ = running.wait();
            if running.is_retired() {
                return Vec::new();
            }
        }
    }

    /// Free one checkpoint, or every checkpoint when `name` is `None`, waiting for the builds in
    /// flight (that checkpoint's own, or all of them). Each checkpoint that was resident fires
    /// `on_evict`, least recently used first, after the router's lock is released.
    pub fn unload(&self, name: Option<&str>) -> Result<()> {
        let freed = match name {
            Some(name) => {
                let key = self.resolve(name)?;
                self.unload_key(&key)
            }
            None => loop {
                let running: Vec<Arc<InFlight>> = {
                    let mut state = self.lock_state();
                    if state.loading.is_empty() {
                        let freed = state.order.clone();
                        state.loaded.clear();
                        state.order.clear();
                        break freed;
                    }
                    state.loading.values().cloned().collect()
                };
                for build in running {
                    let _ = build.wait();
                }
            },
        };
        self.dispatch_lifecycle(HookEvent::Evict, &freed, "LayaRouter::unload")
    }

    /// Installs a hook on this router; it runs after the process-wide defaults and before the
    /// per-call hooks of every call, and sees the lifecycle events. Returns `self` for chaining.
    pub fn add_hook(&self, hook: HookRef) -> &Self {
        self.hooks.registry.add_hook(hook);
        self
    }

    /// Removes a hook by identity (`Arc::ptr_eq`), every installed copy. `true` if it was installed.
    pub fn remove_hook(&self, hook: &HookRef) -> bool {
        self.hooks.registry.remove_hook(hook)
    }

    /// Installs `hooks` until the returned guard drops, then removes them again; see
    /// [`crate::HookRegistry::hooks_installed`].
    #[must_use = "the hooks are removed when the guard is dropped"]
    pub fn hooks_installed(
        &self,
        hooks: impl IntoIterator<Item = HookRef>,
    ) -> crate::hooks::HooksInstalled<'_> {
        self.hooks.registry.hooks_installed(hooks)
    }

    /// The hooks installed on this router, in order: a copy.
    pub fn hooks(&self) -> Vec<HookRef> {
        self.hooks.registry.hooks()
    }

    /// Whether a failing hook fails the call (`true`) or is warned about (`false`).
    pub fn hooks_raise(&self) -> bool {
        self.hooks.raise()
    }

    /// Whether hook calls of concurrent calls may overlap; `false` serialises them.
    pub fn hooks_concurrent(&self) -> bool {
        self.hooks.concurrent()
    }

    /// The per-hook-call timeout in seconds, if any.
    pub fn hooks_timeout(&self) -> Option<f64> {
        self.hooks.timeout()
    }

    /// Currently-resident built-in checkpoints, least-recently-used first. A registered name is
    /// not a [`LayaCheckpoint`] and is left out; [`Self::loaded_names`] lists every name.
    pub fn loaded(&self) -> Vec<LayaCheckpoint> {
        self.lock_state()
            .order
            .iter()
            .filter_map(|name| builtin(name))
            .collect()
    }

    /// Python's `Router.loaded`: the canonical name of every resident checkpoint, registered ones
    /// included, least-recently-used first.
    pub fn loaded_names(&self) -> Vec<String> {
        self.lock_state().order.clone()
    }

    /// The Hub revision each resident built-in checkpoint was loaded for, least-recently-used
    /// first: the pin it was downloaded with, `None` for a local directory or an unpinned load.
    /// Ports `loaded_revisions`; Python's snapshot-directory fallback (`snapshot_revision`) has no
    /// equivalent here. A registered name is left out; see [`Self::loaded_revisions_by_name`].
    pub fn loaded_revisions(&self) -> Vec<(LayaCheckpoint, Option<String>)> {
        let state = self.lock_state();
        state
            .order
            .iter()
            .filter_map(|name| Some((builtin(name)?, state.loaded[name].revision())))
            .collect()
    }

    /// [`Self::loaded_revisions`] by canonical name, registered checkpoints included.
    pub fn loaded_revisions_by_name(&self) -> Vec<(String, Option<String>)> {
        let state = self.lock_state();
        state
            .order
            .iter()
            .map(|name| (name.clone(), state.loaded[name].revision()))
            .collect()
    }

    // ------------------------------------------------------------------ routing

    /// Decide which checkpoint to use, without loading or running anything.
    ///
    /// Precedence: explicit `model` > explicit `task` > detected workflow (opt-in) > explicit
    /// `lang` > `lang_guess` (see [`Self::route_with_lang_guess`]) > detected script/language >
    /// [`LayaRouterOptions::default`].
    pub fn route(
        &self,
        state: &Value,
        questions: Option<&QuestionSet>,
        model: Option<&str>,
        task: Option<&str>,
        lang: Option<&str>,
    ) -> Result<RouteDecision> {
        self.route_with_lang_guess(state, questions, model, task, lang, None)
    }

    /// [`Self::route_with_lang_guess`] for a `bytes` state, which Python's `lang.analyse` accepts:
    /// the bytes are read as strict UTF-8 and invalid UTF-8 counts as no text. A `lang_guess`
    /// callback receives the original bytes as [`GuessInput::Bytes`], as Python's receives the
    /// `bytes` object.
    pub fn route_bytes(
        &self,
        state: &[u8],
        questions: Option<&QuestionSet>,
        model: Option<&str>,
        task: Option<&str>,
        lang: Option<&str>,
        lang_guess: Option<&LangGuess>,
    ) -> Result<RouteDecision> {
        self.route_bytes_with_options(
            state,
            questions,
            model,
            task,
            lang,
            lang_guess,
            &RouteOptions::default(),
        )
    }

    /// [`Self::route_bytes`] with [`RouteOptions`].
    #[allow(clippy::too_many_arguments)]
    pub fn route_bytes_with_options(
        &self,
        state: &[u8],
        questions: Option<&QuestionSet>,
        model: Option<&str>,
        task: Option<&str>,
        lang: Option<&str>,
        lang_guess: Option<&LangGuess>,
        options: &RouteOptions,
    ) -> Result<RouteDecision> {
        let text = Value::String(std::str::from_utf8(state).unwrap_or("").to_string());
        let decision = self.route_inner(
            GuessInput::Bytes(state),
            &text,
            questions,
            model,
            task,
            lang,
            lang_guess,
            options.explain,
        )?;
        // A hook's `states` hold JSON values, so a bytes state reaches `on_route` as its text.
        self.dispatch_route(decision, &text, questions, &CallHooks::new())
    }

    /// [`Self::route`] with Python's per-call `lang_guess` hint.
    ///
    /// `lang_guess` is an opt-in hint -- a language code or a callback taking the state --
    /// checked after an explicit `lang` and before the built-in detection. It only answers "can
    /// the English checkpoint read this?", so any non-English code routes to the multilingual
    /// checkpoint. A hint that resolves to nothing (a blank code, `C`, `POSIX`, `und`, ... or a
    /// callback returning `None`) falls through to detection, which lets a language-identification
    /// model abstain. A hint installed with [`Self::with_lang_guess`] applies to every request,
    /// after this per-call one.
    pub fn route_with_lang_guess(
        &self,
        state: &Value,
        questions: Option<&QuestionSet>,
        model: Option<&str>,
        task: Option<&str>,
        lang: Option<&str>,
        lang_guess: Option<&LangGuess>,
    ) -> Result<RouteDecision> {
        self.route_with_options_and_hooks(
            state,
            questions,
            model,
            task,
            lang,
            lang_guess,
            &RouteOptions::default(),
            &CallHooks::new(),
        )
    }

    /// [`Self::route_with_lang_guess`] with [`RouteOptions`]: `explain` adds the language
    /// diagnostic to `detection`, as Python's `route(..., explain=True)`. The installed hooks
    /// still run.
    #[allow(clippy::too_many_arguments)]
    pub fn route_with_options(
        &self,
        state: &Value,
        questions: Option<&QuestionSet>,
        model: Option<&str>,
        task: Option<&str>,
        lang: Option<&str>,
        lang_guess: Option<&LangGuess>,
        options: &RouteOptions,
    ) -> Result<RouteDecision> {
        self.route_with_options_and_hooks(
            state,
            questions,
            model,
            task,
            lang,
            lang_guess,
            options,
            &CallHooks::new(),
        )
    }

    /// [`Self::route_with_lang_guess`] with per-call hooks. Ports `Router.route(hooks=,
    /// hooks_raise=, hooks_timeout=)`: after the decision is made, `on_route` fires on the
    /// defaults, the hooks installed on the router and `hooks`, and only when one of them handles
    /// it ([`crate::Hook::handles`]). A hook may replace `ctx.decision`, and the replacement is
    /// what comes back. `hooks.hooks_timeout` is checked after the decision, as in Python.
    #[allow(clippy::too_many_arguments)]
    pub fn route_with_hooks(
        &self,
        state: &Value,
        questions: Option<&QuestionSet>,
        model: Option<&str>,
        task: Option<&str>,
        lang: Option<&str>,
        lang_guess: Option<&LangGuess>,
        hooks: &CallHooks,
    ) -> Result<RouteDecision> {
        self.route_with_options_and_hooks(
            state,
            questions,
            model,
            task,
            lang,
            lang_guess,
            &RouteOptions::default(),
            hooks,
        )
    }

    /// Python's `route` with both `explain` ([`Self::route_with_options`]) and per-call hooks
    /// ([`Self::route_with_hooks`]). A hook can replace the decision, its diagnostic included.
    #[allow(clippy::too_many_arguments)]
    pub fn route_with_options_and_hooks(
        &self,
        state: &Value,
        questions: Option<&QuestionSet>,
        model: Option<&str>,
        task: Option<&str>,
        lang: Option<&str>,
        lang_guess: Option<&LangGuess>,
        options: &RouteOptions,
        hooks: &CallHooks,
    ) -> Result<RouteDecision> {
        let decision = self.route_inner(
            GuessInput::Value(state),
            state,
            questions,
            model,
            task,
            lang,
            lang_guess,
            options.explain,
        )?;
        self.dispatch_route(decision, state, questions, hooks)
    }

    /// The `on_route` half of `Router.route`: a context over `[state]` carrying the decision.
    fn dispatch_route(
        &self,
        decision: RouteDecision,
        state: &Value,
        questions: Option<&QuestionSet>,
        hooks: &CallHooks,
    ) -> Result<RouteDecision> {
        let policy = self.hooks.policy(hooks, "LayaRouter::route")?;
        let active = compose_hooks(&self.hooks.registry.hooks(), hooks);
        if !active.iter().any(|hook| hook.handles(HookEvent::Route)) {
            return Ok(decision);
        }
        let mut ctx =
            PredictContext::new(vec![state.clone()], questions.cloned().unwrap_or_default());
        ctx.decision = Some(decision.clone());
        dispatch(&active, HookEvent::Route, &mut ctx, &policy)?;
        Ok(normalise_replaced(
            &decision,
            ctx.decision.ok_or_else(no_decision)?,
        ))
    }

    /// `Router._route`: `given` is the state as the caller passed it (what a hint callback sees),
    /// `state` the JSON text detection reads.
    #[allow(clippy::too_many_arguments)]
    fn route_inner(
        &self,
        given: GuessInput<'_>,
        state: &Value,
        questions: Option<&QuestionSet>,
        model: Option<&str>,
        task: Option<&str>,
        lang: Option<&str>,
        lang_guess: Option<&LangGuess>,
        explain: bool,
    ) -> Result<RouteDecision> {
        if let Some(model) = model {
            let key = self.resolve(model)?;
            return Ok(decision(
                &key,
                format!("explicit model={}", python_repr_str(model)),
                None,
                None,
            ));
        }

        if let Some(task) = task {
            let normalized = task.to_lowercase().replace('-', "_");
            let target = if normalized == "typed_decisions" {
                "typed-decisions"
            } else {
                task
            };
            let key = self.resolve(target)?;
            return Ok(decision(
                &key,
                format!("explicit task={}", python_repr_str(task)),
                None,
                None,
            ));
        }

        let workflow = questions.and_then(Self::match_typed_decisions_workflow);
        if let Some(wf) = &workflow
            && self.auto_task_detection
        {
            return Ok(decision(
                "typed-decisions",
                format!(
                    "question ids match the {} typed-decisions workflow",
                    python_repr_str(wf)
                ),
                None,
                Some(wf.clone()),
            ));
        }

        if let Some(lang) = lang {
            // An explicit `lang` is decisive only when the code names a language. Blank or
            // whitespace, and `C`/`POSIX`/`und`/`zxx`/`mul`, resolve to no usable hint, so they
            // fall through to `lang_guess`/detection exactly as an abstaining hint does.
            if let Some(english) = english_from_code(lang) {
                return Ok(decision(
                    if english { "english" } else { "multilingual" },
                    format!("explicit lang={}", python_repr_str(lang)),
                    None,
                    workflow,
                ));
            }
        }

        // Caller-supplied hint, per-call first, then the one installed on the router. Only a hint
        // that actually answers the question routes here; anything else falls through.
        let hints = [
            ("lang_guess", lang_guess),
            ("Router(lang_guess=...)", self.lang_guess.as_ref()),
        ];
        for (source, hint) in hints {
            if let Some(english) = hint.and_then(|h| h.resolve(given)) {
                return Ok(decision(
                    if english { "english" } else { "multilingual" },
                    format!(
                        "{source}: the caller identified this as {} text",
                        if english { "English" } else { "non-English" }
                    ),
                    None,
                    workflow,
                ));
            }
        }

        let det = LanguageDetection::analyse_with(state, explain);
        let (key, reason) = if det.script == "unknown" {
            (
                self.default.as_str(),
                format!(
                    "no letters detected in state; using default ({})",
                    self.default
                ),
            )
        } else if det.script != "latin" {
            (
                "multilingual",
                format!(
                    "non-Latin script ({}, {:.0}% of letters); the English checkpoint cannot read it",
                    det.script,
                    100.0 * det.non_latin_fraction
                ),
            )
        } else if !det.is_english {
            if let (Some(lang), Some(mixed)) = (&det.language, det.mixed_segment.as_deref())
                && !mixed.is_empty()
            {
                (
                    "multilingual",
                    format!(
                        "Latin script, mostly English, but a line or field reads as {} ({}); \
                         the English checkpoint cannot read it",
                        python_repr_str(lang),
                        python_repr_str(prefix_chars(mixed, 60))
                    ),
                )
            } else if let Some(lang) = &det.language {
                (
                    "multilingual",
                    format!(
                        "Latin script but language looks like {}, not English",
                        python_repr_str(lang)
                    ),
                )
            } else {
                (
                    "multilingual",
                    format!(
                        "Latin script, language not identified but {:.0}% non-English letters; \
                         not safe for the English checkpoint",
                        100.0 * det.diacritic_rate
                    ),
                )
            }
        } else if det.language_undecided {
            (
                self.default.as_str(),
                format!(
                    "Latin script, language not identified and no non-English letters; \
                     using default ({})",
                    self.default
                ),
            )
        } else {
            ("english", "English Latin text".to_string())
        };

        Ok(decision(key, reason, Some(det), workflow))
    }

    // ------------------------------------------------------------------ running

    /// Route, then answer every question in one forward pass on the chosen checkpoint. The
    /// result's [`LayaResult::routing`] records the decision.
    pub fn predict(
        &self,
        state: impl Into<Value>,
        questions: &QuestionSet,
        model: Option<&str>,
        task: Option<&str>,
        lang: Option<&str>,
    ) -> Result<LayaResult> {
        self.predict_with_lang_guess(state, questions, model, task, lang, None)
    }

    /// [`Self::predict`] with a per-call `lang_guess` hint; see [`Self::route_with_lang_guess`].
    pub fn predict_with_lang_guess(
        &self,
        state: impl Into<Value>,
        questions: &QuestionSet,
        model: Option<&str>,
        task: Option<&str>,
        lang: Option<&str>,
        lang_guess: Option<&LangGuess>,
    ) -> Result<LayaResult> {
        self.predict_with_options(
            state,
            questions,
            model,
            task,
            lang,
            lang_guess,
            &PredictOptions::default(),
        )
    }

    /// [`Self::predict_with_lang_guess`] with per-call [`PredictOptions`]. Ports
    /// `Router.predict(min_confidence=...)`: a `null` state is refused first, then the threshold is
    /// validated ([`LayaError::InvalidMinConfidence`]), both before anything is routed or loaded.
    /// The gate runs on the router's own result, so it also covers an attached predictor that
    /// knows nothing of it.
    ///
    /// The predictor is handed `lang` (else the language the routing detection found, as
    /// Python's `effective_lang`) and `options.max_len` / `options.head_max_len`;
    /// `options.lang` is not read here, the `lang` argument being the one that also routes.
    #[allow(clippy::too_many_arguments)]
    pub fn predict_with_options(
        &self,
        state: impl Into<Value>,
        questions: &QuestionSet,
        model: Option<&str>,
        task: Option<&str>,
        lang: Option<&str>,
        lang_guess: Option<&LangGuess>,
        options: &PredictOptions,
    ) -> Result<LayaResult> {
        let state = state.into();
        // Python's `Router.predict` refuses `None` before it routes or loads anything
        // (router.py:1616; `predict_long` reaches the same check through it).
        refuse_null_router_state(&state)?;
        self.predict_run(
            state, questions, model, task, lang, lang_guess, options, None,
        )
    }

    /// Answer `state` against a JSON `schema` through [`Self::predict_with_options`] and return
    /// the decided values. Ports `Router.decide` (`laya/structured.py`) without `return_details`;
    /// the checks, `options` and the gate are as for [`LayaEngine::decide`], and `model`, `task`,
    /// `lang` and `lang_guess` are forwarded to `predict_with_options`.
    #[allow(clippy::too_many_arguments)]
    pub fn decide(
        &self,
        state: impl Into<Value>,
        schema: &Value,
        model: Option<&str>,
        task: Option<&str>,
        lang: Option<&str>,
        lang_guess: Option<&LangGuess>,
        options: &PredictOptions,
    ) -> Result<Map<String, Value>> {
        let (plan, result) = self.decide_run(
            state.into(),
            Some(schema),
            None,
            (model, task, lang, lang_guess),
            options,
        )?;
        plan.values(&result)
    }

    /// [`Self::decide`] with explicit `questions`: the raw answers, by question id.
    #[allow(clippy::too_many_arguments)]
    pub fn decide_questions(
        &self,
        state: impl Into<Value>,
        questions: &QuestionSet,
        model: Option<&str>,
        task: Option<&str>,
        lang: Option<&str>,
        lang_guess: Option<&LangGuess>,
        options: &PredictOptions,
    ) -> Result<IndexMap<String, Answer>> {
        let (_, result) = self.decide_run(
            state.into(),
            None,
            Some(questions),
            (model, task, lang, lang_guess),
            options,
        )?;
        Ok(structured::answer_map(&result))
    }

    /// [`Self::decide`] with `return_details=True`: a [`DecisionResult`] whose
    /// [`DecisionResult::routing`] is the router's decision. Pass exactly one of `schema` and
    /// `questions`; with `questions`, `values` holds the raw answers.
    #[allow(clippy::too_many_arguments)]
    pub fn decide_detailed(
        &self,
        state: impl Into<Value>,
        schema: Option<&Value>,
        questions: Option<&QuestionSet>,
        model: Option<&str>,
        task: Option<&str>,
        lang: Option<&str>,
        lang_guess: Option<&LangGuess>,
        options: &PredictOptions,
    ) -> Result<DecisionResult> {
        let (plan, result) = self.decide_run(
            state.into(),
            schema,
            questions,
            (model, task, lang, lang_guess),
            options,
        )?;
        plan.finish(result)
    }

    #[allow(clippy::type_complexity)]
    fn decide_run<'a>(
        &self,
        state: Value,
        schema: Option<&Value>,
        questions: Option<&'a QuestionSet>,
        (model, task, lang, lang_guess): (
            Option<&str>,
            Option<&str>,
            Option<&str>,
            Option<&LangGuess>,
        ),
        options: &PredictOptions,
    ) -> Result<(structured::Plan<'a>, LayaResult)> {
        let min_confidence = options.min_confidence.as_ref();
        let plan = structured::plan(schema, questions, min_confidence)?;
        let result = self.predict_with_options(
            state,
            &plan.questions,
            model,
            task,
            lang,
            lang_guess,
            options,
        )?;
        let mut results = [result];
        apply_confidence_gate(&mut results, min_confidence);
        let [result] = results;
        Ok((plan, result))
    }

    /// [`Self::decide`] over many states through [`Self::predict_batch`], in input order. Ports
    /// `Router.decide_batch`: one [`BatchRequest`] per state, all with the planned questions, and
    /// `model`, `task`, `lang_guess` and `options.lang` / `options.max_len` /
    /// `options.head_max_len` copied onto every request (a router reads them there, not from the
    /// call); `batch_size` and `sort_by_length` stay call-level. `options.min_confidence` is
    /// checked before planning, is not handed to `predict_batch`, and gates the results
    /// afterwards.
    pub fn decide_batch(
        &self,
        states: &[Value],
        schema: &Value,
        model: Option<&str>,
        task: Option<&str>,
        lang_guess: Option<&LangGuess>,
        options: &BatchOptions,
    ) -> Result<Vec<Map<String, Value>>> {
        let (plan, results) =
            self.decide_batch_run(states, Some(schema), None, model, task, lang_guess, options)?;
        results.iter().map(|result| plan.values(result)).collect()
    }

    /// [`Self::decide_batch`] with explicit `questions`: the raw answers per state.
    pub fn decide_batch_questions(
        &self,
        states: &[Value],
        questions: &QuestionSet,
        model: Option<&str>,
        task: Option<&str>,
        lang_guess: Option<&LangGuess>,
        options: &BatchOptions,
    ) -> Result<Vec<IndexMap<String, Answer>>> {
        let (_, results) = self.decide_batch_run(
            states,
            None,
            Some(questions),
            model,
            task,
            lang_guess,
            options,
        )?;
        Ok(results.iter().map(structured::answer_map).collect())
    }

    /// [`Self::decide_batch`] with `return_details=True`; the checks are
    /// [`Self::decide_detailed`]'s.
    #[allow(clippy::too_many_arguments)]
    pub fn decide_batch_detailed(
        &self,
        states: &[Value],
        schema: Option<&Value>,
        questions: Option<&QuestionSet>,
        model: Option<&str>,
        task: Option<&str>,
        lang_guess: Option<&LangGuess>,
        options: &BatchOptions,
    ) -> Result<Vec<DecisionResult>> {
        let (plan, results) =
            self.decide_batch_run(states, schema, questions, model, task, lang_guess, options)?;
        results
            .into_iter()
            .map(|result| plan.finish(result))
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    fn decide_batch_run<'a>(
        &self,
        states: &[Value],
        schema: Option<&Value>,
        questions: Option<&'a QuestionSet>,
        model: Option<&str>,
        task: Option<&str>,
        lang_guess: Option<&LangGuess>,
        options: &BatchOptions,
    ) -> Result<(structured::Plan<'a>, Vec<LayaResult>)> {
        let min_confidence = options.min_confidence.as_ref();
        let plan = structured::plan(schema, questions, min_confidence)?;
        let shared = Arc::new(plan.questions.as_ref().clone());
        let requests: Vec<BatchRequest> = states
            .iter()
            .map(|state| BatchRequest {
                state: state.clone(),
                questions: Arc::clone(&shared),
                model: model.map(str::to_string),
                task: task.map(str::to_string),
                lang: options.lang.clone(),
                lang_guess: lang_guess.cloned(),
                max_len: options.max_len,
                head_max_len: options.head_max_len,
            })
            .collect();
        let call_level = BatchOptions {
            min_confidence: None,
            lang: None,
            max_len: None,
            head_max_len: None,
            ..options.clone()
        };
        let mut results = self.predict_batch(&requests, &call_level)?;
        apply_confidence_gate(&mut results, min_confidence);
        Ok((plan, results))
    }

    /// Route a heterogeneous request batch without loading any checkpoint. Ports
    /// `Router.route_batch`: each request is routed as [`Self::route_with_lang_guess`] routes it
    /// from its own `model`, `task`, `lang` and `lang_guess`, and the decisions come back in
    /// input order.
    ///
    /// A request whose state is `null` is refused with [`LayaError::InvalidState`], naming the
    /// request's index as Python does; the first failing request fails the call.
    pub fn route_batch(&self, requests: &[BatchRequest]) -> Result<Vec<RouteDecision>> {
        self.route_batch_with_options_and_hooks(
            requests,
            &RouteOptions::default(),
            &CallHooks::new(),
        )
    }

    /// [`Self::route_batch`] with [`RouteOptions`]: one batch-wide `explain`, as Python's
    /// `route_batch(..., explain=True)`. The installed hooks still run.
    pub fn route_batch_with_options(
        &self,
        requests: &[BatchRequest],
        options: &RouteOptions,
    ) -> Result<Vec<RouteDecision>> {
        self.route_batch_with_options_and_hooks(requests, options, &CallHooks::new())
    }

    /// [`Self::route_batch`] with per-call hooks. Ports `Router.route_batch(hooks=, hooks_raise=,
    /// hooks_timeout=)`: each request's decision goes through `on_route` as [`Self::route_with_hooks`]
    /// runs it, one context per request, when a hook handles it. No requests give an empty list
    /// before `hooks.hooks_timeout` is looked at.
    pub fn route_batch_with_hooks(
        &self,
        requests: &[BatchRequest],
        hooks: &CallHooks,
    ) -> Result<Vec<RouteDecision>> {
        self.route_batch_with_options_and_hooks(requests, &RouteOptions::default(), hooks)
    }

    /// Python's `route_batch` with both a batch-wide `explain` ([`Self::route_batch_with_options`])
    /// and per-call hooks ([`Self::route_batch_with_hooks`]).
    pub fn route_batch_with_options_and_hooks(
        &self,
        requests: &[BatchRequest],
        options: &RouteOptions,
        hooks: &CallHooks,
    ) -> Result<Vec<RouteDecision>> {
        if requests.is_empty() {
            return Ok(Vec::new());
        }
        let policy = self.hooks.policy(hooks, "LayaRouter::route_batch")?;
        let active = compose_hooks(&self.hooks.registry.hooks(), hooks);
        let has_on_route = active.iter().any(|hook| hook.handles(HookEvent::Route));
        let mut decisions = Vec::with_capacity(requests.len());
        for (index, request) in requests.iter().enumerate() {
            if request.state.is_null() {
                return Err(LayaError::InvalidState(format!(
                    "request {index} 'state' must not be None; pass a string, dict, or list"
                )));
            }
            let decision = self.route_inner(
                GuessInput::Value(&request.state),
                &request.state,
                Some(&request.questions),
                request.model.as_deref(),
                request.task.as_deref(),
                request.lang.as_deref(),
                request.lang_guess.as_ref(),
                options.explain,
            )?;
            if !has_on_route {
                decisions.push(decision);
                continue;
            }
            let mut ctx =
                PredictContext::new(vec![request.state.clone()], (*request.questions).clone());
            ctx.decision = Some(decision.clone());
            dispatch(&active, HookEvent::Route, &mut ctx, &policy)?;
            decisions.push(normalise_replaced(
                &decision,
                ctx.decision.ok_or_else(no_decision)?,
            ));
        }
        Ok(decisions)
    }

    /// Route and answer a heterogeneous request batch with minimal model churn. Ports
    /// `Router.predict_batch`: requests are routed first (nothing loads if routing fails), grouped
    /// by checkpoint in order of first appearance, and within a checkpoint by question schema
    /// (order-sensitive: ids, types, instructions and options), so the states of one group share
    /// forward passes through [`LayaEngine::predict_batch`]. Each result carries its request's
    /// [`LayaResult::routing`] and the results come back in input order.
    ///
    /// `options` goes to every group: `batch_size` caps states per forward pass and
    /// `sort_by_length` reorders within a group only when that group clears the engine's own
    /// `1 < batch_size < group size` gate. No requests give an empty list. The first failing group
    /// fails the call. Returns [`LayaError::NotSupported`] when a chosen predictor (for example
    /// one registered with [`Self::attach`]) has no batch capability.
    ///
    /// `options.min_confidence` is validated before anything is routed
    /// ([`LayaError::InvalidMinConfidence`]) and gates every result of the call, as one batch-wide
    /// threshold: it takes no part in the grouping, and each result is gated here, by the router,
    /// so an attached predictor needs no support for it.
    ///
    /// Each request's `max_len` and `head_max_len` join the question schema in the grouping key,
    /// since one forward pass carries one budget; so does the request's `lang` (else the detected
    /// language), raw and unnormalised, but only when the predictor has per-language temperatures
    /// ([`LayaPredictor::has_lang_temperatures`]). The group's values are what the predictor is
    /// handed. As in Python, which has no such arguments on `Router.predict_batch`, a batch-wide
    /// `options.lang`, `options.max_len` or `options.head_max_len` is refused with
    /// [`LayaError::NotSupported`] (`... got an unexpected keyword argument '<name>'`); put them on
    /// the requests.
    pub fn predict_batch(
        &self,
        requests: &[BatchRequest],
        options: &BatchOptions,
    ) -> Result<Vec<LayaResult>> {
        self.predict_batch_with_diagnostics(requests, options, &mut BatchDiagnostics::default())
    }

    /// [`Self::predict_batch`] with Python's `diagnostics=` sink. With `options.sort_by_length`
    /// set, `diagnostics.sort_by_length` receives a [`SortByLengthReport`] once every request has
    /// been answered: how many question groups reached a predictor, how many of those could
    /// reorder, and the smallest and largest group size. The sink is left as it was when
    /// `sort_by_length` is off, when `requests` is empty and when the call fails.
    pub fn predict_batch_with_diagnostics(
        &self,
        requests: &[BatchRequest],
        options: &BatchOptions,
        diagnostics: &mut BatchDiagnostics,
    ) -> Result<Vec<LayaResult>> {
        // Python's `Router.predict_batch` takes no batch-wide language or token budget: each
        // request names its own, so the call itself is a `TypeError` before anything is read.
        for (given, name) in [
            (options.lang.is_some(), "lang"),
            (options.max_len.is_some(), "max_len"),
            (options.head_max_len.is_some(), "head_max_len"),
        ] {
            if given {
                return Err(LayaError::NotSupported(format!(
                    "Router.predict_batch() got an unexpected keyword argument '{name}'"
                )));
            }
        }
        let min_confidence = options.min_confidence.as_ref();
        if let Some(min_confidence) = min_confidence {
            min_confidence.validate()?;
        }
        let decisions = self.route_batch_with_hooks(requests, &options.hooks)?;
        if decisions.is_empty() {
            return Ok(Vec::new());
        }
        let policy = self
            .hooks
            .policy(&options.hooks, "LayaRouter::predict_batch")?;
        let active = compose_hooks(&self.hooks.registry.hooks(), &options.hooks);

        // Insertion order keeps cache effects deterministic and collapses an interleaved
        // workload to one load per routed checkpoint for this call.
        let mut groups: Vec<(String, Vec<usize>)> = Vec::new();
        for (index, decision) in decisions.iter().enumerate() {
            // Resolved as Python's `self.resolve(decision["model"])`, so a hook that replaced a
            // decision with a name the router does not know fails here, before anything loads.
            let name = self.resolve(&decision.name)?;
            match groups.iter_mut().find(|(model, _)| *model == name) {
                Some((_, indices)) => indices.push(index),
                None => groups.push((name, vec![index])),
            }
        }

        // The gate is the router's: the predictors score ungated, whatever the caller asked for.
        // The language and budgets are each request's own, set per group below. The call's hooks
        // are the router's; the predictors run with their own installed ones only.
        let ungated = BatchOptions {
            min_confidence: None,
            lang: None,
            max_len: None,
            head_max_len: None,
            hooks: CallHooks::new(),
            ..options.clone()
        };
        let mut results: Vec<Option<LayaResult>> = Vec::with_capacity(requests.len());
        results.resize_with(requests.len(), || None);
        let mut sort_report = options.sort_by_length.then(SortByLengthReport::default);
        for (model, indices) in groups {
            // Outside the try: a failing load raises with no request of the group started.
            let predictor = self.load_checkpoint(&model)?;
            let mut started: Vec<PredictContext> = Vec::with_capacity(indices.len());
            let outcome: Result<()> = (|| {
                // One context per request, built and started the way `predict` does it, so a
                // start hook sees (and can redact, rewrite or skip) each request before it joins a
                // shared forward pass.
                for &index in &indices {
                    let request = &requests[index];
                    let mut ctx = PredictContext::new(
                        vec![request.state.clone()],
                        (*request.questions).clone(),
                    );
                    ctx.decision = Some(decisions[index].clone());
                    ctx.model = Some(model.clone());
                    ctx.max_len = request.max_len;
                    ctx.head_max_len = request.head_max_len;
                    started.push(ctx);
                    let ctx = started.last_mut().expect("just pushed");
                    dispatch(&active, HookEvent::PredictStart, ctx, &policy)?;
                }

                // Order-sensitive at every level: options are positional, so two equal schemas
                // with different orders must not share a group. The checkpoint's group is split
                // again on what the start hooks left, so a rewritten question set or token budget
                // only applies to its own request; it also splits on language, but only for an
                // engine with per-language temperatures: the language is otherwise unused, and
                // splitting on it would break up a group that shares a pass. The language is the
                // request's own, else the one detected, compared as written.
                let has_lang_temperatures = predictor.has_lang_temperatures();
                type GroupKey = (String, Option<i64>, Option<i64>, Option<String>);
                // (key, [(position in `started`, request index)])
                let mut question_groups: Vec<(GroupKey, Vec<(usize, usize)>)> = Vec::new();
                for (position, &index) in indices.iter().enumerate() {
                    let ctx = &mut started[position];
                    if let Some(cached) = ctx.results.take() {
                        // A cache hit short-circuits inference; keep the `routing` key `predict`
                        // adds, without overwriting a routing the cached result has.
                        ctx.results = Some(
                            cached
                                .into_iter()
                                .map(|result| keep_routing(result, &decisions[index]))
                                .collect(),
                        );
                        continue;
                    }
                    let lang_key = if has_lang_temperatures {
                        requests[index].lang.clone().or_else(|| {
                            decisions[index]
                                .detection
                                .as_ref()
                                .and_then(|detection| detection.language.clone())
                        })
                    } else {
                        None
                    };
                    let key = (
                        ctx.questions.schema_key(),
                        ctx.max_len,
                        ctx.head_max_len,
                        lang_key,
                    );
                    match question_groups.iter_mut().find(|(known, _)| *known == key) {
                        Some((_, items)) => items.push((position, index)),
                        None => question_groups.push((key, vec![(position, index)])),
                    }
                }

                for ((_, max_len, head_max_len, lang), items) in question_groups {
                    let batcher = predictor.as_batch_predictor().ok_or_else(|| {
                        LayaError::NotSupported(format!(
                            "the predictor for '{}' has no predict_batch, so a batch cannot \
                             share forward passes",
                            model
                        ))
                    })?;
                    let grouped = BatchOptions {
                        lang,
                        max_len,
                        head_max_len,
                        ..ungated.clone()
                    };
                    let states: Vec<Value> = items
                        .iter()
                        .map(|&(position, _)| started[position].states[0].clone())
                        .collect();
                    let questions = started[items[0].0].questions.clone();
                    let batch = {
                        // The router already ran the defaults for these requests.
                        let _skip = SkipDefaults::enter();
                        batcher.predict_batch(&states, &questions, &grouped)?
                    };
                    if batch.len() != items.len() {
                        return Err(LayaError::Onnx(format!(
                            "internal error: predict_batch returned {} results for {} states",
                            batch.len(),
                            items.len()
                        )));
                    }
                    if let Some(report) = sort_report.as_mut() {
                        // What this group did with the knob, by the engine's own test (`reorders`).
                        // A request a start hook answered from a cache is in no group.
                        let size = items.len();
                        report.groups += 1;
                        report.reordered += usize::from(grouped.reorders(size));
                        report.smallest = Some(report.smallest.map_or(size, |m| m.min(size)));
                        report.largest = Some(report.largest.map_or(size, |m| m.max(size)));
                    }
                    for (&(position, index), result) in items.iter().zip(batch) {
                        started[position].results =
                            Some(vec![result.with_routing(decisions[index].clone())]);
                    }
                }

                // Usage is summed here, not while ending, so a malformed result fails the group
                // like any other error instead of escaping from the end loop.
                for ctx in &mut started {
                    if let Some(results) = ctx.results.as_ref() {
                        ctx.usage = Some(aggregate_usage(results));
                    }
                }
                Ok(())
            })();

            // The caller gets the failure and no result, so every started request of the group
            // failed with it, including a cache hit or one whose question group had run.
            let error = outcome.err();
            for ctx in &mut started {
                if let Some(results) = ctx.results.as_mut() {
                    apply_confidence_gate(results, min_confidence);
                }
            }
            self.end_contexts(&active, &mut started, &policy, error)?;
            for (&index, ctx) in indices.iter().zip(started) {
                results[index] = Some(
                    ctx.results
                        .and_then(|results| results.into_iter().next())
                        .ok_or_else(index_error)?,
                );
            }
        }

        let results = results
            .into_iter()
            .map(|result| {
                result.ok_or_else(|| {
                    LayaError::Onnx(
                        "internal error: batch execution did not produce every result".to_string(),
                    )
                })
            })
            .collect::<Result<Vec<_>>>()?;
        // Written only after every group has answered: never on an error path.
        if let Some(report) = sort_report {
            diagnostics.sort_by_length = Some(report);
        }
        Ok(results)
    }

    /// Ports `Router._end_contexts`: finishes each request of a batch the way `predict` finishes
    /// one. `error` is the failure of the group, if there was one: every context then fails with it
    /// and gets `on_error` before `on_predict_end`. Contexts end in reverse of the order they
    /// started, because all of them started before any ends. Every context gets its events even
    /// when another's hook fails; the first such failure comes back afterwards, and with `error` set
    /// a hook failure rides on it instead (the last one, as the one shared `__context__` slot of
    /// Python's error holds). `elapsed_ms` is set on all of them first.
    fn end_contexts(
        &self,
        active: &[HookRef],
        contexts: &mut [PredictContext],
        policy: &DispatchPolicy<'_>,
        error: Option<LayaError>,
    ) -> Result<()> {
        let now = std::time::Instant::now();
        let error_text = error.as_ref().map(ToString::to_string);
        for ctx in contexts.iter_mut() {
            ctx.elapsed_ms = Some(now.duration_since(ctx.started_at).as_secs_f64() * 1000.0);
            if error_text.is_some() {
                ctx.error = error_text.clone();
            }
        }
        let mut failure = error;
        let mut first_error: Option<LayaError> = None;
        for ctx in contexts.iter_mut().rev() {
            let events: &[HookEvent] = if ctx.error.is_some() {
                &[HookEvent::Error, HookEvent::PredictEnd]
            } else {
                &[HookEvent::PredictEnd]
            };
            for &event in events {
                if let Err(hook_error) = dispatch(active, event, ctx, policy) {
                    match failure.take() {
                        Some(error) => failure = Some(error.with_hook_error(hook_error)),
                        None if first_error.is_none() => first_error = Some(hook_error),
                        None => {}
                    }
                }
            }
        }
        match failure.or(first_error) {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    /// Route once, on the original state, then scan the whole state on the chosen checkpoint with
    /// [`LayaEngine::predict_long`]. The result's [`LayaResult::routing`] records the decision.
    ///
    /// Returns [`LayaError::NotSupported`] when the chosen predictor (for example one registered
    /// with [`Self::attach`]) has no scan capability, rather than truncating the state.
    ///
    /// The scan is handed `lang`, else the language the routing detection found; `options.lang` is
    /// not read here.
    pub fn predict_long(
        &self,
        state: impl Into<Value>,
        questions: &QuestionSet,
        options: &LongOptions,
        model: Option<&str>,
        task: Option<&str>,
        lang: Option<&str>,
    ) -> Result<LayaResult> {
        self.predict_long_with_lang_guess(state, questions, options, model, task, lang, None)
    }

    /// [`Self::predict_long`] with a per-call `lang_guess` hint; see
    /// [`Self::route_with_lang_guess`].
    #[allow(clippy::too_many_arguments)]
    pub fn predict_long_with_lang_guess(
        &self,
        state: impl Into<Value>,
        questions: &QuestionSet,
        options: &LongOptions,
        model: Option<&str>,
        task: Option<&str>,
        lang: Option<&str>,
        lang_guess: Option<&LangGuess>,
    ) -> Result<LayaResult> {
        let state = state.into();
        // Python's `Router.predict` refuses `None` before it routes or loads anything
        // (router.py:1616; `predict_long` reaches the same check through it).
        refuse_null_router_state(&state)?;
        self.predict_run(
            state,
            questions,
            model,
            task,
            lang,
            lang_guess,
            &PredictOptions::default().hooks(options.hooks.clone()),
            Some(options),
        )
    }

    /// Ports `Router.predict` (which `predict_long` calls with the scan to run in place of
    /// `system_one`): route, load, `on_predict_start`, inference, then the gate, `on_error` on a
    /// failure and `on_predict_end` always. `options.hooks` are the per-call hooks; `scan` is
    /// `predict_long`'s command, run only when no hook answered.
    ///
    /// Everything from the routing on is inside the try, as in Python: a failing route or load
    /// fires `on_error` and `on_predict_end`. The inference runs with the process-wide defaults
    /// suppressed, since this call already ran them.
    #[allow(clippy::too_many_arguments)]
    fn predict_run(
        &self,
        state: Value,
        questions: &QuestionSet,
        model: Option<&str>,
        task: Option<&str>,
        lang: Option<&str>,
        lang_guess: Option<&LangGuess>,
        options: &PredictOptions,
        scan: Option<&LongOptions>,
    ) -> Result<LayaResult> {
        let min_confidence = options.min_confidence.as_ref();
        if let Some(min_confidence) = min_confidence {
            min_confidence.validate()?;
        }
        let policy = self.hooks.policy(&options.hooks, "LayaRouter::predict")?;
        let active = compose_hooks(&self.hooks.registry.hooks(), &options.hooks);
        let mut ctx = PredictContext::new(vec![state.clone()], questions.clone());
        ctx.max_len = options.max_len;
        ctx.head_max_len = options.head_max_len;

        let outcome: Result<()> = (|| {
            // Per-call hooks apply to the whole call, including on_route inside route().
            let decision = self.route_with_hooks(
                &state,
                Some(questions),
                model,
                task,
                lang,
                lang_guess,
                &options.hooks,
            )?;
            ctx.decision = Some(decision.clone());
            ctx.model = Some(decision.name.clone());
            let engine = self.load(&decision.name)?;

            // elapsed_ms starts here, after route and load and just before the start hooks.
            ctx.started_at = std::time::Instant::now();
            dispatch(&active, HookEvent::PredictStart, &mut ctx, &policy)?;
            match ctx.results.take() {
                None => {
                    let result = {
                        let _skip = SkipDefaults::enter();
                        let first = ctx.states.first().cloned().ok_or_else(index_error)?;
                        match scan {
                            // After the start chain, not inside it: the scan is the engine's own
                            // pass, so it is not bounded by `hooks_timeout` and holds no hooks
                            // lock. It reads the language from `ctx.decision` as the hooks left it.
                            Some(scan) => {
                                let scanner = engine.as_long_predictor().ok_or_else(|| {
                                    LayaError::NotSupported(format!(
                                        "the predictor for '{}' has no predict_long, so a state \
                                         longer than its window cannot be scanned",
                                        decision.name
                                    ))
                                })?;
                                let scan = LongOptions {
                                    lang: lang
                                        .map(str::to_string)
                                        .or_else(|| detected_lang(ctx.decision.as_ref())),
                                    hooks: CallHooks::new(),
                                    ..scan.clone()
                                };
                                let result = scanner.predict_long(first, &ctx.questions, &scan)?;
                                keep_routing(result, &decision)
                            }
                            // Python passes `lang` always, and the token budgets only when set
                            // (a start hook may have set them); the gate is the router's own.
                            None => {
                                let forwarded = PredictOptions {
                                    min_confidence: None,
                                    lang: effective_lang(lang, &decision),
                                    max_len: ctx.max_len,
                                    head_max_len: ctx.head_max_len,
                                    ..PredictOptions::default()
                                };
                                engine
                                    .predict_with_options(first, &ctx.questions, &forwarded)?
                                    .with_routing(decision)
                            }
                        }
                    };
                    ctx.results = Some(vec![result]);
                }
                Some(cached) => {
                    // A cache hit short-circuits inference, but `predict` still promises a
                    // `routing` key: add it without overwriting one the cached result has.
                    ctx.results = Some(
                        cached
                            .into_iter()
                            .map(|result| keep_routing(result, &decision))
                            .collect(),
                    );
                }
            }
            Ok(())
        })();

        let mut failure = None;
        if let Err(error) = outcome {
            ctx.error = Some(error.to_string());
            failure = Some(
                match dispatch(&active, HookEvent::Error, &mut ctx, &policy) {
                    Ok(()) => error,
                    Err(hook_error) => error.with_hook_error(hook_error),
                },
            );
        }

        ctx.elapsed_ms = Some(ctx.started_at.elapsed().as_secs_f64() * 1000.0);
        if let Some(results) = ctx.results.as_mut() {
            ctx.usage = Some(aggregate_usage(results));
            apply_confidence_gate(results, min_confidence);
        }
        if let Err(hook_error) = dispatch(&active, HookEvent::PredictEnd, &mut ctx, &policy) {
            match failure {
                Some(error) => failure = Some(error.with_hook_error(hook_error)),
                None => return Err(hook_error),
            }
        }
        match failure {
            Some(error) => Err(error),
            None => ctx
                .results
                .and_then(|results| results.into_iter().next())
                .ok_or_else(index_error),
        }
    }
}

impl LayaPredictor for LayaRouter {
    /// [`LayaRouter::predict`] with every override left at its default (no explicit model, task
    /// or lang) — the entry point `laya_shortlist`'s generic `&dyn LayaPredictor` path uses.
    fn predict(&self, state: Value, questions: &QuestionSet) -> Result<LayaResult> {
        LayaRouter::predict(self, state, questions, None, None, None)
    }

    /// [`LayaRouter::predict_with_options`] with `options.lang` as the explicit language.
    fn predict_with_options(
        &self,
        state: Value,
        questions: &QuestionSet,
        options: &PredictOptions,
    ) -> Result<LayaResult> {
        LayaRouter::predict_with_options(
            self,
            state,
            questions,
            None,
            None,
            options.lang.as_deref(),
            None,
            options,
        )
    }

    fn as_long_predictor(&self) -> Option<&dyn LayaLongPredictor> {
        Some(self)
    }

    fn as_batch_predictor(&self) -> Option<&dyn LayaBatchPredictor> {
        Some(self)
    }
}

impl LayaBatchPredictor for LayaRouter {
    /// [`LayaRouter::predict_batch`] with every override left at its default: each state is
    /// routed on its own, as [`LayaRouter::predict`] routes one.
    fn predict_batch(
        &self,
        states: &[Value],
        questions: &QuestionSet,
        options: &BatchOptions,
    ) -> Result<Vec<LayaResult>> {
        let questions = Arc::new(questions.clone());
        let requests: Vec<BatchRequest> = states
            .iter()
            .map(|state| {
                let mut request = BatchRequest::new(state.clone(), Arc::clone(&questions));
                request.lang = options.lang.clone();
                request.max_len = options.max_len;
                request.head_max_len = options.head_max_len;
                request
            })
            .collect();
        // The language and budgets became each request's own above.
        let options = BatchOptions {
            lang: None,
            max_len: None,
            head_max_len: None,
            ..options.clone()
        };
        LayaRouter::predict_batch(self, &requests, &options)
    }
}

impl LayaLongPredictor for LayaRouter {
    /// [`LayaRouter::predict_long`] with every override left at its default.
    fn predict_long(
        &self,
        state: Value,
        questions: &QuestionSet,
        options: &LongOptions,
    ) -> Result<LayaResult> {
        LayaRouter::predict_long(
            self,
            state,
            questions,
            options,
            None,
            None,
            options.lang.as_deref(),
        )
    }
}

/// The language a call hands the predictor: the explicit `lang`, else the language the routing
/// detection found (`router.py`'s `effective_lang`). An empty detected language counts as none.
fn effective_lang(lang: Option<&str>, decision: &RouteDecision) -> Option<String> {
    lang.map(str::to_string)
        .or_else(|| detected_lang(Some(decision)))
}

/// The language `decision`'s detection found, if any and not empty.
fn detected_lang(decision: Option<&RouteDecision>) -> Option<String> {
    decision
        .and_then(|decision| decision.detection.as_ref())
        .and_then(|detection| detection.language.clone())
        .filter(|language| !language.is_empty())
}

/// Brings the two names of a decision a hook replaced back in step: see [`RouteDecision::model`].
fn normalise_replaced(before: &RouteDecision, mut after: RouteDecision) -> RouteDecision {
    if after.name != before.name {
        if let Some(own) = builtin(&after.name) {
            after.model = own;
        }
    } else if after.model != before.model {
        after.name = after.model.subdir().to_string();
    }
    after
}

/// A decision for the checkpoint `name`, canonical.
fn decision(
    name: &str,
    reason: String,
    detection: Option<LanguageAnalysis>,
    workflow: Option<String>,
) -> RouteDecision {
    RouteDecision {
        model: builtin(name).unwrap_or(LayaCheckpoint::TypedDecisions),
        name: name.to_string(),
        reason,
        detection,
        workflow,
    }
}

/// Python's `result.setdefault("routing", dict(decision))`: the decision, unless the result
/// already carries one.
fn keep_routing(result: LayaResult, decision: &RouteDecision) -> LayaResult {
    if result.routing().is_some() {
        result
    } else {
        result.with_routing(decision.clone())
    }
}

/// What `results[0]` is in Python when an end hook leaves a call with no result: an `IndexError`
/// with this text, which is the one a caller sees.
fn index_error() -> LayaError {
    LayaError::Onnx("list index out of range".to_string())
}

/// An `on_route` hook that left `ctx.decision` unset. Python goes on with `None` and fails on the
/// next subscript; a decision is not optional here, so the call fails where the hook left it.
fn no_decision() -> LayaError {
    LayaError::HookFailed(crate::hooks::HookError::new(
        "on_route left ctx.decision unset; a hook may replace the decision but not remove it",
    ))
}

/// Python's `TypeError` for a `None` state in `Router.predict` (router.py:1616), which also
/// names the keyword inputs the router accepts. The engine's own text (onnx_agent.py:475) does not.
fn refuse_null_router_state(state: &Value) -> Result<()> {
    if state.is_null() {
        return Err(LayaError::InvalidState(
            "state must not be None; pass a string, dict, or list (or image=, audio=, video=)"
                .to_string(),
        ));
    }
    Ok(())
}

/// Python `repr()` for a string: single-quoted unless the string itself contains a `'` and no
/// `"`, in which case double quotes are used instead; backslash, the chosen quote character, and
/// the control characters are escaped, as is every character Python does not consider printable
/// (`\xNN`, `\uNNNN`, `\UNNNNNNNN`). The routing reasons embed caller text in this form (the
/// `lang` code and the mixed-language line), so the quoting has to agree with Python's.
pub(crate) fn python_repr_str(s: &str) -> String {
    let quote = if s.contains('\'') && !s.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::with_capacity(s.len() + 2);
    out.push(quote);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if !python_is_printable(c) => {
                let cp = c as u32;
                if cp < 0x100 {
                    out.push_str(&format!("\\x{cp:02x}"));
                } else if cp < 0x10000 {
                    out.push_str(&format!("\\u{cp:04x}"));
                } else {
                    out.push_str(&format!("\\U{cp:08x}"));
                }
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

/// `str.isprintable()` for one character: everything except the "Other" and "Separator"
/// categories (control, format, surrogate, private use, unassigned, line/paragraph/space
/// separators), with the ASCII space as the one printable separator.
fn python_is_printable(c: char) -> bool {
    use unicode_general_category::{GeneralCategory as G, get_general_category};
    c == ' '
        || !matches!(
            get_general_category(c),
            G::Control
                | G::Format
                | G::Surrogate
                | G::PrivateUse
                | G::Unassigned
                | G::LineSeparator
                | G::ParagraphSeparator
                | G::SpaceSeparator
        )
}

#[cfg(test)]
#[path = "laya_router_inflight_tests.rs"]
mod inflight_tests;
