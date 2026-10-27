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
//! Building an engine (unlike inference) *does* happen under the lock, exactly as Python's
//! `load()` holds `self._lock` for the whole `Agent(...)` construction: this is what makes
//! concurrent `Load` of the same checkpoint build the engine exactly once (every later caller
//! blocks on the lock, then sees the checkpoint already resident).

use crate::answers::LayaResult;
use crate::batch_prediction::BatchOptions;
use crate::confidence::apply_confidence_gate;
use crate::error::{LayaError, Result};
use crate::hooks::{
    CallHooks, DispatchPolicy, EngineHooks, HookEvent, HookRef, HookSettings, PredictContext,
    SkipDefaults, aggregate_usage, compose_hooks, dispatch,
};
use crate::language_detection::{LanguageAnalysis, LanguageDetection, prefix_chars, py_strip};
use crate::laya_engine::{LayaEngine, refuse_null_states};
use crate::laya_options::{LayaCheckpoint, LayaOptions};
use crate::long_prediction::LongOptions;
use crate::predict_options::PredictOptions;
use crate::python_json_reader::PyJson;
use crate::questions::QuestionSet;
use crate::revisions::digest_map_from_entries;
use indexmap::IndexMap;
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};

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
    /// The chosen checkpoint.
    pub model: LayaCheckpoint,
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
            python_repr_str(self.model.subdir()),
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
            per_model.insert(
                LayaRouter::normalise_name(name)?,
                digest_map_from_entries(entries),
            );
        }
    }
    for model in models {
        per_model.entry(*model).or_default();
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

/// Builds the [`LayaPredictor`] for one checkpoint. The production path
/// ([`LayaRouter::new`]) always builds a real [`LayaEngine`]; tests substitute a factory that
/// returns a fake predictor with no ONNX weights via [`LayaRouter::with_factory`].
type Factory =
    Box<dyn Fn(LayaCheckpoint, &LayaOptions) -> Result<Arc<dyn LayaPredictor>> + Send + Sync>;

struct RouterState {
    loaded: HashMap<LayaCheckpoint, Arc<dyn LayaPredictor>>,
    /// Least-recently-used first.
    order: Vec<LayaCheckpoint>,
    max_loaded: usize,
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
    default: LayaCheckpoint,
    auto_task_detection: bool,
    lang_guess: Option<LangGuess>,
    factory: Factory,
    /// Per-checkpoint pins, keyed by checkpoint (Python's `Router.revisions`).
    revisions: HashMap<LayaCheckpoint, Option<String>>,
    /// Per-checkpoint digest entries (Python's `Router.sha256_digests`): a key present with `None`
    /// is an entry that names no files.
    sha256_digests: HashMap<LayaCheckpoint, Option<IndexMap<String, String>>>,
    state: Mutex<RouterState>,
    /// The hooks installed on the router and its hook policy.
    hooks: EngineHooks,
}

impl LayaRouter {
    /// Build a router whose checkpoints are real [`LayaEngine`]s, built with
    /// [`LayaEngine::create`] on first use.
    pub fn new(options: LayaRouterOptions) -> Result<Self> {
        Self::with_factory(options, |checkpoint, opts| {
            let mut opts = opts.clone();
            opts.checkpoint = checkpoint;
            let engine = LayaEngine::create(opts)?;
            Ok(Arc::new(engine) as Arc<dyn LayaPredictor>)
        })
    }

    /// A test-only engine-factory seam: builds a router whose checkpoints come from `factory`
    /// instead of a real [`LayaEngine`], so LRU/attach/preload/unload tests can run with fake
    /// predictors and no ~1.3-1.7 GB weights. `factory` receives the checkpoint being loaded and
    /// the (already checkpoint-substituted) engine options template.
    ///
    /// `#[doc(hidden)]` rather than crate-private: Rust has no visibility scoped to "this crate's
    /// own integration tests", and the integration test suite is a separate crate that links
    /// against this one, so the seam must be `pub` to reach it.
    #[doc(hidden)]
    pub fn with_factory(
        options: LayaRouterOptions,
        factory: impl Fn(LayaCheckpoint, &LayaOptions) -> Result<Arc<dyn LayaPredictor>>
        + Send
        + Sync
        + 'static,
    ) -> Result<Self> {
        // Python's `Router.__init__` order (router.py:795-831), so the first error is the same
        // when several arguments are wrong: hooks and their timeout, revisions, then digests.
        let hooks = EngineHooks::new(options.hooks)?;
        let mut revisions = HashMap::new();
        for (name, revision) in options.revisions {
            revisions.insert(Self::normalise_name(&name)?, revision);
        }
        // Seeded from a model-keyed `LAYA_SHA256_DIGESTS`, then overridden checkpoint by
        // checkpoint by the argument, keyed and normalised the same way.
        let mut sha256_digests: HashMap<_, _> = digests_from_env(&[
            LayaCheckpoint::English,
            LayaCheckpoint::Multilingual,
            LayaCheckpoint::TypedDecisions,
        ])?
        .into_iter()
        .map(|(key, map)| (key, Some(map)))
        .collect();
        for (name, digests) in options.sha256_digests {
            sha256_digests.insert(Self::normalise_name(&name)?, digests);
        }
        let router = Self {
            revisions,
            sha256_digests,
            engine_options: options.engine_options,
            default: options.default,
            auto_task_detection: options.auto_task_detection,
            lang_guess: None,
            hooks,
            factory: Box::new(factory),
            state: Mutex::new(RouterState {
                loaded: HashMap::new(),
                order: Vec::new(),
                max_loaded: options.max_loaded.max(1),
            }),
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

    /// Normalise a model name (case-insensitive, whitespace-trimmed, with aliases resolved) to a
    /// [`LayaCheckpoint`]. Ports `normalise_name`.
    pub fn normalise_name(name: &str) -> Result<LayaCheckpoint> {
        let key = name.trim().to_lowercase();
        let key = Self::alias(&key).unwrap_or(key.as_str());
        match key {
            "english" => Ok(LayaCheckpoint::English),
            "multilingual" => Ok(LayaCheckpoint::Multilingual),
            "typed-decisions" => Ok(LayaCheckpoint::TypedDecisions),
            _ => Err(LayaError::InvalidConfig(format!(
                "unknown model {}; choose one of ['english', 'multilingual', 'typed-decisions'] \
                 (or an alias: ['decisions', 'default', 'en', 'laya', 'laya-multilingual', \
                 'laya-typed-decisions', 'ml', 'multi', 'typed', 'typed_decisions'])",
                python_repr_str(name)
            ))),
        }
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

    // ------------------------------------------------------------------ loading

    /// Return the predictor for `name`, downloading and building it on first use. Concurrent
    /// callers requesting the same checkpoint share a single build (see the module docs).
    pub fn load(&self, name: &str) -> Result<Arc<dyn LayaPredictor>> {
        let key = Self::normalise_name(name)?;
        self.load_checkpoint(key)
    }

    /// Ports `Router.load`: a resident checkpoint is touched and returned; a built one fires
    /// `on_evict` for each checkpoint it pushed out, then `on_load`, once the router's lock is
    /// released (so a hook can call the router) and to the defaults and installed hooks only.
    fn load_checkpoint(&self, key: LayaCheckpoint) -> Result<Arc<dyn LayaPredictor>> {
        let (engine, evicted) = {
            let mut state = self.state.lock().expect("router state mutex poisoned");
            if let Some(engine) = state.loaded.get(&key) {
                let engine = Arc::clone(engine);
                Self::touch(&mut state, key);
                return Ok(engine);
            }
            // The lock is held across the build itself (see the module docs): a second caller
            // asking for the same checkpoint blocks here rather than racing a duplicate build.
            let engine = (self.factory)(key, &self.options_for(key))?;
            state.loaded.insert(key, Arc::clone(&engine));
            state.order.push(key);
            let evicted = Self::evict(&mut state);
            (engine, evicted)
        };
        self.dispatch_lifecycle(HookEvent::Evict, &evicted, "LayaRouter::load")?;
        self.dispatch_lifecycle(HookEvent::Load, &[key], "LayaRouter::load")?;
        Ok(engine)
    }

    /// Ports `Router._dispatch_lifecycle`: one context per name (no states or questions, `model`
    /// the checkpoint), seen by the process-wide defaults and the installed hooks only, under the
    /// router's own `hooks_raise`, lock and `hooks_timeout`.
    fn dispatch_lifecycle(
        &self,
        event: HookEvent,
        names: &[LayaCheckpoint],
        site: &'static str,
    ) -> Result<()> {
        if names.is_empty() {
            return Ok(());
        }
        let policy = self.hooks.policy(&CallHooks::new(), site)?;
        let active = compose_hooks(&self.hooks.registry.hooks(), &CallHooks::new());
        for name in names {
            let mut ctx = PredictContext::new(Vec::new(), QuestionSet::new());
            ctx.model = Some(name.subdir().to_string());
            dispatch(&active, event, &mut ctx, &policy)?;
        }
        Ok(())
    }

    /// The options one checkpoint is built with: the shared template, with this checkpoint's pin
    /// and merged digests. A blank or missing entry in `revisions` is "no pin of its own", so the
    /// checkpoint inherits the template's `revision`, and with neither `LAYA_REVISION` applies in
    /// the loader. The digest entry is read here, per load, as Python reads it.
    fn options_for(&self, key: LayaCheckpoint) -> LayaOptions {
        let mut opts = self.engine_options.clone();
        let own = self.revisions.get(&key).and_then(|r| r.as_deref());
        opts.revision = revision_pin(own)
            .or_else(|| revision_pin(self.engine_options.revision.as_deref()))
            .map(str::to_string);
        // Python's `_digest_entry`: no entry at all stays `None` (the loader's own env fallback
        // applies); an entry that is `None` counts as one that names no files.
        let empty = IndexMap::new();
        let entry = self
            .sha256_digests
            .get(&key)
            .map(|e| e.as_ref().unwrap_or(&empty));
        opts.expected_sha256 =
            merge_expected_digests(self.engine_options.expected_sha256.as_ref(), entry);
        opts
    }

    fn touch(state: &mut RouterState, key: LayaCheckpoint) {
        state.order.retain(|&k| k != key);
        state.order.push(key);
    }

    /// Drops least-recently-used checkpoints until `max_loaded` holds; returns the ones dropped,
    /// in the order they went.
    fn evict(state: &mut RouterState) -> Vec<LayaCheckpoint> {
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
    pub fn attach(
        &self,
        name: &str,
        predictor: Arc<dyn LayaPredictor>,
    ) -> Result<Arc<dyn LayaPredictor>> {
        let key = Self::normalise_name(name)?;
        let mut state = self.state.lock().expect("router state mutex poisoned");
        state.loaded.insert(key, Arc::clone(&predictor));
        Self::touch(&mut state, key);
        state.max_loaded = state.max_loaded.max(state.loaded.len());
        Ok(predictor)
    }

    /// Download and build checkpoints up front so no request ever pays a model load. `names`
    /// defaults to every checkpoint (`english`, `multilingual`, `typed-decisions`, in that
    /// order). `max_loaded` is raised first, before any of the loads run, so the loop's own
    /// incremental loads never trigger a premature eviction of what preload is about to build.
    ///
    /// Unlike Python (whose single re-entrant lock covers the whole preload call), each
    /// checkpoint's load here takes and releases the router's lock separately — `std::sync::
    /// Mutex` is not re-entrant, so holding it across a loop of `self.load_checkpoint` calls
    /// (which each need the lock themselves) would deadlock. This does not change the
    /// observable end state: `load_checkpoint` already treats an already-resident checkpoint as
    /// a touch rather than a rebuild, so a preload racing another thread's load/attach still
    /// converges to the same result, just interleaved more finely than Python's.
    pub fn preload(&self, names: Option<&[&str]>) -> Result<()> {
        let keys: Vec<LayaCheckpoint> = match names {
            Some(names) => names
                .iter()
                .map(|n| Self::normalise_name(n))
                .collect::<Result<_>>()?,
            None => vec![
                LayaCheckpoint::English,
                LayaCheckpoint::Multilingual,
                LayaCheckpoint::TypedDecisions,
            ],
        };
        {
            let mut state = self.state.lock().expect("router state mutex poisoned");
            state.max_loaded = state.max_loaded.max(keys.len()).max(state.loaded.len());
        }
        for key in keys {
            self.load_checkpoint(key)?;
        }
        Ok(())
    }

    /// Free one checkpoint, or every checkpoint when `name` is `None`. Each checkpoint that was
    /// resident fires `on_evict`, least recently used first, after the router's lock is released.
    pub fn unload(&self, name: Option<&str>) -> Result<()> {
        let freed = {
            let mut state = self.state.lock().expect("router state mutex poisoned");
            match name {
                None => {
                    let freed = state.order.clone();
                    state.loaded.clear();
                    state.order.clear();
                    freed
                }
                Some(name) => {
                    let key = Self::normalise_name(name)?;
                    let was_loaded = state.loaded.remove(&key).is_some();
                    state.order.retain(|&k| k != key);
                    if was_loaded { vec![key] } else { Vec::new() }
                }
            }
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

    /// Currently-resident checkpoints, least-recently-used first.
    pub fn loaded(&self) -> Vec<LayaCheckpoint> {
        self.state
            .lock()
            .expect("router state mutex poisoned")
            .order
            .clone()
    }

    /// The Hub revision each resident checkpoint was loaded for, least-recently-used first: the
    /// pin it was downloaded with, `None` for a local directory or an unpinned load. Ports
    /// `loaded_revisions`; Python's snapshot-directory fallback (`snapshot_revision`) has no
    /// equivalent here.
    pub fn loaded_revisions(&self) -> Vec<(LayaCheckpoint, Option<String>)> {
        let state = self.state.lock().expect("router state mutex poisoned");
        state
            .order
            .iter()
            .map(|key| (*key, state.loaded[key].revision()))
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
        ctx.decision = Some(decision);
        dispatch(&active, HookEvent::Route, &mut ctx, &policy)?;
        ctx.decision.ok_or_else(no_decision)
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
            let key = Self::normalise_name(model)?;
            return Ok(RouteDecision {
                model: key,
                reason: format!("explicit model={}", python_repr_str(model)),
                detection: None,
                workflow: None,
            });
        }

        if let Some(task) = task {
            let normalized = task.to_lowercase().replace('-', "_");
            let target = if normalized == "typed_decisions" {
                "typed-decisions"
            } else {
                task
            };
            let key = Self::normalise_name(target)?;
            return Ok(RouteDecision {
                model: key,
                reason: format!("explicit task={}", python_repr_str(task)),
                detection: None,
                workflow: None,
            });
        }

        let workflow = questions.and_then(Self::match_typed_decisions_workflow);
        if let Some(wf) = &workflow
            && self.auto_task_detection
        {
            return Ok(RouteDecision {
                model: LayaCheckpoint::TypedDecisions,
                reason: format!(
                    "question ids match the {} typed-decisions workflow",
                    python_repr_str(wf)
                ),
                detection: None,
                workflow: Some(wf.clone()),
            });
        }

        if let Some(lang) = lang {
            // An explicit `lang` is decisive only when the code names a language. Blank or
            // whitespace, and `C`/`POSIX`/`und`/`zxx`/`mul`, resolve to no usable hint, so they
            // fall through to `lang_guess`/detection exactly as an abstaining hint does.
            if let Some(english) = english_from_code(lang) {
                return Ok(RouteDecision {
                    model: if english {
                        LayaCheckpoint::English
                    } else {
                        LayaCheckpoint::Multilingual
                    },
                    reason: format!("explicit lang={}", python_repr_str(lang)),
                    detection: None,
                    workflow,
                });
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
                return Ok(RouteDecision {
                    model: if english {
                        LayaCheckpoint::English
                    } else {
                        LayaCheckpoint::Multilingual
                    },
                    reason: format!(
                        "{source}: the caller identified this as {} text",
                        if english { "English" } else { "non-English" }
                    ),
                    detection: None,
                    workflow,
                });
            }
        }

        let det = LanguageDetection::analyse_with(state, explain);
        let (key, reason) = if det.script == "unknown" {
            (
                self.default,
                format!(
                    "no letters detected in state; using default ({})",
                    self.default.subdir()
                ),
            )
        } else if det.script != "latin" {
            (
                LayaCheckpoint::Multilingual,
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
                    LayaCheckpoint::Multilingual,
                    format!(
                        "Latin script, mostly English, but a line or field reads as {} ({}); \
                         the English checkpoint cannot read it",
                        python_repr_str(lang),
                        python_repr_str(prefix_chars(mixed, 60))
                    ),
                )
            } else if let Some(lang) = &det.language {
                (
                    LayaCheckpoint::Multilingual,
                    format!(
                        "Latin script but language looks like {}, not English",
                        python_repr_str(lang)
                    ),
                )
            } else {
                (
                    LayaCheckpoint::Multilingual,
                    format!(
                        "Latin script, language not identified but {:.0}% non-English letters; \
                         not safe for the English checkpoint",
                        100.0 * det.diacritic_rate
                    ),
                )
            }
        } else if det.language_undecided {
            (
                self.default,
                format!(
                    "Latin script, language not identified and no non-English letters; \
                     using default ({})",
                    self.default.subdir()
                ),
            )
        } else {
            (LayaCheckpoint::English, "English Latin text".to_string())
        };

        Ok(RouteDecision {
            model: key,
            reason,
            detection: Some(det),
            workflow,
        })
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
        // Python's `Router.predict` refuses `None` before it routes or loads anything.
        refuse_null_states(std::slice::from_ref(&state))?;
        self.predict_run(
            state, questions, model, task, lang, lang_guess, options, None,
        )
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
            ctx.decision = Some(decision);
            dispatch(&active, HookEvent::Route, &mut ctx, &policy)?;
            decisions.push(ctx.decision.ok_or_else(no_decision)?);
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
        let mut groups: Vec<(LayaCheckpoint, Vec<usize>)> = Vec::new();
        for (index, decision) in decisions.iter().enumerate() {
            match groups
                .iter_mut()
                .find(|(model, _)| *model == decision.model)
            {
                Some((_, indices)) => indices.push(index),
                None => groups.push((decision.model, vec![index])),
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
            let predictor = self.load_checkpoint(model)?;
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
                    ctx.model = Some(model.subdir().to_string());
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
                            model.subdir()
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
        // Python's `Router.predict` refuses `None` before it routes or loads anything.
        refuse_null_states(std::slice::from_ref(&state))?;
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
            ctx.model = Some(decision.model.subdir().to_string());
            let engine = self.load_checkpoint(decision.model)?;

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
                                        decision.model.subdir()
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
