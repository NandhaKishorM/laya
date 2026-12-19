//! Checkpoint selection and engine configuration. Ports the options `laya.load` / `laya.Agent`
//! accept in `laya/agent.py`.

use indexmap::IndexMap;
use std::path::PathBuf;
use std::sync::Arc;

/// Selects which Laya checkpoint to load. Each maps to a different encoder and context length.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum LayaCheckpoint {
    /// mmBERT-base (322M), 1024-token context, 100+ languages. The safest default for
    /// mixed-language traffic; covers English too, so there is no router to configure.
    #[default]
    Multilingual,
    /// ModernBERT-large (421M), 512-token context, English-optimised. Higher accuracy on
    /// English-only workloads; accuracy collapses on non-Latin scripts.
    English,
    /// ModernBERT-large (421M), 1024-token context, fine-tuned on four typed-decisions
    /// workflows. Use only for the specific workflows it was trained on.
    TypedDecisions,
}

impl LayaCheckpoint {
    /// The local artifact subdirectory name. Used inside the cache root and inside an `onnx/`
    /// tree (e.g. `onnx/multilingual/`).
    pub fn subdir(self) -> &'static str {
        match self {
            LayaCheckpoint::Multilingual => "multilingual",
            LayaCheckpoint::English => "english",
            LayaCheckpoint::TypedDecisions => "typed-decisions",
        }
    }

    /// The subfolder path used in HuggingFace download URLs. For English the checkpoint lives at
    /// the bundle root (empty string), which differs from the local directory name `"english"`.
    pub fn hf_download_subfolder(self) -> &'static str {
        match self {
            LayaCheckpoint::Multilingual => "multilingual",
            LayaCheckpoint::English => "",
            LayaCheckpoint::TypedDecisions => "typed-decisions",
        }
    }
}

/// ONNX execution provider. `Cpu` is always available; the GPU providers need the matching cargo
/// feature, and requesting one without it returns a clear error.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LayaExecutionProvider {
    /// CPU execution (default).
    #[default]
    Cpu,
    /// NVIDIA CUDA. Requires the crate's `cuda` feature.
    Cuda,
    /// Windows DirectML. Requires the crate's `directml` feature.
    DirectMl,
}

/// Progress report for a single file being downloaded from HuggingFace Hub.
#[derive(Debug, Clone)]
pub struct ArtifactDownloadProgress {
    /// The file name being fetched, e.g. `model.onnx.data`.
    pub file_name: String,
    /// Bytes written to disk so far.
    pub bytes_received: u64,
    /// Total file size in bytes, or `None` when the server omits `Content-Length`.
    pub total_bytes: Option<u64>,
}

/// Controls how the Laya engine locates or downloads its ONNX artifact and how it configures
/// ONNX Runtime.
///
/// `Clone`: `laya_router.rs` keeps one `LayaOptions` template shared across every checkpoint it
/// may load and clones it per load, overriding only `checkpoint`. Every field here is itself
/// cheaply cloneable (`Arc` for the progress callback, owned `String`/`PathBuf` elsewhere).
#[derive(Clone)]
pub struct LayaOptions {
    /// The directory that contains `model.onnx`. When set, skips all other resolution steps.
    pub model_directory: Option<PathBuf>,
    /// Which checkpoint to load. The subdirectory, HuggingFace subfolder, and cache path all
    /// derive from this value unless overridden by `hugging_face_subfolder` or `model_directory`.
    pub checkpoint: LayaCheckpoint,
    /// Which hardware back-end to use.
    pub execution_provider: LayaExecutionProvider,
    /// ONNX Runtime environment for this engine's sessions. An explicit handle takes priority.
    /// Laya keeps a clone of the first environment it uses as the process default. With
    /// `None` and no cached handle, it builds an environment using the already-loaded runtime
    /// library, or the usual runtime lookup. If another caller already built an environment,
    /// pass it here at least once. Otherwise ort rejects the attempt to build a second one.
    pub environment: Option<ort::environment::Environment>,
    /// Number of threads used within a single ONNX operator. `None` lets ONNX Runtime choose.
    pub intra_op_threads: Option<u32>,
    /// Number of threads used to run independent ONNX operators in parallel. `None` lets ONNX
    /// Runtime choose.
    pub inter_op_threads: Option<u32>,
    /// Whether the engine may fetch the artifact from HuggingFace Hub when it is not found
    /// locally. Downloading is always opt-in.
    pub allow_download: bool,
    /// HuggingFace repository that hosts the artifact.
    pub hugging_face_repo: String,
    /// Subfolder override for non-standard bundle layouts. `None` derives it from `checkpoint`;
    /// public so `LayaOptions { .., ..Default::default() }` compiles outside the crate.
    pub hugging_face_subfolder: Option<String>,
    /// HuggingFace access token used in the `Authorization: Bearer` header. When `None`, falls
    /// back to the `HF_TOKEN` environment variable. Set to `Some(String::new())` to suppress all
    /// auth (public repos only).
    pub hugging_face_token: Option<String>,
    /// Root directory under which the downloaded artifact is stored. `None` resolves to
    /// `%LOCALAPPDATA%\laya\onnx` on Windows and `~/.cache/laya/onnx` elsewhere.
    pub cache_directory: Option<PathBuf>,
    /// Optional sink for per-file download progress.
    pub download_progress: Option<Arc<dyn Fn(ArtifactDownloadProgress) + Send + Sync>>,
    /// Per-language temperature overrides, Python's `lang_temperatures=` constructor argument:
    /// language code to the temperatures that replace the checkpoint's for a call whose `lang`
    /// names it. Empty (the default) is Python's `None`. Resolved when the engine is built; see
    /// [`crate::lang_temperatures::resolve_lang_temperatures`] for the rules and the errors. A
    /// router passes it to every engine it builds.
    pub lang_temperatures: crate::lang_temperatures::LangTemperatureTable,
    /// Hooks installed at construction and the hook policy: Python's `hooks=`, `hooks_raise=`,
    /// `hooks_concurrent=` and `hooks_timeout=`. An invalid `hooks_timeout` is
    /// [`crate::LayaError::InvalidHooksTimeout`] when the engine is built. See [`crate::hooks`].
    pub hooks: crate::hooks::HookSettings,
    /// Path of a calibration file, Python's `calibration=` constructor argument: the JSON map
    /// `Agent.save_calibration` writes, read onto the engine after the checkpoint's own temperatures
    /// and the `lang_temperatures` table. Its `temperature` and `temperature_by_options` replace the
    /// checkpoint's (clamped, with a warning for what the clamp changed) and its `binning_map`, when it
    /// has one, recalibrates `answer_confidence` (see [`crate::calibration_file`]). `None`, like an
    /// empty path, loads nothing. Construction-time only: there is no per-call form. A router passes
    /// it to every engine it builds. A version 2 file loads as Python loads it, but the warning for a
    /// file fitted to another checkpoint is not ported (the engine has no `model_id_or_path`).
    pub calibration: Option<PathBuf>,
    /// Hub revision (commit SHA, branch or tag) to download, or the word `reviewed` for the pinned
    /// commit of [`Self::hugging_face_repo`]. Ports `revision=`: `None` or empty falls back to the
    /// `LAYA_REVISION` environment variable, a blank value suppresses it, and nothing at all keeps
    /// the Hub default. See [`crate::revisions::resolve_revision`]. A pinned download is cached
    /// under `<cache>/<revision>/<checkpoint>`; an unpinned one keeps `<cache>/<checkpoint>`.
    pub revision: Option<String>,
    /// SHA-256 digests (`{path relative to the artifact directory: hex digest}`) checked before
    /// the config, tokenizer or model is parsed. Ports `expected_sha256=`: `None` reads
    /// `LAYA_SHA256_DIGESTS`, an empty map masks that variable. The key `onnx` (or `onnx_path`)
    /// names the fused `model.onnx` and is refused on a split checkpoint. See
    /// [`crate::revisions::verify_digests`].
    pub expected_sha256: Option<IndexMap<String, String>>,
    /// The directory name this checkpoint's artifacts live under, in the cache root and under
    /// `LAYA_ONNX_ROOT`, in place of [`LayaCheckpoint::subdir`]. `None` keeps the checkpoint's own.
    /// A router sets it for a checkpoint it registered, or re-pointed, at a Hub repo, so two
    /// sources never share a cache folder. Setting it also skips the encoder-family check against
    /// [`Self::checkpoint`]: such an artifact is whatever its own `rl_agent_config.json` says.
    pub cache_subdirectory: Option<String>,
}

impl std::fmt::Debug for LayaOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LayaOptions")
            .field("model_directory", &self.model_directory)
            .field("checkpoint", &self.checkpoint)
            .field("execution_provider", &self.execution_provider)
            .field("environment", &self.environment.is_some())
            .field("intra_op_threads", &self.intra_op_threads)
            .field("inter_op_threads", &self.inter_op_threads)
            .field("allow_download", &self.allow_download)
            .field("hugging_face_repo", &self.hugging_face_repo)
            .field("hugging_face_subfolder", &self.hugging_face_subfolder)
            .field(
                "hugging_face_token",
                &self.hugging_face_token.as_ref().map(|_| "<redacted>"),
            )
            .field("cache_directory", &self.cache_directory)
            .field("download_progress", &self.download_progress.is_some())
            .field("lang_temperatures", &self.lang_temperatures)
            .field("hooks", &self.hooks)
            .field("calibration", &self.calibration)
            .field("revision", &self.revision)
            .field("expected_sha256", &self.expected_sha256)
            .field("cache_subdirectory", &self.cache_subdirectory)
            .finish()
    }
}

impl Default for LayaOptions {
    fn default() -> Self {
        Self {
            model_directory: None,
            checkpoint: LayaCheckpoint::default(),
            execution_provider: LayaExecutionProvider::default(),
            environment: None,
            intra_op_threads: None,
            inter_op_threads: None,
            allow_download: false,
            hugging_face_repo: "convaiinnovations/laya".to_string(),
            hugging_face_subfolder: None,
            hugging_face_token: None,
            cache_directory: None,
            download_progress: None,
            lang_temperatures: Vec::new(),
            hooks: crate::hooks::HookSettings::default(),
            calibration: None,
            revision: None,
            expected_sha256: None,
            cache_subdirectory: None,
        }
    }
}

impl LayaOptions {
    /// The default options: multilingual checkpoint, CPU, no download.
    pub fn new() -> Self {
        Self::default()
    }

    /// Subfolder within the repository and local cache. Derived from `checkpoint` unless set
    /// explicitly with [`Self::set_hugging_face_subfolder`].
    ///
    /// Note that the HuggingFace bundle subfolder for the English checkpoint is the bundle root
    /// (empty string), not `"english"`. When this is left at its default, download URLs are
    /// computed correctly; if you override it for English you must use the empty string for the
    /// download path, while `"english"` remains the conventional local directory name.
    pub fn hugging_face_subfolder(&self) -> String {
        self.hugging_face_subfolder
            .clone()
            .unwrap_or_else(|| self.checkpoint.subdir().to_string())
    }

    /// Set [`Self::calibration`]: the calibration file the engine reads at construction.
    pub fn set_calibration(&mut self, path: impl Into<PathBuf>) {
        self.calibration = Some(path.into());
    }

    /// Override the HuggingFace subfolder. Prefer setting `checkpoint` instead unless loading a
    /// custom export that does not follow the standard bundle layout.
    pub fn set_hugging_face_subfolder(&mut self, value: impl Into<String>) {
        self.hugging_face_subfolder = Some(value.into());
    }

    /// The subfolder path to use in HuggingFace download URLs specifically. Differs from
    /// [`Self::hugging_face_subfolder`] only when the subfolder was never overridden and the
    /// checkpoint is English (see [`LayaCheckpoint::hf_download_subfolder`]).
    pub fn hugging_face_download_subfolder(&self) -> String {
        self.hugging_face_subfolder
            .clone()
            .unwrap_or_else(|| self.checkpoint.hf_download_subfolder().to_string())
    }
}
