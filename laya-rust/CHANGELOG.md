# Changelog

All notable changes to the `laya-onnx` crate are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/). Releases are tagged `laya-rust-v<version>`.

## [Unreleased]

### Added

- `Shield` (Python `laya.shield`, 0.7.0): the firewall against AI agent attacks, with `ShieldOptions`,
  `ShieldEvent` (`from_json` / `from_json_text` are `event_from_json`), `ShieldAnswer`, `SHIELD_ACTIONS`,
  `check`, `confirm`, `report` / `report_event` and `save`. Fixed rules and memory, no model. State and
  key files are Python's, in both directions, written and read a piece at a time. Recorded from Python
  in `tests/golden/routing/shield_probe.json` (`tools/shield_cases.py`). Not ported: the `laya-serve`
  endpoints. New dependency: `getrandom` 0.3, already in the tree.
- `OptionStabilityHook`, ported from Python's `laya/hooks.py`: a reliability signal from reordered
  and renamed copies of each choice question that ride in the same batch. New
  `OptionStabilityHook`, `OptionStabilityOptions`, `OptionLayout`, `ProbesSpec`, `VariantsSpec`,
  `Reliability`, `Variant`, `ChoiceAnswer::reliability` / `Answer::reliability`, `make_variants`,
  `decide_reliability`, `calibrate_reliability`, `PythonRandom` (CPython's `random.Random`) and
  `crc32`. Checked against `option_stability_probe.json`, recorded from Python's own hook, with no
  model. API note: `LayaError` gains `InvalidHookArgument`, so an exhaustive `match` on it outside
  the crate needs an arm for it.
- Registered checkpoints, ported from Python's `Router.register`, `unregister` and `registered`:
  `LayaRouter::{register, register_without_source, unregister, registered, resolve,
  canonical_name, models, revisions, sha256_digests, default_name, loaded_names,
  loaded_revisions_by_name}`, `CheckpointSource` (`repo`, `subfolder`, `directory`),
  `RegisteredCheckpoint`, and `LayaRouterOptions::{models, default_name, standalone_repos}`
  (`standalone_repos` selects Python's `STANDALONE_MODELS`). A registered name works in `model=`,
  `task=`, the default, `load`, `preload` and `unload`, never in automatic routing; `attach` of an
  unknown name registers it with no source. The router no longer holds its lock while an engine
  builds: an in-flight registry makes `unregister`, a replaced source and `unload` wait for the
  build, as Python's does. API notes (semver, pre-1.0): `RouteDecision` gains `name`, `LayaOptions`
  gains `cache_subdirectory`, and `LayaRouterOptions` gains the three fields above, so a struct
  literal of any of them without `..Default::default()` needs them; after an `on_route`
  hook the router reads the field the hook changed (`name` wins if both changed), so a hook that
  pins a built-in by assigning `model` alone still works and one that moves a decision to a
  registered checkpoint sets `RouteDecision::name`; `model` means nothing for a registered name. `LayaRouter::loaded()` and
  `loaded_revisions()` list built-ins only, because a registered name is not a `LayaCheckpoint`.
  `LayaRouter::attach` of an unknown name used to be an error and now registers it.
- Prediction hooks, ported from Python's `laya/hooks.py` for `LayaEngine::predict`,
  `predict_batch` and `predict_long` and for `LayaRouter`. New `Hook` trait (`on_predict_start`,
  `on_predict_end`, `on_error`, and the router's `on_route`, `on_load` and `on_evict`),
  `PredictContext` with `skip`, `HookError`, `HookEvent`, `HookRef`, `HookSettings` (`hooks`,
  `hooks_raise`, `hooks_concurrent`, `hooks_timeout`) as `LayaOptions::hooks` and
  `LayaRouterOptions::hooks`, `CallHooks` on `PredictOptions`, `BatchOptions` and `LongOptions`,
  `LayaEngine::{add_hook, remove_hook, hooks_installed, hooks, hooks_raise, hooks_concurrent,
  hooks_timeout}` and the same on `LayaRouter`, `LayaRouter::{route_with_hooks,
  route_batch_with_hooks}` (and `route_with_options_and_hooks` / `route_batch_with_options_and_hooks`,
  which also take `RouteOptions`), and the default-hooks functions `default_hooks`, `set_default_hooks`,
  `add_default_hook`, `clear_default_hooks`. The router fires `on_route` for `route`,
  `route_batch` and `predict*` (only when a hook handles it, and a hook may replace the
  decision), the prediction events for `predict`, `predict_long` and `predict_batch` (routing and
  loading are inside the call, and a batch ends its requests in reverse order), and `on_evict` and
  `on_load` for `load`, `preload` and `unload`. Python's `AsyncHook` is not ported, and neither
  are `register` and `unregister`. `decide` and `decide_batch` fire the hooks of the `predict` and
  `predict_batch` they make, as Python's do. API notes: `LayaError` gains `HookFailed`,
  `HookTimeout`, `InvalidHooksTimeout` and `HookErrorChained`, so an exhaustive `match` on it
  outside the crate needs arms for them (the enum is not `#[non_exhaustive]`), and
  `LayaOptions` and `LayaRouterOptions` gain `hooks`, so a struct literal of either without
  `..Default::default()` needs it (neither struct is `#[non_exhaustive]`). Everything else is additive.

## [0.1.0] - unreleased

First release: a port of the Laya Python SDK, checked against goldens and routing probes
regenerated from laya (Python) 0.4.14 for the supported paths (see the known gaps below).

### Added

- Language diagnostics, ported from Python's `analyse(state, explain=True)` and
  `route(..., explain=True)` / `route_batch(..., explain=True)`:
  `LanguageDetection::analyse_explained` fills the new `LanguageAnalysis::diagnostic`
  (`LanguageDiagnostic`: `stage`, `reason`, and for a segment or value a `DiagnosticSource` with the
  leaf index, `Option<Vec<PathKey>>` path and 1-based line). `PathKey` is `Key(String)` or
  `Index(i64)`, so a mapping key and a sequence index stay apart as in Python's path list. The
  router takes `RouteOptions { explain }` through the new `route_with_options`,
  `route_bytes_with_options` and `route_batch_with_options` (batch-wide, as Python); `route`,
  `route_with_lang_guess` and `route_batch` are unchanged. The diagnostic exists only when
  built-in detection ran. Without `explain` nothing changes: no path is collected and
  `LanguageAnalysis::diagnostic` is `None`. API note: `LanguageAnalysis` gained a public field; it
  is `#[non_exhaustive]`, so only code that listed its fields in a pattern needs `..`.
- The router's sort report, ported from Python's `Router.predict_batch(diagnostics=...)` (#1111):
  `LayaRouter::predict_batch_with_diagnostics` fills `BatchDiagnostics::sort_by_length`
  (`SortByLengthReport`: `groups`, `reordered`, `smallest`, `largest`) once every request is
  answered, and leaves the sink alone when `sort_by_length` is off, when there are no requests and
  on any error. `predict_batch` is unchanged and delegates to it.
- Cargo features `download-binaries` (on by default) and `load-dynamic`. `download-binaries` forwards `ort`'s `download-binaries`, `tls-native` and `copy-dylibs`, so a default build still fetches a prebuilt ONNX Runtime. `load-dynamic` forwards `ort`'s `load-dynamic`: `--no-default-features --features load-dynamic` skips that download and loads the shared library from `ORT_DYLIB_PATH` (offline builds, and Windows-GNU, which has no prebuilt binary). The existing `download` feature stays on by default.
- Structured decisions, ported from `laya/structured.py` (laya 0.5.12): `LayaEngine` and
  `LayaRouter` get `decide` (schema, returns the values), `decide_questions` (returns the raw
  answers), `decide_detailed` (exactly one of schema or questions, returns a `DecisionResult`) and
  the batch forms `decide_batch`, `decide_batch_questions`, `decide_batch_detailed`. A schema is a
  JSON `serde_json::Value`, planned into questions (`questions_from_json_schema`), and the answers
  are projected back (`answers_to_json`) into `DecisionResult` (`values` (the raw answers in
  questions mode), `confidence`, `probabilities`, `answers`, `usage`, `routing`,
  `answer_confidence`), with Python's checks in Python's order, the `min_confidence` gate, and
  `MAX_PROPERTIES`, `MAX_OPTIONS` and `MAX_SCORE_LEVELS`. Choice labels use the value's JSON
  spelling (`true`, `false`, `null`). The router's `decide_batch` copies `model`, `task`,
  `lang_guess`, `lang`, `max_len` and `head_max_len` onto every request. The pydantic helpers are
  Python-only. API note: `LayaError` has a new variant, `SchemaError` (Python's `SchemaError`, a
  `ValueError`), so an exhaustive `match` on it must add an arm.
  `questions_from_json_schema_text` and `answers_to_json_text` take the schema as JSON text and keep
  integers wider than 64 bits exact, as Python does. A score field's level is the highest-weighted
  of the reported level indices, as in laya 0.6.0 (`b01d0a13`): the keys that are canonical
  integers, the lowest index first on a tie, none meaning the field is omitted, so a choice
  answer's label-keyed probabilities on a score field project nothing. Non-finite payloads are
  no usable answer, as in laya 0.6.0 (#1697): a NaN or infinite `noul`, `score` or probability
  weight omits the field (one such weight among a score field's candidate level indices omits it
  whole), and `DecisionResult` reports a NaN or infinite `confidence` or `noul` as 0.0. A score
  answer with no probabilities and a NaN or infinite `score` no longer returns `InvalidQuestion`.
- Per-language temperatures and per-call overrides, ported from `laya/common.py`
  `resolve_lang_temperatures` and `ONNXAgent`: `LayaOptions::lang_temperatures` (a table of
  `LangTemperature` entries, resolved with Python's key normalisation `lang.split('-')[0].lower()`,
  last-duplicate-wins, clamp and one warning per language through the `log` facade; a temperature
  list that is not three long is `LayaError::InvalidConfig` with Python's `ValueError` text), the
  public `resolve_lang_temperatures`, and the router passing the table to every engine it builds.
  `PredictOptions::lang`, `BatchOptions::lang` and `LongOptions::lang` select an entry per call
  (it replaces both checkpoint maps, with no fallback to the checkpoint's bucket); the router uses
  its explicit `lang` argument, else the detected language, and `predict_batch` adds a request's
  `lang` to the grouping key, raw, only for an engine with a table. `PredictOptions`,
  `BatchOptions` and `BatchRequest` also take `max_len` and `head_max_len` (`i64`: Python does not
  validate them, so `0` and negative values follow its arithmetic, and a question that loses an
  option marker is `LayaError::NoMarkers` naming the value as written); the router splits a batch
  on them. `predict_long` takes neither, as in Python. `LayaRouter::predict_batch` refuses a batch-wide
  `BatchOptions::{lang, max_len, head_max_len}` with Python's `TypeError` text, as the request is
  where they belong. API notes: **breaking:** the `max_len` and `head_max_len` fields of
  `LayaError::NoMarkers` change from `usize` to `i64`, so code that reads or builds them must adapt;
  `LayaOptions` has a new public field, and `LayaPredictor` gained the provided methods `predict_with_options` and `has_lang_temperatures`.
- Calibration files and histogram binning, ported from `ONNXAgent(calibration=...)`,
  `calibrate.apply_calibration_payload` and `calibrate.apply_binning_map`:
  `LayaOptions::calibration` (a path; `LayaOptions::set_calibration`) is read when the engine is
  built, after the checkpoint's temperatures and the `lang_temperatures` table, and the router
  passes it to every engine it builds. The file's `temperature` and `temperature_by_options`
  replace the checkpoint's (clamped, with Python's warning through the `log` facade), a missing or
  `null` `binning_map` clears the map, and a payload Python refuses is `LayaError::InvalidConfig`
  with its `ValueError` text (`CalibrationFile::parse`, checked against
  `routing/calibration_probe.json`). A `binning_map` recalibrates `answer_confidence` only, from
  the unrounded temperature-scaled value and before the four-place rounding, so the
  `min_confidence` gate and `predict_long`'s window choice see the binned value; a call whose `lang`
  selects a `lang_temperatures` entry skips it, as in Python. Not ported: the warning for a version
  2 file fitted to another checkpoint, because an ONNX agent has no `model_id_or_path` to compare
  (such a file loads as Python loads it, without that warning). API notes: `LayaOptions` has a new
  public field, `calibration`, so code that builds it without `..Default::default()` must add it;
  `LayaEngine::binning_map` and the public `calibration_file` module are new.
- `LayaShortlist::predict_tournament`, Python's `predict_tournament`: a choice with more than
  `group_size` labels (default 16, `DEFAULT_TOURNAMENT_GROUP`) is answered in contiguous groups,
  round by round, and the winners meet in one final predict, with no embedder. The result is the
  final call's, plus `LayaResult::tournament()` (`labels`, `n`, `rounds` per choice question). A
  narrowed choice loses its `option_order` with Python's warning. `predict_tournament_with` takes
  the predict call as a closure, so per-call options reach every round and the final call. Errors
  carry Python's text: `group_size` below 2, a reply without a group's answer (`'1'`), and an
  answer that is not a choice (`'choice'`).
- `LayaShortlist::cached_embed_fn` / `CachedEmbed`, Python's `cached_embed_fn`: an LRU cache
  (4096 texts by default) around an embedding function, with exact-text keys, de-duplicated
  misses in one call, `f32` storage, non-finite values cached as `0.0`, Python's shape and
  dimension errors, `cache_info` and `cache_clear`. Safe to share between threads.
- Noul custom labels, Python's `labels`: `Question::with_noul_labels` and `Question::with_labels`
  (plus `Question::labels`) rename a noul question's two options, rendered as
  `"<label>: <criterion or default text>"`. The labels must be exactly `false` and `true`, distinct
  non-empty strings once stripped; invalid labels, and labels on a choice or score, are refused at
  `predict`, `predict_batch` and `predict_long` with `LayaError::InvalidQuestion` and Python's
  text, naming the question. The answer, the temperature bucket and the abstention gate are
  unchanged, a label moves with its slot under `option_order`, and the router includes the labels
  in its batch grouping key. `Question::noul` is unchanged.
- Question-level `option_order`, Python's way to lay a question's options out in another order:
  `Question::with_option_order` and `Question::option_order` on choice, score and noul questions.
  Slot `s` shows option `order[s]`; the model's row is softmaxed in slot order and scattered back
  by option before the temperature bucket, the abstention gate and the answer see it
  (`Calibration::unpermute_probs`). An order that is not a permutation of `0..n` is refused at
  `predict`, `predict_batch` and `predict_long` with `LayaError::InvalidQuestion` and Python's
  text, naming the question. The router includes the order in its batch grouping key, and
  `LayaShortlist::predict` drops the order of a choice it narrows, with Python's warning (`log`,
  target `laya`). Existing constructors are unchanged.
- Revision pinning and SHA-256 digest checks, ported from `laya/revisions.py`, `onnx_agent.py` and
  `router.py`, with Python's error texts. New module `laya::revisions`: `resolve_revision`
  (argument, else `LAYA_REVISION`, stripped; a blank argument suppresses the variable; the word
  `reviewed` selects `PINNED_REVISIONS` case-insensitively and is refused for a repository without
  a pin), `verify_digests` (an explicit map, else `LAYA_SHA256_DIGESTS`; `Some(empty)` masks the
  variable; absolute and `..` paths, missing files and mismatches are refused; the comparison
  ignores case and surrounding whitespace) and `PINNED_REVISIONS`. `LayaOptions::revision` and
  `LayaOptions::expected_sha256` drive them: a pinned download comes from `resolve/<revision>/` and
  is cached per revision under `<cache>/<revision>/<checkpoint>` (the revision is percent-encoded
  into one folder name; an unpinned load keeps `<cache>/<checkpoint>` and `resolve/main/`), and
  verification runs in `ModelArtifacts::resolve` (so in `LayaEngine::create`) as soon as the artifact
  directory is known, local directories included, and before the config, tokenizer or session is
  looked for, so an incomplete and mismatched directory reports the digest. The `onnx` /
  `onnx_path` digest key names the fused `model.onnx`; on a split checkpoint it is refused (list
  `encoder.onnx` and `head.onnx` by path). `LayaRouterOptions::{revisions, sha256_digests}` give
  per-checkpoint pins and digests; a flat or model-keyed `LAYA_SHA256_DIGESTS` is read as Python's
  router reads it (`digests_from_env`, with the mixed-shape error), merged file by file with
  `engine_options.expected_sha256`, the per-checkpoint entry winning (`merge_expected_digests`).
  `LayaRouter::loaded_revisions` and `LayaEngine::revision` / `ModelArtifacts::revision` report the
  commit: the `X-Repo-Commit` header the Hub sent with every file (read from the first response, before the CDN redirect, which is followed by hand without sending the token to another host; stored in a `.laya_revision`
  stamp beside the files, so a cache hit reports it too), else the pin, else `None`; a plain local
  directory reports `None`. Python's `snapshot_revision` has no equivalent. Checked against
  `routing/revision_probe.json`, which Python's own functions write. API notes: new dependency
  `sha2`; `LayaOptions`, `LayaRouterOptions` and `ModelArtifacts` are not `#[non_exhaustive]`, so
  code that builds them with a full struct literal needs the new fields (`..Default::default()`
  avoids that); `LayaError` gains `InvalidRevision`, `InvalidDigests` and `DigestFileNotFound`, so
  an exhaustive `match` needs arms for them; `LayaPredictor` gains a defaulted `revision()`.
- The abstention gate, ported from `laya/confidence.py`: `PredictOptions::min_confidence` with
  `LayaEngine::predict_with_options` and `LayaRouter::predict_with_options`, and
  `BatchOptions::min_confidence` for `predict_batch` on the engine and the router (one threshold
  for the whole batch, applied to every result and no part of the router's grouping).
  `MinConfidence` is a scalar or a per-bucket map, built with `MinConfidence::scalar` and
  `MinConfidence::map`, which refuse what `check_min_confidence` refuses with Python's `ValueError`
  text (`LayaError::InvalidMinConfidence`); the router validates before it routes or loads, and the
  engine before it looks at the states. With a threshold set, `Answer::{low_confidence, abstention,
  abstention_threshold}` report the gate (`GATE_STATES`: passed, abstained, unevaluated); without
  one they report nothing. `Answer::jev_confidence` is Python's `jev_confidence` and
  `bucket_keys()` its `bucket_keys`. `predict_long` takes no threshold, as in Python. Checked
  against `routing/confidence_probe.json`, which Python's own `confidence.py` writes. Two API
  notes: `BatchOptions` no longer derives `Eq` (it now holds floats), and `LayaError` is not
  `#[non_exhaustive]`, so an exhaustive `match` on it outside the crate needs an arm for
  `InvalidMinConfidence`.
- `LangGuess` and `LayaRouter::{route_with_lang_guess, predict_with_lang_guess,
  predict_long_with_lang_guess, with_lang_guess}`: Python's `lang_guess` hint (a language code or a
  callback taking the state), per call or installed on the router, checked after an explicit `lang`
  and before detection. A hint that names no language falls through to detection.
- `LanguageAnalysis::mixed_segment`, the line or field the segment scan singled out in a state that
  reads English as a whole, and the matching routing reason ("Latin script, mostly English, but a
  line or field reads as ..."). `LanguageAnalysis` is now `#[non_exhaustive]`, so a field added
  later does not break callers again; read it, do not construct it.
- `LayaEmail::{clean_body_signed, state_with_max_chars}`: `max_chars` as Python takes it, including
  the `max_chars * 4` pre-cut and the specified results for `0` and negative budgets. `clean_body`
  and `state` are unchanged and keep the 3000-character default.
- `LayaEngine::predict_long` and `LayaRouter::predict_long` (`aggregate="auto"`): scan a state
  longer than one sequence in overlapping token windows and keep the most confident window per
  question, with `Answer::window()` attribution, `LayaResult::scan_usage()` and summed
  `state_usage()`. Matches Python's `ONNXAgent.predict_long` and the .NET SDK; hooks are not part
  of it, and, as in Python, it takes no `min_confidence`. New `LongOptions`, `LayaLongPredictor`,
  `LayaError::{UnsupportedAggregate, InvalidWindow, NotSupported}` and a default
  `LayaTokenizer::decode`. `LayaError` is not `#[non_exhaustive]`, so an exhaustive `match` on it
  outside the crate needs arms for the three new variants.
- `LayaEngine::predict_batch` (and `predict_batch_serialize`) and `LayaRouter::{predict_batch,
  route_batch}`: Python's `ONNXAgent.predict_batch` and `Router.predict_batch` / `route_batch`. One
  result per state in input order, `batch_size` states per forward pass (`None`, `0` and, in
  Python, negative values send them all in one), and `sort_by_length` windows of eight batches
  that apply only with a `batch_size` above one and below the state count. The router groups
  requests by checkpoint and then by question schema, restores request order, attaches each
  request's `routing`, and honours each request's `model`, `task`, `lang` and `lang_guess`;
  `route_batch` loads nothing. New `BatchOptions`, `BatchRequest` (both `#[non_exhaustive]`, with
  chained setters, so hooks can be added later), `LayaBatchPredictor` with the provided method `LayaPredictor::as_batch_predictor` (a
  default of `None`, so existing implementors keep compiling) and `LayaError::InvalidState`, raised
  for a `null` state as Python raises `TypeError`. Hooks are not part of it (the router's
  `diagnostics` report is: see the sort report entry below). `LayaError`
  is not `#[non_exhaustive]`, so an exhaustive `match` on it outside the crate needs an arm for the
  new variant.
- Behaviour change: `LayaEngine::predict` and `predict_serialize` now act as Python's `system_one`,
  a one-state `predict_batch`. A `null` state returns `LayaError::InvalidState` (Python's
  `TypeError`) instead of being scored as the text `"null"`, and an empty `QuestionSet` returns an
  empty result with zero usage instead of `LayaError::InvalidQuestion`. `predict_long` refuses a
  `null` state the same way, before it checks the aggregate mode, as Python does.
- `predict` now runs through a shared multi-state core that scores several states in one forward
  pass; its results are unchanged.
- Advisory parity CI on every push and PR: regenerate fixtures from the current Python checkout,
  test all checkpoints, and reject skipped tests. No golden cache or crate publication.
- Python float-repr parity probes, including exact half-even decimal ties and random bit patterns.
- `LayaResult::state_usage()` reports state-token truncation across question budgets, matching
  Python 0.4.0 without changing the existing `Usage` totals or result constructor.
- Engine score legends render structured criteria as strings, matching Python 0.4.0.
- `NoMarkers` errors include actual/requested marker counts and the total sequence budget,
  matching Python's actionable truncation diagnostic.
- State usage also reports option-span collisions after clipping, including the applied cap.
- `LayaEngine`: `choice`, `score` and `noul` predictions over the exported ONNX checkpoints
  (english, multilingual, typed-decisions); all questions for a state run in one batched forward pass.
- Loads both ONNX layouts: the fused `model.onnx` and the split `encoder.onnx` + `head.onnx`.
- Answers report `confidence` and `answer_confidence` (added in Python 0.3.21).
- Python-compatible sequence building, JSON serialization and calibration, checked against goldens
  recorded from the Python SDK.
- Checkpoint router, language detection, email state and option shortlisting.
- Opt-in model download from Hugging Face (Cargo feature `download`).
- Samples: quickstart, routing and benchmark.

### Fixed

- `Calibration::round4` is now exactly Python's `round(x, 4)`: it rounds the exact binary value half
  to even in integer arithmetic (it used to scale by 10 000 in floating point, which differed on
  about 2% of probabilities, e.g. `0.00625` gave `0.0062` where Python gives `0.0063`) and keeps
  the sign of a value that rounds to zero.
- `predict_long` emits Python's two warnings (window capped, stride reduced), and loading a
  checkpoint whose temperatures were clamped emits Python's warning, each with Python's text
  through the `log` facade (`warn`, target `laya`); `log` is a new dependency.
- A string in a checkpoint's `temperature` or `temperature_by_options` is read as Python's `float(str)` reads it (surrounding whitespace, any-script digits, single underscores, `inf`/`nan`) before clamping, instead of being replaced by 1.0.
- A checkpoint whose temperature is a JSON integer too large for a float loads with the neutral 1.0 for it, and the load warning names the integer digit for digit, as Python 0.4.20's `clamp_temperature` and `temperature_rejected` answer it; a float literal such as `1e400` is read as infinity and replaced by 1.0, as in Python.
- The bare JSON constants `NaN`, `Infinity` and `-Infinity`, which Python's `json.loads` reads as floats, are accepted in `rl_agent_config.json` and `tokenizer_config.json` (a temperature of `NaN` clamps to 1.0 with Python's warning).
- Checkpoint JSON (`rl_agent_config.json`, `tokenizer_config.json`) is read by a reader that follows Python's `json.loads`: integers keep their literal (the temperature warning prints `0` for `-0` and big integers as Python does), `NaN`/`Infinity`/`-Infinity` are numbers only in value position, and nothing is encoded in-band. `serde_json` now uses `float_roundtrip` so JSON floats equal Python's `float()` bit for bit. An identical warning is emitted once per process, as Python's default filter does.
- Config loading matches Python's `ONNXAgent.__init__` and `json.loads` further: `option_layout` other than `sequential` is refused (`parallel` with the runtime message, any other value, `null` included, with `option_layout must be one of sequential, parallel, got ...`, as Python 0.6.0 does); an integer literal of more than 4300 digits is refused with Python's `ValueError` text; `max_len`/`head_max_len` read `true`/`false` as 1/0 and `-0` as 0, and a float, string, `null`, list or object is an error (Python fails at the first prediction; this port refuses the config when it is loaded, with the same `TypeError` text, `head_max_len` first). A negative value is refused too, since Python slices from the end for it. The JSON reader no longer re-validates the rest of the document for every character of a string.
- Config JSON errors read like Python's `JSONDecodeError` (`Expecting ',' delimiter: line 1 column 7 (char 6)`, checked on 1,500 generated malformed texts), a file is read in text mode (`\r\n` becomes `\n` first), and `temperature_by_options` of the wrong JSON type fails while loading with Python's `AttributeError` text.
- A `temperature` that is not a list of exactly three values (short or long list, string, dict, number, `true`, `null`) is refused when the config loads, with Python's `Incompatible model: '<checkpoint directory>' temperature must be a list of 3 floats, got <value>` (`None` in place of the directory for `LayaConfig::parse`); the earlier `IndexError` at prediction time is gone.
- The router's null-state error names the keyword inputs, `state must not be None; pass a string, dict, or list (or image=, audio=, video=)`, as `Router.predict` and `Router.predict_long` do; the engine's text is unchanged.
- `LangGuess` callbacks receive the state as Python passes it (`GuessInput::Value`, or the original
  bytes as `GuessInput::Bytes` from `LayaRouter::route_bytes`).
- Email cleaning matches Python's `re` where the `regex` crate differs: `\b` follows Python's `\w`
  (superscripts and other `No` digits are word characters; combining marks, joiners and connector
  punctuation other than `_` are not) and `re.I` folds U+0130 and U+0131 to `i`.
- Added `LanguageDetection::{state_text_bytes, analyse_bytes, is_english_bytes}` and
  `LayaRouter::route_bytes`: Python's `lang`/`router` accept a `bytes` state, decode it as strict
  UTF-8 and read invalid UTF-8 as no text.

- `LayaRouterOptions::max_loaded` defaults to 2, as Python's `Router(max_loaded=2)` does, so a
  router that alternates two languages no longer reloads a checkpoint on every request.
- Language detection follows Python 0.4.11: the line-by-line and field-by-field scan of a state that
  reads English as a whole, the Swedish and Nordic rules (Swedish, Banglish and Azerbaijani word
  lists, short Swedish requests, the Swedish-Danish overlap marker), the English rescue of a single
  accented loanword, acronym-shaped and all-caps lines no longer named foreign, identifier and code
  lines skipped, fullwidth and IPA letters counted as Latin (cutoff U+02B0) and letters no script
  range claims counted as "other". Python's `\w`, `\s`, `isupper` and `unicodedata.combining` are
  reproduced character for character rather than through the `regex` crate.
- A `lang` of `C`, `POSIX`, `C.UTF-8`, `und`, `zxx`, `mul` or a blank string no longer pins a
  checkpoint: it falls through to `lang_guess` and detection. `en_US` and `en_US.UTF-8` now read as
  English instead of routing to the multilingual checkpoint.
- Routing reasons quote caller text like Python's `%r`, escaping non-printable characters.
- Email cleaning follows Python 0.4.11: nine quote-header patterns (Portuguese, Spanish and French
  attributions that carry a date, Outlook headers in four languages, bare `From:`/`De:` headers
  confirmed by the `Sent:`/`Enviado:`/`Date:` line after them), the wrapped-attribution tail,
  Portuguese/Spanish/French sign-offs, the English sign-off name rule, device and mail-app footers,
  and Portuguese/Spanish/French disclaimers. A bare `From:` line that opens a sentence is kept.
- Language detection follows Python 0.4.14: the English stop list counts question words, auxiliaries,
  pronouns and connectives (116 words, up from 34), so a short request such as "Why hasn't my card
  been delivered?" is read as English instead of staying undecided and taking the multilingual
  checkpoint. The opt-in `explain` diagnostics Python added in 0.4.14 are ported: see the
  language diagnostics entry under Added.
- Dependency: `unicode-normalization` (canonical combining classes for `unicodedata.combining`).
- `Calibration::answer_confidence` returns NaN, unclamped, when any of the first `option_count` probabilities is NaN, as numpy's `max` does (it used to skip the NaN).
- The shortlist ranks as numpy's stable `argsort`: `-0.0` ties with `0.0` in input order, and a NaN similarity ranks after every number, in input order.
- `Answer::jev_confidence` rescales by the largest weight when the weights' sum overflows, as Python does (`{1e308, 1e308}` gave -1.0 instead of 0.0).

### Known gaps

- Language detection, routing and email cleaning follow the regenerated Python 0.4.14 probes; a
  later Python change needs the probes regenerated.
- Not yet ported: per-call hooks.
