# Changelog

All notable changes to the `Laya.Onnx` NuGet package are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/). Releases are tagged `laya-dotnet-v<version>`.

## [0.1.0] - unreleased

First release: a port of the Laya Python SDK, tested against laya (Python) 0.4.11 (routing
goldens: 0.5.12).

### Added

- `LayaEngine.LoadCalibration(path)` (Python `load_calibration`): apply a calibration file to an engine already built, replacing
  the temperatures and the binning map as a whole; a refused file changes nothing. A version 2 file fitted for another
  checkpoint now warns (at construction too) and still loads, as in Python.
- `Calibration.EceScore` (Python `ece_score`): expected calibration error over equal-width confidence bins.
- `OptionStabilityHook` (Python `laya.hooks.OptionStabilityHook`, 0.6.0): an opt-in reliability signal that scores reordered and
  relabelled copies of every choice question in the same batch and sets `ChoiceAnswer.Reliability` (`ReliabilityInfo`: probes,
  layout, decision, soft stability, stability, rename and reorder stability, variant choices and support). The variants come from an
  exact port of CPython's `random.Random(zlib.crc32(...))`, a non-text state is seeded with its Python `repr()`, and the
  constructor refuses with Python's texts in Python's order. Also `OptionStabilityHook.MakeVariants`, `DecideReliability` and
  `CalibrateReliability`. Recorded from Python in `golden/routing/option_stability_probe.json` (`tools/option_stability_cases.py`)
  and replayed without a checkpoint, directly and through the engine's hook dispatch.
- Checkpoints of your own on `LayaRouter`, ported from Python's `Router.register`, `unregister` and `registered`: `Register`,
  `Unregister`, `Resolve`, `Registered`, `CheckpointSource` (repo id, `(repo, subfolder)` pair or local directory),
  `LayaRouterOptions.Models`, `DefaultName` and `StandaloneRepos` (Python's `standalone_repos`), `LoadedNames`,
  `LoadedRevisionsByName` and `RouteDecision.Name`. Names are canonical lowercase strings (`auto` and `vega` refused, a near-typo of a
  built-in warns once); a registered name works through `model`, `task`, the default, `Load`, `Preload`, `Unload`, revisions and
  digests (a nested `LAYA_SHA256_DIGESTS` entry is picked up), and automatic routing never picks one. `Attach` of an unknown name
  registers it with no source. A refused call leaves the router unchanged, a changed source unloads the resident engine, and
  `Unregister` waits for a build in flight (builds now run outside the router lock, one at a time, like Python's `_loading`).
  Re-registering or unregistering a name while it is loading keeps the old build out of the cache: only the callers already waiting
  get it, and it is disposed when their calls end (one handed out by `Load` is the caller's: `Unload()` and `Dispose` dispose it if it is still referenced).
  `OnEvict` fires as in Python. Texts are Python's. `RouteDecision` is now a record with a `Name`; `Model` still works for the
  built-in checkpoints (throws for a registered name), as does the `LayaCheckpoint` constructor and `Deconstruct`. `Preload` sizes
  `MaxLoaded` by the union of the names and the resident ones, as Python does.
- Hooks on the engine, ported from Python `laya.hooks` and the `predict_batch` / `predict_long` dispatch of `ONNXAgent`
  (0.5.12): `ILayaHook` (six events with empty defaults), `BaseHook`, `PredictContext` (with `Skip`), `AsyncHook` over
  `IAsyncLayaHook`, the process-wide defaults (`LayaHooks.SetDefaultHooks`, `AddDefaultHook`, `ClearDefaultHooks`),
  `LayaHooks.ValidateTimeout` and `AggregateUsage`; `LayaOptions.Hooks`, `OnPredictStart`, `OnPredictEnd`, `HooksRaise`,
  `HooksConcurrent` and `HooksTimeout`; `LayaEngine.AddHook`, `RemoveHook`, `HooksInstalled`; and per-call `Hooks`,
  `OnPredictStart`, `OnPredictEnd`, `HooksRaise` and `HooksTimeout` on `LayaPredictOptions`, `LayaBatchOptions` and
  `LayaLongOptions`. `OnPredictStart` runs before the input checks, the abstention gate runs before `OnPredictEnd`, a hook failure
  reaches the caller or warns under `HooksRaise = false` (the original error carries the hook's own in
  `Data["laya.hook_error"]`), `HooksTimeout` runs each hook on its own thread, and `PredictLong` fires the hooks once with every
  window as a state, answers a document from a start hook's `Skip` with `Usage.Windows == 0`, and refuses a start hook that shrinks
  the room after the windows were sized. `Decide` and `DecideBatch` hand the per-call hooks to `Predict` / `PredictBatch`, as Python's `decide` does. The hook cases Python recorded in
  `laya-java/fixtures/hooks.json` are replayed without a checkpoint.
- Hooks on the router, ported from Python `Router.route`, `load`, `unload`, `predict`, `predict_long`, `route_batch` and
  `predict_batch` (0.5.12, including the router hooks closed on failure of #1558): `LayaRouterOptions.Hooks`, `OnPredictStart`,
  `OnPredictEnd`, `HooksRaise`, `HooksConcurrent` and `HooksTimeout`; `LayaRouter.AddHook`, `AddHooks`, `RemoveHook`,
  `HooksInstalled` and the matching properties; `LayaRouteOptions`, `Route(..., LayaRouteOptions?)` (and
  `Route(..., LayaRouteOptions?, bool explain)`),
  `RouteBatch(requests, LayaRouteOptions?)` (and `RouteBatch(requests, LayaRouteOptions?, bool explain)`) and `PredictLong(..., LayaLongOptions?)` overloads; and the per-call hooks of
  `LayaPredictOptions`, `LayaLongOptions` and `LayaBatchOptions` now reach `LayaRouter.Predict`, `PredictLong` and
  `PredictBatch`. `OnRoute` fires only for a hook that implements it (a replaced decision is honoured), `OnLoad` / `OnEvict`
  fire on `Load`, `Preload`, `Unload`, `Dispose` and the load of a prediction (not on `Attach`), a failure in route, load, a hook or
  inference fires `OnError` then `OnPredictEnd`, `PredictBatch` gives each request its own context, ends them in reverse and
  raises the first end-hook failure only after all ran, and the checkpoint a router calls skips the process-wide defaults, which
  the router already ran. `LayaRouterOptions.EngineOptions` refuses hooks, as Python refuses them in `agent_kwargs`. The route and
  route-batch hook cases Python recorded in `laya-go/fixtures/go_extra.json` are replayed without a checkpoint. Existing
  signatures are unchanged.
- Structured decisions, ported from Python 0.5.12 `laya.structured` (`decide`, `decide_batch`, `questions_from_json_schema`,
  `answers_to_json`) for JSON schemas: `LayaEngine` and `LayaRouter` `Decide`, `DecideBatch`, `DecideDetailed` and
  `DecideBatchDetailed` (a schema, or explicit questions, and exactly one of them), `LayaStructured.QuestionsFromJsonSchema` /
  `AnswersToJson` (with `MaxProperties`, `MaxOptions`, `MaxScoreLevels`), `DecisionResult` (values, confidence, probabilities,
  answers, usage, routing and `AnswerConfidence`, which is `null` for a non-finite one and never falls back to `Confidence`) and
  `LayaSchemaException` (Python's `SchemaError`, an `ArgumentException`). The subset, the choice labels (the value's JSON
  spelling: `true`, `false`, `null`, else `str(v)` of the parsed value), the error texts, the `min_confidence` gate (forwarded by `Decide`, applied after by `DecideBatch`) and the
  router's one-request-per-state batch follow Python. `questions_from_pydantic` and `answer_to_pydantic` are Python-only.
  Additive: no existing signature changes.
  Follows Python 0.6.0 (b01d0a13): a score field is projected from the level indices the answer reports (the keys that are
  canonical integers; first greatest wins), so a choice answer whose labels are not integers on a score field projects nothing.
  Follows Python 0.6.0 (#1697): a non-finite noul, score or probability weight leaves its field out of `AnswersToJson`
  (any non-finite weight omits the whole score field), and `DecisionResult` reports a non-finite confidence or noul as `0.0`.
- `LayaShortlist.PredictTournament` (Python's `predict_tournament`, shortlist.py:139-227): elimination rounds
  over the decision model for choices with more than `groupSize` (default 16) labels, then one final call;
  `LayaResult.Tournament` (`TournamentInfo`: `Labels`, `N`, `Rounds`, choice questions only). An overload takes a
  predict function so per-call options reach every round, as Python's `**predict_kwargs`. `CachedEmbedFunction`,
  `EmbedCacheInfo` (Python's `cached_embed_fn`, shortlist.py:287-400): LRU cache of an embedder per exact text.
  Both are recorded against Python's own functions (`tournament_probe.json`, `cached_embed_probe.json`, model
  cases `tournament_*` in `dump_golden.py`). Existing signatures are unchanged.
- Question-level option ordering, Python's `option_order` (agent.py `_check_question`, common.py
  `build_sequence` / `unpermute_probs`): `ChoiceQuestion`, `ScoreQuestion` and `NoulQuestion` gain
  `WithOptionOrder(...)` (a copy of the question) and `Question.OptionOrder`. Slot `s` shows option
  `order[s]`; the softmax runs over the row in slot order and is scattered back to option order before the
  answer, the temperature bucket and the abstention gate are computed. An order that is not a permutation of
  the option indices is rejected by `Predict`, `PredictBatch` and `PredictLong` with Python's text, naming
  the question. `LayaRouter` batch grouping includes the order, and `LayaShortlist.Predict` drops the order of a
  choice it narrows with Python's warning. Existing signatures are unchanged.
- Custom noul labels, Python's `labels` key (agent.py `_check_question`, common.py `_resolve_noul_labels` /
  `render_options`): `NoulQuestion.WithLabels(falseLabel, trueLabel)`, `WithoutLabels()` and
  `NoulQuestion.Labels` (`NoulLabels`). The model reads `<label>: <wording>` in place of `false: ...` /
  `true: ...`; the labels are stripped, must be distinct and non-empty, and are checked when the question is
  answered (`Predict`, `PredictBatch`, `PredictLong`) with Python's text, naming the question. The answer is
  still P(true), and the temperature and `min_confidence` buckets and `OptionOrder` do not depend on them.
  `LayaRouter` batch grouping includes the labels. Existing signatures are unchanged.
- Revision pinning and SHA-256 digest checks, ported from Python `laya/revisions.py`, `onnx_agent.py` and
  `router.py`: `LayaOptions.Revision` (else `LAYA_REVISION`; `reviewed` selects the reviewed SHA of the
  repository, matched case-insensitively, via `LayaRevisions.PinnedRevisions`) downloads from
  `resolve/<revision>/` and caches a pinned load under `<cache>/<revision>/<checkpoint>` (unpinned loads keep
  the `resolve/main/` URL and today's layout); `LayaOptions.ExpectedSha256` (else `LAYA_SHA256_DIGESTS`; an
  empty map masks the variable) is verified after the artifact directory is resolved, local directories
  included, and before the config, tokenizer or session is loaded. `LayaRouterOptions.Revision`, `Revisions`
  and `Sha256Digests` (flat or nested `LAYA_SHA256_DIGESTS`, merged per file with the per-checkpoint entry
  winning) and `LayaRouter.LoadedRevisions` follow the Python router. Errors carry Python's texts
  (`ValueError` is `ArgumentException`, `FileNotFoundError` is `FileNotFoundException`). The digest key
  `onnx` / `onnx_path` means the fused `model.onnx` and is refused on a split checkpoint. Additive: no
  existing signature changes. A model-free probe recorded from Python (`revision_probe.json`, corpus
  `tools/revision_cases.py`, fixtures `tools/revision_fixtures/`) pins the behaviour, the `PINNED_REVISIONS`
  table included. `ModelArtifacts.Revision`, `LayaEngine.Revision` and `LayaRouter.LoadedRevisions` report the
  commit downloaded (the Hub's `X-Repo-Commit`, kept in a `.laya_revision` stamp so a cache hit agrees), falling
  back to the pinned value, else `null`, when the header is missing or inconsistent.
- `LayaEngine.PredictBatch` (`ILayaBatchPredictor`), `LayaBatchOptions` (`BatchSize`, `SortByLength`),
  `LayaRouter.PredictBatch` and `LayaRouter.RouteBatch` over `LayaBatchRequest`, ported from Python
  `ONNXAgent.predict_batch` and `Router.predict_batch` / `route_batch`: shared forward passes, `batch_size`
  chunking, `sort_by_length` inside windows of eight batches (effective only for `1 < batch_size < len(states)`),
  routing grouped by checkpoint then question schema with input order restored, and per-request `lang_guess`.
  Existing signatures are unchanged.
- Language-detection diagnostics, ported from Python `analyse(explain=True)`, `route(explain=True)` and
  `route_batch(explain=True)`: `LanguageDetection.Analyse(state, explain)` fills `LanguageAnalysis.Diagnostic`
  (`LanguageDiagnostic`: `Stage`, `Reason`, `Source`) with the stage that decided, its reason and, for a segment or value
  override, the leaf index, path and 1-based line. Path keys keep integers and strings distinct (`string` or `long`) and
  are `null` past a 128-code-point key or a 63-bit integer key. `LayaRouter.Route` and `RouteBatch` gain overloads that take `explain` (the existing ones are unchanged); the
  diagnostic appears only when built-in detection ran, and an explicit model, task, language, hint or workflow still skips
  it. With `explain` off the output is unchanged.
- `LayaRouter.PredictBatch(requests, options, diagnostics)` with `LayaBatchDiagnostics`, ported from Python
  `Router.predict_batch(diagnostics=...)`: the `sort_by_length` report (`SortByLengthReport`: groups, reordered, smallest,
  largest), written only after every group has answered and only when `SortByLength` is on.
- Per-language temperatures and per-call overrides, ported from Python `lang_temperatures` /
  `resolve_lang_temperatures` and the `lang`, `max_len` and `head_max_len` arguments: `LayaOptions.LangTemperatures`
  (a table of `LayaLangTemperature`, resolved when the engine is created, with Python's key normalisation, clamping,
  warning and `ValueError` text; a router hands it to every engine it builds), `Lang`, `MaxLen` and `HeadMaxLen` on
  `LayaPredictOptions` and `LayaBatchOptions`, `MaxLen` and `HeadMaxLen` on `LayaBatchRequest`, and
  `LayaEngine.PredictLong(state, questions, LayaLongOptions)` with `Lang`. A language the table holds replaces both
  the checkpoint's temperature and its per-bucket map. A router forwards its `lang` argument, else the language it
  detected, to the checkpoint, and `PredictBatch` splits a checkpoint's requests by token budget and, for a
  checkpoint with a table, by language. Token budgets are unchecked as in Python: `0`, a negative value or one too
  small for the options' markers throws the "option markers fit" `ArgumentException`. New interfaces
  `ILayaCallPredictor`, `ILayaLongLangPredictor` and `ILayaLangTemperatures` let a router pass these on; existing
  signatures are unchanged.
- Calibration files and histogram binning, ported from Python's `calibration=` / `load_calibration`
  (`apply_calibration_payload`, `apply_binning_map`): `LayaOptions.Calibration`, the path of a JSON file read when the engine
  is created, after the checkpoint's temperatures and the `LangTemperatures` table. Its `temperature` and
  `temperature_by_options` replace the checkpoint's (clamped, with Python's warning), and its `binning_map` recalibrates
  `AnswerConfidence` alone (`int(p * bins)` of the unrounded `max(p)`, then rounded to four places; a bucket it lacks passes
  through; skipped for a call whose `Lang` the table holds), so `MinConfidence` and the `PredictLong` window choice see the
  binned value. A file Python refuses throws `InvalidDataException` carrying Python's exception type and text. A version 2 file's
  checkpoint-identity warning is not emitted: the SDK has no equivalent of Python's `model_id_or_path` string; temperatures,
  binning and errors are unaffected. A router hands the path to every engine it builds. Existing
  signatures are unchanged.
- Abstention gate, ported from Python `laya/confidence.py` (`min_confidence`, `jev_confidence`): `MinConfidence`
  (`Of` for one threshold, `ForBuckets` for a per-option-count map, `BucketKeys`), `LayaPredictOptions`
  with new `LayaEngine.Predict(state, questions, options)` and `LayaRouter.Predict(..., langGuess, options)`
  overloads, `LayaBatchOptions.MinConfidence` for engine and router batches, and on every `Answer`
  `LowConfidence`, `Abstention` (`GateStates`: `passed`, `abstained`, `unevaluated`; `null` when ungated),
  `AbstentionThreshold` and `JevConfidence()`. Invalid thresholds throw `ArgumentException` with Python's
  `ValueError` text. `PredictLong` takes none, as in Python. Existing signatures are unchanged.
- Behaviour change, to match Python (`system_one` is `predict_batch([state])`): `LayaEngine.Predict` and
  `LayaRouter.Predict` / `PredictLong` refuse a null state with `ArgumentNullException` carrying Python's
  text (`state must not be None; pass a string, dict, or list`; the router's ends `(or image=, audio=, video=)`) instead of answering the text `"null"`,
  and `LayaEngine.Predict` with an empty `QuestionSet` returns an empty answer set with zero usage instead
  of throwing. `LayaEngine.Predict` now reports the usage diagnostics too, as `PredictBatch([state])[0]` does. An unknown model name now carries Python's exact message.
- `LangGuess` (a language code or a callback of the state), Python's `lang_guess`: per call through new
  `LayaRouter.Route`, `Predict` and `PredictLong` overloads, and for every request through
  `LayaRouterOptions.LangGuess`. Precedence is explicit `lang`, then `lang_guess`, then detection;
  a hint that names no language falls through. Existing signatures are unchanged.
- `LayaEmail.State` overload taking Python's `max_chars`, consumed (never a state field) and applied only
  when cleaning.
- `LayaConfig.TemperatureRawValues` / `TemperatureByOptionsRawValues` and
  `Calibration.ClampTemperature(object?)` / `TemperatureRejected`: Python's `clamp_temperature` and
  `temperature_rejected` on the JSON value itself.
- `LayaEngine.PredictLong` and `LayaRouter.PredictLong`, ported from Python
  `ONNXAgent.predict_long`: overlapping token windows, batched inference, deciding-window
  attribution, per-type aggregation and summed scan diagnostics.
- `LayaEngine`: `choice`, `score` and `noul` predictions over the exported ONNX checkpoints
  (english, multilingual, typed-decisions); all questions for a state run in one batched forward pass.
- Loads both ONNX layouts: the fused `model.onnx` and the split `encoder.onnx` + `head.onnx`.
- Answers report `confidence` and `answer_confidence` (added in Python 0.3.21).
- Python-compatible sequence building, JSON serialization and calibration, checked against goldens
  recorded from the Python SDK.
- Checkpoint router, language detection, email state and option shortlisting.
- Opt-in model download from Hugging Face.
- Samples: quickstart, routing and benchmark.

### Fixed

- `Calibration.AnswerConfidence` returns NaN when any of the first `k` probabilities is NaN, like numpy's `max` in Python `answer_confidence`, instead of skipping it.
- Language detection: a line or state written in capitals is no longer named a language on acronym-shaped
  evidence (`MON DES EST LA`, `STORES LOS ANGELES LAS VEGAS`), as Python's `_shouted` rules; combining
  marks count with their script only when they have a combining class, so Devanagari matras read as the
  script; the per-field read falls through to the diacritic rule when a named language is disbelieved; the
  `\w`/`\d`/`\s`/`isupper`/`strip` classes follow Python, including for characters outside the BMP.
- Checkpoint config JSON is read by a reader that follows CPython's `json.loads` (`PythonJsonReader`): the bare
  `NaN`, `Infinity` and `-Infinity` are accepted in value position only (`{NaN: 1}`, `nan`, `+Infinity`, `01`,
  trailing commas, comments and single quotes stay errors), integer and float literals keep their Python type
  (`-0` is the int `0`, `7.0` a float, a 30-digit int prints in full), floats are bit-identical to `float()`,
  and no marker text stands in for a token. `tokenizer_config.json` is read the same way. A temperature given as
  an integer too large for a float fails the load with Python's `OverflowError: int too large to convert to
  float` (`InvalidDataException`), while a float literal such as `1e400` reads as infinity and falls back to 1.0.
- A warning is traced once per process for the same text and call site, as Python's default filter does
  (`stacklevel`): the site is the caller of `LayaEngine.Create` / `FromDirectory` (temperature warning) or of
  `PredictLong` (window and stride warnings), through the router the router's own call. The `predict_long`
  window and stride warnings now carry Python's texts.
- `rl_agent_config.json` and `tokenizer_config.json` are read as strict UTF-8 and a BOM is rejected, as
  Python's `json.load(open(path))` does on a UTF-8 locale (it opens them without an `encoding`, so on a default
  Windows install it would use the ANSI code page; the two agree on ASCII files).
- Config and detection follow Python's loader for the cases the review found: JSON errors carry Python's exact text
  (`Expecting value: line L column C (char P)`, the integer-digit limit text), nesting up to CPython's limit loads,
  config files are read in text mode so CRLF and a lone CR count as one newline; `temperature` must be a list of
  three (`ValueError: Incompatible model: ... temperature must be a list of 3 floats, got ...`, naming the checkpoint
  directory), `temperature_by_options` must be a mapping (`AttributeError`), `option_layout` other than
  `sequential` is refused (`parallel` as unsupported by the ONNX runtime, any other value as not one of `sequential,
  parallel`, as Python 0.6.0 does; `LayaConfig.Parse(json, model)` names the model), and a wrong-typed `max_len` /
  `head_max_len` is refused when the config is loaded, with the `TypeError` text Python raises at the first prediction
  (a float, string, null, list or object; a negative integer is refused with its own message); integers `>= 0` and
  booleans are accepted. See "Differences from Python" in the README. `str.lower()` is exact (final sigma,
  U+0130), only lists and tuples are walked for text (a set holds none and is not JSON serializable), and any
  `IReadOnlyDictionary` is walked as a mapping.
- **Behaviour change for callers passing lazy sequences as a state:** only an `IList` (arrays, `List<T>`) or a tuple is
  serialized as a JSON array and walked for language detection; a set, `Queue<T>`, LINQ iterator or any other
  non-list enumerable now throws `JsonException` when serialized (and holds no text for detection), as Python's
  `json.dumps` rejects a set or generator. Pass `ToList()` / `ToArray()`. A tuple is no longer left-truncated when
  over budget (Python truncates from the left only for a `list`).
- `Calibration.ClampTemperature(object?)` and `TemperatureRejected` accept every boxed numeric type (`int`, `short`,
  `byte`, `sbyte`, `ushort`, `uint`, `ulong`, `float`, `decimal`, `Half`, `nint`, `BigInteger`, `Int128`), converted as
  Python's `float()` rounds.
- Email patterns see astral decimal digits (Unicode Nd, such as the mathematical double-struck digits) as digits, so a
  reply header whose date is written with them is recognised as in Python, while astral numbers that are not decimal
  digits stay word characters only.
- Case-insensitive email matching also treats the long s with `s` and the Kelvin sign with `k`, as `re.I` does.
- Email patterns count and bound code points, not UTF-16 units, so characters outside the BMP next to a
  keyword or inside a `.{0,300}` window behave as in Python.
- `byte[]` states are decoded as strict UTF-8 for detection, and invalid UTF-8 is no text, as in Python;
  serializing one for a prediction throws, as Python's `TypeError` does.
- Route: a blank, whitespace, `C`, `C.UTF-8`, `POSIX`, `und`, `zxx`, `mul` or `.` `lang` falls through to
  detection, and locale codes (`en_US`, `en_US.UTF-8`, ` EN `) normalise as Python does; reasons quote
  caller text with Python's `repr` (non-printable characters escaped).
- Email cleaning: a negative `maxChars` slices as Python does (including the `max_chars * 4` pre-cut);
  U+001C..U+001F count as whitespace, `\b` follows Python's `\w`, and case-insensitive matching treats
  `i`, `I`, `ı` and `İ` as one letter, as `re.I` does.
- Checkpoint temperatures are read as Python does: a numeric string (`"2.5"`, `" 2.5 "`, `"1e1"`) is a
  number, and `true`, `null`, lists, dictionaries and non-numeric strings fall back to 1.0. The load
  warning is one message with Python's text, listing each entry as `name=repr -> applied`.
- `LayaRouterOptions.MaxLoaded` defaults to 2, as Python's `Router(max_loaded=2)` does, so a
  router that alternates two languages no longer reloads a checkpoint on every request.
- Undetermined Latin text uses the router's configured default, including its route reason.
- Language detection counts unlisted scripts, distinguishes mixed-language fields and lines
  (`MixedSegment`), and applies current script, stopword and loanword rules.
- Email cleaning preserves unpunctuated requests before disclaimers, distinguishes prose from
  signatures and reply headers, and handles Portuguese, Spanish and French client markers.
- Oversized questions report the surviving option markers and the actual sequence budget.
- Score legends return the same rendered criterion text shown to the model, including JSON for
  structured levels.
- Golden fixtures regenerated from current Python for all three checkpoints and routing.
- `Calibration.Round4` is exactly Python's `round(x, 4)`: it rounds the exact binary value half to even
  (the old scale-and-round differed on about 2% of values, e.g. `0.00625` and `0.03125`), and keeps
  the sign of a zero result.

### Known gaps

- Python-only opt-in features are not yet ported: the router's hooks and
  calibration binning (`load_calibration`). Batching and engine hooks are ported.
