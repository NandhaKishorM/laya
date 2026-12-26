# Changelog

All notable changes to the `com.convaiinnovations:laya-java` artifact are documented here. The
format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/). Releases are tagged `laya-java-v<version>`.

## [0.1.0] - unreleased

First release: a port of the Laya Python SDK to the JVM, with every expectation recorded by
running the Python package rather than written by hand. **Not yet published to Maven Central** —
see [Installing](README.md#installing).

### Added

- `shield.Shield`, Python's `laya.shield`: `check` / `confirm` / `report` / `save` over `Event` and
  `Answer`, `Event.fromJson`, and state and key files that load in either runtime. Recorded from
  Python in `fixtures/shield.json`. The HTTP endpoints are not ported.
- Per-call `max_len` / `head_max_len` on `Agent.predict`, `Agent.predictBatch` and single
  `Router.predict`, as Python's. A start hook can replace them; a budget that leaves no room for a
  question's options is refused with Python's message.
- The `routing` block on `Router` results: `Prediction.routing()`, `LongPrediction.routing()` and
  `Decisions.Decision.routing()`, set as Python's `Router` sets it.
- `lang_temperatures` at open: `Agent.open(..., langTemperatures)` and
  `AgentConfig.fromModelDirectory(dir, langTemperatures)`. Malformed overrides are refused, and
  replaced values warned about, in Python's words. Behaviour change: a `lang_temperatures` key in
  `rl_agent_config.json` is now ignored, as Python ignores it, so a config carrying the key no
  longer changes temperatures; pass the table to `Agent.open` instead.
- `Metrics`: `eceScore`, `confidenceFromProbs` and `QTYPES`.
- `Router.decide` / `Router.decideBatch`, taking the routing arguments, hooks and token budgets.

- `config.CalibrationFile`, `AgentConfig.withCalibration`, `Agent.loadCalibration`, and
  histogram-binning recalibration in `Decoder.decode`: loads calibration JSON files written by
  Python's `Agent.save_calibration` (UTF-8 with optional BOM, `NaN`/`Infinity` tokens, and
  arbitrary-precision integer literals), validates shape and `binning_map` entries with Python's
  exact refusal messages, clamps out-of-range/non-numeric temperatures into `[0.5, 5.0]` while
  reporting unreachable bucket keys and clamped entries both on `CalibrationFile.Payload.warnings()`
  and via `System.Logger`, replaces the full calibration state (clearing any prior `binning_map`
  when absent or null), and applies `binning_map` to unrounded `answerConfidence` before 4-decimal
  rounding (skipped when a `lang_temperatures` override applies). Parity is pinned against Python
  in `fixtures/calibration_file.json` (221 tests in `CalibrationFileTest`).
- `Agent`: `predict` and `predictBatch` over an exported ONNX checkpoint, with every question for
  a state answered in one batched forward pass. Typed answers — `Answer.Choice`, `Answer.Score`,
  `Answer.Noul` — as a sealed interface, so a choice is not a score at the API boundary.
- Loading a checkpoint (`Agent.open`, `AgentConfig.fromModelDirectory`) refuses an
  `option_layout` other than `"sequential"` or absent, with the Python ONNX runtime's messages, and
  warns about `temperature_by_options` keys no question can ask for, in the checkpoint's table and
  in each `lang_temperatures` override passed at open. `AgentConfig.fromJson` and `fromReader` parse any layout.
- Both ONNX layouts: the fused `laya.onnx` and the split `encoder.onnx` + `head.onnx`.
- SHA-256 digest checks on `Agent.open` (Python's `verify_digests`): pass a map of path to hex
  digest, or set `LAYA_SHA256_DIGESTS`. Files are checked before the config, tokenizer or graph is
  read; a mismatch or unsafe path throws `IllegalArgumentException` and a missing file
  `FileNotFoundException`, with Python's texts. Recorded from Python in `fixtures/digests.json`.
- Per-checkpoint digests on `Router`: `Router.Builder.sha256Digests`, and the nested
  `{model: {path: digest}}` form of `LAYA_SHA256_DIGESTS`, as Python's `sha256_digests`. Both
  factory interfaces gain a `create` overload that receives the map; its default refuses a
  non-empty one. Recorded from Python in `fixtures/router_digests.json`.
- `Usage` and truncation reporting, including which question is blamed for a truncation, and
  `confidence` alongside `answerConfidence`.
- Python-compatible tokenization (BPE and Metaspace, added tokens, normalizers), sequence
  building, collation, answer decoding and calibration.
- `MinConfidence`, Python's `min_confidence`: one threshold or one per option-count bucket, taken
  by `predict` and `predictBatch` on `Agent` and `Router`. The verdicts are on the new
  `Prediction.gate()`, end hooks see them, and a refused value fails before any hook or forward
  pass. `Decisions.decide` hands its threshold to an `Agent` or `Router`, so their end hooks see
  it too. A refused NaN or infinity is now spelled `nan` / `inf`, as Python spells it.
- Question-level `option_order`: `Question.withOptionOrder` shows slot `s` the option
  `order[s]` on `predict`, `predictBatch` and `predictLong`, with probabilities returned in the
  order the question was defined. A non-permutation is refused with Python's message. The order
  is part of `Question.spec()`, so `Router` never shares a forward pass across two layouts;
  `OptionStabilityHook` variants keep it, and a shortlist or tournament that narrows a choice
  drops it with Python's warning. Pinned in `fixtures/option_order.json`.
- `ConfidenceGate`: the opt-in abstention gate. Reports three states — `PASSED`, `ABSTAINED`
  and `UNEVALUATED` — because an answer that carried no usable confidence is not a pass, and a
  boolean cannot say so. Reads `answerConfidence` (what temperature scaling fits) and falls back
  to `confidence` (normalised entropy, a different scale) only when the first is unusable.
  Per-bucket thresholds are supported, since one threshold does not transfer across option
  counts. Unlike the reference it does not mutate the answers — records cannot — so `apply`
  returns a report, and an **ungated** call returns an empty `Optional` rather than a report of
  nulls: the presence of the verdict is how a caller tells "no gate ran" from "everything
  passed".
- `ConfidenceGate.jevConfidence(Answer)`: port of Python's `laya.confidence.jev_confidence`
  (#1699). Computes Jev's choice (`(max(p) - 1/n) / (1 - 1/n)`) and score
  (`max(0, 1 - sum(p_i * |i - mode|) / D)`) confidence metrics bit for bit against CPython 3.12's
  Neumaier compensated `sum()`, ordering score level keys numerically, rescaling on overflow, and
  returning empty for `Answer.Noul` or malformed probabilities. Verified against Python in
  `fixtures/jev_confidence.json`.
- `Agent.predictLong` and `LongPrediction`: questions answered over a state longer than the
  context window. `predict` truncates such a state to one window and drops the rest silently;
  this tokenizes it once, scans it in overlapping windows, scores them in shared graph calls and
  aggregates per question — P(true) is the **max** over windows for a `noul`, and a choice or a
  score takes the single **most-confident** window, so a localized signal is not out-voted by the
  neutral text a long document is mostly made of. Ties take the earliest window. Each answer
  carries the `Window` that decided it, because the probability reported is that window's and not
  a calibrated number for the document.
- Hooks on `Agent.predictLong`, as the reference runs them: installed, process-wide and, through a
  new overload taking a `HookCall`, per-call. One pair covers the scan, and a start hook sees the
  windows as `ctx.states`. A hook that answers gives a result with no window and `windows` 0;
  rewritten states are aggregated without windows; a rewritten question set or token budget that
  leaves less room than a window is refused after the call; an end hook's edited answers lose
  their window. Under `Router.predictLong` the routed agent's hooks now run inside the scan.
  **Behaviour change:** hooks already installed now fire on `predictLong`, and a state that fits
  the room the questions leave is answered in one call (`windows` 1) even when it is longer than
  the default window, which used to scan it.
- `Router.predictLong`: routes as `predict` does, then scans every window on the chosen
  checkpoint with `Agent.predictLong`, with one pair of router hooks around the whole scan. A
  start hook that answers or rewrites the call wins, and scan errors propagate whatever
  `raiseErrors` says. Hooks are typed for `Prediction`, so unlike the reference they do not see
  the windows or the window count, and `truncated` is a flag rather than a count of windows.
  Answers the hooks leave untouched keep their window, and reliability reports they attach are
  on the new `LongPrediction.reliability()`. `windows` is 0 only when no window was scored.
- Per-call hooks on `Router`: `route`, `predict`, `predictLong` and `predictBatch` take a
  `HookCall`, as Python's `hooks`, `on_predict_start`, `on_predict_end`, `hooks_raise` and
  `hooks_timeout`. Its hooks run after the installed ones, `onRoute` included.
- `PredictContext.decision()` and `PredictContext.router()`, Python's `ctx.decision` and
  `ctx.router`. An `onRoute` hook can replace the decision, which `route`, `routeBatch`,
  `predict`, `predictBatch` and `predictLong` then return and use.
- `sequence.WindowPlan`: how a scan over a state longer than one sequence is sized —
  `stateRoom`, `budget` and `batchCap`, ported from `laya.common`. The window is capped at the
  room the questions leave, and at the *smallest* room when several are asked, because a window
  wider than that is re-truncated on the way in: its tail would reach no model while the reported
  span said it did. `Budget` carries the reference's `RuntimeWarning` text as data as well as
  logging it, since every clamp here is a decision the caller cannot otherwise see — their window
  shrinks, their stride shrinks with it, and the forward-pass count can triple.
- `hooks`: the opt-in lifecycle, ported from `laya.hooks`. `Hook` is one interface with six
  default no-op methods — the reference's structural `Hook` protocol and its concrete `BaseHook`
  are the same thing once an interface can carry defaults. `PredictContext` is the per-call,
  mutable state every hook of one call shares: a start hook may rewrite the states, the
  questions and the token budget, or answer the call outright with `ctx.skip(...)`, in which
  case the model never runs; an end hook may replace the results and sees the call's totalled
  `usage` and `elapsedMs`. `HookRegistry` is the per-agent list — `agent.hooks()` — editable
  while the agent is alive and snapshotted per call, with `hooksInstalled` scoping hooks to a
  block. `HookCall` carries per-call hooks and policy overrides. `Hooks` composes the chain —
  **process-wide defaults, then installed, then per-call**, which is a contract and not an
  implementation detail — dispatches it, bounds each hook with an optional deadline, serialises
  it behind a lock when asked, and totals usage. `Agent.predict` and `Agent.predictBatch` run
  it, and so does `Agent.predictLong`.
  Everything above is recorded from the reference in `fixtures/hooks.json`, including what a
  start hook sees, what `skip` does to inference, what a throwing hook does under each policy,
  and how a deadline is spelled in the line an overrun reports.
- Three **deliberate divergences** inside `hooks`, each because a number or a name differed
  between the runtimes where the port claims they do not:
  - A hook that outran `timeout(Duration)` is **cut off from the call**. The deadline bounds the
    WAIT, not the hook and not the request — neither runtime can interrupt a thread that will not
    cooperate — so the abandoned thread is still holding the live, mutable `PredictContext` of a
    call that moved on without it. Measured over 60 calls whose start hook overran a 50 ms
    deadline by 30 ms and then assigned results: 60 of 60 late writes were accepted, and
    `ctx.usage` ended up describing a different answer from `ctx.results` in 60 of 60; in some
    runs the caller itself got the abandoned hook's answer. Every `PredictContext` mutator now
    throws `IllegalStateException` for a thread whose deadline has passed, and the same 60 calls
    disagree 0 times. The reference has the identical hazard and no cheap way to close it. It is
    a narrowing, not a proof: with the overrun cut to 1–5 ms, so that the write and the deadline
    collide, 2 to 17 of 60 late writes still landed. The context's mutable fields are `volatile`
    for the same reason — after `join` expires there is no happens-before edge to the caller.
  - `Hooks.Totals` counts in `long`. Summing per-state `int` usage into an `int` wraps silently —
    three results of 1,000,000,000 input tokens each totalled `-1294967296` — and a Python `int`
    cannot, so the port would have been the only one of the two lying to a metering hook about
    what a call cost.
  - `PredictContext` refuses a null `states` or `questions` **by name**, rather than letting its
    own defensive copy throw a bare `NullPointerException`. Before the hooks were wired in,
    `predictBatch(List.of(), null)` returned an empty list, because the empty-state
    short-circuit ran before anything looked at the questions; the reference refuses a non-dict
    `questions` for an empty batch as much as for any other, so that empty list was this port's
    divergence rather than a ported behaviour.
- The two lines dispatch reports are **greppable across both runtimes**, which they were not.
  A deadline is formatted as CPython's `%g` formats it, so a one-second deadline reads
  `exceeded 1s` and not `exceeded 1.0s` — a whole number of seconds being the common case for a
  deadline — with the rendering recorded per value in `fixtures/hooks.json` rather than typed
  out. And `Hooks.onPredictStart` / `onPredictEnd` return NAMED classes (`_StartAdapter`,
  `_EndAdapter`, the reference's own names), because `getSimpleName()` of the anonymous classes
  they used to return is the empty string: the two advertised low-friction hooks reported
  `laya: hook .on_predict_start failed`, naming nothing, in the one line a swallowed telemetry
  failure leaves. `Hooks.hookName` and `Hooks.seconds` are public so a caller's own `onFailure`
  sink can produce the same text.
- `hooks.OptionStabilityHook` and `hooks.OptionStabilityReport`: opt-in metamorphic option
  reordering and renaming reliability probes, ported from `laya.hooks.OptionStabilityHook` along
  with `makeVariants`, `decideReliability` and `calibrateReliability` (#1703). Reproduces Python's
  CRC32-seeded MT19937 shuffles, duplicate rendered-option suppression (#1493), layout-aware probe
  selection (`AgentConfig.optionLayout()`, defaulting to `"sequential"` when absent), raw
  unrounded `softStability`, and Unicode code-point sorting of `distinctChoices`. Reports are
  attached on `Prediction.reliability()` / `Prediction.reliability(questionId)` (keeping the
  3-arg `Prediction` constructor and `Answer` sealed records unchanged). Recorded from Python in
  `fixtures/option_stability.json`.
- `Agent.using(tokenizer, config, session, modelName)` and `Agent.modelName()`: the checkpoint
  name a hook reads off `PredictContext.model()`. `Agent.open` takes it from the model
  directory's own name, since `rl_agent_config.json` does not carry one.
- `Tokenizer.decode(int[])` and `decode(int[], boolean skipSpecialTokens)`: ids back to text,
  matching the `tokenizers` crate's `ByteLevel`, `Replace`, `ByteFallback`, `Fuse`, `Strip` and
  `Sequence` decoders. Byte-exact against the reference over both shipped checkpoints, including
  201,279 window slices — the shape that cuts a multi-byte character in half, where a decoder that
  agrees on every whole text can still be wrong. Decoding on the multilingual checkpoint is lossy
  by the reference's own behaviour: `Metaspace` prepends its marker and the round trip gains a
  leading space, which this port reproduces rather than corrects.
- `lang.LanguageDetection`: script and language detection, the eight public fields and the
  fourteen intermediate steps the reference exposes.
- `Presets`: the five preset question sets, compared against the reference word for word.
- `Router`: checkpoint selection with its reason strings, plus a load-and-evict lifecycle with
  leases, so a checkpoint in use is never closed under a caller.
- `Router.register`, `unregister` and `registered`: checkpoints of the caller's own, served by name
  beside the built-ins, with the reference's refusals. A name replaced or removed while it is
  loading still answers the callers already waiting, is never cached, and its session is closed
  after its last user. `RouteDecision.modelName`, `Lease.modelName`, `loadedNames`, `resolve`,
  `Builder.register`, `defaultModel` and `registeredAgents` go with them.
- `Router.routeBatch`: Python's `route_batch`, one decision per request with `onRoute` for each and
  no checkpoint loaded. `route` and `routeBatch` take `explain`, which adds
  `Analysis.diagnostic()` (also from `LanguageDetection.analyseExplained`): the rule that decided
  and, for a line or field, where it was. `predictBatch` can report what `sortByLength` did through
  `Router.BatchDiagnostics`, Python's `diagnostics`. Recorded from Python in
  `fixtures/route_batch.json`.
- `Shortlist`: cosine ranking over a caller's embedder, with an LRU cache and numpy's tie order.
- `Shortlist.predictTournament`: elimination rounds over a large choice, a port of
  `predict_tournament`, with no embedder.
- `LayaEmail`: `cleanEmailBody` and `emailState`, with the English, Portuguese, Spanish and French
  marker sets, and `emailQuestions` re-exported from `Presets`.
- `Decisions`: schema-driven decisions — `decide` and `decideBatch` over a JSON schema. An
  `enum` or `const` becomes a `choice`, a `boolean` a `noul`, a bounded `integer`/`number` a
  `score`; `anyOf`/`oneOf` with one non-null branch is unwrapped (pydantic's `Optional`), a
  one-item `allOf` is unwrapped with the outer keys on top, and a local `$ref` is inlined. The
  answers come back as the schema's **values** — the choice's value, not the label it was shown
  under — a score as `minimum + argmax(probabilities)`, and a `noul` as `>= 0.5`, so exactly
  `0.5` is true. A field below `minConfidence` is `null` and a field that was never answered is
  **absent**, because "not believed" and "not asked" are different outcomes. Anything that
  cannot be answered from a fixed option set is refused with a `SchemaException` naming the
  path. Unlike the reference, the gate is not re-implemented: `decide` reads
  `ConfidenceGate`'s report, so the value a caller acts on and the state the gate reports cannot
  drift apart. Only the JSON-schema path is ported — there is no pydantic on the JVM.
- `BatchPredictor`: the batching half of `Predictor`, implemented by `Agent`. The reference
  raises `TypeError` when a runner has no `predict_batch`; here a runner that cannot batch does
  not compile, because looping `decide` N times behind the caller's back is the one thing
  neither wants to do silently.
- `Predictor`: one interface satisfied unchanged by both `Agent` and `Router`.
- `json.PythonJson`: CPython's `repr` and `%.0f`, which the router's reason strings are built from.
- `scripts/prepare_checkpoint.py`: a pinned download and export, writing the two directories
  `Agent.open` takes. See [MODELS.md](MODELS.md).

### Fixed

- `ConfidenceGate`: avoid `NullPointerException` when `Answer.Choice` or `Answer.Score` carries
  `null` probabilities in `optionBucket` (returning `Optional.empty()` so `resolve` and
  `apply(answers, Map)` fall back to `"default"` and then `0.0`, matching Python's
  `_option_bucket`) and when a per-bucket threshold map in `checkMinConfidenceMap` contains a
  `null` value (throwing `IllegalArgumentException` with Python's exact message
  `"min_confidence must be a float in [0.0, 1.0], got None"`) (#1769).
- `CalibrationFile.apply`: accept boxed `Integer`, `Short`, `Byte` (widened to `Long`) and `Float`
  (widened to `Double` via `(double) f`) wherever `Long` and `Double` are accepted — across
  `version`, `temperature`, `temperature_by_options`, `binning_map` `bins`/`values`, and
  type-name error reporting — while keeping `Boolean` rejected and preserving all results and
  error messages for `Json.parsePython` outputs (#1771).
- `AgentConfig.clampTemperature`: parse string temperatures with `CalibrationFile.tryParsePythonFloat`
  (now package-private) instead of `Double.parseDouble(s.trim())`, matching Python's `float(s)`
  grammar across `temperature`, `temperature_by_options`, and `lang_temperatures` — refusing
  Java-only literals (`"2.0f"`, `"2.0d"`, `"3.5D"`, `"0x1.8p+0"`) while accepting Python's
  underscores (`"1_2"`, `"2.5_0"`, `"2.5e0_1"`), Unicode whitespace (`"\u00a02.5\u00a0"`,
  `"\u20072.5"`, `"\u3000 2.5"`), and Unicode decimal digits (`"٢.٥"`) (#1773).
- `Router.predict`: forward the token and head budgets a Router-level start hook sets through
  `ctx.maxLen` / `ctx.headMaxLen` to the agent, as `Router.predictBatch` and Python's
  `Router.predict` already do, so a state over the hook's budget is truncated and reported as such
  (#1775).
- `OptionStabilityHook.seedOf` / `PythonJson.repr(Object)`: seed non-string states from Python's
  `repr(state)` via a new public `PythonJson.repr(Object)` (covering `Map`, `List`, arrays,
  `String`, `Boolean`, `null`, integral numbers, and floats including `nan`/`inf`/`-inf` and
  scientific notation, with `String.valueOf` fallback for non-JSON objects) instead of
  `PythonJson.dumps(state)`, restoring bit-for-bit variant-shuffle parity with Python on
  single structured states without an explicit seed (#1738). Also consolidated
  `CalibrationFile.pyRepr` onto `PythonJson.repr(Object)`.
- `Decisions`: keep out-of-long-range integer `minimum`/`maximum` bounds exact with `BigInteger`
  in `scoreField` and `Plan.project`, widening `Decisions.Field.minimum` to `Number` (`Long` when
  a value fits in 64-bit signed range, `BigInteger` otherwise) so generated score instructions,
  criteria labels, `maximum < minimum` and `MAX_SCORE_LEVELS` span refusal messages, and projected
  score values match Python's arbitrary-precision ints (#1740).
- `Decisions.Plan.project`: omit fields with unusable `noul` or `score` answers to match Python's
  `_project` + `_answer_number` — non-finite `noul` (`NaN`, `±Infinity`), non-finite `score`
  without probabilities (previously threw `IllegalArgumentException`), any `null` or non-finite
  probability on a canonical integer key, and probability maps with no canonical integer keys
  (`key == str(int(key))`) — and run score `argmax` over the canonical integer keys (earliest
  index wins ties) instead of walking `0..size-1` (#1742).
- `Decisions.decide` / `Decisions.decideBatch`: validate `minConfidence` (both scalar and
  per-bucket map overloads) right after the schema/questions check and before planning or invoking
  the runner, matching Python's `laya.structured.decide` / `decide_batch` validation order so bad
  thresholds never pay for a forward pass and take precedence over `SchemaException` (#1744).
- `UnicodeTables.pythonLower`: apply CPython's contextual Greek Final_Sigma rule
  (`handle_capital_sigma` in `Objects/unicodeobject.c`) for `U+03A3` using generated
  `_PyUnicode_IsCased` and `_PyUnicode_IsCaseIgnorable` range tables, so word-final capital sigma
  lowercases to `ς` (`U+03C2`) instead of `σ` (`U+03C3`), and fix the method's Javadoc (#1746).
- `Shortlist.CachedEmbedder`: narrow freshly embedded values to float32 before caching and
  returning (`(double) (float) x`), replacing any value that is non-finite after narrowing
  (including finite doubles outside float32 range such as `1e300`) with `0.0`, matching Python's
  `cached_embed_fn` bit for bit (#1748).
- `Router` hooks match Python. `onRoute` sees the state, the questions and the decision, with no
  `model()`. `predictBatch`
  routes every request before composing the predict hooks, so a routing or load failure reaches
  no `onError` or `onPredictEnd`, and a null request fails after the ones before it were routed.
- A zero or negative `hooks_timeout` is refused with Python's text. On a `HookCall` it is now
  refused by the call it is passed to, as in Python, not when the `HookCall` is built.
- `LayaEmail`: the `DISCLAIMER_HINT` prefilter matched `exclusiv` instead of `exclusi`, so French
  `usage exclusif` disclaimers were skipped before `DISCLAIMER` could run (#1709).
- `AgentConfig.resolveLangTemperatures`: treat any Python-falsy `temperature_by_options` value
  (`null`, `false`, `0`, `0.0`, `-0.0`, `""`, `[]`, `{}`) as an empty map to match Python's
  `cfg.get("temperature_by_options") or {}`, while continuing to refuse truthy non-mappings
  (#1711).
- `Json.parse`: enforce the JSON number grammar (`-?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][-+]?[0-9]+)?`)
  in `readNumber()` instead of accepting any run of sign/digit/dot/exponent characters that
  `Long.valueOf` or `Double.valueOf` would parse (refusing leading zeros like `01`, leading `+`,
  leading/trailing dots like `.5` and `0.`, and incomplete exponents like `1e` / `1e+`), and count
  only digits (excluding a leading `-`) against the 4,300-digit integer cap to match CPython's
  `int_max_str_digits` (#1713).
- `OptionStabilityHook`: sum variant supports for `soft_stability` using CPython 3.12's Neumaier
  compensated float summation (`decode.PythonSum.sum`, shared with `ConfidenceGate.jevConfidence`)
  instead of a naive loop, preventing boundary triage flips such as supports `[0.9, 0.8, 0.7]` at
  `accept=0.8` (`0.7999999999999999` / `VERIFY` in Python vs `0.8000000000000002` / `ACCEPT`
  under naive addition) (#1736).

### Testing

- 1,328 tests **run** with both shipped checkpoints present (1,334 registered,
  6 aborted), and 917 **run** with no checkpoints at all
  (934 registered, 17 aborted). Both counts are tests that actually
  executed, not tests that were registered: a `@TestFactory` that aborts by assumption still
  appears in the report, so the two kinds of number are not comparable and mixing them overstates
  whichever one is the smaller. Measured on JDK 17; the aborted ones need a checkpoint, and the
  end-to-end golden additionally needs a traced graph.
- `typed-decisions` is covered end to end by `TypedDecisionsParityTest` against
  `fixtures/typed_decisions.json`: **14 tests** with the checkpoint present — nine single-state
  cases spanning all four fine-tuned workflow signatures, three batch configurations, and two
  checks on the weights themselves. Four of the 14 register without a checkpoint and one of those
  passes there, since the workflow-signature check reads only the fixture.
- That second pair of checks is not ceremony, and it was not load-bearing either until now.
  `typed-decisions` is fine-tuned from `english` and ships its `tokenizer.json` byte for byte and
  the same encoder, so opening the english checkpoint against the typed graph raises nothing and
  answers. Measured with the english checkpoint symlinked in as `typed-decisions/`: **11 of the
  13 tests passed** under that pairing — every single-state case but `over-budget`, and all three
  batch configurations, so the batch factory contributed nothing to the defence. The config check
  did NOT run "before any probability is compared": JUnit 5 orders nothing by default and the
  class shares one agent, so it ran ninth of thirteen, after all eight probability comparisons.
  It is asserted on the shared agent as it is opened now, so a mispairing fails every case that
  touches the weights and both factories fail to register at all — measured, the same pairing now
  yields 4 tests, 3 failed, and the cell's exact `min-tests` floor fails on the count as well.
  `@Order` puts the named check first in the report to match.
- What actually separates the two checkpoints is narrower than that section used to imply. Their
  `temperature_by_options` tables are **identical** — every key, every digit, `choice:11+` at
  0.10058280825614929 included — so the bucket keyset assertion, the per-bucket loop, the raw
  value and the `TEMP_MIN` clamp all pass unchanged under the wrong checkpoint. Only `max_len`
  (1024 against 512), `head_max_len` (256 against 192) and the fitted `temperature` triple
  discriminate. The triple never reached a forward pass, because every recorded question landed
  in a bucket both files ship, so `unbucketed-score` was added: a six-level score question, which
  `temp_bucket` maps to `score:6-10`, a bucket neither checkpoint ships. The lookup misses and the
  fitted `temperature[QTYPE_SCORE]` is what scales it — 1.0374 here against 1.2514 on english.
- The golden records the `.laya-revision` stamp the graph was exported under, so a `HF_REVISION`
  bump cannot re-record this family in silence: `gen_fixtures.py --check` is what notices.
  `predict.json` still records none — regenerating it needs the multilingual graph.
- Every expectation is **generated from the Python package**, never written by hand:
  `laya-java/fixtures/*.json`, regenerated by `scripts/gen_fixtures.py` and gated by `--check` in
  CI so a change to `laya/` that moves a recorded contract shows up here rather than as drift.
- The compiled-in Unicode tables are checked by a **sha256 over all 1,114,112 code points** per
  property, so they are proven exhaustively rather than on the cases someone thought to write.
- Seven CI lanes: build plus model-free tests, the same tests on JDK 17, 21 and 24 — three
  different Unicode versions, 13.0, 15.0 and 16.0 — and three parity cells split by whether they
  need a traced graph, and then by which checkpoint that graph was traced from. A graph is
  traced from exactly one checkpoint and carries its weights, so the cells cannot share one.
- `-PtestJavaVersion` runs the tests on a different JDK from the one the classes are compiled
  for, because the toolchain pins the compiler to 17 and a lane that merely installs another JDK
  tests the same thing twice.
- Three guards against a suite that is green because it tested nothing. A fixture section that
  emptied used to produce a `@TestFactory` with no tests in it, which JUnit does not fail, so
  `HooksTest.section` now refuses an empty or missing section and names it — the count floor
  alone was not enough, because with the smallest section emptied the `build` lane ran 793
  against a floor of 794 and caught it by exactly one test while the `jdk-matrix` lane, one test
  higher, landed exactly ON 794 and exited 0. The two lanes now carry floors one apart for that
  reason. A recorded value with no Java counterpart used to fall into the branch that asserts
  only about the reference, so a representable addition stopped testing Java silently; the
  timeout factory now fails on a value it has been told nothing about. And the process-wide
  default hooks are cleared after every test in the module by an auto-registered
  `DefaultHooksIsolation` extension, rather than by two classes remembering to — pinned by a
  class that deliberately does not remember.
- That matrix earned itself on its first run. The JDK 21 cell failed where 17 and 24 passed,
  because `Character.isLetter` on Unicode 15.0 agrees with CPython 15.0 EXACTLY, and a test had
  asserted that the JDK disagrees. Catching up is not a reason to drop the table -- it is the
  reason the table exists, since the agreement is two version numbers lining up by accident and
  un-happens on the next release in either direction. The assertion is now the version-independent
  one, and whether a given JDK agrees is recorded rather than required.

### Known limitations

- Not implemented: the `laya-java-client` HTTP module, Android.
- `CalibrationFile` validates the calibration schema `version` identically to Python, but does not
  emit Python's version-2 checkpoint-identity warning (`_warn_if_identity_mismatch`) because
  `laya-java` has no equivalent of Python's `model_id_or_path`/`subfolder` string.
- `AsyncHook` is not ported, and will not be. It exists in the reference to finish a coroutine
  from synchronous code; a JVM method call is already synchronous, so a hook that wants
  asynchronous work composes it and blocks on it in one line. Porting the wrapper would mean
  choosing a future type for every caller and owning a thread pool to await on.
- `Hooks.withoutDefaultHooks` is a `ThreadLocal` where the reference's `_SKIP_DEFAULTS` is a
  `contextvars.ContextVar`. A `ContextVar` is copied into an asyncio task; a `ThreadLocal` is
  not inherited by a thread started inside the scope. Nothing here dispatches hooks off the
  calling thread, so there is nowhere for it to bite today.
- A timed-out hook keeps running, on both runtimes: neither Java nor Python can interrupt a
  thread that will not cooperate, so the deadline bounds the request and not the process.
- `typed-decisions` is routable — `Router` knows it and resolves its aliases — but has no recorded
  end-to-end fixtures. The routing decision is tested; a forward pass against that checkpoint is
  not.
- Only `invoice_processing`'s trained question schema is in this repository, so the other three
  typed-decisions workflows are recorded by their question-id signature with instruction text
  written for the fixture. The ids are what routing reads and the text is recorded verbatim, so
  the forward pass is real; the trained wording is not claimed to be.
- The softmax is computed in `double` where Python computes it in float32, as `laya-ts` and
  `laya-dotnet` also do. Over 200,000 random logit rows the four-decimal probabilities differ on
  88 of them. Rounding, by contrast, is exact: `BigDecimal` at scale 4 with `HALF_EVEN` is
  Python's `round(v, 4)` on Python's operand.
- Float `repr` spelling diverges from CPython on 218 of 1.7M doubles, in the branch that chooses
  scientific notation. It reaches a reason string, never a number.
- Seven tokenizer behaviours are implemented but unexercised, because no shipped checkpoint
  declares them: declared added-token ids, duplicate merge ranks, `end_of_word_suffix`,
  `prepend_scheme: "first"`, the `single_word` fallback, `model.dropout` and `truncation`.

### Where Java is not Python, and what it cost

Recorded here because each one was a defect first and a lesson second.

- `\p{L}` and `\p{N}` in `java.util.regex` follow **the JDK's** Unicode version, so the
  pre-tokenizer returned different token ids from the same jar on different JDKs — Corretto 17
  carries Unicode 13.0 and Corretto 24 carries 16.0, and they disagree on 9,917 code points. The
  classes are recorded from the reference tokenizer and compiled in, and the pattern is a scanner
  over them.
- `truncate_left = isinstance(state, list)`. A conversation serialises newest-last, so passing a
  literal `false` showed the model the *opening* of an oversized conversation and discarded the
  current turn. `usage` was byte-identical either way.
- Python's `str.strip()` takes U+0085, U+00A0, U+2007 and U+202F; `String.trim()` does not. The
  gap routed `"en"` plus an ideographic space to the multilingual checkpoint while the reason
  string still said the caller asked for English.
- Python's `\s` is 29 code points and Java's is 6, or 25 under `UNICODE_CHARACTER_CLASS`; Python's
  `\d` is Nd and Java's follows the JDK. Both are built from the recorded tables.
- Python slices a `str` by **code point**, and a negative index drops the tail rather than
  returning nothing. `substring` does neither.
- `Double.compare` ranks NaN as the largest double; `np.argsort` puts it last. In a shortlist that
  does not merely misreport a score, it changes which labels survive the cut.
- `%.0f` and `round()` are half-to-**even** in CPython; `String.format` and `Math.round` are
  half-up.
- A Java `finally` that throws **replaces** the pending exception, where Python's re-raises the
  original. The reference's hook wrapper goes out of its way to stop a failing end hook masking
  the failure it was observing, so the end-hook stage here is written out longhand rather than
  put in a `finally`, and the hook's failure is attached with `addSuppressed` where the
  reference chains it onto `__context__`.

[0.1.0]: https://github.com/NandhaKishorM/laya
