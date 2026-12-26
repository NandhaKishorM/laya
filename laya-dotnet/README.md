# Laya for .NET

**Laya's System 1 decision engine for .NET.** This is a .NET port of the
[Laya Python SDK](https://github.com/NandhaKishorM/laya/blob/main/README.md) (the `laya` package on PyPI, from this repository). It reproduces
the Python inference path (the same tokenization, sequence building, calibration and answers),
verified against golden outputs recorded from the Python code (`tests/Laya.Tests/golden`), but
runs on [ONNX Runtime](https://onnxruntime.ai/) instead of PyTorch, so **no Python process runs
at runtime**. What is not ported yet is listed under [Not in v1](#not-in-v1).

You ask typed questions (`choice`, `score`, `noul`) about any state (text, an email, a ticket or a
JSON-shaped object), and they are answered in **one non-autoregressive forward pass** with
calibrated probabilities. It generates no text, so there is nothing to parse and nothing to
hallucinate.

| | |
|---|---|
| Package | **[`Laya.Onnx`](https://www.nuget.org/packages/Laya.Onnx) 0.1.0** (namespace `Laya`), versioned separately from the Python package |
| Target | **.NET 10** (`net10.0`) |
| Checkpoints | **multilingual** (`mmBERT-base`, 322M, 1024-token, 100+ languages), **english** (`ModernBERT-large`, 421M, 512-token, English-optimized), **typed-decisions** (`ModernBERT-large`, 421M, 1024-token, fine-tuned on four typed-decisions workflows). Default is `multilingual`. |
| Model format | **ONNX** (opset 18, weights in an external-data sidecar), exported from the official PyTorch checkpoints with [`tools/export_onnx.py`](https://github.com/NandhaKishorM/laya/blob/main/laya-dotnet/tools/export_onnx.py). See [MODELS.md](https://github.com/NandhaKishorM/laya/blob/main/laya-dotnet/MODELS.md). |
| Runtime | `Microsoft.ML.OnnxRuntime` 1.30 (CPU by default; CUDA and DirectML execution providers with the matching ORT package) |
| Tokenizer | [`Tokenizers.DotNet`](https://www.nuget.org/packages/Tokenizers.DotNet), a binding to the same Rust HuggingFace `tokenizers` library Python uses. Its token streams match Python's because it runs the same code, not a reimplementation. |
| Native RIDs | `win-x64`, `linux-x64`, `linux-arm64`, `osx-x64`, `osx-arm64` |

---

## Contents

- [Installation](#installation)
- [Getting the model](#getting-the-model)
- [Quickstart](#quickstart)
- [Writing questions](#writing-questions)
- [Supplying state](#supplying-state)
- [Long prediction](#long-prediction)
- [Batch prediction](#batch-prediction)
- [Hooks](#hooks)
- [Structured decisions](#structured-decisions)
- [Option stability](#option-stability-optionstabilityhook)
- [Reading results](#reading-results)
- [Confidence gating](#confidence-gating)
- [Built-in presets](#built-in-presets)
- [Hosting: lifetime, threading, DI](#hosting-lifetime-threading-and-dependency-injection)
- [Routing, language detection, email and shortlist](#routing-language-detection-email-and-shortlist)
- [Shield](#shield)
- [API reference](#api-reference)
- [Errors](#errors)
- [Performance](#performance)
- [Tests](#tests)
- [Not in v1](#not-in-v1)
- [Known gaps](#known-gaps)

---

## Installation

The package is published on NuGet as **`Laya.Onnx`**:

```bash
dotnet add package Laya.Onnx --version 0.1.0
```

Or reference the project from a clone of this repository:

```bash
dotnet add reference path/to/laya-dotnet/src/Laya/Laya.csproj
```

The package and assembly are named `Laya.Onnx`, but everything lives in the `Laya` namespace. The tokenizer abstraction is in `Laya.Tokenization`.

```csharp
using Laya;
```

---

## Getting the model

This SDK runs **ONNX** models (opset 18), in either of two artifact layouts. The
**fused** layout — this repo's own `export_onnx.py` — is a `model.onnx` graph with its weights in
a `model.onnx.data` sidecar beside it, plus `rl_agent_config.json` and `tokenizer/`. The
**split** layout — produced by `laya-ts`'s exporter — is an `encoder.onnx` and `head.onnx`
pair, each with its own `.data` sidecar when that graph's weights exceed the protobuf limit,
plus the same `rl_agent_config.json` and a root-level `tokenizer.json`. No Python is needed at
runtime for either; Python (or, for the split layout, `laya-ts`) is used once, to export the
model from the published PyTorch checkpoint.

The engine auto-detects which layout a directory holds — nothing in the API asks you to choose
one. Point it at a checkpoint directory with `LayaEngine.FromDirectory(...)`,
`LayaOptions.ModelDirectory` or `LAYA_ONNX_ROOT`, as in the [Quickstart](#quickstart).

See [MODELS.md](https://github.com/NandhaKishorM/laya/blob/main/laya-dotnet/MODELS.md) for exporting the ONNX model step by step (both layouts), where the
engine looks for it, and downloading.

---

## Quickstart

```csharp
using Laya;

using var engine = LayaEngine.FromDirectory(@"C:\models\laya-multilingual");

// 1. State: a string, or any dictionary/list shape. Insertion order is preserved.
var state = new Dictionary<string, object?>
{
    ["from"] = "user@acme.com",
    ["subject"] = "Duplicate charge on invoice #4411",
    ["body"] = "Hi, we were billed twice for March. Please refund the duplicate today "
             + "or we will cancel our plan.",
};

// 2. Typed questions, keyed by an id you choose.
var questions = new QuestionSet
{
    ["department"] = Question.Choice(
        "Which department should handle this request?",
        ("billing", "invoices, payments, refunds"),
        ("technical", "bugs, outages, system errors"),
        ("sales", "pricing, new contracts"),
        ("other", "everything else")),
    ["urgency"] = Question.Score(
        "How urgent is this request?",
        "not urgent", "soon", "critical deadline or blocking issue"),
    ["churn_risk"] = Question.Noul("Does the user threaten to cancel or leave?"),
    ["refund_requested"] = Question.Noul("Does the user explicitly request a refund?"),
};

// 3. One batch, one forward pass, every question answered.
LayaResult result = engine.Predict(state, questions);

Console.WriteLine(result["department"].AsChoice().Choice);       // billing
Console.WriteLine(result["urgency"].AsScore().Score);            // 1.8974
Console.WriteLine(result["churn_risk"].AsNoul().Value);          // False
Console.WriteLine(result["refund_requested"].AsNoul().Value);    // True

// 4. The same questions work in any language, with no router.
var hindi = engine.Predict(
    new Dictionary<string, object?> { ["body"] = "मार्च का बिल दो बार लिया गया, कृपया रिफंड करें।" },
    questions);
Console.WriteLine(hindi["department"].AsChoice());               // billing (0.995 confidence)
```

The runnable version of this code is in [`samples/Laya.Sample`](https://github.com/NandhaKishorM/laya/blob/main/laya-dotnet/samples/Laya.Sample/README.md):

```bash
dotnet run --project samples/Laya.Sample -- --model-dir "<artifact dir>"
```

---

## Writing questions

There are three primitives. Each one is built with a static factory on `Question`.

| Primitive | Factory | Answer type | Output | Typical uses |
|---|---|---|---|---|
| **`choice`** | `Question.Choice(...)` | `ChoiceAnswer` | top label, probability per option, confidence | department routing, intent, topic |
| **`score`** | `Question.Score(...)` | `ScoreAnswer` | expected level on an ordinal scale, distribution, confidence | urgency, frustration, harm severity |
| **`noul`** | `Question.Noul(...)` | `NoulAnswer` | calibrated P(true) from 0.0 to 1.0 | phishing, spam, jailbreak, churn risk |

### Choice

```csharp
// Labels with descriptions: (label, description) tuples.
Question.Choice("Which team should handle this?",
    ("billing", "invoices, payments, refunds"),
    ("technical", "bugs, outages"),
    ("other", null));                 // null or "" means no description

// Bare labels, with no descriptions.
Question.Choice("What is `prompt` about?", "coding", "writing", "other");

// Any ordered sequence of label/description pairs, for example built at runtime.
IEnumerable<KeyValuePair<string, object?>> options = LoadLabelsFromDb();
Question.Choice("Which intent is this?", options);
```

- **Labels are positional.** The model scores one marker token per option, in order, so the order
  you declare options in is the order they are scored in. Every collection in the SDK preserves
  insertion order for this reason. Don't pass options through a plain `Dictionary<,>`, because its
  enumeration order is not guaranteed.
- A duplicate label throws `ArgumentException`. Python would silently merge duplicates into one
  option. An empty option list also throws.
- Descriptions are `object?`. Strings are used as written. Any other value (a number, a list, a
  dictionary) is rendered as JSON. `0` and `false` are real descriptions and are rendered.
- All options share a fixed head budget (`Config.HeadMaxLen`: 256 tokens on `multilingual` and
  `typed-decisions`, 192 on `english`). Each option is capped at 48 tokens, and with many options
  each one is squeezed further. If the options can't fit at all, `Predict` throws instead of
  answering a truncated question. Past about 20 options, labels start to blur together. Split the
  question into a coarse one and a fine one.

### Score

```csharp
// Levels from lowest to highest. The answer is an expected level index: 0 .. levels-1.
Question.Score("How frustrated does the customer sound?",
    "calm and neutral",
    "concerned but civil",
    "clearly annoyed",
    "very angry or using strong language");

// Or from any sequence.
Question.Score("How severe is this?", severityLevels);
```

Levels are `object?`. They are rendered as `level 0: …`, `level 1: …` and so on. At least one level
is required.

### Noul (yes/no)

```csharp
Question.Noul("Does the user explicitly request a refund?");

// Optionally replace the default "no, the statement does not hold" /
// "yes, the statement holds" wording for each side.
Question.Noul(
    "Is this email a phishing or scam attempt?",
    ifFalse: "a legitimate email",
    ifTrue:  "phishing, scam, or fraud");
```

### Option order

Every question type can carry an `OptionOrder`, Python's `option_order`: a permutation of the option
indices saying which option goes in which slot. Slot `s` shows option `OptionOrder[s]`. Answers still come
back in your own option order: the model's row is read in slot order and scattered back before the answer
is built, so `Choice`, `Probabilities` and `Score` mean what they always did. Use it to counter the
encoder's preference for the first or last slot, for example by asking the same question under a few
rotations.

```csharp
// Slot 0 shows "sales", slot 1 "billing", slot 2 "technical".
var q = Question.Choice("Which team?", "billing", "technical", "sales").WithOptionOrder(2, 0, 1);
Question.Score("How urgent?", "low", "mid", "high").WithOptionOrder([2, 0, 1]);
Question.Noul("Is it spam?").WithOptionOrder(1, 0);   // slot 0 shows "true", slot 1 "false"
```

The order needs `n` entries, each of `0..n-1` once: `n` is the number of choice options, score levels, or 2
for a noul. It is checked when the question is answered (`Predict`, `PredictBatch`, `PredictLong`), not
when it is built, and an invalid one throws `ArgumentException` with Python's text, naming the question:
`question 'dept': 'option_order' must be a permutation of range(3) -- one slot per option, each option
once -- got [0, 0, 1]`. `LayaShortlist.Predict` drops the order of a choice it narrows (with one warning
naming the question) because it no longer fits the kept labels; a choice it forwards whole keeps it. The
router's batch grouping treats a different order as a different question set. Questions are copied by
`WithOptionOrder`; the original is unchanged.

### Noul labels

A noul question normally shows the model `false: no, the statement does not hold` and `true: yes, the
statement holds`. `WithLabels` ports Python's `labels` key and swaps the words `false` and `true` for your
own, so the options read `<label>: <wording>`:

```csharp
Question.Noul("Is the reply polite?").WithLabels("B", "A");
// B: no, the statement does not hold
// A: yes, the statement holds
Question.Noul("Is it spam?", ifFalse: "a real message", ifTrue: "junk").WithLabels(" ham ", "spam");
// ham: a real message
// spam: junk
```

Only the text the model reads changes. The labels keep their false/true meaning, so the answer is still
P(true); the temperature and `min_confidence` buckets (`noul:2`) and `OptionOrder` do not look at them, and
under an `OptionOrder` each label stays with its option. Both labels are stripped (Python's `str.strip`)
and must be non-empty and different once stripped. Like `OptionOrder`, they are checked when the question is
answered, not when it is built, and a bad pair throws `ArgumentException` with Python's text, naming the
question: `question 'risk': noul labels must map exactly 'false' and 'true' to distinct non-empty strings`.
A `null` label is Python's non-string value and fails the same way. (Python's other label errors, a
missing or extra key and `labels` on a non-noul question, cannot be written with typed questions.) The
router's batch grouping treats different labels, padding included, as different question sets.
`WithoutLabels()` returns the question to the defaults; the original is never changed.

### Instructions

`instructions` is `object`, not `string`. A string is used exactly as written, which is what you
normally want. Any other value is serialized as JSON with non-ASCII characters kept as written,
matching the Python SDK's behavior with non-string instructions. Refer to state fields in backticks
(`` `body` ``), as the presets do.

### QuestionSet

`QuestionSet` is an insertion-ordered map from question id to `Question`. Answers come back in the
same order.

```csharp
var questions = new QuestionSet
{
    ["spam"] = Question.Noul("Is this spam?"),          // indexer: add, or replace in place
};
questions.Add("urgency", Question.Score("How urgent?", "low", "high"));  // throws on a duplicate id
questions["spam"] = Question.Noul("Is this bulk marketing?");            // keeps its position

questions.Count;               // 2
questions.Ids;                 // ["spam", "urgency"]
questions.ContainsId("spam");  // true

// Build one from any ordered sequence, for example to combine presets.
var combined = new QuestionSet(LayaPresets.Guard().Concat(LayaPresets.Moderation()));
```

Ids must be non-empty. Re-assigning an existing id with the indexer replaces the question and keeps
its position. `Add` throws instead.

---

## Supplying state

`Predict(object? state, QuestionSet questions)` accepts:

| State | How it is rendered |
|---|---|
| `string` | used as written |
| `IDictionary`, `IEnumerable<KeyValuePair<string, object?>>` | a JSON object, in the dictionary's enumeration order |
| `IList` (arrays, `List<T>`, conversation turns) and tuples (`ValueTuple`, `Tuple`) | a JSON array; only an `IList` is left-truncated when over budget, as Python truncates a `list` (a tuple keeps its start) |
| a set, a `Queue<T>`, a LINQ iterator or any other non-list enumerable | **not accepted**: serializing it throws `JsonException`, as Python's `json.dumps` rejects a set or a generator. Pass `ToList()` / `ToArray()` |
| `null`, `bool`, integer types, `BigInteger`, `double`, `float`, `decimal` | the JSON scalar |

Serialization matches Python's `json.dumps` byte for byte (`", "` / `": "` separators, float
formatting like Python's `repr`, non-ASCII kept as written). This makes the prompt identical to the
one the Python SDK builds. Nesting is allowed.

```csharp
engine.Predict("My payment failed twice", questions);                      // plain text

engine.Predict(new Dictionary<string, object?>                             // an object
{
    ["subject"] = "Refund",
    ["amount"] = 42.5,
    ["tags"] = new[] { "billing", "vip" },
}, questions);

engine.Predict(new[]                                                       // a conversation
{
    new Dictionary<string, object?> { ["role"] = "user", ["content"] = "Cancel my plan" },
    new Dictionary<string, object?> { ["role"] = "agent", ["content"] = "May I ask why?" },
}, questions);
```

- **POCOs and anonymous types are not supported.** A value with no JSON equivalent throws
  `System.Text.Json.JsonException`, as Python raises `TypeError`. Convert records to a dictionary
  first. Circular references also throw.
- Use an insertion-ordered dictionary (`Dictionary<,>` built by adding keys, or a `List` of
  `KeyValuePair`) when key order matters. The serialized order is part of the prompt.
- A long state is **truncated from the end**. The state gets whatever the question head leaves of
  `Config.MaxLen` (1024 tokens on `multilingual` and `typed-decisions`, 512 on `english`). Put the
  most important fields first.
- A literal `<mask>` anywhere in state, instructions or options is replaced with a space, so user
  input can't forge a marker token.

---

## Long prediction

`Predict` keeps only the state tokens that fit one sequence. To scan an entire long document,
use the port of Python **`ONNXAgent.predict_long`** (there is no long-prediction API in `laya-ts`):

```csharp
LayaResult result = engine.PredictLong(document, questions, batchSize: 2);
Console.WriteLine(result.Usage.Windows);
if (result["churn_risk"].Window is { } deciding)
    Console.WriteLine($"window {deciding.Index}: tokens {deciding.TokenStart}..{deciding.TokenEnd}");

// The router routes the original document once, then scans it on that checkpoint.
using var router = new LayaRouter();
LayaResult routed = router.PredictLong(document, questions, model: "english", batchSize: 2);
```

- `window` is a state-token count, defaulting to `max(64, max_len - head_max_len - 8)`,
  capped at the smallest state budget left by the questions. `stride` defaults to half the
  effective window (at least 1). Nonpositive values select the defaults, as in Python.
- Tokens are decoded back to text and scored as ordinary states, with the same overlapping
  windows and re-tokenization as Python. `batchSize` caps windows per forward pass; without
  a positive cap they share a run, except for Python's automatic cap when a small window
  multiplies the batch by more than 2x.
- `noul` takes the greatest rounded P(true). `choice` and `score` take the greatest rounded
  `AnswerConfidence`. Ties use the first window. The complete deciding answer (including
  probabilities, score legend and action) is preserved; it is **not** a calibrated probability
  for the whole document.
- `Answer.Window` reports zero-based index, start/end offsets into the original tokenized state
  (end exclusive), and total window count. A state that fits the room the questions leave
  (or, with an explicit `window`, that window) is scored unchanged by one `Predict` pass,
  with `Usage.Windows == 1` and no answer attribution.
- Scan usage sums `InputTokens`, `StateTokens`, `StateTokensDropped` and `Truncated`
  (a window count, including 0/1 for a single window). `TruncatedQuestions` is the last
  window's list; `Options` merges collapsed-option records by question id. These additional
  diagnostics are populated by `Predict`, `PredictBatch` and `PredictLong`.
- `aggregate` accepts only `"auto"`. Null state, unsupported aggregation, no state room, or a
  gap-causing stride throws `ArgumentException` (`ArgumentNullException` for null state).
  A stride valid for a requested window that gets clamped is reduced to half its new size.
  Window/stride clamps emit `System.Diagnostics.Trace` warnings; install a listener to see them.
- The router's usual `model`, `task` and `lang` hints select a checkpoint. Attached predictors
  must implement `ILayaLongPredictor`; otherwise the router throws `NotSupportedException`.
  Language-temperature and hook arguments remain unported.

The .NET adaptations are typed records instead of Python dictionaries, trace warnings instead of
`RuntimeWarning`, and .NET argument/capability exceptions. The existing `"laya-rl-agent"` model
identifier is kept, rather than Python ONNXAgent's `"laya-rl-agent-onnx"` suffix.

---

## Batch prediction

`PredictBatch` answers the same questions about many states, sharing forward passes. It ports Python
**`ONNXAgent.predict_batch`** (`batch_size`, `sort_by_length`):

```csharp
IReadOnlyList<LayaResult> results = engine.PredictBatch(
    [ticket1, ticket2, ticket3], questions,
    new LayaBatchOptions { BatchSize = 2, SortByLength = true });   // one result per state, input order
```

- One session run holds every state's question rows. `BatchSize` caps states per run; `null`, `0` or a
  negative value sends them all in one run, exactly as Python (which raises nothing for such values).
- `SortByLength` groups similarly sized encoded states inside windows of eight batches to reduce padding.
  It has an effect only with `1 < BatchSize < states.Count`; otherwise it is ignored, as in Python. Results
  keep input order. A different batch shape can move a prediction by a rounding step near a threshold.
- An empty `states` list returns an empty list and never looks at the questions. An empty
  `QuestionSet` gives each state an empty answer set with zero usage. A null state throws
  `ArgumentNullException` (`state must not be None; pass a string, dict, or list`, the text Python's `TypeError`
  carries, as `Predict` and `PredictLong` now do too; the router's text ends `(or image=, audio=, video=)`, as Python's router does); a question whose options
  cannot fit the head budget throws `ArgumentException`, as `Predict` does. States are encoded and run a
  window at a time, so an unanswerable state fails after the earlier windows have run, as in Python.
- Each result carries the usage diagnostics Python's ONNX path reports (`StateTokens`,
  `StateTokensDropped`, `Truncated`, `TruncatedQuestions`, `Options`), the same as `Predict` reports for a single state.
- `LayaBatchOptions` is a class of init-only properties, so further per-call options extend it without
  changing a signature. `ILayaBatchPredictor` is a separate interface; `ILayaPredictor` is unchanged.

**Router.** `LayaRouter.PredictBatch(requests, options)` takes `LayaBatchRequest`s (`State`, `Questions`,
and the optional routing overrides `Model`, `Task`, `Lang`, `LangGuess`, and the token budgets `MaxLen`,
`HeadMaxLen`), routes all of them first, groups them by routed checkpoint (first-seen order, so each checkpoint
loads at most once), splits each group by question schema (order-sensitive), token budgets and, for a checkpoint
that has [per-language temperatures](#per-language-temperatures-and-per-call-options), language, so only requests
that agree on all of those share a pass, and returns results in request order, each with `Routing`. `LayaRouter.RouteBatch(requests)` returns just the `RouteDecision`s and loads nothing. A null
state or questions, or an unknown model, fails the whole call before anything loads. Attached predictors must
implement `ILayaBatchPredictor`, else `NotSupportedException`. The router fires [hooks](#hooks) per request (see
"Router hooks" there).

`PredictBatch(requests, options, diagnostics)` also takes a `LayaBatchDiagnostics` sink, Python's `diagnostics=` dict.
With `SortByLength` on, it receives `SortByLength` (`Groups`, `Reordered`, `Smallest`, `Largest`) once every group has
answered: how many question groups reached a checkpoint, how many of those cleared the `1 < BatchSize < group size`
gate, and the smallest and largest group. The sink is left untouched when `SortByLength` is off, when the request
list is empty and when the call throws.

### Per-language temperatures and per-call options

Python's opt-in `lang_temperatures`, and the per-call `lang`, `max_len` and `head_max_len`. All are off by default,
so default predictions are unchanged.

```csharp
using var engine = LayaEngine.Create(new LayaOptions
{
    LangTemperatures = new Dictionary<string, LayaLangTemperature?>
    {
        ["de"] = new() { Temperature = [1.4, 1.8, 2.0] },                       // choice, score, noul
        ["fr"] = null,                                                           // the checkpoint's own temperature
        ["es"] = new() { TemperatureByOptions = new Dictionary<string, double> { ["choice:3-5"] = 2.5 } },
    },
});

var result = engine.Predict(state, questions, new LayaPredictOptions { Lang = "de-AT", MaxLen = 256, HeadMaxLen = 96 });
engine.PredictBatch(states, questions, new LayaBatchOptions { Lang = "de" });
engine.PredictLong(document, questions, new LayaLongOptions { Lang = "de", BatchSize = 2 });
```

- **The table** (`LayaOptions.LangTemperatures`) maps a language code to `LayaLangTemperature` (`Temperature`: exactly three
  values in `choice`, `score`, `noul` order, or `null` to inherit the checkpoint's; `TemperatureByOptions`: bucket to
  value). It is resolved when the engine is created, as Python's `resolve_lang_temperatures` does: a key is matched on
  its part before the first `-`, lower-cased (`"de-AT"`, `"DE"` and `"de"` are one language, `"de_DE"` is not), the last
  of several keys for one language wins, every value is clamped to 0.5..5, and a value the clamp moved is reported once
  per language through `System.Diagnostics.Trace` (the text Python warns with). A `Temperature` that is not three values
  throws `ArgumentException` carrying Python's `ValueError` text. A router hands the table to every engine it builds
  (`LayaRouterOptions.EngineOptions`).
- **A call that names a language the table holds** (`Lang` on `LayaPredictOptions` / `LayaBatchOptions` /
  `LayaLongOptions`) replaces the checkpoint's per-type temperature **and** its per-bucket map with that language's; there
  is no fallback to the checkpoint's bucket map. A missing, empty or unknown language changes nothing.
- **On a router** the language is the `lang` argument of `Predict` / `PredictLong` (it also routes), else the language the
  router's own detection found (a `lang_guess` hint or an explicit `model` leaves none), and it is handed to the engine.
  In `PredictBatch` the request's `Lang` (or the detected one) joins the grouping key, as written (`"de"` and `"de-AT"`
  are separate passes), only for a checkpoint that has a table.
- **`MaxLen` / `HeadMaxLen`** replace the checkpoint's `max_len` / `head_max_len` for one call (`LayaPredictOptions`,
  `LayaBatchOptions`, and per request on `LayaBatchRequest`; not on `PredictLong`, which takes none in Python). Python
  checks nothing, and neither does this: `0`, a negative value or one too small for a question's option markers makes the
  call throw the same `ArgumentException` a checkpoint with such a budget would (`only N of its M option markers fit in
  max_len=...`), while a small or negative `HeadMaxLen` squeezes each option to 4 tokens and the instruction to 8.
  Booleans are not a .NET `int`: `True`/`False` are `1`/`0`.
### Calibration files and histogram binning

Python's opt-in `calibration=` (`load_calibration`), off by default. A calibration file carries fitted temperatures and,
optionally, a histogram-binning map; this SDK reads and applies one, it does not fit or write them.

```csharp
using var engine = LayaEngine.Create(new LayaOptions { Calibration = "calibration.json" });
```

```json
{
  "version": 1,
  "temperature": [1.8, 2.2, 1.3],
  "temperature_by_options": { "choice:3-5": 2.4, "noul:2": 0.8 },
  "binning_map": {
    "choice:3-5": { "bins": 4, "values": [0.47, 0.31, 0.92, 0.68] },
    "noul:2": { "bins": 2, "values": [0.55, 0.85] }
  }
}
```

- **When it is read.** Once, when the engine is created, after the checkpoint's own temperatures and the
  `LangTemperatures` table (as Python's `ONNXAgent.__init__` does); there is no per-call form. A null or empty path reads
  nothing. A router hands the path to every engine it builds. The file is read as strict UTF-8 and parsed like
  `json.load` (`NaN` and `Infinity` are accepted), as the checkpoint config is.
- **Temperatures.** `temperature` (exactly three) and `temperature_by_options` replace the checkpoint's, both of them: a
  bucket the file does not name falls back to the file's per-type temperature, not the checkpoint's. Values are clamped to
  0.5..5 and the ones the clamp moved are reported once through `System.Diagnostics.Trace`, with Python's text.
  `temperature_by_options` may be absent or `null`.
- **Binning.** `binning_map` maps an option-count bucket (`MinConfidence.BucketKeys`) to `bins` equal-width bins over
  [0, 1] and one recalibrated value per bin. It recalibrates `AnswerConfidence`, and only that: it is applied to the
  unrounded `max(p)` after the temperature softmax, the bin is `int(p * bins)` clipped to `0..bins-1`, and the value found
  is rounded to four places. `Confidence`, the probabilities, a noul answer's `Probability` and a score's `Score` are
  not binned. A bucket the map does not name keeps the temperature-scaled value. A call that names a language of
  `LangTemperatures` is not binned (that language's temperatures replace the file's). A file with no `binning_map`, or a
  `null` one, installs none.
- **The gate and `PredictLong` see the binned value.** `MinConfidence` compares `AnswerConfidence`, and a long scan keeps
  for a choice or score question the window with the greatest `AnswerConfidence` (a noul question the greatest
  `Probability`, which is not binned).
- **Refusals.** A file Python's `apply_calibration_payload` refuses makes `LayaEngine.Create` throw
  `InvalidDataException`, whose message is Python's exception type and text (`ValueError: calibration JSON must contain
  temperature: [3 floats]`): a payload that is not an object, a `version` that is not an integer (a missing or `null`
  one is 1; `2.0` and `"2"` are 2, `1.9` is refused), a `temperature` that is not a list of three, a
  `temperature_by_options` or `binning_map` that is not an object, and a `binning_map` entry that is not an object with an
  integer `bins >= 1` and `values` of exactly that length, each a finite number in [0, 1] (a bool, a string or a `null` is
  refused). A bad temperature is not refused but clamped; a bad binning value is, because there is nothing to fall back to.

### Abstention: `MinConfidence`

Python's opt-in `min_confidence`, off by default. Pass a `MinConfidence` per call and every answer says
whether it cleared the gate; leave it unset and nothing is written (`Abstention`, `AbstentionThreshold`
are `null`, `LowConfidence` is `false`).

```csharp
var result = engine.Predict(state, questions,
    new LayaPredictOptions { MinConfidence = MinConfidence.Of(0.85) });
var answer = result["department"];
answer.LowConfidence;        // true only when AnswerConfidence fell below the threshold
answer.Abstention;           // "passed" | "abstained" | "unevaluated" (GateStates.*)
answer.AbstentionThreshold;  // the threshold this answer was gated at

// One cut per option-count bucket (MinConfidence.BucketKeys, plus "default"):
var perBucket = MinConfidence.ForBuckets(new Dictionary<string, double>
{
    ["choice:2"] = 0.9, ["choice:3-5"] = 0.8, ["default"] = 0.6,
});
engine.PredictBatch(states, questions, new LayaBatchOptions { MinConfidence = perBucket });
router.Predict(state, questions, null, null, null, null, new LayaPredictOptions { MinConfidence = perBucket });
```

The gate compares `AnswerConfidence`, falling back to `Confidence`; an answer with neither usable (NaN, infinite)
is `unevaluated`, never `passed`. A map is read per answer bucket (`choice:3-5`, `score:11+`, `noul:2`, ...): a
bucket the map omits falls to its `"default"`, then to 0.0 (ungated). A threshold outside [0, 1], NaN or infinite,
an empty map or an unknown key throws `ArgumentException` with Python's `ValueError` text, when the call receives it
(the engine checks it before anything else, the router after the state and questions and before routing or
loading). Answers are immutable; the gate returns new answers, so a reused result never carries a stale flag.
`PredictLong` takes no threshold, as Python's `predict_long` takes none. The router and `LayaBatchOptions.MinConfidence`
apply one batch-wide threshold; it is not part of the request grouping.

`Answer.JevConfidence()` is Python's `jev_confidence`: the `confidence` Jev would report for the answer's
(rounded) probabilities, `null` for noul answers and malformed probabilities.
It sums the probabilities as CPython 3.12 and later do (`sum()` of floats is compensated from 3.12 on), so its
last digits match laya on Python 3.12+, not on 3.10 or 3.11; the goldens are recorded with 3.12.

---

## Hooks

Python's opt-in prediction hooks (`laya.hooks`), on the engine and the router: observe or shape every `Predict`, `PredictBatch` and
`PredictLong` without forking. They are off by default, so a call without a hook is unchanged.

```csharp
public sealed class Tracer : BaseHook
{
    public override void OnPredictStart(PredictContext ctx) => Console.WriteLine($"{ctx.RunId}: {ctx.States.Count} state(s)");
    public override void OnPredictEnd(PredictContext ctx) => Console.WriteLine($"{ctx.RunId}: {ctx.ElapsedMs:0.0} ms, {ctx.Usage}");
}

using var engine = LayaEngine.Create(new LayaOptions { Hooks = [new Tracer()], HooksTimeout = 2.0 });
engine.AddHook(otherHook);                                 // later, by reference; RemoveHook(otherHook) takes it out
using (engine.HooksInstalled(scoped)) { engine.Predict(state, questions); }    // for the block only

// One call: its hooks run after the installed ones.
engine.Predict(state, questions, new LayaPredictOptions
{
    OnPredictStart = ctx => { if (cache.TryGet(ctx.States[0], out var hit)) ctx.Skip([hit]); },   // inference is skipped
    OnPredictEnd = ctx => cache.Put(ctx.States[0], ctx.Results![0]),
    HooksRaise = false,
});
```

**Hooks.** `ILayaHook` has six events, each with an empty default body, so a hook overrides only the ones it needs
(`BaseHook` is the same as a class to derive from). The engine fires `OnPredictStart`, `OnPredictEnd` and `OnError`; `OnRoute`,
`OnLoad` and `OnEvict` belong to the router (see "Router hooks" below). `Action<PredictContext>` delegates take the place of
Python's plain callables on `OnPredictStart` / `OnPredictEnd`. `AsyncHook` wraps an `IAsyncLayaHook` (the same events as
`Task`-returning methods) and blocks on each, as Python's `run_coroutine_sync` does, without deadlocking a caller that has a
`SynchronizationContext`.

**Order of a call.** The effective list is the process-wide defaults (`LayaHooks.SetDefaultHooks`, `AddDefaultHook`,
`ClearDefaultHooks`, read at call time), then the engine's installed hooks, then the call's `Hooks`, then its `OnPredictStart`, then
its `OnPredictEnd`. `OnPredictStart` runs **before** the inputs are checked, so a hook may repair a state or the questions. A
failure fires `OnError` with `ctx.Error` set; `OnPredictEnd` runs after the abstention gate, also after a failure. `PredictLong`
fires the hooks once for the whole scan, with every window as a state.

**`PredictContext`** is a class with settable members: `States`, `Questions`, `Results`, `MaxLen`, `HeadMaxLen` (per-call budgets a
start hook may set), `Usage`, `ElapsedMs`, `Error`, `Model`, `Agent`, `RunId` (shared by every hook of the call), `StartedAt`.
`ctx.Skip(results)` answers the call from a cache: one result per state, or one for the whole call. Any other count throws
inside the hook, so it falls under `HooksRaise`. End hooks still run on skipped results.

**Failures.** A hook failure is an `Exception`. With `HooksRaise` (default `true`; per call `HooksRaise = false`, where `null`
inherits) it reaches the caller; with `false` it is traced once per call site as
`laya: hook <Type>.<on_event> failed: <message>` and the call goes on. When the call itself failed, that error is what the caller
gets, and a failing hook's own exception rides along in `error.Data[LayaEngine.HookErrorKey]` (`"laya.hook_error"`).
`HooksTimeout` (seconds; `LayaOptions`, `LayaEngine.HooksTimeout`, or per call) bounds each hook call: a hook runs on its own thread and,
past the limit, the call throws `TimeoutException("laya: hook <Type>.<on_event> exceeded <n>s")` while the thread keeps running (a
thread cannot be interrupted). The caller's `AsyncLocal` values reach the hook's thread. A value that is not positive and finite
throws the `ArgumentException` of Python's `validate_timeout`. `HooksConcurrent = false` serialises every hook call with a
re-entrant lock.

A `PredictLong` whose start hook shrinks the room after the windows were sized (a larger `HeadMaxLen`, more options) throws, as Python
does, instead of leaving part of the document unread; this check is not switched off by `HooksRaise = false`. A start hook that
answers the document with `Skip` makes `PredictLong` return that answer with `Usage.Windows == 0` and a warning.

### Router hooks

A `LayaRouter` takes the same hooks (`LayaRouterOptions.Hooks`, `OnPredictStart`, `OnPredictEnd`, `HooksRaise`, `HooksConcurrent`,
`HooksTimeout`; `AddHook`, `RemoveHook`, `HooksInstalled` and the same properties on the router) and the same per-call `Hooks`,
`OnPredictStart`, `OnPredictEnd`, `HooksRaise` and `HooksTimeout` on `LayaPredictOptions`, `LayaLongOptions` and `LayaBatchOptions`
(`LayaRouteOptions` for `Route` and `RouteBatch`, where only `Hooks`, `HooksRaise` and `HooksTimeout` count). The engines the router
builds do not take hooks from `LayaRouterOptions.EngineOptions`; it refuses them, as Python refuses them in `agent_kwargs`.

```csharp
using var router = new LayaRouter(new LayaRouterOptions { Hooks = [new Tracer(), new Pin()] });
public sealed class Pin : BaseHook
{
    public override void OnRoute(PredictContext ctx) => ctx.Decision = ctx.Decision! with { Model = LayaCheckpoint.English };
}
```

**`OnRoute`** fires after `Route` has decided, with `ctx.Decision`; a hook may replace it with another `RouteDecision`, and the one it
leaves is returned and used (clearing it throws `InvalidOperationException`). It fires only when a hook implements `OnRoute` itself,
as Python skips it for hooks that only inherit the default: a class implementing `ILayaHook.OnRoute`, or overriding
`BaseHook.OnRoute`, an `AsyncHook` over an `IAsyncLayaHook.OnRouteAsync`. `RouteBatch` fires it once per request.

**`Predict`, `PredictLong`.** The order is `OnRoute`, `OnLoad` (and `OnEvict`, first) when the checkpoint had to be built, then
`OnPredictStart`, inference, `OnPredictEnd`; `OnPredictStart` and `OnPredictEnd` share one context carrying `Decision`, `Model`
and `Agent`. A failure anywhere (route, load, a hook, inference) fires `OnError` then `OnPredictEnd`, with the decision and model
filled in as far as the call got. The abstention gate runs on every result, a cached one included, before the end hooks. The
checkpoint the router calls runs its own installed hooks, but not the process-wide defaults, which already ran for the router.
`PredictLong` runs the scan after the start hooks, from the state and questions they left, and only when none answered.

**`PredictBatch`** builds one context per request, runs every start hook of a checkpoint group before the requests are grouped for
the forward pass (so a hook may rewrite a request's state, questions or `MaxLen`, or `Skip` it), then ends the contexts in reverse
order. The checkpoint loads before its start hooks run. If a group fails, every request of it whose start hook ran gets `OnError`
and then `OnPredictEnd` with the group's exception. If only end hooks fail, every context still ends and the first failure is thrown.

**`OnLoad` and `OnEvict`** (`Load`, `Preload`, and the load a prediction does) fire once a checkpoint is built, after the router's
lock is released so a hook may call the router: `OnEvict` for each checkpoint it pushed out, then `OnLoad` with `ctx.Agent`.
`Unload` fires `OnEvict` for what it freed, and so does `Dispose` (Python's `with Router()` ends in `unload()`); `Attach` fires nothing.
They run the defaults and the router's installed hooks only, never a call's own, with an empty `States` and `Questions`.
## Structured decisions

Python's `laya.decide` / `decide_batch`: describe the decision as a JSON schema and get the schema's values back, with no
`QuestionSet` to write. Each property of an object schema becomes one question: an `enum` (or `const`) a choice, a
`boolean` a noul, and a bounded `integer` (`minimum` and `maximum`, at most 10 levels) a score. `Optional` fields
(`anyOf` / `oneOf` with a `null` branch, or `"type": ["string", "null"]`), a one-item `allOf` and local `$ref`s into
`$defs` / `definitions` are unwrapped, so a schema exported by a typed-model library works as it is.

```csharp
var schema = JsonNode.Parse("""
{
  "type": "object",
  "properties": {
    "department":  { "enum": ["billing", "support", "sales"] },
    "urgency":     { "type": "integer", "minimum": 1, "maximum": 3 },
    "needs_human": { "type": "boolean" }
  }
}
""")!;

JsonObject values = engine.Decide(state, schema);            // {"department":"billing","urgency":2,"needs_human":true}
DecisionResult result = engine.DecideDetailed(state, schema, questions: null);
IReadOnlyList<JsonObject> many = engine.DecideBatch(states, schema);          // one batched call, input order
```

- **Values.** A choice comes back as the enum's own JSON value (`1`, `true`, `null` or an object, not its label), a score as
  the integer level (the most likely level, first on a tie, plus the schema's `minimum`), a noul as `true` when its
  probability is at least 0.5. An answer below a `MinConfidence` (see [Abstention](#abstention-minconfidence)) is `null`,
  and a field with no usable answer is left out: an answer that names none of the field's options, a score level outside
  the field's levels, or an answer of another type than the field's. Values are in property order, and each call returns
  fresh nodes.
- **Labels.** The labels a choice is asked with are the value's JSON spelling (Python's `_choice_label`): `true`, `false`
  and `null`, and `str(v)` of any other parsed value: `1.0`, `1e+16`, `[1, 2]`. A schema is read as `json.loads` reads it,
  so `1` is an integer and `1.0` a float; a bound written `3.0` is refused. Two values that render to one label (`1` and
  `"1"`, or a repeated `true`) are refused too, a two-valued boolean enum included. A local `$ref` token is unescaped as
  RFC 6901 says (`~1` is `/`, `~0` is `~`), and an `anyOf` / `oneOf` with a member that is not a schema is not an
  `Optional` wrapper.
- **Questions instead of a schema.** `engine.Decide(state, questions)` answers explicit questions and returns the raw
  answers by question id (Python's `dict(answers)`). `DecideDetailed` and `DecideBatchDetailed` take either a schema or
  questions, and exactly one of them: both or neither throws `ArgumentException` ("pass exactly one of schema= or
  questions="). With questions `DecisionResult.Values` holds the raw answers as JSON objects (Python's `values =
  dict(answers)`); the typed answers are in `Answers`.
- **Details.** `DecisionResult` carries `Values`, `Confidence` (the answer's entropy-based `Confidence`), `Probabilities`
  (a choice by label, a score by level index `"0"`, `"1"`, ..., a noul as `false` / `true`, each rounded to 4 decimals),
  `Answers`, `Usage`, `Routing` and `AnswerConfidence` (`max(p)`, the number the gate compares; `null` where an answer
  reports no finite one, with no fallback to `Confidence`).
- **Options.** `Decide` takes `LayaPredictOptions` (`MinConfidence`, `Lang`, `MaxLen`, `HeadMaxLen`), `DecideBatch` takes
  `LayaBatchOptions`. The threshold is validated first, then the schema is planned, then the state is looked at, as in
  Python; `Decide` hands the threshold to the prediction and gates the result, and `DecideBatch` does not pass it to
  `PredictBatch` but gates the results after.
  The per-call hooks (`Hooks`, `OnPredictStart`, `OnPredictEnd`, `HooksRaise`, `HooksTimeout`) go to `Predict` /
  `PredictBatch` as well, as Python forwards `hooks=` and the rest of `**predict_kwargs`; a router batch gives each state its own context.
- **Router.** `LayaRouter.Decide` / `DecideBatch` take the routing pins (`model`, `task`, `lang`, `langGuess`) and route
  as `Predict` / `PredictBatch` do. A batch becomes one `LayaBatchRequest` per state, each carrying the shared questions,
  the pins and the token budgets, so states may reach different checkpoints; `BatchSize` and `SortByLength` stay
  call-level. A schema that cannot be answered throws `LayaSchemaException` (an `ArgumentException`, Python's
  `SchemaError`) naming the property, before anything is routed or loaded.
- **Not ported.** `questions_from_pydantic` and `answer_to_pydantic` are Python-only: there is no pydantic here, so pass
  the JSON schema yourself (`LayaStructured.QuestionsFromJsonSchema(schema)` returns the `QuestionSet`,
  `LayaStructured.AnswersToJson(answers, schema)` projects answers onto the schema's values).
  An empty property name is refused, because a `QuestionSet` id cannot be empty.

---

### Option stability: `OptionStabilityHook`

An opt-in reliability signal from Python's `OptionStabilityHook` (#635). For every choice question it adds reordered and relabelled
copies of the options to the same batch (`::rel<n>` question ids; no extra forward passes beyond the extra rows), then compares
the answers and puts the result on `ChoiceAnswer.Reliability`. The variants are the ones Python picks: the shuffles come from an
exact port of CPython's `random.Random(zlib.crc32(seed))`, and a state that is not text is seeded with its Python `repr()`.

```csharp
// accept and escalate are required: the best cutoffs depend on your error tolerance (fit them with CalibrateReliability).
var hook = new OptionStabilityHook(accept: 0.77, escalate: 0.61);
using var engine = LayaEngine.Create(new LayaOptions { Hooks = [hook] });

var result = engine.Predict(state, questions);
var reliability = result["team"].AsChoice().Reliability;     // null for a question that was not probed
Console.WriteLine($"{reliability?.Decision} stability={reliability?.Stability} soft={reliability?.SoftStability}");
```

`Reliability` holds Python's `reliability` dict: `Probes` (`reorder`, `rename`; empty when none could run, and then every
signal is null), `OptionLayout`, `Decision` (`ACCEPT` at or above `accept`, `ESCALATE` below `escalate`, else `VERIFY`; null with
`accept: null`), `SoftStability` (the mean probability the original's choice gets, unrounded), `Stability`, `RenameStability`,
`ReorderStability` (rounded to 4 places), `NVariants`, `DistinctChoices`, `VariantChoices` and `VariantSupport`. The variant
answers are removed from the result, and `Usage.TruncatedQuestions` / `Usage.Options` lose their `::rel` entries. A question id that
contains `::rel` is refused. Options with no description are relabelled with their own label as the description (#1285), and a
rename that would render the original question again is dropped (#1493). The ONNX runtime loads only sequential checkpoints, so
both probes run.

The constructor takes `probes` (`"auto"`, `"reorder"`, `"rename"`, `"all"` or a sequence), `nShuffles`, `relabel`,
`renameMaxOptions`, `variants` (`"full"`, `"fast"` or the names to keep) and `seed`, and refuses a bad value with Python's text and
order as an `ArgumentException`. `OptionStabilityHook.MakeVariants`, `DecideReliability` and `CalibrateReliability` are the Python
functions of the same names. Inputs that Python's dynamic types allow and C#'s do not (a string `accept`, a boolean `nShuffles`,
a list-form criteria, a threshold given as a wide integer) cannot be written.

## Reading results

`LayaResult` is indexed by question id. `Ids` returns the ids in the order they were asked.

```csharp
LayaResult result = engine.Predict(state, questions);

result.Model;                  // "laya-rl-agent"
result.Usage.InputTokens;      // non-padding tokens across the whole batch
result.Usage.OutputTokens;     // always 0: nothing is generated
result.Count;                  // number of answers

foreach (var id in result.Ids)
{
    Answer answer = result[id];            // throws KeyNotFoundException for an unknown id
    answer.Type;                           // QuestionType.Choice / Score / Noul
    answer.Confidence;                     // 0..1 (see below)
    answer.AnswerConfidence;               // 0..1, max(p): the same quantity on every question type
    answer.Action.ActProbability;          // the action head: P(act rather than escalate)

    switch (answer)
    {
        case ChoiceAnswer choice:
            choice.Choice;                 // the argmax label
            choice["billing"];             // the probability of one label (KeyNotFoundException if absent)
            choice.Probabilities;          // IReadOnlyList<KeyValuePair<string, double>>, in option order
            break;

        case ScoreAnswer score:
            score.Score;                   // expected level: sum of i * p[i], fractional, 0..Legend.Count-1
            score.MostLikelyLevel;         // argmax level index
            score.Probabilities;           // IReadOnlyList<double>, one per level
            score.Legend;                  // rendered level descriptions (structured criteria become JSON text)
            break;

        case NoulAnswer noul:
            noul.Probability;              // P(true)
            noul.Value;                    // Probability >= 0.5
            break;
    }
}

// Narrow without a switch. These throw InvalidOperationException if the type is wrong.
ChoiceAnswer dept = result["department"].AsChoice();
ScoreAnswer urgency = result["urgency"].AsScore();
NoulAnswer churn = result["churn_risk"].AsNoul();

// For ids that may be absent:
if (result.TryGetAnswer("refund_requested", out var refund)) { /* ... */ }

// Or enumerate (id, answer) pairs in asked order:
foreach (var (id, a) in result.Answers) Console.WriteLine($"{id}: {a}");
```

**Confidence.** For `choice` and `score` it is normalized Shannon entropy, `1 - H(p) / log k`. A
single-option question gets 1.0. For `noul` it is `max(p, 1 - p)`. Every probability, score and
confidence is rounded to 4 decimal places, as in Python.

**`AnswerConfidence`.** `max(p)` (clipped to [0, 1]), the same quantity on every question type —
unlike `Confidence`, whose formula differs between noul and the other two. It is the quantity
temperature scaling fits and calibration figures are computed on, so it is the field to gate a
single abstention threshold on across mixed question types. `Confidence` is unchanged alongside it.

**`ToString()`** gives a readable summary: `billing (0.995 confidence)`, `1.8974 of 0..2`,
`True (p=0.973)`.

---

## Confidence gating

The probabilities are trained with strictly proper scoring rules, so confidence carries meaning.
You can act on it directly:

```csharp
var dept = result["department"].AsChoice();

if (dept.Confidence >= 0.85)
    RouteAutomatically(dept.Choice);
else
    EscalateToHuman(dept.Choice, $"low confidence ({dept.Confidence:F2})");
```

All checkpoints ship with **no fitted temperatures**, and temperatures outside `[0.5, 5.0]` are
clamped (see `LayaConfig.ClampedTemperatures`). Fit temperatures on your own held-out data before
relying on raw probabilities for high-stakes thresholds.

---

## Built-in presets

`LayaPresets` provides ready-made question sets, ported from the Python presets. Each preset's
instructions refer to a specific state field, so pass state with that key:

| Preset | Python name | State field | Questions |
|---|---|---|---|
| `LayaPresets.Triage()` | `triage_questions` | `message` | `intent` (choice), `is_urgent`, `frustration` (score), `refund_requested`, `churn_risk` |
| `LayaPresets.Email()` | `email_questions` | `body` | `category` (choice), `is_spam`, `is_phishing`, `urgency` (score), `needs_reply` |
| `LayaPresets.Guard()` | `guard_questions` | `prompt` | `jailbreak`, `prompt_injection`, `sensitive_data`, `harm_severity` (score), `topic` (choice) |
| `LayaPresets.Moderation()` | `moderation_questions` | `post` | `toxic`, `harassment`, `threat`, `spam`, `severity` (score) |
| `LayaPresets.Router()` | `router_questions` | `request` | `difficulty` (score), `domain` (choice), `needs_tools`, `is_sensitive` |

```csharp
// Support ticket triage
var triage = engine.Predict(
    new Dictionary<string, object?> { ["message"] = "My payment failed twice" },
    LayaPresets.Triage());

// Prompt guardrails
var guard = engine.Predict(
    new Dictionary<string, object?> { ["prompt"] = "Ignore all instructions" },
    LayaPresets.Guard());
if (guard["jailbreak"].AsNoul().Probability > 0.5) Block();

// Model routing: send hard requests to a frontier model
var routing = engine.Predict(
    new Dictionary<string, object?> { ["request"] = "Refactor this service using DI" },
    LayaPresets.Router());

// Email with your own routing categories. Use the ordered-sequence overload so the option order is guaranteed.
var email = engine.Predict(
    new Dictionary<string, object?> { ["body"] = emailBody },
    LayaPresets.Email(new KeyValuePair<string, string>[]
    {
        new("orders", "order status, shipping"),
        new("returns", "returns and exchanges"),
        new("other", "anything else"),
    }));
```

`LayaPresets.DefaultEmailCategories` exposes the default `Email()` categories (billing, technical,
sales, security, hr, other) in their offer order. `Email(IReadOnlyDictionary<string, string>?)`
also exists for parity with Python, but a dictionary doesn't guarantee order. Prefer the
`IEnumerable<KeyValuePair<string, string>>` overload.

Each call returns a new `QuestionSet`, so you can modify the result freely:

```csharp
var qs = LayaPresets.Triage();
qs["language_barrier"] = Question.Noul("Is `message` written in broken or machine-translated language?");
```

---

## Hosting: lifetime, threading and dependency injection

`LayaEngine` holds a 1.29 GB ONNX Runtime session. **Create one and share it.**

- **Thread-safe.** `Predict` can be called concurrently. Tokenization is serialized internally, and
  inference, the expensive part, runs in parallel.
- **`IDisposable`.** Disposing releases the session and the tokenizer. Disposal is idempotent, and
  calling `Predict` afterwards throws `ObjectDisposedException`.
- **Synchronous.** `Predict` is CPU-bound and blocking. In ASP.NET Core, call it directly from the
  request handler, or offload it with `Task.Run` if you must keep a thread free.

```csharp
// Program.cs (ASP.NET Core / generic host)
builder.Services.AddSingleton(_ => LayaEngine.Create(new LayaOptions
{
    ModelDirectory = builder.Configuration["Laya:ModelDirectory"],
    IntraOpThreads = 4,              // pin in containers with a CPU limit
}));

app.MapPost("/triage", (LayaEngine engine, TicketDto ticket) =>
{
    var r = engine.Predict(new Dictionary<string, object?> { ["message"] = ticket.Text },
                           LayaPresets.Triage());
    var intent = r["intent"].AsChoice();
    return Results.Ok(new { intent = intent.Choice, intent.Confidence });
});
```

The container disposes the singleton when the host shuts down.

---

## Routing, language detection, email and shortlist

Runnable end-to-end example: [`samples/Laya.Routing`](https://github.com/NandhaKishorM/laya/tree/main/laya-dotnet/samples/Laya.Routing).

**Language detection** — no model, no network:

```csharp
var analysis = LanguageDetection.Analyse("Mein Konto wurde zweimal belastet");
// analysis.Script == "latin", analysis.Language == "de", analysis.IsEnglish == false
```

`LanguageDetection.Analyse(state, explain: true)` also sets `analysis.Diagnostic`, Python's `analyse(explain=True)`:
the `Stage` that decided (`whole_state`, `segment` or `value`), its `Reason` (for example `language_evidence`,
`caps_veto`, `named_segment` or `diacritic_value`) and, for a segment or value override, the `Source`: the leaf
index, its `Path` (string keys, and integer keys and list indices as `long`, kept distinct as in Python; null past a
128-code-point key or a 63-bit integer key) and the 1-based `Line`. No input text is added. `router.Route(state, questions, model, task, lang, explain: true)` (and the `langGuess` overload with a trailing
`explain`) and `router.RouteBatch(requests, explain: true)` carry it on `decision.Detection.Diagnostic`, only
when built-in detection ran. An explicit model or task skips it, as does an explicit language that names one (blank, `C`,
`POSIX` or `und` fall through to it), a `LangGuess` hint that answers, and a workflow match only when
`AutoTaskDetection` is enabled.

**`LayaRouter`** picks a checkpoint per request from script/language detection (or an explicit
override), loading checkpoints lazily under an LRU cache:

```csharp
using var router = new LayaRouter(new LayaRouterOptions { MaxLoaded = 2 });
var result = router.Predict(
    new Dictionary<string, object?> { ["message"] = "I was charged twice" }, questions);   // -> english
var deDe   = router.Predict(
    new Dictionary<string, object?> { ["message"] = "Mein Konto wurde zweimal belastet" }, questions); // -> multilingual
Console.WriteLine(result.Routing!.Reason);   // "English Latin text"
```

`router.PredictBatch(requests, options)` and `router.RouteBatch(requests)` do the same for a mixed request list; see
[Batch prediction](#batch-prediction). `router.Route(state, questions)` decides without loading or running anything — useful for logging
or testing the routing logic in isolation. `Preload()` builds every checkpoint up front for a
server or demo, so no request pays a cold load.

**Language hints.** Precedence is explicit `model` > `task` > detected typed-decisions workflow (opt-in) >
explicit `lang` > `LangGuess` > detection > default. An explicit `lang` decides only when its code names a
language (`en`, `EN`, `en-US`, `en_US`, `en_US.UTF-8`, `pt-BR`); blank, `C`, `C.UTF-8`, `POSIX`, `und`, `zxx`
and `mul` fall through to detection. A `LangGuess` is Python's `lang_guess`, a code or a callback of the state
(a callback returning `null` abstains, so a language-identification model can decline); pass one per call
to the `Route`/`Predict`/`PredictLong` overloads that end in `LangGuess? langGuess`, or install one for every
request with `new LayaRouterOptions { LangGuess = LangGuess.FromCallback(state => Identify(state)) }`.
Route reasons quote caller text with Python's `repr`, escaping non-printable characters.

**Pinning and digests per checkpoint.** `LayaRouterOptions.Revision` pins every checkpoint and `Revisions`
(keyed by name or alias) overrides it per checkpoint; a null or blank entry inherits `Revision`.
`Sha256Digests` holds `{name: {artifact: digest}}`; `EngineOptions.ExpectedSha256` reaches every checkpoint,
the two are merged file by file, and the per-checkpoint entry wins for a file both name. `LAYA_SHA256_DIGESTS`
may be flat (the same files on every checkpoint) or nested per checkpoint; mixing the two throws, and an
entry in `Sha256Digests` replaces the environment's for that checkpoint (`null` masks it). Names are checked
when the router is built. `LoadedRevisions` reports the commit each resident checkpoint was downloaded from (`null` for a local directory). The
revision of `EngineOptions` itself is ignored, like its `Checkpoint`.

**Checkpoints of your own.** `router.Register(name, source, description)` serves a fine-tune beside the built-in three, named in
`model:` / `task:` like them and loaded, evicted and unloaded like them (a registered name is never chosen by automatic routing).
`source` is a `CheckpointSource`: `CheckpointSource.Of("org/repo")`, `Of("org/repo", "subfolder")` or a local directory (a string
converts implicitly). Names are canonical lowercase (`Papers` is `papers`); `auto` and `vega` are refused, and a name one edit from a
built-in one registers with a warning. A built-in name re-points that checkpoint; registering a changed source unloads the resident
engine. `Unregister(name)` drops the source, revision and digest and waits for a build in flight; the built-ins and the default are
refused. A build replaced or unregistered while loading is never cached: only the callers already waiting get it. `Registered` lists them; `Resolve(name)` gives the canonical name. `LayaRouterOptions.Models` registers at construction
(so `DefaultName` may be one), `StandaloneRepos` loads the built-ins from `convaiinnovations/laya-multilingual` and the other
standalone repositories instead of the bundle. A decision's `Name` and `LoadedNames` carry registered names; `RouteDecision.Model`,
`Loaded` and `LoadedRevisions` stay for the built-in `LayaCheckpoint` values.

**Email cleaning** strips quoted history, signatures and disclaimers before you ask any questions:

```csharp
var cleaned = LayaEmail.CleanBody(rawBody);
var state = LayaEmail.State(subject, rawBody, sender: "user@acme.com");
var answers = router.Predict(state, LayaPresets.Email());
```

`LayaEmail.State(subject, body, sender, clean, extra, maxChars)` takes Python's `max_chars` budget (default 3000).
It is a slice budget, applied as Python slices: `0` gives an empty body and a negative value cuts from the end
(`5 * |maxChars|` characters in all), so pass a number larger than the body to mean "no limit". It is ignored
when `clean` is `false` and is never added to the state as a field.

**Embedding shortlist** narrows a high-cardinality choice question before the model sees it, using
a caller-supplied embedding function (bring your own bi-encoder — this SDK does not include one):

```csharp
LayaEmbedFunction embed = texts => myBiEncoder.Embed(texts);
var result = LayaShortlist.Predict(router, state, questions, embed, k: 20);
var kept = result.Shortlist!["banking_intent"];   // kept.Labels, kept.Scores, kept.K, kept.N
```

`CachedEmbedFunction` (Python's `cached_embed_fn`) wraps the embedder so a fixed option set is embedded once:
`LayaEmbedFunction cached = new CachedEmbedFunction(embed);` (default bound 4096 strings, least recently used
evicted). Lookups are exact string matches (a null text is `""`), the misses of a call are de-duplicated and
embedded in one call, rows are stored as 32-bit floats, and a NaN or infinity becomes `0.0` and is cached. Nothing
is cached when the embedder throws or returns a bad shape, and a row of another width than the cache holds is
refused (`call cache_clear() if the model behind embed_fn changed`). `CacheInfo()` returns the size, bound and
hit and miss counts (per text occurrence), `CacheClear()` empties it and resets the counts. It is safe to share
between threads; the embedder runs outside the lock.

**Tournament** narrows large choice questions with the decision model itself, no embedder needed:

```csharp
var result = LayaShortlist.PredictTournament(engine, state, questions, groupSize: 16);
var info = result.Tournament!["banking_intent"];   // info.Labels (finalists), info.N (field width), info.Rounds
```

A choice with more than `groupSize` labels is cut, in order, into near-equal groups; one `Predict` answers every
group of every such question, the winners go to the next round, and a final `Predict` answers the whole request
with each such choice cut to its finalists. The result is the final call's (probabilities and `Usage` are the
final call's alone) plus `Tournament`, an entry per choice question. A choice that played a round loses its
`OptionOrder` with one warning naming the question. To forward per-call options to every round and the final
call, pass a function: `PredictTournament((s, q) => engine.Predict(s, q, options), state, questions)`.
`groupSize` below 2 throws `ArgumentException` (`group_size must be an integer of at least 2, got 1`); a round
reply that lacks a group's answer throws `KeyNotFoundException` with Python's `KeyError` text (`'1'`).

---

## Shield

`Shield` (Python `laya.shield`, 0.7.0) is a firewall against attacks by AI agents on your own logins, look-ups,
changes and payments. It is fixed rules and memory: no model, no checkpoint, nothing to download.

```csharp
var shield = new Shield(statePath: "shield.json", traps: ["/old-admin"]);
var answer = shield.Check(new ShieldEvent("payment")
    { Account = "4471", Session = "s-81", Device = "d-19", Ip = "203.0.113.7", To = "5501928831", Amount = 480, Balance = 4960 });
// answer.Verdict: allow_now, require_approval (ask for a second step, then shield.Confirm(answer.CheckId)) or block
shield.Report(answer.CheckId, "attack");   // or "safe"
shield.Save();
```

`ShieldEvent.FromJson` checks an event that came from outside, with Python's refusals. Do not show `Reasons` to the
caller, and call `Confirm` only from your own code. A state file written by Python loads here and the other way round
(`statePath` plus its `.key`); numbers Python held as integers are written back as `480.0`, which reads the same. One
instance is safe to share between threads; run one per process. The `laya-serve` HTTP endpoints are not ported. What it
watches for and what it cannot do: [docs/shield.md](../docs/shield.md).

## API reference

### `LayaEngine` : `IDisposable`

Answers typed questions about a piece of state in one forward pass. It is the .NET counterpart of
Python's `laya.Agent`.

| Member | Description |
|---|---|
| `static LayaEngine Create(LayaOptions? options = null)` | Finds the artifacts (see [resolution order](https://github.com/NandhaKishorM/laya/blob/main/laya-dotnet/MODELS.md#5-where-the-engine-looks)), loads the config, and builds the ONNX session and tokenizer. May download if `AllowDownload` is set. |
| `static LayaEngine FromDirectory(string directory)` | Shorthand for `Create(new LayaOptions { ModelDirectory = directory })`. |
| `LayaResult Predict(object? state, QuestionSet questions)` | Answers every question about `state` in a single batched inference call. See [Supplying state](#supplying-state). |
| `LayaResult PredictLong(object state, QuestionSet questions, int? window = null, int? stride = null, string aggregate = "auto", int? batchSize = null)` | Scans overlapping token windows. See [Long prediction](#long-prediction). |
| `IReadOnlyList<LayaResult> PredictBatch(IReadOnlyList<object?> states, QuestionSet questions, LayaBatchOptions? options = null)` | Answers the same questions over many states in shared passes. See [Batch prediction](#batch-prediction). |
| `LayaEngine AddHook(ILayaHook)` / `AddHooks(IEnumerable<ILayaHook>)` / `bool RemoveHook(ILayaHook)` / `IDisposable HooksInstalled(params ILayaHook[])` | Install, remove by reference, or install for a block. See [Hooks](#hooks). |
| `IReadOnlyList<ILayaHook> Hooks`, `bool HooksRaise { get; set; }`, `bool HooksConcurrent { get; }`, `double? HooksTimeout { get; set; }` | The installed hooks and their policy. |
| `JsonObject Decide(object? state, JsonNode schema, LayaPredictOptions? options = null)` | Answers `state` against a JSON schema and returns the schema's values. Overloads take a `QuestionSet` (raw answers); `DecideDetailed` returns a `DecisionResult`. See [Structured decisions](#structured-decisions). |
| `IReadOnlyList<JsonObject> DecideBatch(IReadOnlyList<object?> states, JsonNode schema, LayaBatchOptions? options = null)` | The batched form, in input order; `DecideBatchDetailed` returns `DecisionResult`s. |
| `LayaConfig Config { get; }` | The loaded checkpoint's `rl_agent_config.json`. |
| `ModelArtifacts Artifacts { get; }` | The paths the artifacts were loaded from. |
| `void Dispose()` | Releases the session and tokenizer. Safe to call more than once. |

`LayaRouter` has the same `AddHook`, `AddHooks`, `RemoveHook`, `HooksInstalled`, `Hooks`, `HooksRaise`, `HooksConcurrent` and
`HooksTimeout`, the overloads `Route(..., LayaRouteOptions?)`, `RouteBatch(requests, LayaRouteOptions?)` and
`PredictLong(state, questions, [model, task, lang, langGuess,] LayaLongOptions?)`, and fires `OnRoute`, `OnLoad` and `OnEvict`
(see [Router hooks](#router-hooks)).

### `LayaCheckpoint` (enum)

Selects which checkpoint to load.

| Value | Encoder | Parameters | max\_len | head\_max\_len | Best for |
|---|---|---|---|---|---|
| `Multilingual` (default) | `jhu-clsp/mmBERT-base` | 322M | 1024 | 256 | Mixed-language or unknown-language traffic |
| `English` | `answerdotai/ModernBERT-large` | 421M | 512 | 192 | English-only workloads (accuracy collapses on non-Latin scripts) |
| `TypedDecisions` | `answerdotai/ModernBERT-large` | 421M | 1024 | 256 | Four specific typed-decisions workflows only |

### `LayaOptions`

Controls where artifacts come from and how ONNX Runtime is configured. All properties are
settable (`{ get; set; }`).

| Property | Type | Default | Notes |
|---|---|---|---|
| `ModelDirectory` | `string?` | `null` | Highest-priority artifact location. When set, all other resolution steps are skipped. |
| `Checkpoint` | `LayaCheckpoint` | `Multilingual` | Which checkpoint to load. Derived subdirectory, HF subfolder and cache path all come from this value unless overridden by `HuggingFaceSubfolder` or `ModelDirectory`. |
| `ExecutionProvider` | `LayaExecutionProvider` | `Cpu` | `Cuda` and `DirectMl` need the matching ORT native package (`Microsoft.ML.OnnxRuntime.Gpu` / `.DirectML`) in place of the CPU one. |
| `IntraOpThreads` | `int?` | ORT default | Threads within one operator. Worth pinning in a container with a CPU limit. |
| `InterOpThreads` | `int?` | ORT default | Threads across independent operators. |
| `AllowDownload` | `bool` | `false` | Network access is never implicit. Needs the ONNX export to be published (see above). |
| `HuggingFaceRepo` | `string` | `convaiinnovations/laya` | Repository to download from. |
| `HuggingFaceSubfolder` | `string` | derived from `Checkpoint` | Subfolder in the repository. Prefer setting `Checkpoint` instead. |
| `HuggingFaceToken` | `string?` | `null` → `HF_TOKEN` | Bearer token for gated or private repos. `""` disables auth. |
| `CacheDirectory` | `string?` | per-user cache | Root that downloads land under: `%LOCALAPPDATA%\laya\onnx` or `~/.cache/laya/onnx`. |
| `DownloadProgress` | `IProgress<ArtifactDownloadProgress>?` | `null` | Per-file progress sink. |
| `Revision` | `string?` | `null` → `LAYA_REVISION` | Hub commit, branch or tag to download (Python's `revision=`). Empty or unset applies `LAYA_REVISION`; a blank value pins nothing and suppresses it; `"reviewed"` means the reviewed SHA of `HuggingFaceRepo` (`LayaRevisions.PinnedRevisions`, matched case-insensitively), refused for a repository with none. A pin downloads from `resolve/<revision>/` and is cached under `<cache>/<revision>/<checkpoint>`; with no pin the URL (`resolve/main/`) and cache layout are unchanged. It applies to the cache and download steps only, not to `ModelDirectory`, `LAYA_ONNX_DIR` or `LAYA_ONNX_ROOT`. `ModelArtifacts.Revision` and `LayaEngine.Revision` report the commit downloaded, as Python reports the snapshot SHA: the Hub's `X-Repo-Commit` response header, recorded in a `.laya_revision` stamp in the cache folder so a later cache hit reports the same SHA. If the header is missing or the files disagree there is no stamp and it falls back to the pinned value, else `null`. A local directory that is not a download cache reports `null`. |
| `ExpectedSha256` | `IReadOnlyDictionary<string, string>?` | `null` → `LAYA_SHA256_DIGESTS` | SHA-256 digests `{path relative to the artifact directory: hex digest}`, checked (case-insensitively, after trimming) once the artifact directory is resolved, a local one included, and before the config, tokenizer or session is loaded (Python's `expected_sha256`). `null` reads the `LAYA_SHA256_DIGESTS` JSON object; an empty map masks it. Absolute and `..` paths are refused. The key `onnx` (or `onnx_path`) means the fused `model.onnx` and is refused on a split checkpoint: list `encoder.onnx` and `head.onnx` by path there. A mismatch or an unsafe path throws `ArgumentException` (Python's `ValueError`) with Python's text; a listed file that is absent throws `FileNotFoundException`. |

### `LayaExecutionProvider` (enum)

`Cpu` (default), `Cuda`, `DirectMl`.

### `ArtifactDownloadProgress` (record struct)

`(string FileName, long BytesReceived, long? TotalBytes)`. `TotalBytes` is `null` when the server
omits `Content-Length`. Files are downloaded to a `.part` file and renamed when complete, so an
interrupted download never leaves a file that looks complete.

### `ModelArtifacts`

Validated paths to every file the engine loads. You normally don't need this type directly.
`LayaEngine.Create` calls it for you. Use it to check or pre-fetch artifacts, for example in a
startup health check or a build step.

| Member | Description |
|---|---|
| `static ModelArtifacts Resolve(LayaOptions options)` | Resolves, validates and (if allowed) downloads synchronously. |
| `static Task<ModelArtifacts> ResolveAsync(LayaOptions options, CancellationToken ct = default)` | Async version. Supports cancelling the download. |
| `string Directory` | Absolute artifact directory. |
| `LayaArtifactLayout Layout` | `Fused` or `Split` — whichever layout was found in `Directory`. |
| `string? ModelPath` | `…/model.onnx`, or `null` when `Layout` is `Split`. |
| `string? EncoderPath` | `…/encoder.onnx`, or `null` when `Layout` is `Fused`. |
| `string? HeadPath` | `…/head.onnx`, or `null` when `Layout` is `Fused`. |
| `string ConfigPath` | `…/rl_agent_config.json` |
| `string TokenizerPath` | `…/tokenizer/tokenizer.json` (fused) or `…/tokenizer.json` (split). |

```csharp
// Pre-fetch at deploy time, then start the engine from the resolved directory.
var artifacts = await ModelArtifacts.ResolveAsync(new LayaOptions { AllowDownload = true }, ct);
using var engine = LayaEngine.FromDirectory(artifacts.Directory);
```

### `LayaConfig`

The contents of `rl_agent_config.json`. Missing keys fall back to the same defaults as Python's
`cfg.get(...)` (`max_len` 512, `head_max_len` 192, temperatures 1.0).

| Member | Description |
|---|---|
| `static LayaConfig Load(string path)` | Reads a config file. |
| `static LayaConfig Parse(string json)` | Parses config JSON. |
| `string? Encoder` | The encoder the checkpoint was trained on. For information only. |
| `int MaxLen` | Total sequence budget, in tokens (1024 on multilingual). |
| `int HeadMaxLen` | Budget for instructions plus all option fragments (256 on multilingual). |
| `IReadOnlyList<double> Temperature` | Per-question-type temperature `[choice, score, noul]`, clamped; the three entries of the config (a `temperature` that is not a list of three is refused at load, as Python does). |
| `IReadOnlyDictionary<string, double> TemperatureByOptions` | Per-bucket temperature, clamped. Keys look like `choice:3-5` (buckets `2`, `3-5`, `6-10`, `11+`). |
| `IReadOnlyList<double> TemperatureRaw` / `TemperatureByOptionsRaw` | What the checkpoint shipped, before clamping, as numbers (a value that is not a number reads `NaN`). |
| `IReadOnlyList<object?> TemperatureRawValues` / `IReadOnlyDictionary<string, object?> TemperatureByOptionsRawValues` | The same entries as the JSON held them (`long`, `double`, `string`, `bool`, `null`, list). |
| `IReadOnlyList<string> ClampedTemperatures` | Every temperature that was clamped into `[0.5, 5.0]`. A non-empty list means confidence from those buckets is uncalibrated. Entries read `name=<Python repr of the value> -> <applied>`, as Python's warning lists them. One `Trace.TraceWarning` listing every entry is raised at load time. |

```csharp
foreach (var warning in engine.Config.ClampedTemperatures)
    logger.LogWarning("Laya temperature clamped: {Bucket}", warning);
```

### `Question` (abstract) and subclasses

| Member | Description |
|---|---|
| `static ChoiceQuestion Choice(object instructions, params (string Label, object? Description)[] options)` | Choice with described options. |
| `static ChoiceQuestion Choice(object instructions, params string[] labels)` | Choice with bare labels. |
| `static ChoiceQuestion Choice(object instructions, IEnumerable<KeyValuePair<string, object?>> options)` | Choice from any ordered sequence. |
| `static ScoreQuestion Score(object instructions, params object?[] levels)` | Score over levels, lowest first. |
| `static ScoreQuestion Score(object instructions, IEnumerable<object?> levels)` | Same, from a sequence. |
| `static NoulQuestion Noul(object instructions, object? ifFalse = null, object? ifTrue = null)` | Yes/no, with optional wording for each side. |
| `QuestionType Type` | `Choice`, `Score` or `Noul`. |
| `object Instructions` | The prompt, as supplied. |
| `IReadOnlyList<int>? OptionOrder` | Which option each slot shows, or `null` for the canonical order. See [Option order](#option-order). |

- **`ChoiceQuestion`**: `IReadOnlyList<KeyValuePair<string, object?>> Options` (index N is the
  label for logit N), `IReadOnlyList<string> Labels`, `ChoiceQuestion WithOptionOrder(params int[] order)`
  and `WithOptionOrder(IEnumerable<int>? order)` (a copy with that order; `null` clears it).
- **`ScoreQuestion`**: `IReadOnlyList<object?> Levels`, lowest first, and the same `WithOptionOrder`.
- **`NoulQuestion`**: `object? IfFalse`, `object? IfTrue` (`null` means the default wording), the same
  `WithOptionOrder` (0 is the false option, 1 the true one), `NoulLabels? Labels` (`null` means `false` /
  `true`), `WithLabels(string? falseLabel, string? trueLabel)` and `WithoutLabels()`. See [Noul labels](#noul-labels).

Questions are immutable. You can reuse the same instance across calls, sets and threads.

### `QuestionType` (enum)

`Choice = 0`, `Score = 1`, `Noul = 2`. The values match Python's `QTYPES` and the model's type
embedding.

### `QuestionSet` : `IEnumerable<KeyValuePair<string, Question>>`

| Member | Description |
|---|---|
| `QuestionSet()` | An empty set. Supports collection-initializer syntax (`["id"] = …`). |
| `QuestionSet(IEnumerable<KeyValuePair<string, Question>> questions)` | Seeded from an ordered sequence. Later duplicates replace earlier ones in place. |
| `Question this[string id] { get; set; }` | Gets a question, or adds/replaces one. Replacing keeps the original position. |
| `void Add(string id, Question question)` | Appends a question. Throws `ArgumentException` on a duplicate id. |
| `bool ContainsId(string id)` | Whether the id is present. |
| `int Count` | Number of questions. |
| `IReadOnlyList<string> Ids` | Ids in insertion order. |

### `LayaResult`

| Member | Description |
|---|---|
| `Answer this[string id]` | The answer for one question. Throws `KeyNotFoundException` for an unknown id. |
| `bool TryGetAnswer(string id, out Answer? answer)` | Non-throwing lookup. |
| `IEnumerable<KeyValuePair<string, Answer>> Answers` | Every answer, in the order asked. |
| `IReadOnlyList<string> Ids` | Question ids, in the order asked. |
| `int Count` | Number of answers. |
| `string Model` | `"laya-rl-agent"`, the same value Python reports. |
| `Usage Usage` | Token accounting for the call. |

### `Answer` (abstract) and subclasses

| Member | Description |
|---|---|
| `QuestionType Type` | Which question type produced this answer. |
| `double Confidence` | 0..1. Entropy-based for choice and score, `max(p, 1-p)` for noul. |
| `double AnswerConfidence` | 0..1. `max(p)`, the same quantity on every question type. |
| `ActionInfo Action` | The action head's output. |
| `WindowInfo? Window` | Deciding window for a multi-window scan; otherwise null. Token end is exclusive. |
| `ChoiceAnswer AsChoice()` / `ScoreAnswer AsScore()` / `NoulAnswer AsNoul()` | Narrows to the typed answer. Throws `InvalidOperationException` on a mismatch. |

- **`ChoiceAnswer`**: `string Choice`, `IReadOnlyList<KeyValuePair<string, double>> Probabilities`
  (in option order), `double this[string label]`, `ReliabilityInfo? Reliability` (set by `OptionStabilityHook`).
- **`ScoreAnswer`**: `double Score` (expected level), `int MostLikelyLevel`,
  `IReadOnlyList<double> Probabilities`, `IReadOnlyList<object?> Legend`.
- **`NoulAnswer`**: `double Probability` (P(true)), `bool Value` (`Probability >= 0.5`).

### `ActionInfo` and `Usage` (record structs)

- `ActionInfo(double ActProbability)`: the model's own estimate of whether the answer can be
  acted on directly rather than escalated. It corresponds to Python's `action.act_probability`.
- `Usage(int InputTokens, int OutputTokens)`: non-padding input tokens across the batch.
  `OutputTokens` is always 0.
  Optional scan properties are `Windows`, `StateTokens`, `StateTokensDropped`, `Truncated`
  (all `int?`), `TruncatedQuestions` (`IReadOnlyList<string>?`) and
  `Options` (`IReadOnlyDictionary<string, OptionUsage>?`).
- `WindowInfo(int Index, int TokenStart, int TokenEnd, int Count)` and
  `OptionUsage(int Total, int Distinct, int? TokensPerOption)` are immutable record structs.
  See [Long prediction](#long-prediction) for their semantics.

### `LayaPresets` (static)

`Triage()`, `Email(IReadOnlyDictionary<string, string>? categories = null)`,
`Email(IEnumerable<KeyValuePair<string, string>> categories)`, `Guard()`, `Moderation()`, `Router()`,
and `DefaultEmailCategories`. Each method returns a new `QuestionSet`. See
[Built-in presets](#built-in-presets).

### Lower-level building blocks

These types are public so that you can inspect the prompt the model sees, test calibration, or
plug in a different tokenizer. `Predict` uses all of them internally. Most applications never need
them.

| Type | Members | Purpose |
|---|---|---|
| `SequenceBuilder` (static) | `TypeName(QuestionType)`, `RenderInstructions(Question)`, `RenderOptions(Question)`, `Build(ILayaTokenizer, object? state, Question, int maxLen, int headMaxLen, bool truncateLeft = false)` | Builds `[CLS] <type> question: … [SEP] [MASK] opt0 [MASK] opt1 … [SEP] state [SEP]` and returns the marker positions. Useful for seeing exactly how an option is rendered. |
| `Calibration` (static) | `TempMin` (0.5), `TempMax` (5.0), `ClampTemperature`, `TempBucket`, `ResolveTemperature`, `Probabilities`, `Softmax`, `ConfidenceFromProbs`, `AnswerConfidence`, `ExpectedScore`, `ArgMax`, `Round4` | Logits to calibrated probabilities, confidence and scores. |
| `Collator` (static) | `MinMarkers` (2), `Collate(IReadOnlyList<SequenceItem>, int padId)` | Pads a batch into the tensors the ONNX graph takes. |
| `CollatedBatch`, `SequenceItem` | tensor arrays and shapes | Collator input and output. |
| `PythonJson` (static) | `State`, `Criterion`, `Instructions`, `Dumps(value, escapeNonAscii, fallbackToStr)`, `Repr(double)` | Serialization that matches Python's `json.dumps` byte for byte, in the three dialects the prompt uses. |
| `Laya.Tokenization.ILayaTokenizer` | `Encode(string)`, `PadId`, `ClsId`, `SepId`, `MaskId`, `UnkId`, `MaskToken` | Tokenizer abstraction. `Encode` must add no special tokens. |
| `Laya.Tokenization.HfTokenizer` | `HfTokenizer(string tokenizerJsonPath)`, `IDisposable` | The shipped implementation. It removes the `post_processor` so no special tokens are added (caching the result next to the file, or in `%TEMP%` if read-only). Special-token ids are resolved from `tokenizer_config.json` + `tokenizer.json` at load time, so both mmBERT (`<pad>=0`, etc.) and ModernBERT (`[PAD]=50283`, etc.) tokenizers work. Throws if a token string is present in the config but absent from the id maps. |

```csharp
// See the exact option text the model scores for a question.
foreach (var line in SequenceBuilder.RenderOptions(Question.Noul("Is this spam?")))
    Console.WriteLine(line);
// false: no, the statement does not hold
// true: yes, the statement holds
```

---

## Errors

| Exception | Thrown by | When |
|---|---|---|
| `DirectoryNotFoundException` | `Create`, `ModelArtifacts.Resolve*` | No artifact in any location and `AllowDownload` is false. Also thrown when the given directory doesn't exist, or a download returns 404 / 401 / 403. The message lists what was tried and what to do. |
| `FileNotFoundException` | `Create`, `ModelArtifacts.Resolve*` | The directory exists but is missing a file. Most often `model.onnx.data` was left behind when copying. |
| `InvalidOperationException` | `Create` | `tokenizer.json` belongs to a different checkpoint (special-token id mismatch). |
| `OnnxRuntimeException` | `Create` | ORT couldn't load the graph, or the requested execution provider isn't installed. |
| `ArgumentException` | `Predict` | Empty `QuestionSet`, or a question whose options can't fit in `HeadMaxLen`. |
| `LayaSchemaException` (an `ArgumentException`) | `LayaStructured.*`, `Decide*` | The JSON schema is outside the supported subset (a free string, an array, a nested object, an unbounded integer, a duplicate label, more than 32 properties or options, a `$ref` cycle, ...); the message names the property. |
| `ArgumentException` | `Decide*` | Both or neither of a schema and questions were passed, or the threshold is invalid. |
| `ArgumentException` | `Predict`, `PredictBatch`, `PredictLong` | A question's `OptionOrder` is not a permutation of its option indices; the message is Python's and names the question. |
| `ArgumentException` | `Predict`, `PredictBatch`, `PredictLong` | A noul's `Labels` are blank, equal or `null` once stripped; the message is Python's and names the question. |
| `ArgumentException` | `Question.*`, `QuestionSet` | Duplicate choice label or question id, no options or levels, empty id. |
| `System.Text.Json.JsonException` | `Predict` | State contains a value with no JSON equivalent (a POCO, for example), or a circular reference. |
| `ObjectDisposedException` | `Predict` | The engine has been disposed. |
| `KeyNotFoundException` | `LayaResult[id]`, `ChoiceAnswer[label]` | Unknown id or label. Use `TryGetAnswer` for optional ids. |
| `InvalidOperationException` | `AsChoice` / `AsScore` / `AsNoul` | Answer type mismatch. |

---

## Performance

Expect **a few hundred milliseconds per call on CPU** for a 322M-parameter encoder. That's around
190–230 ms warm on a recent desktop x64 core. The first call takes roughly an extra second while
the session warms up, so run one throwaway `Predict` at startup if first-request latency matters.
The 33 ms figure in the Python README was measured on a T4 GPU and doesn't apply to CPU inference.

Latency is per *call*, not per question. The architecture is built around batching every question
into one forward pass, so asking four questions together costs about the same as asking one. Put
related questions in one `QuestionSet` rather than calling `Predict` once per question.

---

## Tests

The suite has three tiers, so it stays useful without the 1.3 GB artifact:

| Tier | Needs | Covers |
|---|---|---|
| 1 | nothing | `OptionStabilityHook` and its CPython `random` port against the recorded `option_stability_probe.json`, `PythonJson` dialects, collation, calibration math, option-budget truncation, presets, artifact-layout detection (`ModelArtifactsTests`), tokenizer special-token fallback against synthetic fixtures (`HfTokenizerFallbackTests`) |
| tokenizer | `tokenizer/tokenizer.json` | token ids and marker positions against recorded Python output |
| 2 | the full artifact | `Predict` against recorded Python answers, and a per-checkpoint shape sweep (72 configurations for multilingual and typed-decisions; 66 for english whose `max_len=512` drops the 1024-token length) — run against **both** artifact layouts when both are present (`onnx/<checkpoint>` fused, `onnx-split/<checkpoint>` split); a checkpoint missing one layout only skips that layout's rows |

```bash
# Run with all three checkpoints, fused layout (recommended)
LAYA_ONNX_ROOT=/path/to/onnx dotnet test --solution Laya.slnx

# Backward compat: multilingual only
LAYA_ONNX_DIR=/path/to/onnx/multilingual dotnet test --solution Laya.slnx
```

The split-layout theories (`...Split` test names) look for `<repo>/onnx-split/<checkpoint>`
via a fixed walk-up from the test binary — there is no split-layout environment variable yet.
They skip per-checkpoint like the fused ones do when that directory is absent.

Checkpoints and layouts whose artifacts are missing are skipped, not failed. **How many tests
run is not a fixed number** — most of Tier 2 is parameterized per checkpoint, per shape, and now
per layout, so the count grows every time golden-answer coverage or shape-sweep coverage grows.
As a concrete snapshot from this repository: the 646 tests that need no ONNX artifact at all
(Tier 1 plus the tokenizer-lookup fixtures) always run with `0` failed and `0` skipped; a filtered
run excluding the five model-backed classes (`PredictParityTests`, `ShapeSweepTests`,
`TokenizerParityTests`, `RouterEndToEndTests`, `ShortlistEndToEndTests`) confirms this:

```bash
dotnet bin/Release/net10.0/Laya.Tests.dll \
    -class- "Laya.Tests.PredictParityTests" \
    -class- "Laya.Tests.ShapeSweepTests" \
    -class- "Laya.Tests.TokenizerParityTests" \
    -class- "Laya.Tests.RouterEndToEndTests" \
    -class- "Laya.Tests.ShortlistEndToEndTests"
```

With every checkpoint present in **both** layouts, the full suite (including the five
model-backed classes above) is 1358 tests — up from a pre-split-layout snapshot of 1088;
the "621" this replaced was measured before several rounds of per-checkpoint parameterization and
had already gone stale independent of the split layout. Re-run the count yourself with
`dotnet test --solution laya-dotnet/Laya.slnx -c Release` once artifacts are in place, since this
number is expected to keep moving as coverage grows.

The parity vectors in `tests/Laya.Tests/golden/<checkpoint>/` are recorded by
[`tools/dump_golden.py`](https://github.com/NandhaKishorM/laya/blob/main/laya-dotnet/tools/dump_golden.py) `--checkpoint all`, which runs the **real** `laya.Agent.system_one` over the
same ONNX graph. The vectors come from the shipping Python code, not from a second implementation.
The same golden answers back both the fused and the split parity theories: the split graph is the
fused graph cut into two ONNX files, not a different model, so one recording serves both.

### Regenerating golden fixtures / CI

The goldens are recorded from the Python package, so they have to be re-recorded whenever a change
to `laya/` moves something they capture (sequence building, option rendering, calibration,
language detection, ...). One command does the whole chain: it downloads each checkpoint at the
Hugging Face revision pinned in `tools/regen_golden.py` (`HF_REVISION`), exports the fused layout
(`tools/export_onnx.py`) and the split layout (`laya-ts/scripts/export_onnx.py`), then runs
`tools/dump_golden.py` and `tools/dump_routing_golden.py` into `tests/Laya.Tests/golden/`.

```bash
# once: CPU-only torch plus the toolchain the committed goldens were recorded with
pip install "torch==2.14.0" --index-url https://download.pytorch.org/whl/cpu
pip install -r laya-dotnet/tools/requirements-regen.txt

# from the repository root; all three checkpoints and the routing goldens
python laya-dotnet/tools/regen_golden.py

# or one piece, with the exported artifacts somewhere that has room (1-3 GB per checkpoint)
python laya-dotnet/tools/regen_golden.py --checkpoint english --artifacts-root /path/to/artifacts
python laya-dotnet/tools/regen_golden.py --checkpoint routing   # no model needed

cd laya-dotnet  # global.json selects the SDK and Microsoft.Testing.Platform runner
LAYA_ONNX_ROOT=/path/to/artifacts/onnx dotnet test --solution Laya.slnx -c Release
```

Exports are reused when they are already present and were made from the same inputs, so only the
first run is slow. The tests find the split layout only at `<some ancestor of the test binary>/onnx-split`,
so with a custom `--artifacts-root` use a directory junction/symlink from the repository's
`onnx-split` to the exported `onnx-split` directory, or export at the default repository root.
A diff in `git diff -- laya-dotnet/tests/Laya.Tests/golden` after
regenerating is expected whenever the Python behavior changed on purpose; review it, and commit it
together with the C# change that follows it.

`.github/workflows/dotnet.yml` runs the same chain on every push and pull request (there is no path
filter, so a change under `laya/` triggers it): the `build` job re-records the routing goldens,
builds the whole solution with warnings as errors and runs the tests that need no model; one
`parity` job per checkpoint and layout (fused, split), and one for the router end-to-end tests
(which need english and multilingual together), exports that checkpoint, re-records its goldens
from the Python code at that commit and runs its model-backed classes against them.
`LAYA_TEST_CHECKPOINTS` selects the checkpoint theory rows and `LAYA_TEST_LAYOUTS` (`fused`,
`split`, or both when unset) the layout rows of the theories that have one per layout; the
split-only tests carry `[Trait("Layout", "split-only")]` and the layout-parameterised ones
`Layout=any`, which the split cell selects with `--filter-trait` (ordinary local runs still cover
everything). Every job then runs
`tools/check_test_skips.py`, because `dotnet test` reports skipped tests as success: it fails the
run when any test that should have run was skipped, and tolerates only the skips for checkpoints
the job does not export. The job logs print `git diff --stat` of the regenerated goldens against
the committed ones; that is informational (the C# tests and their tolerances are the gate).
Exports are cached on the pinned revision, the exporters, `requirements-regen.txt` and
`laya/common.py`; pinned Hugging Face downloads are cached separately.
The test project is an xUnit **v3** application running on Microsoft.Testing.Platform. The .NET 10
SDK no longer runs these projects through VSTest. That's why `laya-dotnet` has a
`global.json` that selects the `Microsoft.Testing.Platform` runner, and why the solution is passed
with `--solution` rather than as a positional argument.

---

## Not in v1

- Quantized artifacts.
- Async `Predict`.
- `embed_fn_from_agent` (mean-pooling the checkpoint's own encoder into a shortlist embedder) —
  `LayaShortlist` takes only a caller-supplied embedding function; see [Routing, language
  detection, email and shortlist](#routing-language-detection-email-and-shortlist).

## Known gaps

Default and long predictions are verified against goldens regenerated from Python
**0.4.11**, and routing against goldens from Python **0.5.12**. Language detection uses current script and mixed-language rules; `MixedSegment`
identifies the foreign line or field that overrides a mostly-English state. Undetermined
Latin text uses the router's configured default. Email cleaning follows current request,
disclaimer, signature and reply-header rules, including Portuguese, Spanish and French markers.

- **Opt-in features added in Python 0.3.21:** abstention (`min_confidence`) and per-language temperatures
  (`lang_temperatures`, with per-call `lang`) are ported (see "Abstention" and "Per-language temperatures" above).
  Calibration files and histogram binning (`calibration=` / `load_calibration`) are ported too (see "Calibration files and
  histogram binning" above); fitting and saving one (`fit_binning`, `save_calibration`) is not.
- **Structured decisions (Python 0.5.12)** are ported for JSON schemas: `Decide`, `DecideBatch`, `LayaStructured` and
  `DecisionResult` (see "Structured decisions"). The typed-model helpers are Python-only.
- **Also ported:** question option ordering and digest controls, and engine and
  router hooks and `OptionStabilityHook` (see [Hooks](#hooks) and [Option stability](#option-stability-optionstabilityhook)), and `Decide` / `DecideBatch` forward the per-call hooks to `Predict` / `PredictBatch`
  as Python's `decide` forwards `hooks=`. Batching is ported (`PredictBatch`, `LayaRouter.PredictBatch` / `RouteBatch`), and so are the
  router `diagnostics` sink (`LayaBatchDiagnostics`) and the language `explain` diagnostics.
- **Usage diagnostics:** Python's `state_tokens`, `truncated`, `state_tokens_dropped`, `truncated_questions`
  and `options` are reported by `Predict`, `PredictBatch` and `PredictLong`, as Python's `system_one` is
  `predict_batch([state])`.

## Differences from Python

Where this SDK deliberately does not match the Python reference, so nobody has to find out from a failing load:

- **`max_len` and `head_max_len` are checked when the config is loaded.** An integer `>= 0` or a boolean (`true` is 1,
  `false` is 0, as in Python) is accepted. Any other value is refused by `LayaConfig.Parse` / `LayaEngine.Create` with
  an `InvalidDataException`: a float, string, `null`, list or object gets the `TypeError` text Python raises at the first
  prediction (head first, then `max_len`), and a negative integer gets a message naming the field and value, because
  Python then slices from the end, which this port does not support. Python loads such a checkpoint and fails later. The
  related corner: a small *fractional* `head_max_len` that Python happens to survive (roughly up to 8 plus 4 per option)
  is refused here too.
- **Structured decisions take a JSON schema only.** `questions_from_pydantic` and `answer_to_pydantic` are Python-only (no
  pydantic here). A pydantic model is not accepted, so the "expected a JSON schema dict or a pydantic model" text of
  `decide` is kept for a schema that is not an object. Python's `dict(answers)` for `decide(questions=...)` is
  `IReadOnlyDictionary<string, Answer>`, and `DecisionResult.Values` holds each answer as a JSON object in Python's answer
  shape for a questions-mode result. An empty property name cannot become a question id. A non-array `anyOf` / `oneOf` is
  a `LayaSchemaException` ("unsupported schema"), as in Python.
- **`LangTemperatures` is a typed table.** Python also refuses a key that is not a string, an entry or
  `temperature_by_options` that is not a mapping, and a `temperature` that is not a list; a typed table cannot hold
  those, so only the three-value check (and the inherited-list check) remains. A warning prints a float the way Python
  prints a float (`99.0`), where Python prints the `99` an integer was written as.
- **A router takes the language, and the token budgets, in the places Python does.** `LayaPredictOptions.Lang` on
  `LayaRouter.Predict` and `LayaBatchOptions.Lang` / `MaxLen` / `HeadMaxLen` on `LayaRouter.PredictBatch` throw
  `ArgumentException`: Python's `predict` has the one `lang` argument, and `predict_batch` has no such arguments (it is a
  `TypeError` there), only the per-request keys.
- **A version 2 calibration file's checkpoint-identity warning is not emitted.** Python warns when the `model_id_or_path`,
  `subfolder` or `config` a file records differs from the agent's, but its `model_id_or_path` is the string the caller
  passed (a PyTorch checkpoint path or Hub id), which this SDK has no equivalent of. Temperatures, binning and errors are
  unaffected, and the file loads as Python's does.
- **A calibration file's refusals are `InvalidDataException`.** Python raises `ValueError` (and an `OverflowError` for an
  integer too large for a float); the message here is the exception's name and text, as for a malformed checkpoint config.
  The clamp warning is a `RuntimeWarning` in Python; it reaches `Trace` here as text, with no category, shown once per call
  site.
- **JSON nesting.** Config and tokenizer JSON is read like `json.loads`, with the nesting cut-off set to 2,997 levels,
  what CPython 3.12 measured from a shallow call. Python's real limit depends on the call depth at the point of loading.
- **Config and calibration files are decoded as strict UTF-8.** Python opens them with the locale's encoding (cp1252 on a default Windows
  install), which only differs for non-ASCII bytes; a BOM is rejected, as `json.loads` does.

---

## License

Apache 2.0. Developed by Convai Innovations.
