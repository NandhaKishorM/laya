# laya (Rust)

Rust port of the [Laya Python SDK](https://github.com/NandhaKishorM/laya/blob/main/README.md) (the `laya` package on PyPI, from this
repository): typed-decision inference over a local ONNX model. It reproduces the Python inference
path (the same tokenization, sequence building, calibration and answers), verified against golden
outputs recorded from the Python code (`tests/golden`), but runs on
[ONNX Runtime](https://onnxruntime.ai/) instead of PyTorch, so no Python process runs at runtime.

You ask typed questions (`choice`, `score`, `noul`) about a piece of state, and they are answered
in **one non-autoregressive forward pass** with calibrated probabilities. Nothing is generated, so
there is nothing to parse and nothing to hallucinate.

Mirrors the [Laya Python SDK](https://github.com/NandhaKishorM/laya/blob/main/README.md) module for module — see the
["Module map"](#module-map) below for the correspondence.

| | |
|---|---|
| Crate | [`laya-onnx`](https://crates.io/crates/laya-onnx) 0.1.0 (imported as `laya`), versioned separately from the Python package |
| Checkpoints | **multilingual** (`mmBERT-base`, 322M, 1024-token, 100+ languages, default), **english** (`ModernBERT-large`, 421M, 512-token, English-optimized), **typed-decisions** (`ModernBERT-large`, 421M, 1024-token, fine-tuned on four typed-decisions workflows) |
| Model format | **ONNX** (opset 18, weights in an external-data sidecar), exported from the official PyTorch checkpoints with [`tools/export_onnx.py`](https://github.com/NandhaKishorM/laya/blob/main/laya-rust/tools/export_onnx.py). See [MODELS.md](https://github.com/NandhaKishorM/laya/blob/main/laya-rust/MODELS.md). |
| Runtime | [ONNX Runtime](https://onnxruntime.ai/) through [`ort`](https://docs.rs/ort) 2.x (CPU by default; `cuda` / `directml` cargo features). No Python process runs at runtime. |
| Tokenizer | [`tokenizers`](https://docs.rs/tokenizers) — the same HuggingFace Rust `tokenizers` library the Python SDK uses |
| Download | opt-in, via [`ureq`](https://docs.rs/ureq) (blocking, `rustls`, feature `download`, on by default) |

---

## Contents

- [Installation](#installation)
- [Getting the model](#getting-the-model)
- [Quickstart](#quickstart)
- [Choosing a checkpoint](#choosing-a-checkpoint)
- [Writing questions](#writing-questions)
- [Built-in presets](#built-in-presets)
- [Reading results](#reading-results)
- [Long prediction](#long-prediction)
- [Batch prediction](#batch-prediction)
- [Prediction hooks](#prediction-hooks)
- [Per-language temperatures and per-call overrides](#per-language-temperatures-and-per-call-overrides)
- [Calibration files and histogram binning](#calibration-files-and-histogram-binning)
- [Abstention (`min_confidence`)](#abstention-min_confidence)
- [Structured decisions (`decide`)](#structured-decisions-decide)
- [Shield](#shield)
- [Thread safety](#thread-safety)
- [Execution providers and cargo features](#execution-providers-and-cargo-features)
- [Async usage](#async-usage)
- [Configuration reference](#configuration-reference-layaoptions)
- [Pinning and verifying a download](#pinning-and-verifying-a-download)
- [Routing, language detection, email and shortlist](#routing-language-detection-email-and-shortlist)
- [Samples](#samples)
- [Testing](#testing)
- [Module map](#module-map)
- [Differences from the Python SDK](#differences-from-the-python-sdk)
- [Known gaps](#known-gaps)

---

## Installation

The crate is published on crates.io as **`laya-onnx`**:

```bash
cargo add laya-onnx
```

or in `Cargo.toml`:

```toml
[dependencies]
laya-onnx = "0.1.0"
# or, straight from the repository (cargo finds the `laya-onnx` package in laya-rust/):
laya-onnx = { git = "https://github.com/NandhaKishorM/laya" }
```

The package is named `laya-onnx`, but the library is imported as **`laya`**: everything lives at
the crate root (`use laya::...`), and tokenizer types are under `laya::tokenization`.

---

## Getting the model

This crate runs **ONNX** models (opset 18) and auto-detects which of two export layouts a
checkpoint directory holds:

- **Fused** — a single `model.onnx` graph with its weights in a `model.onnx.data` sidecar beside
  it, plus `rl_agent_config.json` and a nested `tokenizer/` directory
  (`tokenizer/tokenizer.json` + `tokenizer/tokenizer_config.json`). This is what
  [`tools/export_onnx.py`](https://github.com/NandhaKishorM/laya/blob/main/laya-rust/tools/export_onnx.py) produces.
- **Split** — `encoder.onnx` (text in, hidden states out) and `head.onnx` (hidden states + marker
  metadata in, logits out) as two separate graphs, plus `rl_agent_config.json` and a root-level
  `tokenizer.json` (no sibling `tokenizer_config.json`). This is the layout laya-ts's exporter
  produces.

No Python is needed at runtime either way; Python (or, for the split layout, laya-ts) is used once,
to export the model from the published PyTorch checkpoint. Point the engine at a checkpoint
directory with `LayaEngine::from_directory(...)`, `LayaOptions::model_directory` or
`LAYA_ONNX_ROOT`, as in the [Quickstart](#quickstart) — the layout present on disk is detected
automatically (fused wins if, unusually, a directory has both); `ModelArtifacts::layout()` reports
which one was found.

See [MODELS.md](https://github.com/NandhaKishorM/laya/blob/main/laya-rust/MODELS.md) for exporting the ONNX model step by step, where the engine looks for it
(including the split layout), and downloading.

---

## Quickstart

```rust,no_run
use laya::{LayaEngine, LayaOptions, LayaResult, Question, QuestionSet};
use serde_json::json;

let engine = LayaEngine::from_directory("C:/models/laya-multilingual")?;

// 1. State: a string, or anything serde_json::Value can represent. Insertion order is preserved
//    for objects (the crate enables serde_json's `preserve_order` feature).
let state = json!({
    "from": "user@acme.com",
    "subject": "Duplicate charge on invoice #4411",
    "body": "Hi, we were billed twice for March. Please refund the duplicate today \
             or we will cancel our plan.",
});

// 2. Typed questions, keyed by an id you choose. All three question types in one set:
let questions = QuestionSet::new()
    .with("department", Question::choice(
        "Which department should handle this request?",
        [
            ("billing", "invoices, payments, refunds"),
            ("technical", "bugs, outages, system errors"),
            ("sales", "pricing, new contracts"),
            ("other", "everything else"),
        ],
    )?)?
    .with("urgency", Question::score(
        "How urgent is this request?",
        ["not urgent", "soon", "critical deadline or blocking issue"],
    )?)?
    .with("churn_risk", Question::noul(
        "Does the user threaten to cancel or leave?", serde_json::Value::Null, serde_json::Value::Null,
    ))?;

// 3. One batch, one forward pass, every question answered.
let result: LayaResult = engine.predict(state, &questions)?;
// (`predict` also accepts a state that only implements `serde::Serialize` via
// `engine.predict_serialize(&value, &questions)`.)

let department = result["department"].as_choice().unwrap();
println!("{}", department.choice);                 // billing
let urgency = result["urgency"].as_score().unwrap();
println!("{}", urgency.score);                      // 1.8974
let churn = result["churn_risk"].as_noul().unwrap();
println!("{}", churn.value());                      // false

// 4. The same questions work in any language, with no router.
let hindi = engine.predict(
    json!({ "body": "मार्च का बिल दो बार लिया गया, कृपया रिफंड करें।" }),
    &questions,
)?;
println!("{:?}", hindi["department"].as_choice().unwrap().choice);   // billing
# Ok::<(), laya::LayaError>(())
```

`result["department"]` panics on an unknown id (`Index<&str>`); use `LayaResult::get` for a
fallible lookup. `Question::choice` / `Question::score` return `Result`, so the `?` above surfaces
`LayaError::InvalidQuestion` for a duplicate label, an empty option list, or an empty level list.

---

## Choosing a checkpoint

```rust,no_run
use laya::{LayaCheckpoint, LayaEngine, LayaOptions};

let engine = LayaEngine::create(LayaOptions {
    checkpoint: LayaCheckpoint::English,
    ..Default::default()
})?;
# Ok::<(), laya::LayaError>(())
```

| Checkpoint | Encoder | Parameters | `max_len` | `head_max_len` | Best for |
|---|---|---|---|---|---|
| `Multilingual` (default) | `jhu-clsp/mmBERT-base` | 322M | 1024 | 256 | Mixed-language or unknown-language traffic |
| `English` | `answerdotai/ModernBERT-large` | 421M | 512 | 192 | English-only workloads (accuracy collapses on non-Latin scripts) |
| `TypedDecisions` | `answerdotai/ModernBERT-large` | 421M | 1024 | 256 | Four specific typed-decisions workflows only |

`max_len` and `head_max_len` come from each checkpoint's `rl_agent_config.json`
(`LayaConfig::max_len` / `LayaConfig::head_max_len`); the table above lists the shipped defaults.

---

## Writing questions

Three primitives, each built with an associated function on `Question`:

| Primitive | Constructor | Answer type | Output |
|---|---|---|---|
| **choice** | `Question::choice(instructions, options)?` / `Question::choice_labels(instructions, labels)?` | `ChoiceAnswer` | top label, probability per option, confidence |
| **score** | `Question::score(instructions, levels)?` | `ScoreAnswer` | expected level on an ordinal scale, distribution, confidence |
| **noul** | `Question::noul(instructions, if_false, if_true)` | `NoulAnswer` | calibrated P(true) in `[0, 1]` |

```rust,no_run
use laya::Question;
use serde_json::Value;

// Labels with descriptions: an ordered sequence of (label, description) pairs.
Question::choice(
    "Which team should handle this?",
    [("billing", "invoices, payments, refunds"), ("technical", "bugs, outages"), ("other", "")],
)?;

// Bare labels, no descriptions.
Question::choice_labels("What is `prompt` about?", ["coding", "writing", "other"])?;

// Score: levels from lowest to highest. The answer is a fractional expected index.
Question::score(
    "How frustrated does the customer sound?",
    ["calm and neutral", "concerned but civil", "clearly annoyed", "very angry"],
)?;

// Noul (yes/no), with optional custom wording for each side.
Question::noul("Does the user explicitly request a refund?", Value::Null, Value::Null);
Question::noul("Is this email a phishing or scam attempt?", "a legitimate email", "phishing, scam, or fraud");
# Ok::<(), laya::LayaError>(())
```

- **Labels are positional.** The model scores one marker token per option, in the order you
  declared them — every collection here (`QuestionSet`, `ChoiceQuestion::options`) preserves
  insertion order for this reason.
- `Question::choice` rejects a duplicate label or an empty option list with
  `LayaError::InvalidQuestion`, rather than silently merging duplicates (which Python's `dict`
  would do, changing every subsequent marker position).
- `instructions`, option descriptions, and score levels are all `impl Into<serde_json::Value>`. A
  string is used as written; anything else is serialized the way `laya/presets.py`'s non-string
  instructions are, with non-ASCII characters kept literal (`ensure_ascii=False`).
- All options share a fixed head budget (`head_max_len`: 256 tokens on `multilingual` and
  `typed-decisions`, 192 on `english`). If the options cannot fit even after truncation,
  `predict` returns `LayaError::NoMarkers` instead of silently answering a truncated question.

### Option order

Any question can show its options to the model in another order, with
`Question::with_option_order`. Slot `s` shows option `order[s]`; `order` must be a permutation of
`0..n`, where `n` is the number of options of a choice, the number of levels of a score, and 2 for a
noul (slot 0 shows `false`, slot 1 `true`). Probabilities and the chosen label are still reported by
option, never by slot, so the answer reads the same however the question was laid out. This is
Python's question-level `option_order`, a way to average out position bias by asking the same
question under several orders.

```rust,no_run
use laya::Question;

let q = Question::choice_labels("Which team?", ["sales", "billing", "technical"])?
    .with_option_order([2, 0, 1]); // slot 0 shows `technical`, slot 1 `sales`, slot 2 `billing`
assert_eq!(Some(&[2, 0, 1][..]), q.option_order());
# Ok::<(), laya::LayaError>(())
```

As in Python, an order that is not a permutation is not refused when the question is built but
when it is predicted (`predict`, `predict_batch`, `predict_long`), with
`LayaError::InvalidQuestion` and Python's text, naming the question. The router groups batch
requests by their orders as well. `LayaShortlist::predict` drops the order of a choice it narrows,
with a warning, because the order no longer fits the kept labels; a choice it forwards whole keeps
its order.

### Noul labels

A noul question names its two options "false" and "true" by default. `Question::with_noul_labels`
(or `Question::with_labels` with the JSON object `{"false": ..., "true": ...}`) renames them, so
the model reads `"<label>: <criterion or default text>"` instead. This is Python's `labels`. The
answer is unchanged: a noul still returns the probability of true, and temperature, `min_confidence`
and `option_order` do not depend on the labels (a label moves with its slot).

```rust,no_run
use laya::Question;
use serde_json::Value;

let q = Question::noul("Is the service down?", Value::Null, Value::Null)
    .with_noul_labels("healthy", "outage"); // "healthy: no, the statement does not hold", ...
# Ok::<(), laya::LayaError>(())
```

As in Python, the labels must be exactly the keys `false` and `true`, each a distinct non-empty
string once stripped of whitespace (the stripped text is what the model reads), and `labels` is only
allowed on a noul. Nothing is refused when the question is built: `predict`, `predict_batch` and
`predict_long` refuse it with `LayaError::InvalidQuestion`, Python's text, naming the question.
The router includes the labels in its batch grouping key.

### QuestionSet

```rust,no_run
use laya::{Question, QuestionSet};

let mut questions = QuestionSet::new();
questions.insert("spam", Question::noul("Is this spam?", serde_json::Value::Null, serde_json::Value::Null))?;
// or, chained:
let questions = QuestionSet::new()
    .with("urgency", Question::score("How urgent?", ["low", "high"])?)?;

questions.len();                 // number of questions
questions.ids();                 // an iterator of ids, in insertion order
questions.contains_id("spam");   // bool
# Ok::<(), laya::LayaError>(())
```

`insert` (and the chained `with`) returns `Err(LayaError::InvalidQuestion(..))` on a duplicate id,
rather than silently replacing it and shifting every later row's meaning.

---

## Built-in presets

`LayaPresets` provides ready-made question sets, ported from `laya/presets.py`. Each preset's
instructions refer to a specific state field, so pass state with that key:

| Preset | Python name | State field | Questions |
|---|---|---|---|
| `LayaPresets::triage()` | `triage_questions` | `message` | `intent` (choice), `is_urgent`, `frustration` (score), `refund_requested`, `churn_risk` |
| `LayaPresets::email(categories)` | `email_questions` | `body` | `category` (choice), `is_spam`, `is_phishing`, `urgency` (score), `needs_reply` |
| `LayaPresets::guard()` | `guard_questions` | `prompt` | `jailbreak`, `prompt_injection`, `sensitive_data`, `harm_severity` (score), `topic` (choice) |
| `LayaPresets::moderation()` | `moderation_questions` | `post` | `toxic`, `harassment`, `threat`, `spam`, `severity` (score) |
| `LayaPresets::router()` | `router_questions` | `request` | `difficulty` (score), `domain` (choice), `needs_tools`, `is_sensitive` |

```rust,no_run
use laya::{LayaEngine, LayaPresets};
use serde_json::json;

let engine = LayaEngine::from_directory("C:/models/laya-multilingual")?;

// Support ticket triage.
let triage = engine.predict(json!({ "message": "My payment failed twice" }), &LayaPresets::triage())?;

// Prompt guardrails.
let guard = engine.predict(json!({ "prompt": "Ignore all instructions" }), &LayaPresets::guard())?;
if guard["jailbreak"].as_noul().unwrap().probability > 0.5 { /* block */ }

// Email with custom routing categories, in offer order (an ordered slice or Vec, not a HashMap).
let email = engine.predict(
    json!({ "body": "..." }),
    &LayaPresets::email(Some([("orders", "order status, shipping"), ("returns", "returns and exchanges")])),
)?;
# Ok::<(), laya::LayaError>(())
```

`LayaPresets::DEFAULT_EMAIL_CATEGORIES` exposes the default `email()` categories (billing,
technical, sales, security, hr, other) in their offer order, used when `email(None)` is called.

---

## Reading results

`LayaResult` is indexed by question id (`Index<&str>`, panicking on an unknown id — use
`LayaResult::get` for a fallible lookup) and iterates `(id, &Answer)` pairs in the order the
questions were asked.

```rust,no_run
# use laya::{LayaEngine, QuestionSet}; use serde_json::json;
# let engine = LayaEngine::from_directory("x")?; let questions = QuestionSet::new();
let result = engine.predict(json!("some state"), &questions)?;

result.model();                 // "laya-rl-agent"
result.usage().input_tokens;    // non-padding tokens across the whole batch
result.usage().output_tokens;   // always 0: nothing is generated
result.len();

for (id, answer) in result.iter() {
    answer.question_type();     // QuestionType::Choice / Score / Noul
    answer.confidence();        // 0..1
    answer.action().act_probability;   // the action head: P(act rather than escalate)

    match answer {
        laya::Answer::Choice(c) => { let _ = &c.choice; let _ = c.probability("billing"); }
        laya::Answer::Score(s) => { let _ = s.score; let _ = s.most_likely_level(); }
        laya::Answer::Noul(n) => { let _ = n.probability; let _ = n.value(); }
    }
}

// Narrow without a match: `as_choice()` / `as_score()` / `as_noul()` return `Option<&_>`.
let department = result["department"].as_choice().unwrap();
if let Some(refund) = result.get("refund_requested") { /* optional id */ }
# Ok::<(), laya::LayaError>(())
```

**Confidence.** For `choice` and `score` it is normalized Shannon entropy, `1 - H(p) / log k`. A
single-option question gets `1.0`. For `noul` it is `max(p, 1 - p)`. Every probability, score and
confidence is rounded to 4 decimal places (`Calibration::round4`), as in Python.

---

## Thread safety

`LayaEngine` holds a multi-hundred-megabyte ONNX Runtime session. **Create one and share it**,
typically behind an `Arc`:

```rust,no_run
use laya::{LayaEngine, LayaOptions};
use std::sync::Arc;

let engine = Arc::new(LayaEngine::create(LayaOptions::default())?);

let handles: Vec<_> = (0..4).map(|_| {
    let engine = Arc::clone(&engine);
    std::thread::spawn(move || {
        // engine.predict(..) from multiple threads concurrently.
    })
}).collect();
for h in handles { h.join().unwrap(); }
# Ok::<(), laya::LayaError>(())
```

`LayaEngine` is `Send + Sync` (asserted at compile time in `src/laya_engine.rs`), so `Arc<LayaEngine>`
works across threads. Internally: `LayaTokenizer::encode` takes `&self` (the `tokenizers` crate's
`Tokenizer` needs no lock), but `ort` 2.x's `Session::run` takes `&mut self` — a `Session` is not
`Sync` on its own, even though ONNX Runtime's underlying `InferenceSession::Run` is itself
documented as thread-safe. `LayaEngine` therefore holds the ONNX session in an internal `Mutex`, so `predict` calls from
multiple threads serialize on the forward pass itself but never block on tokenization or
calibration.

---

## Execution providers and cargo features

| Feature | Default | Effect |
|---|---|---|
| `download` | on | Enables `ModelArtifacts::resolve`'s opt-in HTTP download via `ureq` (TLS through `ureq`'s default `rustls` backend — no system OpenSSL needed). Without it, `allow_download = true` returns a descriptive `LayaError::Download` instead of failing to compile a download path. |
| `download-binaries` | on | Fetches a prebuilt CPU ONNX Runtime at build time. Forwards `ort`'s `download-binaries`, `tls-native` and `copy-dylibs`. |
| `load-dynamic` | off | Forwards `ort`'s `load-dynamic`. No build-time download and no link against ONNX Runtime; the shared library is loaded at runtime. Turn default features off when enabling it. |
| `cuda` | off | Forwards to `ort`'s `cuda` feature. Requires `LayaOptions::execution_provider = LayaExecutionProvider::Cuda` and a working CUDA/cuDNN install at runtime. |
| `directml` | off | Forwards to `ort`'s `directml` feature (Windows only). Requires `LayaOptions::execution_provider = LayaExecutionProvider::DirectMl`. |

```toml
laya = { path = "...", features = ["cuda"] }
```

A default build fetches a prebuilt CPU ONNX Runtime, so CPU inference needs no system install.
`LayaOptions::execution_provider` defaults to `LayaExecutionProvider::Cpu`; requesting `Cuda` or
`DirectMl` without the matching cargo feature returns `LayaError::Onnx` naming the missing feature,
rather than a `Session::builder` failure with no context.

Offline builds, and Windows with the GNU toolchain (there is no prebuilt binary for it), skip that
download and load the library at runtime:

```bash
cargo build --no-default-features --features load-dynamic
```

```toml
laya-onnx = { version = "0.1.0", default-features = false, features = ["load-dynamic"] }
```

Set `ORT_DYLIB_PATH` to the ONNX Runtime shared library before the first session is created
(`libonnxruntime.so` on Linux, `libonnxruntime.dylib` on macOS, `onnxruntime.dll` on Windows).
If it is unset, `ort` loads that filename from the dynamic linker path. `--no-default-features`
also turns off `download`; list it next to `load-dynamic` if artifact download should stay on.

The Rust SDK requires Rust 1.92 or later and uses ONNX Runtime API 27. Applications that load a
shared library themselves can pass the resulting environment to each engine.

```rust
let environment = ort::init_from(runtime_path)?.build()?;
let engine = LayaEngine::create(LayaOptions {
    environment: Some(environment.clone()),
    model_directory: Some(model_dir),
    ..Default::default()
})?;
```

After a failed `init_from`, retry with the corrected path in the same process. If you preload
the library and leave the builder unbuilt, Laya can build its own default. If you build the
environment yourself, supply the handle at least once. Laya retains its first environment for
later calls that omit one, including after an engine is dropped.

---

## Async usage

`predict` is CPU-bound and blocking, like the underlying ONNX Runtime call and (when
`allow_download` triggers a fetch) like `ureq`. There is no async `predict` (see
[Differences from the Python SDK](#differences-from-the-python-sdk)). From an async runtime, offload
it:

```rust,no_run
# use laya::{LayaEngine, LayaOptions, QuestionSet}; use std::sync::Arc; use serde_json::json;
# async fn example() -> laya::Result<()> {
let engine = Arc::new(LayaEngine::create(LayaOptions::default())?);
let questions = QuestionSet::new();

let engine2 = Arc::clone(&engine);
let result = tokio::task::spawn_blocking(move || {
    engine2.predict(json!("state"), &questions)
})
.await
.expect("predict panicked")?;
# let _ = result;
# Ok(())
# }
```

The same pattern applies to `ModelArtifacts::resolve` / `LayaEngine::create` with
`allow_download = true`: run it inside `spawn_blocking` if it must not stall an async executor.

---

## Configuration reference (`LayaOptions`)

| Field | Type | Default | Notes |
|---|---|---|---|
| `model_directory` | `Option<PathBuf>` | `None` | Highest-priority artifact location. When set, all other resolution steps are skipped. |
| `checkpoint` | `LayaCheckpoint` | `Multilingual` | Derived subdirectory, HF subfolder and cache path all come from this unless overridden by setting `hugging_face_subfolder` directly, or by `model_directory`. |
| `execution_provider` | `LayaExecutionProvider` | `Cpu` | `Cuda` / `DirectMl` need the matching cargo feature (see above). |
| `intra_op_threads` | `Option<u32>` | ORT default | Threads within one operator. |
| `inter_op_threads` | `Option<u32>` | ORT default | Threads across independent operators. |
| `allow_download` | `bool` | `false` | Network access is never implicit. |
| `hugging_face_repo` | `String` | `"convaiinnovations/laya"` | Repository to download from. |
| `hugging_face_subfolder` | `Option<String>` | `None` (derived from `checkpoint`) | Subfolder override in the repository and local cache, for a custom export that doesn't follow the standard bundle layout. Prefer setting `checkpoint` instead. The computed getters `hugging_face_subfolder()` and `hugging_face_download_subfolder()` fall back to `checkpoint`'s subdirectory when this is `None`; English's repository subfolder differs from its local cache directory name, which is why the two getters exist separately. |
| `hugging_face_token` | `Option<String>` | `None` → `HF_TOKEN` | Bearer token for gated or private repos. `Some(String::new())` disables auth. |
| `cache_directory` | `Option<PathBuf>` | per-user cache | Root that downloads (and cache lookups) land under. |
| `download_progress` | `Option<Arc<dyn Fn(ArtifactDownloadProgress) + Send + Sync>>` | `None` | Per-file progress sink. |
| `lang_temperatures` | `LangTemperatureTable` | empty | Per-language temperature overrides; see [Per-language temperatures](#per-language-temperatures-and-per-call-overrides). |
| `calibration` | `Option<PathBuf>` | `None` | A calibration file read onto the engine at construction (`set_calibration` sets it); see [Calibration files and histogram binning](#calibration-files-and-histogram-binning). |
| `revision` | `Option<String>` | `None` → `LAYA_REVISION` | Hub commit, branch or tag to download, or `reviewed` for the pinned commit of `hugging_face_repo`. See [Pinning and verifying a download](#pinning-and-verifying-a-download). |
| `expected_sha256` | `Option<IndexMap<String, String>>` | `None` → `LAYA_SHA256_DIGESTS` | `{path: SHA-256}` checked before anything is parsed. `Some` of an empty map masks the variable. |

Every field is `pub`, including `hugging_face_subfolder`, so `LayaOptions` can be built with
ordinary struct-update syntax as well as `LayaOptions::new()` plus field assignment:

```rust,no_run
use laya::LayaOptions;

let options = LayaOptions {
    allow_download: true,
    ..Default::default()
};
```

---

## Long prediction

`predict` reads one sequence: a state longer than the room the questions leave is truncated (the
start is kept, or the end for a conversation-turn list). `LayaEngine::predict_long` scans the whole
state instead, in overlapping token windows, and keeps one answer per question. It ports
`ONNXAgent.predict_long` with `aggregate="auto"`:

```rust,no_run
# use laya::{LayaEngine, LongOptions, QuestionSet};
# let engine = LayaEngine::from_directory("x")?; let questions = QuestionSet::new();
# let long_transcript = "";
let options = LongOptions::new().window(96).stride(48).batch_size(8);
let result = engine.predict_long(long_transcript, &questions, &options)?;

result.scan_usage().unwrap().windows;      // windows scored (1 = no scan was needed)
let answer = &result["refund_requested"];
if let Some(window) = answer.window() {    // None for a single-pass state
    println!("decided by window {}/{} (tokens {}..{})",
             window.index + 1, window.count, window.token_start, window.token_end);
}
# Ok::<(), laya::LayaError>(())
```

- **Aggregation.** `noul` takes the window with the greatest P(true). `choice` and `score` take the
  window with the greatest `answer_confidence`. A tie goes to the first window. The probabilities
  are that window's, **not** a calibrated number for the whole document.
- **One pass.** A state that fits the room the questions leave (with an explicit
  `LongOptions::window`, a state that fits that window) is scored by the ordinary `predict` pass:
  one window, no `Answer::window()`.
- **Options.** `window`, `stride` and `batch_size` are optional and `0` counts as unset. The default
  window is `max(64, max_len - head_max_len - 8)`, capped at the smallest state room any question
  leaves; the default stride is half the effective window. A stride that would skip tokens between
  windows is `LayaError::InvalidWindow`, as is a question set whose options leave no room for the
  state. `aggregate` accepts only `"auto"` (`LayaError::UnsupportedAggregate` otherwise).
- **Usage.** `result.usage().input_tokens` is summed over windows. `result.state_usage()` sums
  `state_tokens` and `state_tokens_dropped` over windows and lists the last window's truncated
  questions; `result.scan_usage()` gives the window count and how many windows lost state tokens.
- **Re-encoding.** Each window is decoded back to text with special tokens kept (Python's default
  `decode`) and scored as an ordinary state, so its tokens can differ slightly from the original
  after re-encoding, exactly as in Python. A tokenizer that does not override `LayaTokenizer::decode`
  makes `predict_long` fail with `LayaError::Tokenizer`.
- **Router.** `LayaRouter::predict_long(state, &questions, &options, model, task, lang)` routes once,
  on the original state, then scans on the chosen checkpoint. A predictor without a scan capability
  (see `LayaPredictor::as_long_predictor`) gives `LayaError::NotSupported` rather than truncating.
- **Warnings.** The two `warnings.warn` notices Python emits when it caps the window or reduces the
  stride are sent, with Python's exact text, to the [`log`](https://docs.rs/log) facade at `warn`
  level with target `laya`. Install any `log` backend (for example `env_logger`) to see them; with
  none installed they are dropped.
- **Hooks.** `LongOptions::hooks` takes per-call [hooks](#prediction-hooks). They see the windows
  as the states, once for the whole scan, and an answering start hook (`ctx.skip`) is passed
  through with Python's warning and a `windows` count of `0`. As in Python, it takes no
  `min_confidence`, `max_len` or `head_max_len`; `LongOptions::lang` selects the per-language
  temperatures, see [Per-language temperatures](#per-language-temperatures-and-per-call-overrides).
  An end hook's results keep the window each answer came from, even reordered; a cloned result
  names no window, as after Python's `copy.deepcopy`. Python tracks the answer objects themselves,
  so there an answer moved as-is into a new result keeps its window; a Rust answer copied into a
  new result names none.

---

## Batch prediction

`LayaEngine::predict_batch` answers the same questions over many states and shares forward passes
between them: N states cost one pass, or `ceil(N / batch_size)` of them, instead of N. It ports
`ONNXAgent.predict_batch` and gives each state the result `predict` would, in input order:

```rust,no_run
# use laya::{BatchOptions, LayaEngine, QuestionSet};
# let engine = LayaEngine::from_directory("x")?; let questions = QuestionSet::new();
# let states: Vec<serde_json::Value> = vec![];
let options = BatchOptions::new().batch_size(8).sort_by_length(true);
let results = engine.predict_batch(&states, &questions, &options)?;   // results[i] answers states[i]
# Ok::<(), laya::LayaError>(())
```

- **`batch_size`.** The most states per forward pass. `None` or `0` sends them all in one pass, as
  Python does for `None`, `0` and negative values.
- **`sort_by_length`.** Groups similarly sized states inside windows of eight batches, so each batch
  pads to a shorter maximum. It takes effect only with a `batch_size` above one and below the number
  of states, and results keep input order. Different batch shapes can change floating-point
  predictions slightly near a decision threshold.
- **Edges.** No states give an empty list. No questions give one empty result per state, with no
  state usage. A `null` state is `LayaError::InvalidState` (Python's `TypeError`); any other error
  fails the whole call.
- **Router.** `LayaRouter::predict_batch(&requests, &options)` takes `BatchRequest`s (state,
  questions and the optional `model`, `task`, `lang` and `lang_guess` overrides), routes each,
  groups them by checkpoint and then by question schema (order-sensitive, so option order is
  positional), runs each group through `predict_batch` and returns the results in request order,
  each with its `routing`. `LayaRouter::route_batch(&requests)` returns only the decisions and loads
  nothing. A predictor without a batch capability (see `LayaPredictor::as_batch_predictor`) gives
  `LayaError::NotSupported`.
- **`min_confidence`.** `BatchOptions::min_confidence` gates every result of the call; see
  [Abstention](#abstention-min_confidence).
- **Per-call `lang`, `max_len`, `head_max_len`.** On `BatchOptions` for the engine, and per request
  on `BatchRequest` for the router; see
  [Per-language temperatures](#per-language-temperatures-and-per-call-overrides).
- **Sort report.** `LayaRouter::predict_batch_with_diagnostics(&requests, &options, &mut sink)` is
  `predict_batch` plus Python's `diagnostics=` dict. With `sort_by_length` set, `sink.sort_by_length`
  receives a `SortByLengthReport` once every request is answered: how many question groups reached
  a predictor (`groups`), how many of them could reorder (`reordered`, the engine's own
  `1 < batch_size < group size` test) and the `smallest` and `largest` group size. The sink is left
  alone when `sort_by_length` is off, when there are no requests and when the call fails.
- **Hooks.** `BatchOptions::hooks` takes per-call [hooks](#prediction-hooks), for the engine and for
  the router, where they wrap each request. `BatchOptions` and `BatchRequest` are
  `#[non_exhaustive]` so more can be added without breaking callers.

---

## Prediction hooks

Hooks observe or change a call. They port Python's `laya/hooks.py` for `LayaEngine::predict`,
`predict_batch` and `predict_long` and for `LayaRouter`'s `route`, `route_batch`, `predict`,
`predict_batch` and `predict_long` and its `load` and `unload`. `decide` and `decide_batch` fire the
hooks of the `predict` and `predict_batch` they make, as Python's do, and take per-call hooks in
their `PredictOptions` / `BatchOptions`; they have no events of their own.

- **The trait.** `Hook` has six methods, all default no-ops returning `Result<(), HookError>`:
  `on_predict_start`, `on_predict_end`, `on_error`, and the router's `on_route`, `on_load` and
  `on_evict`. They take `&mut PredictContext` (`states`, `questions`, `results`, `decision`,
  `model`, `usage`, `elapsed`, `error`, `max_len`, `head_max_len`, ...). `start_hook` and
  `end_hook` wrap a closure. `ctx.skip(results)` answers the call without the model. A hook that
  has no `on_route` should say so with `Hook::handles`, so the router skips the context it would
  build for it.
- **Where they go.** `LayaOptions::hooks` and `LayaRouterOptions::hooks` (a `HookSettings` with
  `hooks_raise`, `hooks_concurrent` and `hooks_timeout`), `LayaEngine::add_hook` and
  `LayaRouter::add_hook` (and `remove_hook`, by `Arc::ptr_eq`), the process-wide defaults
  (`set_default_hooks`, `add_default_hook`, `clear_default_hooks`) and per-call `CallHooks` on
  `PredictOptions`, `BatchOptions` and `LongOptions`, and on `LayaRouter::route_with_hooks` and
  `route_batch_with_hooks` (`route_with_options_and_hooks` and `route_batch_with_options_and_hooks`
  take `explain` as well). They run in that order: defaults, installed, per-call.
- **The router.** `route` fires `on_route` only when a hook handles it, and a hook may replace
  `ctx.decision` (the replacement is returned and used; it cannot be removed). `predict` routes,
  loads (`on_evict` for each checkpoint pushed out, then `on_load`, to the defaults and the
  router's installed hooks only), then runs `on_predict_start`, the checkpoint, `on_error` on a
  failure and `on_predict_end`. Routing and loading are inside the call: a failure of either
  fires `on_error` and `on_predict_end`. `predict_long` runs the scan after the start hooks, so a
  start hook that answers wins and the router's hooks see one state. `predict_batch` builds one
  context per request, starts them all, runs the checkpoint, then ends them in reverse order; a
  failure of the group gives every request `on_error`, and with none every end runs before the
  first hook failure is raised. The load of a group is outside that, so a failing load raises
  with nothing started. `unload` fires `on_evict` for each checkpoint it freed. The engines a
  router serves run their own installed hooks for the nested call, with the process-wide defaults
  left out, since the router already ran them.
- **Router differences.** A hook's `states` are JSON values, so a `route_bytes` state reaches
  `on_route` as its text. `PredictContext` has no `agent` or `router`. An `on_route` hook cannot
  leave `ctx.decision` unset: the call fails with a `HookFailed` error where Python would fail on
  the next line. `register` (a changed source), `unregister`, `load` and `unload` fire `on_evict`
  and `on_load` for the name they act on, a registered one included.
- **Failures.** A hook that returns `Err` raises `LayaError::HookFailed` when `hooks_raise` is on
  (the default). With it off, the failure is logged once through the `log` facade with Python's text
  and the call goes on. A hook that fails while a call is already failing leaves the original error
  as the result: `LayaError::HookErrorChained` carries both (`original()`, `hook_error()`). A
  panic in a hook propagates.
- **Timeouts.** `hooks_timeout` (seconds, per hook call) runs the hook on its own thread. On an
  overrun the call fails with `LayaError::HookTimeout` and the thread is abandoned, so its later
  changes to the context are lost. `LayaError::InvalidHooksTimeout` is Python's `ValueError`.
- **No `AsyncHook`.** Python's `AsyncHook` adapts coroutine hooks to a sync call. A Rust `Hook` is
  already a plain call, so the adapter is Python-only.
- **`OptionStabilityHook`.** An opt-in reliability signal (Python's hook of the same name). At
  `on_predict_start` it adds reordered (reversed, shuffled) and renamed (`A`, `B`, ...) copies of
  each choice question to the same batch, so no extra forward pass runs; at `on_predict_end` it
  reads their answers back into `ChoiceAnswer::reliability()` (`stability`, `soft_stability`, the
  `ACCEPT` / `VERIFY` / `ESCALATE` decision, per-variant choices and support) and removes the extra
  rows. Build it with `OptionStabilityOptions::new(accept, escalate)` (both required; `None` for
  both gives the metrics without a decision) and `OptionStabilityHook::new`, which refuses bad
  arguments with Python's texts as `LayaError::InvalidHookArgument`. The shuffles are CPython's
  `random.Random` seeded by the CRC32 of `"{seed}|{id}"` (`PythonRandom`), so the variants and the
  numbers match Python's; a state that is not text seeds with Python's `repr()`. `make_variants`,
  `decide_reliability` and `calibrate_reliability` (thresholds from labelled scores) are exported.
  The layout is sequential, the only one the ONNX runtime loads, unless
  `OptionStabilityOptions::option_layout` says `Parallel` (rename probes only).

---

## Registered checkpoints

`LayaRouter::register(name, source, description)` serves a checkpoint of your own beside the
built-in three; it ports Python's `Router.register`, `unregister` and `registered`.

- **Sources.** A `CheckpointSource`: `repo("org/name")`, `subfolder("org/name", "folder")` or
  `directory(path)`. Nothing loads at registration; the checkpoint loads on first use, counts toward
  `max_loaded` and is evicted like a built-in. The revision stays per router (`revisions`).
- **Names.** Letters, digits, `.`, `_` and `-`, starting with a letter or digit, trimmed and
  lowercased (`" Papers "` is `papers`); `auto` and `vega` are refused, and a name one edit from a
  built-in registers with a warning (`log` target `laya`). A built-in name or alias re-points that
  checkpoint for this router.
- **Use.** A registered name works in `model=`, `task=`, `LayaRouterOptions::default_name`,
  `load`, `preload` and `unload`; automatic routing never picks one. `RouteDecision::name` carries
  it (`model` is only meaningful for a built-in). `loaded_names()` and `loaded_revisions_by_name()`
  list registered names too; `loaded()` and `loaded_revisions()` list the built-ins.
- **Changes.** Registering a name again with another source unloads the resident engine and fires
  `on_evict`; the same source keeps it. `unregister` refuses a built-in and the default, drops the
  name's source, description, revision, digests and engine, and waits for a build in flight. A
  refused call leaves the router unchanged.
- **At construction.** `LayaRouterOptions::models` (Python's `Router(models=)`) and
  `standalone_repos` (the built-ins from `laya`, `laya-multilingual` and `laya-typed-decisions`).
- **Not ported.** Python's `TypeError`s for a source of the wrong type or a malformed pair: no such
  `CheckpointSource` exists. A waiter whose build failed builds for itself; Python re-raises the
  builder's error.

---

## Per-language temperatures and per-call overrides

Ports `lang_temperatures`, `lang`, `max_len` and `head_max_len` from Python's `ONNXAgent` and
`Router`.

- **`LayaOptions::lang_temperatures`.** A table of language code to `LangTemperature` (an optional
  list of three temperatures, which inherits the checkpoint's own when absent, and optional
  `temperature_by_options` buckets), built once when the engine is. A router passes it to every
  engine it builds. Keys are matched as `code.split('-')[0].lower()` (`de-AT` and `DE` both name
  `de`), the last duplicate wins, and every value is clamped to `[0.5, 5]` exactly as the
  checkpoint's own are. A value the clamp replaced is named in one warning per language, sent with
  Python's text to the `log` facade (`warn`, target `laya`). A temperature list that is not three
  long is `LayaError::InvalidConfig` with Python's `ValueError` text. The same parser is
  `resolve_lang_temperatures`.
- **Per-call `lang`.** `PredictOptions::lang`, `BatchOptions::lang` and `LongOptions::lang` select
  an entry for that call. A language in the table replaces both the checkpoint's bucket map and its
  per-type temperature (there is no fallback to the checkpoint's bucket); an unknown or empty code
  changes nothing. Under an override the calibration file's histogram binning is skipped, as in
  Python (see [Calibration files](#calibration-files-and-histogram-binning)). On `LayaRouter`, the explicit `lang` argument is the language (it also routes), else
  the language the routing detection found; the fields on the options are not read there (batch-wide ones are refused by `predict_batch`). In
  `predict_batch` a request's `lang` (else the detected one) joins the grouping key, raw and
  unnormalised, only when the engine has a table, so a table-less group still shares one pass.
  `LayaRouter::predict_batch` has no batch-wide `lang`, `max_len` or `head_max_len`, as in Python
  (`TypeError: Router.predict_batch() got an unexpected keyword argument 'lang'`): the same
  fields on its `BatchOptions` are refused with `LayaError::NotSupported` and that text.
- **Per-call `max_len` and `head_max_len`.** `PredictOptions`, `BatchOptions` and `BatchRequest`
  (setters `max_len` / `head_max_len`) override the checkpoint's budget for that call; `None` keeps
  it. They are `i64` because Python does no validation: `0` and negative values flow into the same
  arithmetic and slices, so `max_len` of `0` or below leaves no option marker and the question is
  `LayaError::NoMarkers` naming the value as written, while a `head_max_len` of `0` or below gives
  each option four tokens. `predict_long` takes neither, as in Python. In `LayaRouter::predict_batch`
  requests that ask for different budgets are split into separate forward passes. (A config's own
  `max_len` / `head_max_len` are still refused at load when negative; see the differences below.)
- **Attached predictors.** `LayaPredictor::predict_with_options` and `has_lang_temperatures` have
  defaults, so existing implementors compile. The default drops `lang` and refuses a token-budget
  override with `LayaError::NotSupported`; Python passes the budget on and the agent raises a
  `TypeError`.

---

## Calibration files and histogram binning

Ports `ONNXAgent(calibration=...)` / `load_calibration`, `calibrate.apply_calibration_payload` and
`calibrate.apply_binning_map`. This crate only reads and applies a calibration file; Python's
fitters and `save_calibration` write it.

- **`LayaOptions::calibration`.** The path of a JSON file (also `LayaOptions::set_calibration`),
  read when the engine is built, after the checkpoint's own temperatures and the `lang_temperatures`
  table, as Python reads it. It is construction-time only: there is no per-call form. A router
  passes it to every engine it builds. `None`, like an empty path, loads nothing. The file is read
  with the crate's Python-json reader (what `json.load` accepts, including `NaN` and `Infinity`),
  as strict UTF-8 like the checkpoint's config; Python opens it with the locale encoding.
- **What it installs.** `temperature` (exactly three entries) and `temperature_by_options` replace
  both of the checkpoint's maps; each value is clamped to `[0.5, 5]` as the checkpoint's are, and
  what the clamp replaced is named in one warning, sent with Python's text to the `log` facade
  (`warn`, target `laya`, once per text). `LayaEngine::config()` then shows the file's values, as
  Python's `agent.temperature` does. A missing or `null` `temperature_by_options` is `{}`, and a
  missing or `null` `binning_map` clears any map (the file is the whole calibration state, not a
  patch). A `version` that is missing or `null` is 1; a `version` that is not an integer is refused.
- **Shape checks.** A payload that is not an object, a `version` that is not an integer, a
  `temperature` that is not a list of three, a `temperature_by_options` that is not an object, or a
  `binning_map` that is not an object of `{bins, values}` (an integer `bins` of at least 1, `values`
  of exactly that length, each a finite number in `[0, 1]`) is `LayaError::InvalidConfig` with
  Python's `ValueError` text. A bad temperature is forgiven and clamped (an integer too wide for a
  double, like `10**400`, is the neutral 1.0 and is named digit for digit in the warning, as Python
  0.4.20 does); a bad binning value is refused, a huge integer too (`values must be numbers`, as
  Python 0.4.21 does). An error Python raises as another type (an infinite confidence reaching a bin
  is an `OverflowError`) carries the type's name in front. The checks are `CalibrationFile::parse`,
  checked against `routing/calibration_probe.json`, which Python's own `apply_calibration_payload` and
  `apply_binning_map` write over 152 payloads and 62 lookups.
- **Histogram binning.** After the temperature softmax the unrounded
  `answer_confidence = max(p)` is looked up in its bucket's histogram:
  `values[min(bins - 1, max(0, int(confidence * bins)))]`, then rounded to four places. A bucket
  with no entry keeps the temperature-scaled value. Only `answer_confidence` is recalibrated;
  `confidence`, the probabilities, `noul` and `score` are not. It is skipped for a call whose `lang`
  selects a `lang_temperatures` entry, since the map was fitted for the checkpoint's temperatures,
  and an empty `binning_map` (`{}`) does nothing. The `min_confidence` gate and `predict_long`'s
  window choice read `answer_confidence`, so they see the binned value.
  `LayaEngine::binning_map()` returns the map.
- **Not ported: the checkpoint-identity warning.** Python warns when a version 2 file records a
  `model_id_or_path`, `subfolder` or `config` other than the agent's. An ONNX agent's
  `model_id_or_path` is the string its caller passed to name the PyTorch checkpoint (a Hub id or a
  path); this crate loads an exported artifact directory and has no such string, so there is
  nothing faithful to compare. A version 2 file loads exactly as Python loads it, with the same
  temperatures, binning, errors and clamp warning, but never warns about the checkpoint it was
  fitted for. Check that the file matches the checkpoint yourself.

---

## Abstention (`min_confidence`)

An opt-in gate on `answer_confidence` (`max(p)`, the quantity the calibration figures describe). It
ports `min_confidence` from Python's `system_one`, `predict_batch` and `Router.predict`. A threshold
is a `MinConfidence`: one number for every answer, or a map from option-count bucket to threshold,
because one level does not transfer across option counts.

```rust,no_run
# use laya::{LayaEngine, MinConfidence, PredictOptions, QuestionSet};
# let engine = LayaEngine::from_directory("x")?; let questions = QuestionSet::new();
let gate = MinConfidence::map([("choice:2", 0.8), ("choice:3-5", 0.6), ("default", 0.5)])?;
let options = PredictOptions::new().min_confidence(gate);
let result = engine.predict_with_options("I want a refund", &questions, &options)?;
for (_id, answer) in result.iter() {
    // "passed", "abstained" or "unevaluated"; None when no threshold was set.
    println!("{:?} below {:?}: {}", answer.abstention(), answer.abstention_threshold(), answer.low_confidence());
}
# Ok::<(), laya::LayaError>(())
```

- **Buckets.** Keys are `choice`, `score` or `noul` plus `:2`, `:3-5`, `:6-10` or `:11+`
  (`laya::bucket_keys()`), and `"default"` for any bucket the map does not name. A bucket the map
  does not name, with no `"default"`, is gated at `0.0`, which gates nothing.
- **Verdict.** With a threshold set every answer reports `abstention` (`laya::GATE_STATES`) and
  `abstention_threshold`; `low_confidence()` is true only for `"abstained"`. An answer with no
  usable confidence is `"unevaluated"`, not a pass. A threshold of `0.0` was set, so it still
  reports states. With no threshold nothing is reported (`abstention()` is `None`).
- **Validation.** `MinConfidence::scalar` and `MinConfidence::map` refuse what Python's
  `check_min_confidence` refuses (out of `[0.0, 1.0]`, NaN, an empty map, an unknown bucket key)
  with Python's `ValueError` text as `LayaError::InvalidMinConfidence`. The variants are public, so
  the engine and the router validate again where Python does: the router before it routes or loads
  anything, the engine before it looks at the states.
- **Router.** `LayaRouter::predict_with_options` and `BatchOptions::min_confidence` on
  `LayaRouter::predict_batch` (one threshold for the whole batch, not part of the grouping). The
  router applies the gate itself, so an attached predictor needs no support for it.
- **`predict_long`.** Takes no threshold, as in Python.
- **`Answer::jev_confidence()`.** The `confidence` Jev would report for the answer's probabilities
  (choice and score only; `None` for noul or malformed probabilities). It is a different formula
  from Laya's normalized entropy, so a threshold carried over from Jev selects about twice as much
  on Laya.
- **Python 3.12 arithmetic.** `jev_confidence` sums with Python's compensated `sum()` (CPython
  3.12 and later), so its last digits match a 3.12+ Python, not 3.11 or earlier.

---

## Structured decisions (`decide`)

`decide` and `decide_batch` turn a JSON schema into questions, answer them, and project the answers
back onto the schema's shape. They port `laya.decide` / `decide_batch` (`laya/structured.py`,
laya 0.6.0) on `LayaEngine` and `LayaRouter`.

```rust,no_run
# use laya::{LayaEngine, PredictOptions};
# use serde_json::json;
# let engine = LayaEngine::from_directory("x")?;
let schema = json!({
    "type": "object",
    "properties": {
        "department": {"enum": ["billing", "support", "sales"]},
        "urgency": {"type": "integer", "minimum": 0, "maximum": 2},
        "needs_human": {"type": "boolean"}
    }
});
let values = engine.decide("My card was charged twice", &schema, &PredictOptions::new())?;
println!("{}", serde_json::Value::Object(values));                    // {"department": "billing", ...}
let detailed = engine.decide_detailed("My card was charged twice", Some(&schema), None, &PredictOptions::new())?;
println!("{:?}", detailed.answer_confidence);                         // per field, None when unreported
# Ok::<(), laya::LayaError>(())
```

- **Schema only.** The input is a `serde_json::Value`. Python's pydantic helpers
  (`questions_from_pydantic`, `answer_to_pydantic`) are Python-only: there is no typed-model mapping
  in this crate.
- **The accepted subset** is Python's: an object of properties, each an `enum` or `const` (a choice),
  a boolean (or a two-boolean enum), or an integer or number with integer `minimum` and `maximum`
  (a score, at most `MAX_SCORE_LEVELS` = 10 levels). Nullable type lists, `Optional` as `anyOf` or
  `oneOf`, a one-item `allOf` and local `$ref`s to `$defs` or `definitions` are unwrapped. At most
  `MAX_PROPERTIES` = 32 properties and `MAX_OPTIONS` = 32 options. Anything else is a
  `LayaError::SchemaError` with Python's text, which names the path.
- **Three forms.** `decide(state, &schema, ..)` returns the values (a `serde_json::Map`),
  `decide_questions(state, &questions, ..)` the raw answers (an `IndexMap<String, Answer>`), and
  `decide_detailed(state, schema?, questions?, ..)` a `DecisionResult` (Python's
  `return_details=True`). `decide_batch`, `decide_batch_questions` and `decide_batch_detailed` are
  the batch forms, on `LayaEngine` and `LayaRouter`.
- **Values.** `DecisionResult::values` is a `serde_json::Map` in property order: a choice's own
  enum value, an integer level plus the schema's `minimum`, a boolean (`noul >= 0.5`), and `null`
  for an answer the `min_confidence` gate flagged. A property with no usable answer is omitted: an
  answer that names none of the field's options, a score level outside the field's levels, or an
  answer of another type than the field's. A score field's level is the highest-weighted of the
  reported level indices (laya 0.6.0): a score answer's are `0..n`, a choice answer's are the labels
  that are canonical integers (`int(label)` succeeds and spells back as the label), the lowest index
  first on a tie; with none the field is omitted. A `noul`, a `score` (when there are no probabilities)
  or a probability weight that is NaN or infinite is no usable answer and omits the field (laya
  0.6.0, #1697); one such weight among a score field's candidate level indices omits the whole field.
  Python's `null`, list, string and non-dict payloads cannot occur: the answers are typed. With questions
  `values` holds the raw answers as Python's answer dicts (`values = dict(answers)`).
  `questions_from_json_schema` and `answers_to_json` expose the two halves.
- **Labels.** The labels a choice is asked with are the value's JSON spelling (Python's
  `_choice_label`): `true`, `false` and `null`, and `str(v)` of any other value. Two values that
  render to one label (`1` and `"1"`, or a repeated `true`) are refused, a two-valued boolean enum
  included. A local `$ref` token is unescaped as RFC 6901 says (`~1` is `/`, `~0` is `~`), and an
  `anyOf` or `oneOf` that is not an array of schemas is not an `Optional` wrapper.
- **Details.** `confidence` (0.0 when it is NaN or infinite), `probabilities` (a noul is
  `{"false", "true"}` rounded to four places; a NaN or infinite `noul` reports `{"false": 1.0, "true": 0.0}`),
  `answer_confidence` (`max(p)`, no fallback to `confidence`, `None` when not usable), the raw
  `answers` (by field), `usage` and `routing`.
- **Arguments.** `decide_detailed` takes exactly one of `schema` and `questions` (both or neither is
  `LayaError::InvalidQuestion`). `min_confidence` is validated before the schema is planned; `decide` hands
  it to `predict_with_options` and gates the result, `decide_batch` gates after `predict_batch`.
  `LayaRouter::decide_batch` copies `model`, `task`, `lang_guess` and the `lang`, `max_len` and
  `head_max_len` of its `BatchOptions` onto every request; `batch_size` and `sort_by_length` stay
  call-level.

---

## Shield

`Shield` (Python `laya.shield`, 0.7.0) is a firewall against attacks by AI agents on your own logins,
look-ups, changes and payments. It is fixed rules and memory: no model, no checkpoint, nothing to
download.

```rust,no_run
use laya::{Shield, ShieldEvent, ShieldOptions};

let shield = Shield::new(ShieldOptions {
    state_path: Some("shield.json".into()),
    traps: vec!["/old-admin".into()],
    ..ShieldOptions::default()
})?;
let payment = ShieldEvent {
    account: "4471".into(),
    session: "s-81".into(),
    device: "d-19".into(),
    ip: "203.0.113.7".into(),
    to: "5501928831".into(),
    amount: 480.0,
    balance: Some(4960.0),
    ..ShieldEvent::new("payment")
};
let answer = shield.check(&payment, None)?;
// answer.verdict: allow_now, require_approval (ask for a second step, then
// shield.confirm(&answer.check_id, None)) or block
shield.report(&answer.check_id, "attack", None)?; // or "safe"
shield.save(None)?;
# Ok::<(), laya::LayaError>(())
```

`ShieldEvent::from_json` and `from_json_text` check an event that came from outside, with Python's
refusals. Do not show `reasons` to the caller, and call `confirm` only from your own code. A state
file written by Python loads here and the other way round (`state_path` plus its `.key`); it is
written and read a piece at a time, and numbers Python held as integers are written back as `480.0`,
which reads the same. One instance is safe to share between threads; run one per process. The
`laya-serve` HTTP endpoints are not ported. What it watches for and what it cannot do:
[docs/shield.md](https://github.com/NandhaKishorM/laya/blob/main/docs/shield.md).

---

## Routing, language detection, email and shortlist

Runnable end-to-end example: [`samples/laya-routing`](https://github.com/NandhaKishorM/laya/tree/main/laya-rust/samples/laya-routing).

**Language detection** — no model, no network:

```rust,no_run
use laya::language_detection::LanguageDetection;
use serde_json::json;

let analysis = LanguageDetection::analyse(&json!("Mein Konto wurde zweimal belastet"));
assert_eq!(analysis.script, "latin");
assert_eq!(analysis.language.as_deref(), Some("de"));
assert!(!analysis.is_english);
```

**`LayaRouter`** picks a checkpoint per request from script/language detection (or an explicit
override), loading checkpoints lazily under an LRU cache (`Arc<dyn LayaPredictor>` per slot, so an
evicted checkpoint stays alive until every in-flight `predict` on it finishes):

```rust,no_run
use laya::laya_router::{LayaPredictor, LayaRouter, LayaRouterOptions};
use serde_json::json;
# use laya::QuestionSet;
# let questions = QuestionSet::new();

let router = LayaRouter::new(LayaRouterOptions { max_loaded: 2, ..Default::default() })?;
let result = router.predict(json!({ "message": "I was charged twice" }), &questions, None, None, None)?; // -> english
let de = router.predict(json!({ "message": "Mein Konto wurde zweimal belastet" }), &questions, None, None, None)?; // -> multilingual
println!("{}", result.routing().unwrap().reason);   // "English Latin text"
# Ok::<(), laya::LayaError>(())
```

`router.route(state, Some(&questions), None, None, None)` decides without loading or running
anything. `router.preload(None)` builds every checkpoint up front for a server or demo.

**Why a state was routed that way.** `LanguageDetection::analyse_explained(&state)` is `analyse`
plus Python's `explain=True`: `analysis.diagnostic` names the stage that decided (`whole_state`,
`segment` or `value`), the reason (`language_evidence`, `non_latin_script`, `named_segment`,
`diacritic_value`, ...) and, for a segment or value, its source: leaf index, path
(`PathKey::Key` or `PathKey::Index` elements, `None` past a 128-character key) and 1-based line.
It carries no input text. On the router, pass `RouteOptions::new().explain(true)` to
`route_with_options` or `route_batch_with_options`; the diagnostic is then in
`decision.detection`. A request that names a model or task, names a usable language (a blank
value, or a code that names no language such as `C`, `POSIX` or `und`, falls through to detection), has a hint that answers, or matches a
typed-decisions workflow with `auto_task_detection` on runs no detection and has none.

A state that reads English as a whole is still checked line by line and field by field, so a
Portuguese message under an English stack trace goes to the multilingual checkpoint
(`LanguageAnalysis::mixed_segment` names the line). An explicit `lang` that names no language
(blank, `C`, `POSIX`, `C.UTF-8`, `und`, `zxx`, `mul`) falls through to detection instead of pinning a
checkpoint. If you already run a language-identification model, hand its answer to the router as a
`LangGuess` -- a code or a callback, checked after an explicit `lang` and before detection, and
abstaining (`None`, blank, `C`, ...) falls through:

```rust,no_run
use laya::laya_router::{LangGuess, LayaRouter, LayaRouterOptions};
use serde_json::json;

// one hint for every request ...
let router = LayaRouter::new(LayaRouterOptions::default())?.with_lang_guess("ro");
// ... or per call, as a function of the state
let hint = LangGuess::callback(|state| my_language_id_model(state));
let decision = router.route_with_lang_guess(&json!("Care este ora in Tokyo?"), None, None, None, None, Some(&hint))?;
# fn my_language_id_model(_: laya::laya_router::GuessInput<'_>) -> Option<String> { None }
# Ok::<(), laya::LayaError>(())
```

**Email cleaning** strips quoted history, signatures and disclaimers before you ask any questions:

```rust,no_run
use laya::laya_email::LayaEmail;

let cleaned = LayaEmail::clean_body(raw_body, laya::laya_email::DEFAULT_MAX_CHARS);
let state = LayaEmail::state(subject, raw_body, Some("user@acme.com"), true, std::iter::empty());
```

It reads English, Portuguese, Spanish and French mail (Gmail's `Em ... escreveu:` / `Le ... a écrit :`,
Outlook's `-----Mensagem original-----`, `Atenciosamente` / `Cordialement`, `Envoyé depuis mon
iPhone`, confidentiality footers). `max_chars` is a slice budget: raise it for a long message
(`LayaEmail::state_with_max_chars`, `clean_body_signed`). `0` gives an empty body and a negative value
trims from the end, exactly as in Python, so "no limit" means a budget larger than the body.

**Embedding shortlist** narrows a high-cardinality choice question before the model sees it, using
a caller-supplied embedding function (bring your own bi-encoder — this SDK does not include one):

```rust,no_run
use laya::laya_shortlist::LayaShortlist;
# use laya::{laya_router::LayaPredictor, QuestionSet}; use serde_json::json;
# fn embed(_texts: &[String]) -> laya::Result<Vec<Vec<f64>>> { Ok(vec![]) }
# let router: &dyn LayaPredictor = todo!(); let state = json!(""); let questions = QuestionSet::new();

let result = LayaShortlist::predict(router, state, &questions, embed, 20)?;
let kept = &result.shortlist().unwrap()["banking_intent"]; // kept.labels, kept.scores, kept.k, kept.n
# Ok::<(), laya::LayaError>(())
```

`LayaShortlist::cached_embed_fn(embed, 4096)` (or `CachedEmbed::new`) wraps the embedder in an LRU
cache keyed by exact text, so a fixed label set is embedded once; call it as
`|texts| cache.embed(texts)`. Misses go to one `embed` call, rows are stored as `f32`, non-finite
values become `0.0` (and stay cached), and `cache_info()` / `cache_clear()` report and reset it.

**Tournament** narrows a choice with more than `group_size` labels without any embedder: the model
answers the labels in contiguous groups, and the group winners meet in one more call.

```rust,no_run
use laya::laya_shortlist::LayaShortlist;
# use laya::{laya_router::LayaPredictor, QuestionSet}; use serde_json::json;
# let router: &dyn LayaPredictor = todo!(); let state = json!(""); let questions = QuestionSet::new();

let result = LayaShortlist::predict_tournament(router, state.clone(), &questions, 16)?;
let meta = &result.tournament().unwrap()["banking_intent"]; // meta.labels (finalists), meta.n, meta.rounds
// Per-call options go to every round and the final call through a closure:
let again = LayaShortlist::predict_tournament_with(
    |state, questions| router.predict(state, questions), // or predict_with_options(.., &options)
    state, &questions, 16)?;
# Ok::<(), laya::LayaError>(())
```

The result is the final call's, with its usage; `tournament()` has an entry per choice question
only. A choice that played a round loses its `option_order`, with Python's warning (`log`, target
`laya`).

---

## Samples

`laya-rust` is a Cargo workspace (`[workspace] members` in its `Cargo.toml` lists the three
`samples/` crates, with the `laya-onnx` library itself as the workspace's root package) so the sample crates, the library, and their tests all share one `target/` directory and `Cargo.lock`. Plain
`cargo build` / `cargo test` at the workspace root still only touch the `laya-onnx` library crate (the
default member); build or test everything, including the samples, with `--workspace`:

```bash
cargo build --workspace
cargo test --workspace
```

| Sample | What it shows |
|---|---|
| [`samples/laya-sample`](https://github.com/NandhaKishorM/laya/tree/main/laya-rust/samples/laya-sample) | The quickstart above as a runnable console app: one engine, four typed questions, answered in English then Hindi. Also a parity fixture — see its README's "What it is testing". |
| [`samples/laya-benchmark`](https://github.com/NandhaKishorM/laya/tree/main/laya-rust/samples/laya-benchmark) | Cold/warm latency, p95, peak memory and an answer snapshot for one checkpoint, as one JSON object — pairs with the Python benchmark. |
| [`samples/laya-routing`](https://github.com/NandhaKishorM/laya/tree/main/laya-rust/samples/laya-routing) | Language detection, `LayaRouter` (routing decisions and multi-checkpoint predict), email cleaning and the embedding shortlist, in five sections. |

```bash
# from laya-rust/, with the exports in the repository-root onnx/ folder
cargo run --release -p laya-sample -- --model-dir ../onnx/multilingual
cargo run --release -p laya-benchmark -- --checkpoint multilingual --model-dir ../onnx/multilingual
cargo run --release -p laya-routing -- --model-root ../onnx
```

---

## Testing

```bash
cargo build
cargo build --no-default-features    # `download` and `download-binaries` off
cargo build --no-default-features --features load-dynamic  # runtime library via ORT_DYLIB_PATH
cargo test
cargo clippy --all-targets -- -D warnings
cargo fmt --check
```

The suite has tiers, so it stays useful without the ~1.3 GB artifact:

| Tier | Needs | Covers |
|---|---|---|
| 1 | nothing | `PythonJson` dialects, calibration math, sequence building against a stub tokenizer, collation, presets, `ModelArtifacts` resolution/validation with temp directories |
| tokenizer | `tokenizer/tokenizer.json` per checkpoint | token ids and marker positions against recorded Python output |
| 2 | the full artifact per checkpoint | `predict` against recorded Python answers, plus a shape sweep and a concurrency test |

Golden vectors are read from `tests/golden/<checkpoint>/` (recorded from Python by
[`tools/dump_golden.py`](https://github.com/NandhaKishorM/laya/blob/main/laya-rust/tools/dump_golden.py)), overridable with `LAYA_GOLDEN_DIR`. ONNX artifacts are found via `LAYA_ONNX_DIR` (multilingual only, legacy) or
`LAYA_ONNX_ROOT` (parent of all three checkpoint subdirectories), or by walking up from the crate
root looking for `onnx/<checkpoint>/`. Tests whose artifacts are missing print a `skip:` line and
return, rather than failing — a machine with no exported checkpoints still gets a green Tier-1 run.

The advisory [Rust parity lane](../.github/workflows/rust.yml) runs on **every push and PR**,
with no path filter. It is sharded per checkpoint (english, multilingual, typed-decisions, plus
a router cell for the tests that load english and multilingual together), and each checkpoint
again into `batch`, `long` and `rest` cells: the two slow replays (`predict_batch`,
`predict_long`) get a cell each, and `rest` runs everything else. Each cell regenerates
its own checkpoint's goldens, and the routing goldens, from the Python `laya/` at that commit
using [`tools/regen_golden.py`](tools/regen_golden.py), then runs the Cargo tests with
`LAYA_TEST_CHECKPOINTS` set to its checkpoints and its own `--min-passed` floor. A cell records
only the golden families it replays (`--family standard|batch|long`, repeatable, default all):
`batch` and `long` are the success cases of those two replays, `standard` is everything else,
every error case included. The case files of the other families are removed, and `meta.json`
names the families that were recorded.
Goldens are never cached; the exports are, per checkpoint. A `skip:` diagnostic or ignored test makes the lane red, even when
Cargo counts a missing-model early return as a pass. Job-level `continue-on-error` keeps Python
improvements unblocked; Rust drift needs a follow-up port. This workflow never publishes crates.
The skip guard runs only after successful Cargo tests; regeneration/build failures retain their
own diagnostics instead of producing a secondary missing-log error.

The regeneration self-check compares option logits within `1e-3` and every **unrounded action
softmax probability** within `1e-4`, matching the signal Python and Rust predict consume.
Action classes are not padded option slots and none are excluded. Raw action logits remain
recorded (and their max difference reported) for diagnostics, but large saturated logits can
vary across CPU kernels without changing action probabilities. Nonfinite or mismatched-shaped
outputs are rejected. The recorded-graph Rust test uses the same action probability bound.

Engine results expose Python 0.4.0's state-budget diagnostics via `LayaResult::state_usage()`:
original state tokens, worst-case dropped tokens, whether truncation occurred, and the affected
question ids. The existing `Usage` totals and result constructor remain source-compatible.
`state_usage().options` additionally identifies questions whose clipped option spans collide.

To reproduce it, install CPU torch and [`tools/requirements-regen.txt`](tools/requirements-regen.txt),
then run from the repository root:

```bash
python laya-rust/tools/test_ci_tools.py
python laya-rust/tools/regen_golden.py
cd laya-rust
cargo test --workspace --locked -- --nocapture --test-threads=1 2>&1 | tee cargo-test.log
python tools/check_test_skips.py cargo-test.log --min-passed 200
```

Float-formatting probes can also be regenerated without models:
`python laya-rust/tools/regen_golden.py --checkpoint repr`. Their IEEE-754 bit patterns cover
half-even ties, subnormals, notation boundaries and 2,000 deterministic random finite values.

Use `--artifacts-root` for exports outside the checkout, with `LAYA_ONNX_ROOT=<root>/onnx`
and `LAYA_ONNX_SPLIT_ROOT=<root>/onnx-split`. Regeneration reuses only complete exports whose
stamp matches the pinned checkpoint, exporters, toolchain and Python model definition.
The fused exporter is shared with `laya-dotnet/tools/export_onnx.py`; split exports use
`laya-ts/scripts/export_onnx.py`.

`LAYA_TEST_CHECKPOINTS` (space- or comma-separated subdirectory names, e.g. `english` or
`"english multilingual"`) limits the model-backed and golden-backed tests to those checkpoints; a
deselected checkpoint is skipped silently, a selected one with missing artifacts or goldens prints a
`skip:` line, and an unknown name panics. Unset runs every checkpoint.

Model loads are ~1.3–1.7 GB each; run model-backed tests serially (optionally with `--release`):

```bash
LAYA_ONNX_ROOT=/path/to/onnx cargo test --release -- --test-threads=1
```

`ModelArtifacts`'s own download-path unit tests (404 / 401 / 403 handling, the `.part`-then-rename
write) run against a local `TcpListener`, not the real network, so they run in every `cargo test`
invocation that has the `download` feature enabled (the default) with no external dependency.

---

## Pinning and verifying a download

Ports `laya/revisions.py`. Both controls are opt-in and work the same way: an option, else an
environment variable, else nothing.

- **Revision.** `LayaOptions::revision` (else `LAYA_REVISION`) names a commit, branch or tag; the
  word `reviewed` means the commit this SDK's reviewed table holds for `hugging_face_repo`
  (`laya::revisions::PINNED_REVISIONS`), and is refused for a repository without one. Both are
  stripped, the option wins, and a blank option suppresses the variable. A pinned download is
  fetched from `resolve/<revision>/` and cached under `<cache>/<revision>/<checkpoint>`, so two
  revisions never share files; unpinned loads keep `<cache>/<checkpoint>` and `resolve/main/`.
- **Digests.** `LayaOptions::expected_sha256` (else `LAYA_SHA256_DIGESTS`, a JSON object) maps paths
  relative to the checkpoint directory to SHA-256 digests. It is checked in `ModelArtifacts::resolve` (so in `LayaEngine::create`),
  for downloaded and local directories alike, before the config, tokenizer or model is looked for.
  Absolute and `..` paths, missing files and mismatches are refused; case and surrounding
  whitespace in a digest do not matter. The key `onnx` (or `onnx_path`) means the fused
  `model.onnx`; a split checkpoint is refused for that key, so list `encoder.onnx` and `head.onnx`.
- **Router.** `LayaRouterOptions::revisions` and `sha256_digests` pin each checkpoint;
  `engine_options.revision` / `expected_sha256` apply to all. The two digest maps merge file by
  file, the per-checkpoint entry winning. `LAYA_SHA256_DIGESTS` may be flat (the same files on
  every checkpoint) or model-keyed (`{"english": {...}, ...}`); mixing the two is refused.
- **What was loaded.** `LayaRouter::loaded_revisions()` and `LayaEngine::revision()` report the
  commit the Hub sent (`X-Repo-Commit`, kept in a `.laya_revision` file beside the downloaded
  files), else the pin, else `None`. Local directories report `None`.

---

## Module map

| Rust module | Purpose | Rust type(s) |
|---|---|---|
| `src/python_json.rs` | Byte-for-byte `json.dumps` dialects | `PythonJson` |
| `src/questions.rs` | Typed question definitions | `QuestionType`, `Question`, `ChoiceQuestion`, `ScoreQuestion`, `NoulQuestion`, `QuestionSet` |
| `src/answers.rs` | Typed answer results | `Answer`, `ChoiceAnswer`, `ScoreAnswer`, `NoulAnswer`, `ActionInfo`, `LayaResult`, `Usage`, `ScanUsage`, `StateUsage`, `WindowInfo` |
| `src/calibration.rs` | Temperature scaling and confidence math | `Calibration` |
| `src/laya_config.rs` | Parsed `rl_agent_config.json` | `LayaConfig` |
| `src/lang_temperatures.rs` | Per-language temperature table and its parser | `LangTemperature`, `TemperatureValue`, `LangTemperatures`, `resolve_lang_temperatures` |
| `src/calibration_file.rs` | Calibration file loader and histogram binning | `CalibrationFile`, `BinningMap`, `BinningEntry` |
| `src/laya_options.rs` | Engine construction options | `LayaOptions`, `LayaCheckpoint`, `LayaExecutionProvider`, `ArtifactDownloadProgress` |
| `src/model_artifacts.rs` | Locating/downloading model files | `ModelArtifacts`, `ModelLayout`, `ModelPaths` (the fused/split layout enum and its resolved paths — see [Getting the model](#getting-the-model)) |
| `src/revisions.rs` | Revision pins and SHA-256 digest checks | `resolve_revision`, `verify_digests`, `PINNED_REVISIONS`, `DigestGraph` |
| `src/laya_presets.rs` | Built-in question presets | `LayaPresets` |
| `src/sequence_builder.rs` | Token sequence construction | `SequenceBuilder` |
| `src/collator.rs` | Batches sequences for one forward pass | `Collator`, `CollatedBatch`, `SequenceItem` |
| `src/tokenization/laya_tokenizer.rs` | Tokenizer abstraction | `LayaTokenizer` (trait) |
| `src/tokenization/hf_tokenizer.rs` | HuggingFace tokenizer implementation | `HfTokenizer` |
| `src/laya_engine.rs` | Loads the ONNX model and answers questions | `LayaEngine` |
| `src/long_prediction.rs` | Window plan and aggregation for `predict_long` | `LongOptions` |
| `src/batch_prediction.rs` | Chunking, sort windows and order restoration for `predict_batch` | `BatchOptions` |
| `src/confidence.rs` | The abstention gate and Jev's `confidence` | `MinConfidence`, `GATE_STATES`, `bucket_keys` |
| `src/predict_options.rs` | Per-call options for `predict_with_options` | `PredictOptions` |
| `src/structured.rs` | JSON-schema planning, projection and details for `decide` | `DecisionResult`, `questions_from_json_schema`, `answers_to_json`, `MAX_PROPERTIES`, `MAX_OPTIONS`, `MAX_SCORE_LEVELS` |
| `src/shield/` | The firewall of `laya/shield.py`, its memory and state file | `Shield`, `ShieldOptions`, `ShieldEvent`, `ShieldAnswer`, `SHIELD_ACTIONS` |
| `src/error.rs` | Error type | `LayaError`, `Result<T>` — every fallible call in this crate returns `Result<T, LayaError>` |

Where the equivalent Python code is a module of related functions (`common.py`, `agent.py`), the
Rust port groups the corresponding functions into a unit struct with associated functions
(`PythonJson::state(...)`, `Calibration::round4(...)`, ...) so call sites read the same way.

---

## Differences from the Python SDK

- **`LayaError` instead of exceptions.** One `thiserror` enum covers every failure mode Python
  expresses by raising (missing files, bad config, invalid questions, no markers left after
  truncation). Library code never panics on bad input.
- **No async `predict`.** `ModelArtifacts::resolve`'s download step and `LayaEngine::predict` are
  both synchronous, blocking calls (`ureq` for HTTP, blocking `ort::Session::run` for inference).
  An async caller wraps the call in `spawn_blocking` (see [Async usage](#async-usage)).
- **`serde_json::Value` instead of a dynamically-typed object.** State, instructions, option
  descriptions and score levels are `serde_json::Value` (with the `preserve_order` feature, so
  objects keep insertion order), the same JSON model Python's `dict`/`list`/scalar values map onto.
  Public constructors take `impl Into<Value>`, so `&str`, `String`, numbers and
  `serde_json::json!{..}` all work directly; a type that implements `serde::Serialize` but isn't
  already a `Value` goes through `serde_json::to_value` first.
- **`PythonJson::criterion`'s `default=str` fallback is not reachable.** Python's
  `render_criterion` falls back to `str(value)` for values `json.dumps` cannot serialize on its
  own; the three dialect functions here take `&serde_json::Value`, which can only ever hold
  JSON-representable data, so that fallback path has nothing to reach. The blank-criterion rule and
  the float/escaping rules are otherwise byte-for-byte identical to Python.
- **Warnings use the `log` facade.** The clamped-temperature warning (`LayaConfig::parse`) and the
  two `predict_long` window warnings are sent, with Python's text, to `log` at `warn` level with
  target `laya`. `LayaConfig::clamped_temperatures` still records the clamped entries.
- **`option_order` is a builder, not a dictionary key.** `Question::with_option_order` takes
  integers, so Python's refusal of a bool, a float or a non-list order has nothing to refuse; the
  permutation rule and its text are the same, and so is the timing (at prediction).
- **`labels` is a builder, not a dictionary key.** `Question::with_labels` takes any JSON value
  (`with_noul_labels` is the two-string shortcut), so Python's refusal of a non-dict, a missing or
  extra key and a non-string is reproduced at prediction with the same text and timing.
- **`QuestionType` carries no methods.** The Python type name lives on
  `SequenceBuilder::type_name` rather than on the enum, and the `qtype` tensor's integer encoding
  is a plain `qtype as i64` cast (the enum's discriminants already match `QTYPES`). The reverse
  conversion uses `TryFrom<i64>`, since Rust has no implicit enum-from-integer cast the way
  Python's dynamic typing allows.
- **`Agent::new_with_defaults()`, reused across all five files in one download.** Matches Python's
  single reused HTTP session, but there's no async cancellation token — a download that must be
  cancellable should run on its own thread and be dropped/joined by the caller.
- **Config values Python reads loosely are refused at load.** `max_len` and `head_max_len` accept a
  non-negative JSON integer or a bool (`true` is 1, `false` is 0), as Python does. A float, string,
  `null`, list or object is refused when the engine is created, with the `TypeError` text Python
  raises at its first prediction (`head_max_len` is met first); a negative value is refused with
  `max_len=-5: must be a non-negative integer`, since Python slices from the end for it. Python
  also tolerates a small fractional `head_max_len` (roughly up to 8 plus 4 per option); that is
  refused here too.
- **`decide` takes a JSON schema only, and returns one result type.** Python's pydantic helpers
  are Python-only. `return_details` is split into `decide` / `decide_questions` / `decide_detailed`, and in
  questions mode `DecisionResult::values` holds the raw answers as JSON. A `serde_json::Value`
  cannot hold an integer beyond 64 bits (this crate does not turn on `arbitrary_precision`), so it
  is the nearest double: such a score bound or enum value is read as a float, and refused or
  labelled as one. Python keeps it as an `int`; pass the schema as text to
  `questions_from_json_schema_text` and `answers_to_json_text`, which read it as `json.loads`
  does and keep it exact. A decided integer beyond 64 bits is still the nearest double.
- **The shield's event is typed.** `ShieldEvent::amount` and `balance` are `f64`, so a state file holds
  `480.0` where a Python caller that passed an integer has `480`; a lone surrogate, which Python
  refuses when it fingerprints a name, cannot be held at all; an integer too large for a float is
  refused by `from_json` as not a number (Python raises `OverflowError`).
- **The shield after a clock went back.** If an account already knows 20 devices and the new one is
  the oldest of them by time, Python's `confirm` and `report(..., "safe")` raise `KeyError`; here
  `confirm` returns `false` and `report` / `report_event` return `Ok(true)`.
- **Revision reporting.** Python's `snapshot_revision` (the commit a Hub snapshot directory points at) has no equivalent; the reported revision is the `X-Repo-Commit` the Hub sent, else the pin, else `None`. A pinned download is cached per revision, and the `onnx` digest key means the fused `model.onnx` and is refused on a split checkpoint.
- **Lone surrogate escapes in config JSON are refused.** `"\ud800"` loads in Python and is an error
  here, because a Rust `String` cannot hold a lone surrogate.
- **JSON nesting is cut off at 1000 levels.** Python's limit depends on the interpreter's
  recursion limit.
- **Config files are decoded as strict UTF-8.** Python opens them with the locale's encoding (cp1252
  on a default Windows install), which only differs for non-ASCII bytes; a BOM is rejected, as
  `json.loads` does.

---

## Known gaps

- **Language detection, routing and email cleaning follow Python 0.4.14** and are checked against
  routing probes and a seeded differential corpus regenerated at that version
  (`tools/regen_golden.py --checkpoint routing`). A later Python change needs them regenerated.
- **Opt-in features are ported.** Language diagnostics (`explain`), the router's `diagnostics` sort report, `predict_long`,
  `predict_batch`, the `min_confidence` gate, `lang_temperatures`, the per-call `lang`, `max_len`
  and `head_max_len`, calibration files with histogram binning, and engine and router
  [hooks](#prediction-hooks), including hooks on `decide`, are ported. They are off by default in
  Python, so default predictions are unaffected.
