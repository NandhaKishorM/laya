# HTTP API

`laya-serve` exposes Laya over the TypeSafe Jev `/v1/systemone` wire protocol. A client written
against Jev -- `hs-jev`, `typesafe-sdk`, or your own -- can point its base URL at this server and
keep working: Laya's `predict()` output is already schema-compatible, and the server adds only the
HTTP surface: single and batch inference, a routing snapshot, a health probe, an optional bearer
check and request limits.

The [Python HTTP client](https://github.com/NandhaKishorM/laya/blob/main/sdk/python/README.md)
provides synchronous `predict` and `health` calls with no runtime dependencies. Install it
from `sdk/python` in the application environment to keep the inference stack on the server.

A client that targets `laya-serve` rather than the Jev API exists for PHP:
[`marcreichel/laya-php`](https://github.com/marcreichel/laya-php) is a Composer SDK (PHP 8.4+)
that maps a class of enums and attributes onto questions and returns an instance, reads `GET /health`
for a deploy check, and ships a test fake so callers can unit-test without a running server.

```bash
pip install "laya[serve]"
laya-serve            # http://0.0.0.0:8000
```

The same entry point runs embedded in any ASGI server: `laya.serve.create_app()` builds the FastAPI
app, optionally with a `Router` you inject (`create_app(router)`) instead of one built from the
environment.

## Configuration

Everything is environment variables, so one image serves a laptop dev run and a systemd unit.

| env var | meaning | default |
|---|---|---|
| `LAYA_HOST` | bind address | `0.0.0.0` |
| `LAYA_PORT` | bind port | `8000` |
| `LAYA_ROOT_PATH` | public URL prefix when served behind a reverse proxy | empty |
| `LAYA_DEVICE` | torch device for every checkpoint | auto |
| `LAYA_PRELOAD` | build the checkpoints at startup, not lazily | `1` |
| `LAYA_MODELS` | comma list to preload (`english,multilingual,typed-decisions`, `vega`); empty = what routing uses: every encoder checkpoint, or the vega lane with `LAYA_VEGA_DEFAULT=1` | what routing uses |
| `LAYA_THREADS` | cap torch intra-op threads on CPU; keep it <= physical cores -- oversubscribing logical cores is a large regression | torch default |
| `LAYA_AUTO_TASK` | auto-route to the typed-decisions checkpoint | `0` |
| `LAYA_VEGA_DEFAULT` | where text goes. Unset: the encoders, routed by language, with vega for images, audio, video, states past the encoders' length and the three workflows whose shipped fitted heads beat the encoders. `1` sends all text to vega; `0` keeps all text the encoders can read on them, those workflows included, as in 0.5 | (unset) |
| `LAYA_IDLE_UNLOAD_SECONDS` | unload resident checkpoints after this many idle seconds; the next request loads its checkpoint again. Zero disables unloading | `0` |
| `LAYA_MAX_LOADED` | checkpoints kept resident at once; a cap below what routing chooses rebuilds one per switch, and `preload()` raises it to hold whatever it builds | `2` |
| `LAYA_MAX_TOKEN_BUDGET` | server-side ceiling on the per-request `max_len` and `head_max_len` overrides; a larger value is a `422`. Unparseable or non-positive input logs a warning and falls back | `8192` |
| `LAYA_DEFAULT_MODEL` | checkpoint a state with no language evidence falls back to; aliases such as `ml` resolve the way core resolves them, and an unresolvable name stops the server at startup | `multilingual` |
| `LAYA_EXTRA_MODELS` | JSON object `{name: source}` registering extra checkpoints beside the bundled ones: a Hub repo id or local checkpoint directory as a string, or a `["repo", "subfolder"]` pair. Names get the same `model=` pin a built-in does; a malformed value or bad name stops the server at startup | none |
| `LAYA_API_KEY` | if set, require `Authorization: Bearer <key>` on every route, and stop serving `/docs`, `/redoc` and `/openapi.json` (FastAPI's own routes, which per-route auth never covered) | none |
| `LAYA_LOG_LEVEL` | uvicorn log level | `info` |
| `LAYA_MAX_CONCURRENT` | requests admitted past auth at once; excess gets `503` | `16` |
| `LAYA_BODY_READ_TIMEOUT` | seconds a request may spend delivering its body before the server answers `408` and releases the admission slot it was holding. Unparseable, non-positive or infinite input falls back | `10` |
| `LAYA_MAX_BATCH_TOKENS` | tokens one `/v1/systemone/batch` FORWARD PASS may collate (`states` x questions x row width); a larger batch is split into several passes, not refused | `131072` |
| `LAYA_JEV_STRICT` | serve the strict Jev wire contract: no root `routing`, no per-answer `action` / `answer_confidence`, no abstention gate report (`abstention`, `abstention_threshold`, `low_confidence`), no `confidence` on noul answers, and `usage` reduced to `input_tokens` + `output_tokens`. For clients that validate the response against the Jev contract with no extra fields | `0` |
| `LAYA_TOURNAMENT_GROUP` | answer a `choice` with more options than this by elimination, in groups of this size, on `/v1/systemone` and `/v1/systemone/batch`, and raise their option cap from 100 to 255. See [Large choices](#large-choices-laya_tournament_group). Unset, or outside 2 to 100, is off | `0` |
| `LAYA_SHIELD` | `1` adds `/v1/shield/check`, `/confirm` and `/report`, the firewall for your own site and API. Needs `LAYA_API_KEY`; the server does not start without it. See [Shield](shield.md) | `0` |
| `LAYA_SHIELD_REPORT_KEY` | a second key for `/v1/shield/report`, different from `LAYA_API_KEY`. Without it nobody can report over the network | none |
| `LAYA_SHIELD_STATE` | file that keeps what the shield learned, written once a minute and when the server stops | none |
| `LAYA_SHIELD_TRAPS` | comma list of decoy paths and account numbers; whoever touches one is stopped | none |

For a deployment published under a prefix such as `/laya`, set `LAYA_ROOT_PATH=/laya`.
FastAPI uses it when generating OpenAPI and Swagger UI URLs. Configure the reverse proxy to
strip `/laya` before forwarding requests to Laya; the app's routes remain `/health` and
`/v1/systemone`, `/v1/systemone/batch` and `/v1/route` internally.

For containers, including CUDA and ARM64 images, see [Docker quickstart](docker.md).

For bursty local use, set `LAYA_IDLE_UNLOAD_SECONDS=300`. Inference and unload run on the same
worker, and the idle window starts again when a single or batch forward pass finishes, including
failed requests. The next prediction pays a cold load. Unloading releases model references and
device caches, including Metal; the process allocator may retain RAM pages, so process RSS need
not fall by the size of the checkpoint.

## Endpoints

### `GET /health`

Liveness is always open (no auth), and stays responsive during inference because the CPU-bound
forward pass runs on its own worker, not the event loop. The fields below liveness are not open on
a deployment that set `LAYA_API_KEY`: without the bearer, `/health` answers `{"status": "ok"}` and
nothing else, because the rest names resident checkpoints, their exact revision SHAs, the device
state and each checkpoint's last fallback reason, which quotes host hardware. A probe needs only
the 200, so a healthcheck is unaffected and a wrong bearer is still a 200 rather than a 401. With
no `LAYA_API_KEY` set, every caller gets the full payload shown here.

```json
{"status": "ok", "loaded": ["english", "multilingual"], "revisions": {"english": "...", "multilingual": "..."},
 "device": "cuda", "device_is_preference": false,
 "checkpoint_devices": {"english": "cuda", "multilingual": "cuda"},
 "cpu_fallbacks": {"english": {"count": 0, "last_reason": null}, "multilingual": {"count": 0, "last_reason": null}}}
```

One server's answer, so the blocks agree with each other: every key of `revisions`,
`checkpoint_devices` and `cpu_fallbacks` is a name in `loaded`. `tests/test_serve.py` holds this
sample to the handler that produces it, field by field.

With idle unloading enabled, authenticated health responses also include `idle_unload_seconds`
(the configured window) and `idle_seconds` (time since the last inference request or completion).
Health probes and routing snapshots do not reset that clock. An empty `loaded` list is normal
after an idle unload.

- `status` is `ok` whenever the process answers at all. It says nothing about the checkpoints.
- `loaded` lists the checkpoints resident in memory. It is empty until a request builds one, which is
  what `LAYA_PRELOAD=0` leaves the process doing.
- `revisions` is the artifact revision each resident checkpoint was loaded from, keyed by the same
  names as `loaded`, so a deployment can confirm what it is actually serving.
- `device` is the device a resident checkpoint really computes on, which is not always what
  `LAYA_DEVICE` asked for: a checkpoint that wants a GPU it cannot get falls back to CPU silently and
  still answers correctly. With nothing resident it is the configured preference instead.
- `device_is_preference` is `true` exactly while nothing is resident, and `false` as soon as the
  handler can measure. That is the difference between a server reporting its configuration and a
  server reporting where its work is: one that quietly lost its GPU says `false` with `device`
  `cpu`, rather than going on answering `cuda`.
- `checkpoint_devices` gives the measurement per checkpoint, keyed by the names in `loaded`;
  `device` is the first of those values.
- `cpu_fallbacks` counts, per resident checkpoint, the requests that exhausted GPU memory and were
  retried once on CPU: `count` since the process started, and `last_reason` carrying the error text
  of the latest one. The demotion is scoped to the request that failed, so a checkpoint built on CPU
  because the GPU was never available is not a fallback and counts `0` here -- that shows in `device`.

### `POST /v1/route`

Inspect the deployed Router's checkpoint selection without requesting inference. This is useful
when an application's local routing configuration differs from the service's. MCP remote routing
still runs locally; it does not call this endpoint.

```bash
curl -s localhost:8000/v1/route -H 'content-type: application/json' -d '{
  "state": {"message": "Turn lights off"},
  "questions": {},
  "explain": true
}'
```

With the default fallback model, this returns:

```json
{"model": "multilingual", "repo": "convaiinnovations/laya/multilingual",
 "reason": "Latin script, language not identified and no non-English letters; using default (multilingual)",
 "diagnostic": {"stage": "whole_state", "reason": "insufficient_words", "source": null}}
```

`state` and `questions` are required, with the same shape and size limits as prediction. An empty
questions object is allowed. This is a routing snapshot, not a complete inference-request validator:
a successful route does not certify that every question will pass inference-time validation.

The optional routing controls are `model`, `task`, `lang` and `lang_guess`, with the same
[model aliases, registry and override semantics](#post-v1systemone) as prediction. Omitted controls
(and `null` routing overrides) leave deployment settings in charge. `explain` defaults to `false`;
only JSON booleans are accepted. Strings, numbers and `null` return `422` naming `explain` before
routing. Unknown fields are ignored, as on the prediction endpoints, but prediction-only controls
`max_len`, `head_max_len`, `min_confidence`, `batch_size`, `sort_by_length`, `diagnostics` and `states`
are refused with `422`, including when their value is `null`. The same applies to `hooks`,
`on_route`, `on_predict_start`, `on_predict_end`, `hooks_raise` and `hooks_timeout`: hook policy
belongs to the operator.

The default response contains only `model`, `repo` and `reason`. With `explain: true`, it also
contains `diagnostic`, read from the final decision **after** `on_route`; no detector is run a
second time. It is `null` when that decision carries no diagnostic. Built-in diagnostics contain
`stage`, `reason` and `source`, preserving `source: null` when no source is available. The full
`detection` mapping, including `mixed_segment` containing verbatim input, is never exported.
Built-in diagnostic metadata does not include caller values, but `source.path` may contain
caller-chosen field names. Hook-provided diagnostics remain operator-controlled. The routing
`reason` can include input text, so the response as a whole is **not text-free**.

Authentication, admission, body-read timeout and request limits are shared with prediction.
Routing runs behind the same gate on the same worker, so it can wait behind a forward pass;
use `/health` for liveness. The endpoint does not call prediction or load a checkpoint. Startup
preload is unchanged, and operator-installed hooks still run and may have side effects.
Cancellation of an HTTP request or a hook timeout does not forcibly stop code already running.
Routing does not reset the inference idle deadline on success, failure or cancellation, though
queued/running work can delay unloading. The result describes routing **now**, not a guarantee
about a later prediction if configuration, hooks or input change.

An injected legacy router without the `explain` parameter still supports omitted/false requests;
`explain: true` returns a clear `422`, without silently retrying. As with prediction, a `ValueError`
returns `422` with its message, including one raised by an operator hook. Other unexpected errors
are logged server-side and return `500` with `routing failed`.
There is no batch routing endpoint or SDK routing method in this change.

#### Try a configuration mismatch locally

From a checkout, run the complete example without downloading checkpoints or starting a server:

```bash
python -m pip install -e ".[serve]" httpx
python examples/http_route.py
```

The example uses FastAPI's in-process `TestClient` against the real handler. Its local Router
defaults to `multilingual`, while its injected server Router defaults to `english`. The same short
state produces identical language diagnostics but different model selections, demonstrating why
local diagnostics cannot establish a deployment's decision. It also checks the default three-field
response and an explicit model pin, whose diagnostic is `null`, and verifies that neither Router
loaded checkpoints. Each response is a snapshot of that request, not a reservation for later
inference. Injecting the Router keeps the example independent of normal startup preload;
`httpx` is needed for the test client, not by the routing endpoint.

### `POST /v1/systemone`

One request carries a `state` and any number of questions over it. Those questions share that
state: each is answered against the whole serialized context, so a question whose instructions
name `rows[i]` still sees every record. One answer per record is one entry of `states` on
`POST /v1/systemone/batch`.

```bash
curl -s localhost:8000/v1/systemone -H 'content-type: application/json' -d '{
  "state": "I was charged twice this month, I want my money back",
  "questions": {
    "queue":   {"type": "choice", "instructions": "Which team?",
                "criteria": {"billing": "billing and refunds", "tech": "login and app issues",
                             "other": "everything else"}},
    "urgency": {"type": "score",  "instructions": "How urgent?",
                "criteria": ["calm", "firm", "angry", "furious"]}
  }
}'
```

| field | required | meaning |
|---|---|---|
| `state` | yes | the one context every question in the request is answered against: text, email, ticket or JSON; a missing or `null` state is a `400` |
| `questions` | yes | object keyed by question id; each question is `choice` / `score` / `noul` with `instructions` and `criteria` |
| `model` | no | names a checkpoint; a path or unpublished Hub id is a `422`, anything else is ignored (see below) |
| `task` | no | forces a checkpoint by workflow name instead of letting routing decide; an unknown name is a `422` naming it |
| `lang` | no | a language code (`de`, `en-US`) that skips detection when it names a language; a blank or unrecognised code falls through to detection |
| `lang_guess` | no | a language code from the client's own identifier, consulted after `lang` and before detection; any non-English code routes to the multilingual checkpoint |
| `max_len` | no | total token window for this request, capped by `LAYA_MAX_TOKEN_BUDGET` |
| `head_max_len` | no | token window the option prompt shares, same cap; see [Widening the Token Budget](langchain.md) for when a question needs it |
| `min_confidence` | no | abstention threshold: a number in `[0.0, 1.0]`, or a per-bucket map keyed by option-count bucket (`{"choice:3-5": 0.9, "default": 0.4}`) so the threshold can differ by option count; an answer whose `answer_confidence` falls below its own threshold comes back marked `low_confidence`, and the answer itself is kept |

`model`, `task`, `lang`, `lang_guess`, `max_len`, `head_max_len` and `min_confidence` are the
arguments `Router.predict` takes that a JSON body can state; each is forwarded only when the request
sends it, so an absent one leaves the deployment's own `Router(...)` setting in charge. The five
hook arguments `predict` also takes -- `hooks`, `on_predict_start`, `on_predict_end`,
`hooks_raise`, `hooks_timeout` -- are refused with a `422` rather than dropped: a hook is a callable
that runs inside the server process, and the last two say how the hooks a deployment installed
execute, so no value a caller sends has a meaning here. The same five are refused client-side by a
LangChain node with a `base_url` (`laya.integrations.langchain`), so a chain and a raw HTTP client
now get the same answer. `image`, `audio` and `video`, which `predict` takes since 0.4.25 to route a
picture, a recording or a clip to the vega lane, are refused with a `422` as well: this endpoint
takes text states only, and media goes through `laya.Agent(vegaml=True)` or a `Router` with the vega
lane in the process that holds the model.

`model` is accepted so a Jev client can keep sending one. The public Hugging Face ids
(`convaiinnovations/laya-multilingual`, `convaiinnovations/laya-typed-decisions`), the checkpoint
names (`english`, `multilingual`, `typed-decisions`) and their aliases select a checkpoint, and so
does every name `LAYA_EXTRA_MODELS` registered on this server's Router -- including a name that
re-points a built-in, which is how a fine-tune is served under `english` without a code change.
`convaiinnovations/laya`, and any other value that is not a path or a Hub repo id -- including a
Jev id like `jev-1` -- means "let the router choose", and the response's `routing` block records
what was chosen and why. A value that looks like a filesystem path or an unpublished Hub id
(`/path/to/checkpoint`, `org/repo`, `~/ckpt`, `.\ckpt`) is a `422` on both `/v1/systemone` and
`/v1/systemone/batch`: this server cannot load it, and answering with another checkpoint would
hide that. The detail is the same `unknown model` text core raises, plus the reminder to omit
`model` to let the router choose.

### Response

```json
{
  "model": "laya-rl-agent",
  "answers": {
    "queue": {"type": "choice", "choice": "billing",
              "probabilities": {"billing": 0.9519, "tech": 0.0327, "other": 0.0154},
              "confidence": 0.797, "answer_confidence": 0.9519,
              "action": {"act_probability": 1.0}, "x_jev_confidence": 0.9278},
    "urgency": {"type": "score", "score": 1.6994,
                "legend": {"0": "calm", "1": "firm", "2": "angry", "3": "furious"},
                "probabilities": {"0": 0.0249, "1": 0.4136, "2": 0.3985, "3": 0.1629},
                "confidence": 0.1925, "answer_confidence": 0.4136,
                "action": {"act_probability": 1.0}, "x_jev_confidence": 0.2507}
  },
  "usage": {"input_tokens": 83, "output_tokens": 0, "state_tokens": 12,
            "state_tokens_dropped": 0, "truncated": false, "truncated_questions": []},
  "routing": {"model": "english", "repo": "convaiinnovations/laya", "reason": "English Latin text",
              "detection": {"script": "latin", "script_profile": {"latin": 1.0}, "language": "en",
                            "is_english": true, "language_undecided": false, "diacritic_rate": 0.0,
                            "non_latin_fraction": 0.0, "mixed_segment": null},
              "workflow": null}
}
```

The sample is one answer this server gave, verbatim: the request above, the cached `english`
checkpoint on CPU. `answers` and `usage` are the keys Jev clients decode; `model` is the constant
name of the decision head, and the checkpoint that answered is in `routing`.

`probabilities` on `choice` and `score` answers are rounded independently to four decimal places
and need not sum exactly to 1, just as in the [in-process API](questions-and-answers.md#probability-precision).
For strict unit-sum validation, allow a rounding tolerance that accounts for the number of options,
or normalize a copy of the distribution.

| answer type | keys |
|---|---|
| `choice` | `choice` (the argmax option), `probabilities` per option, `x_jev_confidence` |
| `score` | `score` (expected level index, may fall between levels), `probabilities` keyed `"0".. "k-1"`, `legend` mapping index to the level text, `x_jev_confidence` |
| `noul` | `noul`, the probability of the yes option |
| all | `type` (the discriminator, echoing the question's own type), `confidence`, `answer_confidence`, and `action.act_probability` |
| gate | `abstention`, `abstention_threshold` and `low_confidence`, written by the abstention gate -- see below |

The gate row is the abstention report (#361), and it is the only way a caller can see that the gate
it paid for ran. A request that sets `min_confidence` gets it; one that does not gets none of the
three keys. `abstention` is one of three states, written on **every** answer of a gated request (unless
`LAYA_JEV_STRICT` is set -- see below):
`passed` (its confidence cleared the threshold), `abstained` (it fell below, and `low_confidence` is
`true` on exactly those answers), or `unevaluated` (the answer carried no usable confidence, so the
gate could not decide -- reporting that as a pass would be the same lie as reporting it as a flag).
`abstention_threshold` echoes the threshold those states were measured against, which is what makes a
batch run with per-class thresholds re-splittable after the fact. With `min_confidence` unset none of
the three keys appear on any answer: absence is the report, not a fourth state, and it is how a caller
tells an ungated run from a cleared gate -- except under `LAYA_JEV_STRICT`, which rebuilds every
answer from the contracted keys only and so drops all three whether or not the gate ran. Absence is
not decisive there, and a strict client that needs the gate report has to turn strict mode off.
`min_confidence` of exactly `0.0` *was* set, so states are
reported, and nothing can fall below it, so every answer reads `passed` -- the echoed `0.0` is what
distinguishes that from a pass at a real threshold. The answer itself is kept in every state; the gate
marks, it does not drop.

`usage` reports what the forward pass was built from. How much of a state the model reads is a token
budget, not a character count, and the budget moves with `max_len`, `head_max_len` and every
question's own option prompt (#174), so these keys are the only place in the response
that fact is visible:

| `usage` key | meaning |
|---|---|
| `input_tokens` | non-pad tokens of the state's rows -- one row per question, so it grows with the questions rather than being a context length |
| `output_tokens` | always `0` -- the head answers in one pass, it generates nothing |
| `state_tokens` | tokens the whole serialized state needs |
| `state_tokens_dropped` | tokens of it at least one question did not get: the worst case over the questions, since each leaves the state a different room |
| `truncated` | `true` when that worst case dropped anything |
| `truncated_questions` | the ids of the questions whose own window was cut, `[]` when none |
| `options` | present only when some question's options no longer have a token span each: keyed by question id, with `total` (the options that question defines), `distinct` (the spans that reached the sequence) and `tokens_per_option` |

A truncated answer is still an answer -- the head decides on the evidence it was given -- but a
caller sizing states by character count cannot see the cut anywhere else in the response. When
`usage.truncated` is true or `state_tokens_dropped` is above zero, the server logs one warning
for the request with that dropped-token count and the question ids. The warning is written on
`/v1/systemone` and `/v1/systemone/batch` before `LAYA_JEV_STRICT` projects the payload, so a
strict response that no longer carries these keys still leaves the cut in the server log. A
batch logs once, with the indexes of the results that were cut and the dropped-token count of
each, rather than once per answer.

`routing` records which checkpoint answered and why:

| `routing` key | meaning |
|---|---|
| `model` | the checkpoint that answered: `english`, `multilingual` or `typed-decisions` |
| `repo` | where it was loaded from, as `repo` or `repo/subfolder`. The default server loads all three from the `convaiinnovations/laya` bundle, so `multilingual` and `typed-decisions` report `convaiinnovations/laya/multilingual` and `convaiinnovations/laya/typed-decisions` -- a readable id, not a Hub repo id to fetch with |
| `reason` | the sentence for the choice, naming the evidence it acted on |
| `detection` | `laya.lang.analyse()` on the state -- `script`, `script_profile`, `language`, `is_english`, `language_undecided`, `diacritic_rate`, `non_latin_fraction`, `mixed_segment` -- or `null` when the route decided before reading the text |
| `workflow` | the typed-decisions workflow the question ids match, or `null` |

`detection` is `null` on every path that decides without reading the state: one forced by `model` or
`task`, one answered by `lang` or `lang_guess`, or one that matched a typed-decisions workflow from
the question ids. A `lang_guess` leaves no key of its own -- the hint it acted on is named in
`reason`. The `model` and `task` branches report `workflow` as `null` too, because they answer
before the question ids are read.

### Confidence: three numbers, not interchangeable

- `answer_confidence` is the probability mass on the reported answer (`max(p)`). It is the
  quantity temperature scaling fits and the one this repo's ECE figures are computed on, so it
  carries the gating property the [Benchmarks and known limits](benchmarks.md) page relies on --
  but only for a checkpoint whose temperature fit has been validated on your traffic.
- `confidence` means something different per type: normalized entropy `1 - H(p)/log(k)` on
  `choice` and `score`, and `max(p_yes, p_no)` on `noul` (where it equals `answer_confidence`).
- `x_jev_confidence` is the `confidence` Jev would report for the same probabilities, on `choice`
  and `score` answers only (a Jev `noul` answer has no confidence). It uses TypeSafe's own
  formulas: `(p_max - 1/n)/(1 - 1/n)` for `choice`, and for `score` one minus the probability-weighted
  distance from the most likely level, scaled by the same distance for a uniform distribution.
  The formula is the library's own, not the server's: `laya.jev_confidence(answer)` takes one
  answer dict -- the shape this route returns and the shape `Agent.predict` returns -- and gives
  the unrounded number, so a caller running Laya in-process filters on the same quantity the
  served field carries without an HTTP round trip.

Never compare them against one threshold. When porting from Jev, a threshold carried over from a
Jev deployment gates differently on Laya's entropy `confidence` (#302); read it against
`x_jev_confidence` instead. The `x_` prefix keeps the field clear of any name Jev adds later.

### Strict Jev contract: `LAYA_JEV_STRICT`

The payload above is the full Laya payload. The Jev contract a client may hold it to defines
less: three top-level fields (`model`, `answers`, `usage`), the contracted keys on each answer
and nothing else, and a `usage` of the two token counts. A client that validates the response
against that contract with no extra fields -- OpenClaw's TypeSafe provider plugin is one --
rejects the full payload, so `LAYA_JEV_STRICT=1` projects the response onto the contract before
answering, on both `/v1/systemone` and `/v1/systemone/batch`:

- the root keeps `model`, `answers` and `usage` only; `routing` is not sent;
- a `choice` answer keeps `type`, `choice`, `probabilities` and `confidence`;
- a `score` answer keeps `type`, `score`, `probabilities`, `confidence` and `legend`;
- a `noul` answer keeps `type` and `noul`;
- `usage` keeps `input_tokens` and `output_tokens`; the truncation facts and the collapsed-
  options ceiling are not sent;
- `x_jev_confidence` is not sent, like the other additions.

The projection keeps only the contracted keys and recomputes nothing: every value is the one the
result already carries, so the probabilities and scores a strict client reads are identical to
the ones the full payload reports. The default stays the full payload, and a deployment that
turns the flag on loses the truncation visibility `usage` provides. The server has already
logged the dropped state tokens by then, so a cut state is in the log, where the response no
longer carries it. Score `criteria` should stay plain strings under the
strict contract: a strict client compares the returned `legend` against the criteria it sent,
and Laya renders a structured criterion with Python's JSON, which a JavaScript caller that
stringifies its own criteria may not match byte for byte.

Successful responses also carry `Server-Timing: inference;dur=<ms>` and `X-Inference-Time-Ms`.

### Large choices: `LAYA_TOURNAMENT_GROUP`

One pass reads every option of a `choice` inside one option budget, so past a few dozen options
they stop getting a token span each (`usage.options` reports when that happens), and past about 100
the request is refused. Jev accepts up to 255. With `LAYA_TOURNAMENT_GROUP=16`, both decision routes
answer a choice with more than 16 options the way `laya.predict_tournament` does: the options are
cut into groups of at most 16, each group is answered in one shared call, and the group winners go
to a final call. Their option cap becomes 255. A choice of 16 or fewer, and every other question,
takes the usual path unchanged. The group size is limited to 2 to 100, the one-pass cap, so every
choice the raised cap newly admits is always narrowed rather than read in one pass it cannot fit.
A larger group is not a better one: each group is still read in one pass, and one pass loses
accuracy as its options grow (the measurement below), so keep the group small; 16 is what was
measured.

The answer keeps the Jev shape, so the official SDK parses it:

- `probabilities` names every option, in criteria order. The finalists carry the final round's
  probabilities and an option eliminated in an earlier round carries `0.0`, so `choice` is still
  the argmax, but the rounded values need not sum exactly to 1;
- `x_tournament` lists the `finalists` and the number of `rounds`, so a caller can tell an
  eliminated option from one the final round scored. Under `LAYA_JEV_STRICT` it is not sent;
- `confidence` and `answer_confidence` are the final round's, over the finalists;
- `usage.input_tokens` is summed over every call; the other `usage` keys are the final call's.

Narrowing drops an `option_order`, since an order over the full label set no longer fits a group
(#1062). So a choice that sets one keeps the one-pass path while one pass can read it. Once a
request has a choice over 100 options, which only the raised cap admits, it is narrowed, and a
narrowed choice that carried an order reports `x_tournament.option_order_dropped: true`. A label
that is not a string cannot be mapped back onto the answer: such a choice keeps one pass, and a
request that has to be narrowed is refused with a `422` naming it.

On `/v1/systemone/batch` the question set is shared, so the decision is made once: a batch with
nothing to narrow is the single batched pass it has always been, and one with a large choice runs
the elimination state by state. `batch_size` and `sort_by_length` shape one batched pass, so they
do not apply on that path; `total_usage` still sums every call.

Measured on the `english` checkpoint (CPU) with one test query per intent from CLINC150 (150
intents, `random_state=0`), the question listing every intent and the instruction "Which intent does
this request express?": with the flag off the request is refused (`150 > 100`); with
`LAYA_TOURNAMENT_GROUP=16` it is answered at 86.7% accuracy (130/150), median 0.77 s per request. On
50-option subsets of the same queries, the tournament scored 94.0% against 82.7% for one pass. That
is one dataset and one sample; measure on your own labels before relying on it.

## Limits

Request guardrails are checked before tokenization, so an oversized request costs the server
nothing but the bytes it read. Every size limit below is a `413`; the `detail` says which limit was
hit. The last row is the exception: the concurrency cap is an admission limit, not a size one, and
it answers `503` with `Retry-After: 1`.

| limit | value |
|---|---|
| request body | 2 MiB, enforced while streaming -- a chunked or understated `Content-Length` cannot bypass it |
| `state` | 50,000 characters of the text the model is given -- the string itself for a string state, `json.dumps(state, ensure_ascii=False)` for an object or array |
| questions per request | 64 |
| `states` per batch request | 64 |
| options per `choice` question | 100; 255 with `LAYA_TOURNAMENT_GROUP` set |
| levels per `score` question | 32 |
| options across all questions | 512 |
| concurrent admitted requests (`503`, not `413`) | `LAYA_MAX_CONCURRENT` (16) |

`/v1/systemone/batch` is bounded differently, and not by a refusal. It tokenizes each state once per
question and collates every row into a single tensor, so the field caps multiply: 64 states of 64
questions is 4096 rows, which every other limit on this page permits. What a row costs is its width,
and `max_len` is itself a request field, so the cost of a batch is `states x questions x width`.

Rather than refuse a large batch, the endpoint **splits** it: when that product exceeds
`LAYA_MAX_BATCH_TOKENS` (131,072 by default) it chooses a `batch_size` so each forward pass stays
inside the budget, and `Router.predict_batch` runs the batch in several passes. Every state is still
answered and the response is unchanged. A request whose rows already fit is passed no `batch_size` at
all, so it behaves exactly as before -- which matters because batch shape can move floating-point
results. A `batch_size` the caller sends may make a pass *smaller* than that plan -- it asked for a shape -- but never larger: the budget is a property of one forward pass, so a value above the plan is capped at it.

At the default, 256 rows go through in one pass -- 64 states of 4 questions, or 8 of 32. Larger
batches are split, and raising `max_len` makes each pass narrower rather than costing 16 times the
work. What this does not bound is how long one request occupies the server; that is
`LAYA_MAX_CONCURRENT` and the single inference worker, and is already true of one `/v1/systemone`
request over a 50,000-character state.

The option caps are HTTP-only amplification guards -- `MAX_CHOICE_OPTIONS` per question (100, or
`MAX_TOURNAMENT_CHOICE_OPTIONS` = 255 with `LAYA_TOURNAMENT_GROUP` set) and `MAX_TOTAL_OPTIONS`
across the request (512). The model's own budget does not refuse a question that is inside them for
having long option text; it truncates that text. Measured on the `laya` checkpoint (CPU, offline)
with one choice question of 100 options, each one `opt<i>` plus the same 15-word description: at the
default `head_max_len=192` the head caps every option at `tokens_per_option=4`, still keeps all 100
markers in 411 tokens, and `max_len=512` answers it (`input_tokens=423`, the state's 11 tokens
among them) -- while the response says nothing about the cap. `usage` gains an `options` entry only
when the cap makes two options share a token span, and the truncation keys it does carry
(`truncated`, `state_tokens_dropped`) are about the state. What the `422` reports is option *markers*
running past `max_len`, and because `head_max_len` is spent *out of* `max_len` rather than on top of
it, raising `head_max_len` is how a caller gets there: the same question at `head_max_len=1024` gives
each option 10 tokens, the head grows to 1014, and `max_len=512` refuses it with `only 50 of its 100
option markers fit in max_len=512 with head_max_len=1024 spent on the question; lower head_max_len,
raise max_len, or use fewer options`, which `max_len=1024` then answers. The message names both
levers because either can be the fix; `laya/agent.py::_encode_state` keeps a comment recording that
naming only `head_max_len` "pointed at the wrong knob in both directions".

How many options fit at all is set by that same pair *and* by their text *and* by the question's own
`instructions`. With no description on the options and a three-token instruction (`Which queue?`), at
`max_len=512` and `head_max_len=192` the largest single choice question that is not refused carries
168 options when each label is `T <i>` and 126 when each is `Tickets routed to queue <i>`; at
`max_len=1024` those become 339 and 254. Each of those four boundaries was met through the public call:
it answers at the ceiling and refuses one option above it. Change the instruction and they move -- a
two-token one gives 169, 127, 339 and 255, an eight-token one gives 168, 126, 338 and 254 -- because
`laya/common.py::build_head` truncates the encoded `choice question: <instructions>` prefix to
`max(8, opt_budget)` tokens, so the first `[MASK]` lands at position 7, 8 or 10 for those three
wordings and every marker after it shifts with it. The ceiling stops moving once the instruction
reaches the cap: the same seventeen-token wording returns the eight-token numbers exactly. The state
does not move it either -- at `max_len=1024` with the eight-token instruction, 338 options answer and
339 refuse whether the state is one word or the eleven-token sentence this section has been using.
Those 126 sentence labels carry a second lesson -- the answered call reports
`options: {"q": {"total": 126, "distinct": 1, "tokens_per_option": 4}}`, because the 4-token cap left
every option the same span, so the question could not tell its 126 choices apart, and only a
collision like that puts `options` in the response. Both default ceilings sit above
`MAX_CHOICE_OPTIONS=100`, so a one-pass caller meets the count cap first -- a `413`, never a budget
refusal -- and reaches a budget refusal only by raising `max_len` or `head_max_len` itself, each of
which is accepted up to `LAYA_MAX_TOKEN_BUDGET`, 8192 by default. (`LAYA_TOURNAMENT_GROUP` raises the
count cap to 255 but narrows those choices into groups, so they never reach the one-pass budget.) A
caller comparing this endpoint with another server's stated "maximum N options" therefore has to quote
the budget it sent, the option text and the instruction, not just N. The [Evaluation harness](evals.md)
runs the same requests in-process without the HTTP layer, so there the 168/126 ceiling is the one that
binds.

## Errors

| status | when | body `detail` |
|---|---|---|
| `400` | body is not valid JSON, not an object, has no `questions`, `state` is missing or `null`, `questions` is not an object, or a string anywhere in the body holds an unpaired `\udXXX` surrogate escape | what is wrong |
| `401` | `LAYA_API_KEY` is set and the bearer token is missing or wrong | `invalid or missing bearer token` |
| `413` | any limit above | which limit and by how much |
| `422` | the question is well-formed JSON but invalid to Laya (unknown type, options over the head budget), or a request control (`lang`, `min_confidence`, a hook argument) is not in the form this endpoint accepts | names the question or the field and what to fix |
| `500` | inference failed for any other reason | `inference failed` -- always this string, so paths, weights and memory state never leak; the cause is in the server log |
| `503` | `LAYA_MAX_CONCURRENT` requests are already in flight | `server busy, try again later` |

The unpaired-surrogate `400` is the one that looks unusual. `\udXXX` with no pair is legal JSON, but
the character it names cannot be UTF-8 encoded, so the tokenizer raises `TypeError` on it -- the
caller's own string arriving as a server fault, with a traceback per request. Both decision routes
therefore walk the parsed body for lone surrogates and refuse one before it reaches inference. The
walk runs after the size checks, so an oversized body is still refused first and the character and
question limits bound what it can reach. A *paired* surrogate is one ordinary astral character by
the time the parser is done, so an emoji in a state is unaffected.

Over-cap load is refused, not queued: clients holding an admission slot while streaming a slow body
cannot starve `/health`, and a retry can take the slot a refused client left.

## Concurrency model

Inference is a synchronous torch call that takes hundreds of milliseconds to seconds on CPU, so it
never runs on the event loop: requests are handed to a single-worker executor, which means one
forward pass at a time -- the shape a single checkpoint on one device wants. Admission (the
`LAYA_MAX_CONCURRENT` semaphore) is checked before any body byte is read and held through
inference; the inference gate is joined only after the body is complete, so a slow client holds an
admission slot but never an inference slot. That ordering is what bounds how many bodies are
buffered at once, so the body read carries its own deadline (`LAYA_BODY_READ_TIMEOUT`, 10 s): a peer
that sends a request head and then stops writing answers `408` and gives the slot back, rather than
holding one of the `LAYA_MAX_CONCURRENT` slots -- and so both decision routes -- out of service for
as long as it keeps the socket open.

## Not (yet) here

This server speaks one protocol on purpose. There is no OpenAI-compatible endpoint; run several
questions in one request instead, since they share a single forward pass per question set.
`POST /v1/systemone/batch` answers one `questions` set over an array of
`states`. Each state is its own context, which is what a caller needs for one decision per
record; questions in one `/v1/systemone` request see the whole shared state, including when
their text names `rows[i]`. It has no section on this page yet -- its request shape is in the
README's self-hosting section -- and every check above applies to it as it does to
`POST /v1/systemone`: the same shape `400`s, the same unpaired-surrogate refusal, the same auth,
admission, size limits, body-control validation and `500` mapping. A state that does not fit
the token room is truncated the same way, and a batch with any truncated result logs one
warning for the call. The `laya` CLI and MCP server cover local use -- see the
[README](https://github.com/NandhaKishorM/laya#readme).
