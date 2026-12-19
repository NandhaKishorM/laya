# vegaml inside laya: `Agent(vegaml=True)`

One argument swaps the engine under laya's surface for [vegaml](https://github.com/NandhaKishorM/vegaml)'s:
a frozen 0.8B universal reader with a small physics engine on top. Every method keeps its laya
name, and the answers gain what that engine knows that an encoder does not. The class behind it
is `laya.VegaAgent`, in `laya/vega.py`.

```bash
pip install -U laya               # vegaml ships with laya 0.4.23 and newer
pip install 'laya[vision]'        # images and video: Pillow and torchvision
pip install 'laya[audio]'         # audio files: soundfile; a numpy waveform needs nothing
```

```python
import laya

agent = laya.Agent(vegaml=True)                 # the 0.8B universal reader (nandakishorm/vega-U), the default

# Switching the model underneath is one string. Every option keeps the same engine, questions and fields:
#   laya.Agent(vegaml="4b")                                # the Qwen3.5-4B reader from the same Hub repo
#   laya.Agent(vegaml="gemma-1b")                          # the gemma-3-1b-it reader, same repo
#   laya.Agent(vegaml="nandakishorm/vega-U")               # any Hub repo id holding a vega-U checkpoint
#   laya.Agent(vegaml="./my-reader/")                      # a local dir from VegaAgent.attach(...), your own LLM ported in
#   laya.Agent(vegaml=True, backbone="Qwen/Qwen3.5-0.8B")  # name the reader weights explicitly, e.g. a mirror
# Without the argument, laya's own encoders, also by Hub name (laya.Agent() is the English one):
#   laya.Agent("convaiinnovations/laya")                   # English, 39.5 ms on a T4
#   laya.Agent("convaiinnovations/laya-multilingual")      # 100+ languages, up to 8,192 tokens with max_len=8192
#   laya.Agent("convaiinnovations/laya-typed-decisions")   # fine-tuned for the typed-decisions workflows

out = agent.predict(state, questions)
ans = out["answers"]["department"]
ans["choice"]                                    # as always
ans["probabilities"], ans["answer_confidence"]   # as always: the calibrated one is max p
ans["prediction_set"]                            # the conformal set at alpha (0.1)
ans["abstain"]                                   # the engine's own refusal
ans["unbound"]                                   # far from every well: likely off-distribution
ans["route"], ans["route_reason"]                # "auto" or "review", decided for you
```

## What changes, feature by feature

| | laya checkpoints | `Agent(vegaml=True)` |
|---|---|---|
| reader | ModernBERT encoder, ~150M | frozen decoder reader, 0.8B (or the 4B) |
| context | 512 or 1,024 tokens, `predict_long` windows past that | 73k tokens, read whole |
| learning from your labels | gradient fine-tune | `agent.fit(rows)`: a head per question over the frozen features, seconds |
| calibration | a shipped temperature map | refit on your rows: temperature, conformal threshold, escalation band |
| refusal | `min_confidence` you choose | `abstain`, `unbound`, the conformal set, the fitted band |
| images, speech, video | no | `predict(image=...)`, `predict(audio=...)`, `predict(video=...)` |
| speed on text (T4) | ~16 ms a decision batched | ~72 ms a decision; each served head adds a read |
| memory | under 1 GB | 2 to 4 GB |

## Fit and calibrate

```python
rows = [{"state": "...", "questions": questions, "gold": {"department": "billing"}}, ...]
report = agent.fit(rows)            # heads, then temperature + conformal + band, one call
report["serving"]                   # the questions whose head actually beat the engine
agent.predict(state, questions)     # heads serve where they earned it; route from the band
agent.save_calibration("fit/")      # heads.npz + calibration.json
agent.load_calibration("fit/")      # on a fresh VegaAgent, identical answers and routes
```

Rows are the same `{"state", "questions", "gold" or "expected"}` shape laya's fine-tune reads,
so a corpus prepared for one fits the other unchanged. A path to a CSV works too: a `state`
column and one column per question id holding the gold label, as in
[`examples/data/routing_labels.csv`](https://github.com/NandhaKishorM/laya/blob/main/examples/data/routing_labels.csv),
60 messages routed to billing, HR, PR, sales or technical with an urgency level:
`agent.fit("examples/data/routing_labels.csv", questions=questions)`. The fewest rows `fit`
accepts is `laya.VegaAgent.min_rows(questions)`: five per option of the widest question for the
heads, plus a quarter held out inside `fit` to calibrate on, never fewer than ten, so 35 for a
five-way choice and 20 for a yes/no question. A quarter held out is the rule because a head is
right on its own rows: calibrating there rails the temperature to its floor and puts every
confidence at 1.000. When the calibration rows cannot certify the review line at
`target_precision`, the band is reported `None` for that question and the conformal set routes
its answers, with `route_reason` saying so. The full measured loop, before and after on held-out
rows with an ablation over the number of fitting rows, is `examples/42_fit_and_calibrate_vegaml.py`
and its output is in the README. A head is kept only if it beats chance
under cross-validation and served only if it also beats the engine on the same rows:
`report["heads"][qid]["used_by_auto"]` is the fact to read, not `fitted`.

`agent.calibrate(rows)` (also reachable as `fit_temperatures`) does the calibration half alone.
The argmax is invariant under a temperature, so it moves confidence, sets, `abstain` and
`route`, never which option wins.

## Automatic thresholding

Nothing here needs a confidence number from you. `route` is decided per answer, in this order:

1. A fitted band, if `fit` or `calibrate` has run: its line for that question was placed where
   precision holds at `target_precision` (0.95) on your rows, with a Wilson bound to spare.
2. Otherwise the engine's own machinery, with no labels at all: `review` when it abstains or
   when the conformal set at `alpha` (0.1) holds more than one option; `auto` only when both
   agree. `unbound` is still reported on every answer but no longer routes: with the published
   threshold it fired on 71% of in-domain banking77 rows, so it sent most good answers to review.
3. On a loaded policy, a record further outside the policy's space than any of its calibration
   rows comes back with `outbound` and `review`, and an answer naming an option the policy never
   saw skips the calibration, says `calibrated: False` and routes to `review`.

`alpha` and `target_precision` are targets with defaults, not thresholds to guess at.
`agent.thresholds()` prints what is deciding right now. laya's `min_confidence` is still
accepted and applied on top when given.

Gate on `route`, not on `confidence`. A fitted head can report 1.000 on an answer it gets wrong;
`route` on the same answer is still right, because it comes from the set and the band rather
than the top probability.

## Loading a trained policy

`load_calibration` takes a policy folder, or the `.zip` Studio downloads, as it is, and returns
the questions ready for `predict`:

```python
agent = laya.Agent(vegaml=True)
info = agent.load_calibration("acme-policy.zip")
agent.predict("the message to decide", info["questions"])
```

Before anything is installed it checks that every file has the SHA-256 its manifest states, that
a signed policy's Ed25519 signature verifies against a key laya trusts
(`laya.policy.TRUSTED_KEYS`), and that the loaded engine is the one the policy was trained on.
Any failure raises `laya.policy.PolicyError` naming the file, the key or the engine.
`verify="signed"` also refuses an unsigned policy, and `verify=False` skips the checks.
`save_calibration` writes an unsigned manifest of hashes, so laya's own folders are
integrity-checked on load; folders written before 0.4.28 still load, reported as unverified.

## Fitted heads laya ships

`laya.Agent(vegaml=True)` comes with heads already fitted for 13 common workflows, and the default
`Router` sends three of them to vega by itself (see [below](#which-workflows-the-router-sends-to-vega)).
A question from one of them is answered by a head fitted on labelled rows for that question, with
its own calibration, instead of by the engine alone. There is nothing to fit or load:

```python
import laya

laya.fitted.names()                              # the workflows with shipped heads
qs = laya.fitted.questions("tool-calling")       # a workflow's question sheet, ready for predict
agent = laya.Agent(vegaml=True)
out = agent.predict("Refund order 99120 in full to the original card.", qs)
out["answers"]["tool"]["fitted"]                 # {"policy": "tool-calling", "question": "tool"}
agent.fitted_routes(qs)                          # which questions a head answers, without reading anything
laya.fitted.describe("tool-calling")             # what it decides, how it was fitted, what it scored
```

Routing is per question and by content. A question goes to a shipped head when its instructions,
type and options are the same as the head's; the id, letter case, spacing and option order do not
matter, and one changed word or option sends it to the engine as before. Other questions in the
same call are answered by the engine. A head's answer is calibrated with its own temperature,
conformal threshold and band, so `route` means what it means for a head you fit yourself.

A head you fit or calibrate yourself for a question takes that question over. `mode="engine"`
asks the engine alone, and `laya.Agent(vegaml=True, fitted=False)` turns the shipped heads off. They were
fitted on the default 0.8B reader and its engine, so on another reader (`vegaml="4b"`, your own)
nothing routes to them.

A question earned a shipped head only if the head beat vega zero-shot on records it never saw and
routed no more wrong answers to `auto`; where a public data set existed, it also had to be no
worse there. The other questions in each sheet stay on the engine, and three workflows (AI as
judge, answer checking, lead qualification) ship no head. Measured on records written for this
check, never seen by any fit:

| workflow | question | fresh records | vega zero-shot right | shipped head right |
|---|---|---|---|---|
| `agent-gate` | `irreversible` | 14 | 8 | 8 |
| `banking-triage` | `action` | 11 | 2 | 7 |
| `content-moderation` | `action` | 11 | 4 | 8 |
| `document-sorting` | `needs_action` | 11 | 7 | 8 |
| `email-triage` | `bucket` | 14 | 8 | 11 |
| `email-triage` | `today` | 12 | 6 | 7 |
| `model-routing` | `high_stakes` | 12 | 7 | 11 |
| `model-routing` | `route` | 12 | 9 | 11 |
| `order-screening` | `mismatch` | 11 | 7 | 8 |
| `prompt-injection-guard` | `technique` | 24 | 10 | 24 |
| `reply-sorting` | `outcome` | 14 | 7 | 10 |
| `review-triage` | `is_a_defect` | 14 | 9 | 13 |
| `review-triage` | `severity` | 10 | 0 | 4 |
| `support-routing` | `urgent` | 10 | 7 | 8 |
| `tool-calling` | `ready` | 12 | 3 | 10 |
| `tool-calling` | `tool` | 14 | 7 | 11 |
| `ai-ops-triage` | `legal_or_safety_risk` | 11 | 8 | 11 |
| `ai-ops-triage` | `needs_human` | 8 | 5 | 8 |
| `ai-ops-triage` | `route` | 16 | 6 | 15 |

These are small sets, so read a difference of one or two records as noise. Agent-gate's
`irreversible` ties here; it earned its head on 14 further hand-written records (9 right against 5)
and by sending fewer wrong answers to `auto` across both sets (9 against 15). On a public set the
email `bucket` head marks Enron spam as junk on 380 of 550 against 368 for zero-shot. The
prompt-injection `block` head is not shipped: better than zero-shot on a public prompt-injection
set (325 of 429 against 296) but worse on toxic-chat jailbreaks (325 of 550 against 485), where
it blocks harmless prompts.

On CPU the shipped heads add little to a typical call and about a third to the slowest ones.
Measured on 42 short records (two questions each on average), 2 threads on an Apple M5's
performance cores: median 1.45 s a call with the heads against 1.46 s without, and the slowest
tenth of calls 2.06 s against 1.50 s. The English encoder checkpoint answered the same calls in
0.14 s. On the M5's efficiency cores, a stand-in for a small CPU, it was 7.9 s against 1.7 s, and
vega held about 4.5 GB of memory against 2.9 GB.

### Which workflows the Router sends to vega

A head beating vega zero-shot does not make vega better than laya's English encoder, which reads
short English text well on its own. The same fresh records, every question of each workflow
counted (questions without a shipped head answered by vega zero-shot), `convaiinnovations/laya`
against `laya.Agent(vegaml=True)`:

| workflow | answers | English encoder right | vega with its heads right | the `Router` sends it to |
|---|---|---|---|---|
| `tool-calling` | 26 | 12 | 21 | vega |
| `model-routing` | 24 | 16 | 22 | vega |
| `ai-ops-triage` | 62 | 42 | 50 | vega |
| `prompt-injection-guard` | 48 | 37 | 41 | the encoders |
| `agent-gate` | 30 | 15 | 17 | the encoders |
| `banking-triage` | 48 | 29 | 31 | the encoders |
| `reply-sorting` | 28 | 22 | 23 | the encoders |
| `document-sorting` | 24 | 20 | 20 | the encoders |
| `support-routing` | 33 | 26 | 25 | the encoders |
| `review-triage` | 38 | 29 | 27 | the encoders |
| `email-triage` | 26 | 22 | 18 | the encoders |
| `order-screening` | 22 | 17 | 13 | the encoders |
| `content-moderation` | 25 | 20 | 13 | the encoders |
| all 16 workflows, the three without heads included | 513 | 351 (68.4%) | 359 (70.0%) | |

The Router sends a workflow to vega when vega won by ten points or more
(`laya.fitted.sends_to_vega(name)`); `laya.fitted.describe(name)["versus_encoder"]` carries these
counts. The rule and the three it picks were set on these same records, so the margins are
optimistic. The public sets point the same way for the two biggest workflows left on the encoders:
on Enron spam the English encoder marks junk right on 94.7% of 550 against 69.1% for vega with the
email heads, and on a public prompt-injection set it blocks right on 80.9% of 429 against 69.0%.
Every record here is English; non-English text was not compared.

`Router(vega_default=True)` (or `LAYA_VEGA_DEFAULT=1`) sends all text to vega, where every shipped
head answers; `vega_default=False` (or `0`) keeps the three workflows on the encoders too.

## Images, speech, video, long documents

```python
# text: up to 73,728 tokens in one pass; usage["truncated"] says if a state hit the limit
agent.predict_long(document, questions)
# image: PIL image, path or HxWx3 array, any format Pillow opens; scaled to ~1 megapixel, no file-size cap
agent.predict(image=img, questions=questions)
# audio: path or bytes (wav, flac, ogg, mp3; needs soundfile) or a 1-D waveform with sampling_rate=;
#        any length, resampled to 16 kHz, transcribed in 30 s windows, transcript counts toward the 73,728 tokens
agent.predict(audio=wave, questions=questions, sampling_rate=16000)
# video: path or bytes, any container ffmpeg opens, any length and resolution (needs the ffmpeg binary);
#        speech is transcribed and decided as text, a silent clip is decided on 4 sampled frames as one image
agent.predict(video="call.mp4", questions=questions)
```


The modality is chosen by which argument you passed; the questions and the answer shape are the
same. An audio answer carries `transcript` and `asr`, because a decision made on words you never
saw cannot be audited. `predict_image_text` answers the same questions with the image withheld,
which measures what the picture itself contributed.

## Model switching

Since 0.4.25 the ordinary `laya.Router()` does this by itself when vegaml is installed: images,
speech, video, states past 8,192 tokens, questions with heads you fitted on vega and, since 0.6.0,
the three workflows whose shipped heads beat the encoders go to vega, everything else to the
encoders, with `Router(vega=False)` to turn it off. See
[the vega lane](routing.md#the-vega-lane). `laya.vega.Router` below is the explicit two-model form.


```python
from laya.vega import Router

router = Router(fast=laya.Agent("convaiinnovations/laya"), vega=agent)
out = router.predict(state, questions)
out["routing"]                     # {"model": "fast" | "vega", "reason": "..."}
```

The rule, in order: an image, audio or video goes to vega; a `Router` with no fast model attached
sends everything to vega; a state longer than the fast model's context
goes to vega; non-English or non-Latin text goes to vega; a question with a head you fitted on
vega, or of one of those three workflows, goes to vega; everything else goes to the fast encoder. `model=` forces one, except that
`model="fast"` with an image, audio or video raises `ValueError`. The result carries
`routing` in the shape `laya.Router` already returns.

## Your own reader

```python
laya.VegaAgent.attach("Qwen/Qwen3.5-4B", texts, "my-reader/")   # no labels needed
agent = laya.Agent(vegaml="my-reader/")
```

## What stays the same, and what is not here

`predict`, `system_one`, `predict_batch`, `predict_long`, `fit_temperatures`,
`save_calibration`, `load_calibration` and the hooks all keep their names. `predict_batch` is a
loop: vegaml packs a state's questions into one pass, not many states. `fit_binning` raises,
because histogram binning is laya's own calibration and on vegaml the calibrated probabilities
come from `calibrate()`. Without the `vegaml` package installed, `laya.vega` is never imported
and `Agent(vegaml=True)` says what to install.
