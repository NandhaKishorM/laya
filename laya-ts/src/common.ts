import type { TokenizerLike } from "./tokenizer.js";
export type QType = "choice" | "score" | "noul";
export interface InternalQ {
  t: QType;
  ins: string;
  crit: unknown;
  labels?: { false: string; true: string };
  /** The caller's option indices in the order the head should see them: slot `s` shows option
  `optionOrder[s]`. Set by `toInternal` from a question's `option_order`. */
  optionOrder?: number[];
}
/** Python `json.dumps` for a finite number. JavaScript prints the same shortest round-trip
digits, but CPython's `repr` switches to exponent notation when the decimal exponent is below -4
OR at or above 16 -- JavaScript's `String(v)` switches below 1e-6 and at 1e21 -- and pads a single
digit exponent to two (`5e-05`, not `5e-5`, and `1e+16`, never `1e16`). An integer-valued number
prints as before, which matches a Python int below 1e21: JavaScript cannot tell Python's `49.0`
from `49`. The upper bound is not cosmetic: `1e16` is `10000000000000000` in JavaScript and
`1e+16` in Python, and that text is what the tokenizer sees. */
function pyNumber(v: number): string {
  const [mant, exp] = v.toExponential().split("e");
  const e = Number(exp);
  if (e >= -4 && e < 16) return String(v);
  return `${mant}e${e < 0 ? "-" : "+"}${String(Math.abs(e)).padStart(2, "0")}`;
}
/** Python `json.dumps(v, ensure_ascii=False)` replica: separators (", ", ": "),
unicode raw, unknown types fall back to undefined (caller applies str()). */
function pyJson(v: unknown): string | undefined {
  if (v === null) return "null";
  if (typeof v === "string" || typeof v === "boolean") return JSON.stringify(v);
  if (typeof v === "number") {
    if (Number.isNaN(v)) return "NaN";
    if (v === Infinity) return "Infinity";
    if (v === -Infinity) return "-Infinity";
    return pyNumber(v);
  }
  if (Array.isArray(v)) return `[${v.map((x) => pyJson(x) ?? "null").join(", ")}]`;
  if (typeof v === "object") {
    const proto = Object.getPrototypeOf(v);
    if (proto !== Object.prototype && proto !== null) return undefined;
    const parts: string[] = [];
    for (const [k, x] of Object.entries(v as Record<string, unknown>)) {
      const s = pyJson(x);
      if (s !== undefined) parts.push(`${JSON.stringify(k)}: ${s}`);
    }
    return `{${parts.join(", ")}}`;
  }
  return undefined;
}
// Python's round(x, 4) rounds the exact binary value of the double, breaking a tie to the even
// digit. Math.round instead rounds `x * 10000`, which differs in two ways: it breaks a tie away
// from zero, and the multiplication invents a tie where the double is not one. Both are reachable
// from a ratio of small counts. 1 diacritic in 32 characters is 0.03125 exactly, and Python
// reports 0.0312 where Math.round reported 0.0313. 1 in 4000 is 0.00025 only to the decimal
// reader -- the double is 0.0002500000000000000052, above the halfway point, so Python reports
// 0.0003 while `0.00025 * 10000` lands on 2.5 exactly and a tie rule would report 0.0002. So the
// digits are taken from the double's own decimal expansion, where "tie" means what it means to
// Python, and only a real tie consults the parity of the digit before it.
export function round4(x: number): number {
  // 20 fraction digits is not the whole expansion, and `toFixed` ROUNDS at the digit it stops on,
  // so a double whose deciding digits sit past position 20 arrives here already rounded into a
  // clean tie. 0.00005 is 0.000050000000000000002396..., above the halfway point, but
  // `toFixed(20)` renders it "0.00005000000000000000": the tail reads as empty, the tie test takes
  // the parity branch, and the answer is 0 where Python says 0.0001. The 0.00025 case in the
  // comment above only survives because its deciding digits land ON position 20 and `toFixed`
  // rounds them up into view. 100 is `toFixed`'s maximum and covers the full expansion of any
  // double this is asked about, so "tie" is decided by the number rather than by a prefix of it.
  const [whole, fraction = ""] = x.toFixed(100).split(".");
  const kept = Number(whole + fraction.slice(0, 4).padEnd(4, "0"));
  const rest = fraction.slice(4);
  const first = rest.charAt(0);
  const tail = rest.slice(1).replace(/0+$/, "");
  if (first > "5" || (first === "5" && (tail.length > 0 || kept % 2 === 1))) {
    return (kept + 1) / 10000;
  }
  return kept / 10000;
}


export function serializeState(state: unknown): string {
  if (typeof state === "string") return state;
  return pyJson(state) ?? String(state);
}
/** The text of a criterion: the string itself, else the JSON the model was shown.
 *
 * Exported because `agent.ts` needs it for a `score` answer's `legend`, which maps an index to the
 * text of that level. Putting the raw value in made the response's JSON types depend on the
 * caller's input -- a numeric scale came back as `{"0": 1}`, a boolean as `{"0": true}` and a null
 * as `{"0": null}`, which a Jev client refuses to parse (#302).
 */
export function renderCriterion(v: unknown): string {
  return typeof v === "string" ? v : pyJson(v) ?? String(v);
}
function pyStr(v: unknown): string {
  if (typeof v === "string") return v;
  if (typeof v === "boolean") return v ? "True" : "False";
  if (v === null || v === undefined) return "None";
  if (typeof v === "number") {
    if (Number.isNaN(v)) return "nan";
    if (v === Infinity) return "inf";
    if (v === -Infinity) return "-inf";
    return Number.isInteger(v) ? String(v) : pyNumber(v);
  }
  return String(v);
}
function choiceRawEntries(crit: unknown): [unknown, unknown][] {
  if (crit instanceof Map) {
    return Array.from(crit.entries());
  }
  if (Array.isArray(crit)) {
    const seen = new Set<string>();
    const out: [unknown, unknown][] = [];
    for (const c of crit) {
      const k = String(c);
      if (seen.has(k)) continue;
      seen.add(k);
      out.push([c, null]);
    }
    return out;
  }
  return Object.entries((crit ?? {}) as Record<string, unknown>);
}
export function choiceEntries(crit: unknown): [string, unknown][] {
  return choiceRawEntries(crit).map(([k, v]) => [String(k), v]);
}
export function renderOptions(q: InternalQ): string[] {
  if (q.t === "choice") {
    return choiceRawEntries(q.crit).map(([k, v]) => {
      const label = pyStr(k);
      return v === null || v === undefined || v === "" ? label : `${label}: ${renderCriterion(v)}`;
    });
  }
  if (q.t === "score") {
    return (q.crit as unknown[]).map((c, i) => `level ${i}: ${renderCriterion(c)}`);
  }
  const crit = (q.crit ?? {}) as Record<string, unknown>;
  const labels = q.labels ?? { false: "false", true: "true" };
  const f = crit["false"], t = crit["true"];
  return [
    labels.false + ": " + (f !== null && f !== undefined && f !== "" ? renderCriterion(f) : "no, the statement does not hold"),
    labels.true + ": " + (t !== null && t !== undefined && t !== "" ? renderCriterion(t) : "yes, the statement holds"),
  ];
}
export interface OptionStats {
  /** Options the question defines, not the markers that survived the sequence clamp. */
  total: number;
  /** How many of them still have a token span of their own. */
  distinct: number;
  /** The per-option cap the head budget forced, or null when none was applied. */
  tokens_per_option: number | null;
}
export interface QuestionPrefix {
  /** [CLS] head [SEP] options [SEP] — the state-independent part of the sequence. */
  ids: number[];
  /** Mask-marker positions (absolute; the prefix sits at the start of the final sequence). */
  markers: number[];
  nOptions: number;
  optionStats: OptionStats;
}
/** The question half of `buildSequence`: everything before the state tokens. Hoisted out so
 * callers asking several questions about the same state can encode the state text only once. */
// Per-tokenizer prefix cache (cap 1k, clear on overflow); repeat triage skips re-encode.
const prefixCache = new WeakMap<object, Map<string, QuestionPrefix>>();
export function buildQuestionPrefix(tok: TokenizerLike, q: InternalQ,
    maxLen = 512, headMaxLen = 192, optionOrder?: number[]): QuestionPrefix {
  let per = prefixCache.get(tok as object);
  if (!per) {
    per = new Map();
    prefixCache.set(tok as object, per);
  }
  // Key on what actually builds the prefix: raw criteria lie (JSON.stringify
  // drops undefined values and throws on BigInt), rendered options don't.
  const key = JSON.stringify([q.t, q.ins, renderOptions(q), maxLen, headMaxLen, optionOrder ?? null]);
  const hit = per.get(key);
  if (hit) return hit;
  const built = buildQuestionPrefixUncached(tok, q, maxLen, headMaxLen, optionOrder);
  if (per.size > 1000) per.clear();
  per.set(key, built);
  return built;
}
function buildQuestionPrefixUncached(tok: TokenizerLike, q: InternalQ,
    maxLen = 512, headMaxLen = 192, optionOrder?: number[]): QuestionPrefix {
  const maskTok = tok.maskToken;
  const opts = renderOptions(q);
  const order = optionOrder ?? opts.map((_, i) => i);
  const ins = String(q.ins).split(maskTok).join(" ");
  let headIds = tok.encode(`${q.t} question: ${ins}`);
  let optIds = order.map((i) =>
    [tok.maskId, ...tok.encode(" " + opts[i].split(maskTok).join(" ")).slice(0, 48)]);
  let budget = headMaxLen - optIds.reduce((a, o) => a + o.length, 0);
  let tokensPerOption: number | null = null;
  if (budget < 16) {
    const per = Math.max(4, Math.floor((headMaxLen - 16) / Math.max(1, optIds.length)));
    optIds = optIds.map((o) => o.slice(0, per));
    budget = headMaxLen - optIds.reduce((a, o) => a + o.length, 0);
    tokensPerOption = per;
  }
  headIds = headIds.slice(0, Math.max(8, budget));
  const ids = [tok.clsId, ...headIds, tok.sepId];
  const markers: number[] = [];
  for (const o of optIds) { markers.push(ids.length); ids.push(...o); }
  ids.push(tok.sepId);
  // Counted on the capped option ids, before assembly, exactly as Python's `build_head` does:
  // re-slicing the finished sequence cannot close the last option's span, so the last option
  // always looks distinguishable however it collided (#538).
  return {
    ids, markers, nOptions: opts.length,
    optionStats: {
      total: opts.length,
      distinct: new Set(optIds.map((o) => o.join(","))).size,
      tokens_per_option: tokensPerOption,
    },
  };
}
export interface SequenceStats {
  /** Encoded length of the full state, before the window clamp. */
  state_tokens: number;
  /** State tokens that actually reached the encoder after the final maxLen clamp. */
  state_tokens_used: number;
  /** State tokens dropped by the clamp: state_tokens - state_tokens_used. */
  state_tokens_dropped: number;
  /** True when the clamp dropped any state token. */
  truncated: boolean;
  /** What the head budget did to this question's options (Python `build_sequence`'s other stats). */
  options: OptionStats;
}

/** Append pre-encoded state tokens to a question prefix. Identical output to building the
 * whole sequence in one pass, but the state only needs encoding once per state, not once
 * per (state, question) pair.
 *
 * The state is clamped to whatever room the head leaves; `stats` reports that clamp so callers
 * never have to guess it from the character length of what they sent (issue #174, Python #181). */
export function sequenceWithState(prefix: QuestionPrefix, stateIds: number[], sepId: number,
    maxLen = 512, truncateLeft = false): { ids: number[]; markers: number[]; stats: SequenceStats } {
  const room = Math.max(0, maxLen - prefix.ids.length - 1);
  // not stateIds.slice(-room): with no room left, slice(-0) is the whole state rather than none of it
  const kept = truncateLeft ? stateIds.slice(Math.max(0, stateIds.length - room)) : stateIds.slice(0, room);
  const ids = [...prefix.ids, ...kept, sepId].slice(0, maxLen);
  // Count against the final clamp rather than `kept`: the clamp is what actually decided
  // which state tokens reached the encoder.
  const used = Math.max(0, Math.min(kept.length, maxLen - prefix.ids.length));
  return {
    ids,
    markers: prefix.markers.filter((m) => m < maxLen),
    stats: {
      state_tokens: stateIds.length,
      state_tokens_used: used,
      state_tokens_dropped: stateIds.length - used,
      truncated: used < stateIds.length,
      options: prefix.optionStats,
    },
  };
}
/** Define an own enumerable data property so keys like `"__proto__"` are kept rather than invoking the prototype setter. */
export function setOwn<T>(obj: Record<string, T>, key: string, value: T): void {
  Object.defineProperty(obj, key, { value, enumerable: true, writable: true, configurable: true });
}

/** The questions whose options no longer have a token span each, keyed by question id.
 *
 * `total` is what the question defines, not the number of markers that reached the sequence, so a
 * report cannot say "43 of 43" about a question whose 28 missing options never entered the input
 * at all. Mirrors Python `laya.common.collapsed_options`; empty when nothing collapsed, which is
 * the overwhelming majority of requests, so the agents add the key only when it says something. */
export function collapsedOptions(qids: string[],
    stats: (SequenceStats | undefined)[]): Record<string, OptionStats> {
  const out: Record<string, OptionStats> = {};
  qids.forEach((qid, i) => {
    const s = stats[i]?.options;
    if (s && s.distinct < s.total) setOwn(out, qid, { total: s.total, distinct: s.distinct,
      tokens_per_option: s.tokens_per_option });
  });
  return out;
}
export function buildSequence(tok: TokenizerLike, state: unknown, q: InternalQ,
    maxLen = 512, headMaxLen = 192, optionOrder?: number[], truncateLeft = false): { ids: number[]; markers: number[]; stats: SequenceStats } {
  const stAll = tok.encode(serializeState(state).split(tok.maskToken).join(" "));
  return sequenceWithState(buildQuestionPrefix(tok, q, maxLen, headMaxLen, optionOrder), stAll, tok.sepId, maxLen, truncateLeft);
}
/** Put a slot-ordered probability row back into the caller's option order.
 *
 * `buildQuestionPrefix` puts option `order[s]` in slot `s`, so a head row comes back indexed by
 * slot, while everything downstream indexes by option -- `keys[best]` for a choice, `i * p[i]` for a
 * score level, `p[1]` for noul-true. Without the inverse the probabilities stay attached to the
 * wrong options, which is silent. Mirrors `laya.common.unpermute_probs` (`laya/common.py:557`): a
 * missing order, or one whose length is not the row's, returns the row untouched, so the canonical
 * path is unaffected. */
export function unpermuteProbs(p: number[], order?: number[] | null): number[] {
  if (!order || order.length !== p.length) return p;
  const canonical = new Array<number>(p.length);
  for (let s = 0; s < order.length; s++) canonical[order[s]] = p[s];
  return canonical;
}
export function softmax(z: number[]): number[] {
  const m = Math.max(...z);
  const e = z.map((v) => Math.exp(v - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / s);
}
export function confidenceFromProbs(p: number[]): number {
  const k = p.length;
  if (k < 2) return 1.0;
  const ent = -p.reduce((a, v) => a + v * Math.log(Math.max(v, 1e-12)), 0);
  return Math.min(1, Math.max(0, 1 - ent / Math.log(k)));
}
export function answerConfidence(p: number[]): number {
  // Probability mass on the reported answer: max(p). This is the quantity temperature
  // scaling fits and the one every calibration figure is computed on, so it is stable
  // across option counts and comparable across question types -- unlike
  // confidenceFromProbs, whose entropy scale moves with k.
  if (p.length < 1) return 1.0;
  return Math.min(1, Math.max(0, Math.max(...p)));
}

/**
 * NumPy's pairwise summation (`pairwise_sum_DOUBLE` in `numpy/_core/src/umath/loops_utils.h.src`):
 * blocks of `< 8` elements sum left-to-right, blocks of `<= 128` elements use 8 unrolled
 * accumulators reduced in a balanced binary tree followed by any tail elements, and larger
 * blocks split recursively at `floor(n / 2)` rounded down to a multiple of 8.
 */
function pairwiseSum(values: readonly number[], start: number, n: number): number {
  if (n < 8) {
    let res = 0.0;
    for (let i = 0; i < n; i++) {
      res += values[start + i];
    }
    return res;
  }
  if (n <= 128) {
    let r0 = values[start];
    let r1 = values[start + 1];
    let r2 = values[start + 2];
    let r3 = values[start + 3];
    let r4 = values[start + 4];
    let r5 = values[start + 5];
    let r6 = values[start + 6];
    let r7 = values[start + 7];
    let i = 8;
    for (; i <= n - 8; i += 8) {
      r0 += values[start + i];
      r1 += values[start + i + 1];
      r2 += values[start + i + 2];
      r3 += values[start + i + 3];
      r4 += values[start + i + 4];
      r5 += values[start + i + 5];
      r6 += values[start + i + 6];
      r7 += values[start + i + 7];
    }
    let res = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7));
    for (; i < n; i++) {
      res += values[start + i];
    }
    return res;
  }
  const n2 = Math.floor(n / 2);
  const mid = n2 - (n2 % 8);
  return pairwiseSum(values, start, mid) + pairwiseSum(values, start + mid, n - mid);
}

/**
 * Expected Calibration Error across confidence bins (#1705).
 *
 * Bit-for-bit port of Python `laya.common.ece_score`:
 * - `bins` must be an integer >= 1 (booleans, non-integers, NaN, and values < 1 throw with
 *   Python's `bins must be an integer of at least 1, got <repr>` message).
 * - `conf` and `correct` must have equal length; a mismatch throws an `Error` (in Python,
 *   numpy raises a boolean-index length mismatch `IndexError` as soon as any bin is non-empty;
 *   checking up front rejects mismatched lengths consistently, including empty vs non-empty).
 * - Empty inputs return `NaN`.
 * - Bin edges match `np.linspace(0, 1, bins + 1)` (`step = 1 / bins`, `edges[k] = k * step`,
 *   with `edges[bins] = 1.0`). Bin 0 is `[lo, hi]`; subsequent bins are `(lo, hi]`.
 * - Bin means use NumPy's pairwise summation so results match bit for bit. `correct` entries
 *   may be booleans or numbers (booleans map to `1.0` / `0.0`).
 */
export function eceScore(
  conf: readonly number[],
  correct: readonly (number | boolean)[],
  bins: number = 15,
): number {
  if (typeof bins !== "number" || !Number.isInteger(bins) || bins < 1) {
    throw new Error(`bins must be an integer of at least 1, got ${pyRepr(bins)}`);
  }
  const n = conf.length;
  if (n !== correct.length) {
    throw new Error(`conf and correct must have the same length, got ${n} and ${correct.length}`);
  }
  if (n === 0) {
    return NaN;
  }
  const step = 1.0 / bins;
  const edges = new Array<number>(bins + 1);
  for (let k = 0; k < bins; k++) {
    edges[k] = k * step;
  }
  edges[bins] = 1.0;

  let e = 0.0;
  const selConf: number[] = [];
  const selCorr: number[] = [];
  for (let i = 0; i < bins; i++) {
    const lo = edges[i];
    const hi = edges[i + 1];
    selConf.length = 0;
    selCorr.length = 0;
    for (let j = 0; j < n; j++) {
      const c = conf[j];
      if ((i === 0 ? c >= lo : c > lo) && c <= hi) {
        selConf.push(c);
        const y = correct[j];
        selCorr.push(typeof y === "boolean" ? (y ? 1.0 : 0.0) : y);
      }
    }
    const m = selConf.length;
    if (m > 0) {
      const frac = m / n;
      const confMean = pairwiseSum(selConf, 0, m) / m;
      const corrMean = pairwiseSum(selCorr, 0, m) / m;
      e += frac * Math.abs(confMean - corrMean);
    }
  }
  return e;
}

/**
 * Python's builtin `sum()` over floats as CPython 3.12 computes it (`builtin_sum_impl` in
 * `Python/bltinmodule.c`): Neumaier compensated summation, not a plain left-to-right add.
 */
function pythonSum(values: readonly number[]): number {
  let f = 0.0;
  let c = 0.0;
  for (let i = 0; i < values.length; i++) {
    const x = values[i];
    const t = f + x;
    c += Math.abs(f) >= Math.abs(x) ? (f - t) + x : (x - t) + f;
    f = t;
  }
  return c !== 0.0 && Number.isFinite(c) ? f + c : f;
}

/**
 * The `confidence` Jev would report for this answer's `probabilities`, or null (#302).
 *
 * Port of Python `laya.confidence.jev_confidence` (and .NET `ConfidenceGate.Jev`):
 *
 * - `choice`: `(max(p) - 1/n) / (1 - 1/n)`
 * - `score`: `max(0, 1 - sum(p_i * |i - mode|) / D)`, `D` the same sum for a uniform distribution
 *
 * Both are 1.0 for a single option, and a zero total is read as uniform. A `noul` answer has no
 * Jev confidence, and a malformed answer -- non-dict or empty probabilities, a probability that
 * does not read as a number as Python `float()` would, a boolean, a non-finite or negative value,
 * or a non-integer score key -- returns null rather than a guess.
 */
export function jevConfidence(answer: object | null | undefined): number | null {
  if (!isPlainDict(answer)) return null;
  const kind = answer.type;
  const probabilities = answer.probabilities;
  if ((kind !== "choice" && kind !== "score") || !isPlainDict(probabilities)) return null;
  const entries = Object.entries(probabilities);
  if (entries.length === 0) return null;

  let rawValues: unknown[];
  if (kind === "score") {
    const keyed: Array<{ order: number; value: unknown }> = [];
    for (const [key, value] of entries) {
      const parsed = intFromText(key);
      if (parsed === null) return null;
      keyed.push({ order: parsed, value });
    }
    keyed.sort((a, b) => (a.order < b.order ? -1 : a.order > b.order ? 1 : 0));
    rawValues = keyed.map((entry) => entry.value);
  } else {
    rawValues = entries.map(([, value]) => value);
  }

  let p = new Array<number>(rawValues.length);
  for (let i = 0; i < rawValues.length; i++) {
    const raw = rawValues[i];
    if (typeof raw === "boolean") return null;
    let num: number | null;
    if (typeof raw === "number") num = raw;
    else if (typeof raw === "bigint") num = Number(raw);
    else if (typeof raw === "string") num = floatFromText(raw);
    else return null;
    if (num === null || !Number.isFinite(num) || num < 0.0) return null;
    p[i] = num;
  }

  const n = p.length;
  if (n === 1) return 1.0;

  let total = pythonSum(p);
  if (!Number.isFinite(total)) {
    // Individually finite weights can still overflow when added. A common scale cancels
    // in the normalization, and scaling by the maximum keeps every addend at most 1.
    const scale = maxOf(p, 0);
    p = p.map((v) => v / scale);
    total = pythonSum(p);
  }
  p = total !== 0.0 ? p.map((v) => v / total) : Array<number>(n).fill(1.0 / n);

  if (kind === "choice") {
    return (maxOf(p, 0) - 1.0 / n) / (1.0 - 1.0 / n);
  }

  let mode = 0;
  for (let i = 1; i < n; i++) {
    if (p[i] > p[mode]) mode = i;
  }
  const spreadTerms = new Array<number>(n);
  const center = (n - 1) / 2;
  const uniformTerms = new Array<number>(n);
  for (let i = 0; i < n; i++) {
    spreadTerms[i] = p[i] * Math.abs(i - mode);
    uniformTerms[i] = Math.abs(i - center);
  }
  const spread = pythonSum(spreadTerms);
  const uniformSpread = pythonSum(uniformTerms) / n;
  return Math.max(0.0, 1.0 - spread / uniformSpread);
}

/**
 * The value as CPython's `repr` renders it, for a refusal that has to name what was passed.
 *
 * Exported because `hooks.ts` needs it for the `hooks_timeout` refusals, whose messages are
 * compared against `laya/hooks.py::validate_timeout` character for character, and so a refusal
 * raised here can name a container the way the reference names one.
 */
export function pyRepr(v: unknown): string {
  if (typeof v === "boolean") return v ? "True" : "False";
  if (v === null || v === undefined) return "None";
  if (typeof v === "number") {
    if (Number.isNaN(v)) return "nan";
    if (v === Infinity) return "inf";
    if (v === -Infinity) return "-inf";
    return Number.isInteger(v) ? String(v) : pyNumber(v);
  }
  if (typeof v === "string") return pyStrRepr(v);
  if (Array.isArray(v)) return `[${v.map(pyRepr).join(", ")}]`;
  if (typeof v === "object") {
    const entries = Object.entries(v as Record<string, unknown>).map(
      ([k, val]) => `${pyRepr(k)}: ${pyRepr(val)}`
    );
    return `{${entries.join(", ")}}`;
  }
  return String(v);
}

/** The option layouts a checkpoint config may name (`laya/common.py::OPTION_LAYOUTS`). */
export const OPTION_LAYOUTS = ["sequential", "parallel"] as const;

/**
 * Refuse a checkpoint config whose `option_layout` this runtime cannot run, as Python's ONNX
 * agent does at load (`laya/onnx_agent.py`, through `common.py::uses_parallel_layout`).
 *
 * A misspelled value (or a non-string) is a broken config; `"parallel"` is a layout the exported
 * graph lacks, since it takes the five sequential-layout inputs only and would run the checkpoint
 * without the masks it was trained with. An absent key means the sequential layout.
 */
export function refuseUnsupportedOptionLayout(cfg: unknown): void {
  if (cfg === null || typeof cfg !== "object" || !Object.prototype.hasOwnProperty.call(cfg, "option_layout")) return;
  const layout = (cfg as Record<string, unknown>).option_layout;
  if (!(OPTION_LAYOUTS as readonly unknown[]).includes(layout)) {
    throw new Error(`option_layout must be one of ${OPTION_LAYOUTS.join(", ")}, got ${pyRepr(layout)}`);
  }
  if (layout === "parallel") {
    throw new Error(
      `option_layout=${pyRepr(layout)} is not supported by the ONNX runtime; load this checkpoint with laya.Agent`,
    );
  }
}

/**
 * CPython's `str.isprintable()` is False for general categories Cc, Cf, Cs, Co, Cn, Zl, Zp, and
 * Zs (except ASCII space U+0020); `repr(str)` escapes every such code point as `\xhh`, `\uhhhh`,
 * or `\Uhhhhhhhh`.
 */
const PY_NONPRINTABLE = /[\p{Cc}\p{Cf}\p{Cs}\p{Co}\p{Cn}\p{Zl}\p{Zp}\p{Zs}]/u;

/**
 * CPython's `repr` of a str: `'quoted'`, unless the text holds a `'` and no `"`, where it flips to
 * double quotes to avoid escaping. `JSON.stringify` always double-quotes, so a container rendered
 * through it -- `['a']`, `{'a': 1}` -- shows the wrong quotes for its strings, and a refusal
 * naming the value stops being comparable to the oracle's. See `laya-java/fixtures/
 * confidence_gate.json`, which records the reference's `got '0.5'` for a string value.
 */
function pyStrRepr(s: string): string {
  const quote = s.includes("'") && !s.includes('"') ? '"' : "'";
  let out = "";
  for (const ch of s) {
    if (ch === quote || ch === "\\") out += `\\${ch}`;
    else if (ch === "\n") out += "\\n";
    else if (ch === "\r") out += "\\r";
    else if (ch === "\t") out += "\\t";
    else if (ch !== " " && PY_NONPRINTABLE.test(ch)) {
      const cp = ch.codePointAt(0)!;
      if (cp < 0x100) out += `\\x${cp.toString(16).padStart(2, "0")}`;
      else if (cp < 0x10000) out += `\\u${cp.toString(16).padStart(4, "0")}`;
      else out += `\\U${cp.toString(16).padStart(8, "0")}`;
    } else out += ch;
  }
  return `${quote}${out}${quote}`;
}

/** The option types and option-count sizes `optionBucket`/`tempBucket` can produce. The bucket
 *  type and the runtime `BUCKET_KEY` check below are both derived from these, so what the type
 *  accepts cannot drift from the keys the runtime produces. */
const BUCKET_TYPES = ["choice", "score", "noul"] as const;
const BUCKET_SIZES = ["2", "3-5", "6-10", "11+"] as const;

/** The option-count bucket for a question with `k` options. */
function optionCountBucketSize(k: number): (typeof BUCKET_SIZES)[number] {
  return k <= 2 ? BUCKET_SIZES[0] : k <= 5 ? BUCKET_SIZES[1] : k <= 10 ? BUCKET_SIZES[2] : BUCKET_SIZES[3];
}

/** One bucket key the runtime can produce, e.g. "choice:2" or "score:11+". */
export type MinConfidenceBucket = `${(typeof BUCKET_TYPES)[number]}:${(typeof BUCKET_SIZES)[number]}`;
/** A `MinConfidenceMap` key: a bucket the runtime can produce, or "default" for the rest. */
export type MinConfidenceKey = MinConfidenceBucket | "default";

export type MinConfidenceMap = { [K in MinConfidenceKey]?: number };
export type MinConfidence = number | MinConfidenceMap;

const BUCKET_KEY = new RegExp(
  `^(${BUCKET_TYPES.join("|")}):(${BUCKET_SIZES.map((size) => size.replace("+", "\\+")).join("|")})$`,
);

/**
 * Validate a per-bucket abstention-threshold map (#394).
 *
 * Keys are option-count bucket strings like "choice:2", "choice:3-5", "score:6-10", "noul:2",
 * plus an optional "default". Values are numbers in [0.0, 1.0].
 */
export function checkMinConfidenceMap(m: unknown): MinConfidenceMap {
  if (!m || typeof m !== "object" || Array.isArray(m) || Object.keys(m).length === 0) {
    throw new Error(`a min_confidence map must be a non-empty dict of bucket -> float, got ${pyRepr(m)}`);
  }
  const out: Record<string, number> = {};
  for (const [key, val] of Object.entries(m as Record<string, unknown>)) {
    if (key !== "default" && !BUCKET_KEY.test(key)) {
      throw new Error(`min_confidence map keys must be a bucket like 'choice:3-5' or 'default', got ${pyRepr(key)}`);
    }
    if (typeof val === "boolean" || typeof val !== "number" || !Number.isFinite(val) || val < 0.0 || val > 1.0) {
      throw new Error(`min_confidence must be a float in [0.0, 1.0], got ${pyRepr(val)}`);
    }
    out[key] = val;
  }
  return out;
}

/**
 * Validate opt-in abstention threshold `min_confidence` (#361, #394).
 *
 * Either a real number in [0.0, 1.0] or a per-bucket mapping. Booleans are rejected.
 */
export function checkMinConfidence(v: unknown): MinConfidence {
  if (v && typeof v === "object" && !Array.isArray(v)) {
    return checkMinConfidenceMap(v);
  }
  if (typeof v === "boolean" || typeof v !== "number" || !Number.isFinite(v) || v < 0.0 || v > 1.0) {
    throw new Error(`min_confidence must be a float in [0.0, 1.0], got ${pyRepr(v)}`);
  }
  return v;
}

const DECIMAL_DIGIT = /\p{Nd}/u;

/**
 * The digit value of a Unicode decimal digit.
 *
 * Unicode decimal digits come in ordered sets of ten. Several sets can touch, as the five
 * mathematical styles do, so count from the start of the whole run and take the last digit.
 */
function decimalValue(ch: string): number {
  const code = ch.codePointAt(0)!;
  if (code >= 0x30 && code <= 0x39) return code - 0x30;
  let start = code;
  while (start > 0 && DECIMAL_DIGIT.test(String.fromCodePoint(start - 1))) start--;
  return (code - start) % 10;
}

/**
 * CPython's `int()` applied to a string, or null where `int()` raises.
 *
 * Only decimal digits and single underscores between them are read: `' 2 '` is 2, `'1_0'` is 10
 * and `'٢'` is 2, because `int()` reads any Unicode decimal digit. `'2.5'`, `'1e3'` and `'0x10'`
 * are null: `int()` parses base 10 integers only, so a text that `Number()` would happily read is
 * a refusal here.
 */
function intFromText(text: string): number | null {
  const body = text.trim();
  const negative = body.startsWith("-");
  const digits = negative || body.startsWith("+") ? body.slice(1) : body;
  const chars = [...digits];
  if (chars.length === 0) return null;
  let value = 0;
  for (let i = 0; i < chars.length; i++) {
    const ch = chars[i];
    if (ch === "_") {
      if (i === 0 || i === chars.length - 1 || chars[i - 1] === "_") return null;
      continue;
    }
    if (!DECIMAL_DIGIT.test(ch)) return null;
    value = value * 10 + decimalValue(ch);
  }
  return negative ? -value : value;
}

/**
 * What Python's `str.isspace()` matches (takes U+0085 and leaves out the BOM, unlike JS `\s`).
 */
const PY_SPACE = "[\\t\\n\\v\\f\\r\\x1c-\\x20\\x85\\xa0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000]";
const PY_TRIM = new RegExp(`^${PY_SPACE}+|${PY_SPACE}+$`, "gu");

/** Python's `str.strip()` with no argument: trims what `str.isspace()` matches, never a BOM. */
export function pyStrip(text: string): string {
  return text.replace(PY_TRIM, "");
}
const PY_DIGITS = "(?:\\p{Nd}+(?:_\\p{Nd}+)*)";
const PY_FLOAT_STRING = new RegExp(
  `^[+-]?(?:${PY_DIGITS}(?:\\.${PY_DIGITS}?)?|\\.${PY_DIGITS})(?:[eE][+-]?${PY_DIGITS})?$`,
  "u",
);

/**
 * Python's `float()` read of a string, or null for a string `float()` rejects.
 *
 * `Number()` diverges in both directions: it reads `"0b11"` / `"0x10"` / `"0o10"` and BOM-padded
 * strings where `float()` raises, and gives NaN for `"inf"`, `"1_5"`, `"٢"` and U+0085 padding
 * where `float()` parses a number.
 */
export function floatFromText(text: string): number | null {
  const body = text.replace(PY_TRIM, "");
  if (/^[+-]?nan$/i.test(body)) return NaN;
  if (/^[+-]?(?:inf|infinity)$/i.test(body)) return body.startsWith("-") ? -Infinity : Infinity;
  if (!PY_FLOAT_STRING.test(body)) return null;
  let ascii = "";
  for (const ch of body) {
    if (ch === "_") continue;
    ascii += DECIMAL_DIGIT.test(ch) ? String(decimalValue(ch)) : ch;
  }
  return Number(ascii);
}

/** Every refusal `checkMaxLoaded` makes names the value the way CPython's `repr` would. */
function refuseMaxLoaded(v: unknown): never {
  throw new Error(`max_loaded must be a count of checkpoints to keep resident, got ${pyRepr(v)}`);
}

/**
 * Validate a Router residency cap the way `int()` does, so a cap the runtime cannot read is
 * refused instead of silently turned off.
 *
 * `laya/router.py`'s `Router.__init__` is `max(1, int(max_loaded))`, and `int()` either yields an
 * integer or raises -- the reference can never hold a cap it cannot compare against. `Number()`
 * instead gives NaN for `'abc'`, `{}` or NaN, and `Math.max(1, NaN)` is NaN, so `Router._evict`'s
 * `while (this._order.length > this.maxLoaded)` never fires and every checkpoint loaded stays
 * resident for the life of the process: the one failure `maxLoaded` exists to prevent.
 * `tests/router.test.ts` replays the oracle's table, measured by constructing
 * `laya.router.Router` with each value:
 *
 *   refuses `'abc'` `'2.5'` `'1e3'` `'0x10'` `''` `'  '` NaN Infinity -Infinity `{}` `[]` `[3]`
 *   reads   `'2'` and `' 2 '` as 2, `'1_0'` as 10, `'٢'` as 2, `2.7` as 2, and `-3`/`0`/`True` as 1
 *
 * A boolean is read rather than refused, unlike `hooks_timeout`: `int()` has no bool guard, so
 * `max_loaded=True` is a cap of one in the reference. `null` and `undefined` never reach here --
 * the constructor applies its `?? 2` default first, the port's convention for an unset option.
 */
export function checkMaxLoaded(v: unknown): number {
  let count: number;
  if (typeof v === "number") {
    if (!Number.isFinite(v)) refuseMaxLoaded(v);
    count = Math.trunc(v);
  } else if (typeof v === "bigint") {
    count = Math.trunc(Number(v));
  } else if (typeof v === "boolean") {
    count = v ? 1 : 0;
  } else if (typeof v === "string") {
    const read = intFromText(v);
    if (read === null) refuseMaxLoaded(v);
    count = read;
  } else {
    refuseMaxLoaded(v);
  }
  return Math.max(1, count);
}

export function optionBucket(answer: Record<string, unknown>): string | null {
  const qt = answer.type;
  if (qt !== "choice" && qt !== "score" && qt !== "noul") return null;
  const probs = answer.probabilities;
  let k: number;
  if (probs && typeof probs === "object" && !Array.isArray(probs) && Object.keys(probs).length > 0) {
    k = Object.keys(probs).length;
  } else if (qt === "noul") {
    k = 2;
  } else {
    return null;
  }
  const size = optionCountBucketSize(k);
  return `${qt}:${size}`;
}

export function resolveMinConfidence(
  answer: Record<string, unknown>,
  thresholds: MinConfidenceMap,
  defaultVal: number = 0.0,
): number {
  const key = optionBucket(answer);
  if (key !== null) {
    const threshold = (thresholds as Record<string, number | undefined>)[key];
    if (threshold !== undefined) return threshold;
  }
  return thresholds.default ?? defaultVal;
}

/**
 * The number the abstention gate compares against the threshold, or null if there is none.
 *
 * Mirrors Python `laya.confidence._gate_confidence` exactly, including the two places it is
 * easy to get wrong:
 *
 * - the fallback is taken whenever `answer_confidence` is not a usable number, not only when
 *   it is absent or null. An `answer_confidence` of `NaN` beside a usable `confidence` is
 *   gated on the `confidence`, because "unusable" and "missing" are the same case here;
 * - a number outside [0, 1] is still a number. It is compared, not discarded: a negative
 *   `answer_confidence` is below every threshold and so is flagged, and one above 1 clears
 *   every threshold. Treating out-of-range as "nothing to gate on" would silently clear a
 *   marker Python sets.
 *
 * null means no usable number, never an unusable one, which is what lets the caller tell
 * "nothing to gate on" from "a gate ran".
 */
/** Python's `isinstance(x, dict)` for a JSON-shaped value: an object that is not an array. */
const isPlainDict = (x: unknown): x is Record<string, unknown> =>
  typeof x === "object" && x !== null && !Array.isArray(x);

function gateConfidence(answer: Record<string, unknown>): number | null {
  const primary = answer.answer_confidence;
  if (typeof primary === "number" && Number.isFinite(primary)) return primary;
  const fallback = answer.confidence;
  if (typeof fallback === "number" && Number.isFinite(fallback)) return fallback;
  return null;
}

/**
 * Opt-in abstention marker (#361, #394): flag answers whose confidence falls below `min_confidence`.
 *
 * Reads `answer_confidence` (the calibrated max(p) confidence, invariant to label count k),
 * falling back to `confidence` whenever `answer_confidence` is not a usable number -- see
 * `gateConfidence`, which mirrors Python's `_gate_confidence`.
 * The raw answer and confidence stay intact; `low_confidence: true` is added when the answer
 * falls below the threshold, and removed if a previously-flagged answer now clears it (e.g.
 * when a result dict is reused or re-evaluated with a different threshold).
 *
 * Supports both a scalar number in [0.0, 1.0] and a per-bucket mapping of thresholds.
 *
 * Exactly 0.0 runs this same loop rather than short-circuiting out of it. Nothing falls below
 * it, so it marks no answer -- and the pass is what clears a marker an earlier, stricter threshold
 * left on a reused payload (#910).
 */
export function flagLowConfidence(
  results: object | readonly object[],
  minConfidence: MinConfidence,
): void {
  const isMap = typeof minConfidence === "object" && minConfidence !== null;
  const list = Array.isArray(results) ? results : [results];
  for (const res of list) {
    const answers = res && typeof res === "object" ? (res as Record<string, unknown>).answers : null;
    if (!isPlainDict(answers)) continue;
    for (const a of Object.values(answers)) {
      if (!isPlainDict(a)) continue;
      const ansObj = a as Record<string, unknown>;
      const conf = gateConfidence(ansObj);
      if (conf === null) {
        delete ansObj.low_confidence;
        continue;
      }
      const thr = isMap ? resolveMinConfidence(ansObj, minConfidence) : minConfidence;
      if (conf < thr) {
        ansObj.low_confidence = true;
      } else {
        delete ansObj.low_confidence;
      }
    }
  }
}

/**
 * The states `applyConfidenceGate` reports, and the only ones (Python `laya.confidence.GATE_STATES`).
 * There is no "no gate configured" member: an ungated call writes nothing, so the presence of
 * `abstention` is what tells a caller a gate ran.
 */
export const GATE_STATES = ["passed", "abstained", "unevaluated"] as const;
export type GateState = (typeof GATE_STATES)[number];

/**
 * Report the confidence gate's state on every answer a gate was applied to (Python
 * `laya.confidence.apply_confidence_gate`).
 *
 * With `minConfidence` set, every answer gets `abstention` -- `"abstained"` when it is flagged,
 * `"unevaluated"` when it carries no usable confidence, `"passed"` otherwise -- and
 * `abstention_threshold`, the threshold its own bucket was gated at. With it null or undefined
 * this writes nothing, so an ungated call returns exactly the payload it did before. The flag
 * itself stays `flagLowConfidence`'s, so the boolean and the state cannot drift apart.
 */
export function applyConfidenceGate(
  results: object | readonly object[],
  minConfidence?: MinConfidence | null,
): void {
  if (minConfidence === null || minConfidence === undefined) return;
  flagLowConfidence(results, minConfidence);
  const isMap = typeof minConfidence === "object";
  const list = Array.isArray(results) ? results : [results];
  for (const res of list) {
    const answers = res && typeof res === "object" ? (res as Record<string, unknown>).answers : null;
    if (!isPlainDict(answers)) continue;
    for (const a of Object.values(answers)) {
      if (!isPlainDict(a)) continue;
      const ansObj = a as Record<string, unknown>;
      ansObj.abstention = ansObj.low_confidence ? "abstained"
        : gateConfidence(ansObj) === null ? "unevaluated" : "passed";
      ansObj.abstention_threshold = isMap ? resolveMinConfidence(ansObj, minConfidence) : minConfidence;
    }
  }
}
export const TEMP_MIN = 0.5, TEMP_MAX = 5.0;
/**
 * A usable temperature: `t` confined to [`TEMP_MIN`, `TEMP_MAX`], falling back to the neutral 1.0
 * when it is not a number. Parity with py `common.clamp_temperature`, which asks that question with
 * `float()`.
 *
 * `Number()` asks it more loosely, so a value that is not a number at all reaches the clamp as one.
 * Measured as `clamp_temperature(t)` / `clampTemperature(t)` over the values a checkpoint config can
 * hold:
 *
 *     t        py     ts (before)
 *     " "      1.0    0.5     Number(" ") is 0, float(" ") raises
 *     []       1.0    0.5     Number([]) is 0
 *     [2]      1.0    2.0     Number([2]) is 2
 *     ["2"]    1.0    2.0     Number(["2"]) is 2
 *
 * The nested lists are the worse half: 2.0 is inside the range, so the loader's own diagnostic
 * compared it, found it equal, and said nothing about the value the reference refuses outright.
 * Whichever number landed then scales the logits every published confidence comes from. Take an
 * answer the neutral 1.0 puts at 0.60: the port's old 0.5 reads it as 0.69 among two options and
 * 0.92 among six, and its old 2.0 reads the same answer as 0.55 and 0.35. So one malformed field
 * made a coin flip look certain or a real preference look like noise, depending on which way
 * `Number()` happened to coerce it. Only a number, or a string that holds one, reaches the clamp.
 */
export function clampTemperature(t: unknown): number {
  let f: number | null;
  if (typeof t === "number" || typeof t === "bigint") f = Number(t);
  else if (typeof t === "string") f = floatFromText(t);
  else return 1.0;
  if (f === null || !Number.isFinite(f)) return 1.0;
  return Math.min(TEMP_MAX, Math.max(TEMP_MIN, f));
}
export function tempBucket(qtype: number, k: number): string {
  return `${BUCKET_TYPES[qtype]}:${optionCountBucketSize(k)}`;
}

/** Match Python's warn_unreachable_temperature_buckets without rejecting older artifacts. */
export function warnUnreachableTemperatureBuckets(table: Record<string, unknown>, where: string): void {
  if (!isPlainDict(table)) return;
  const unknown = Object.keys(table).filter((key) => !BUCKET_KEY.test(key));
  if (!unknown.length) return;
  // Python sorts strings by code point, not UTF-16 code unit.
  unknown.sort((a, b) => {
    for (let i = 0; i < a.length && i < b.length; i++) {
      const diff = a.codePointAt(i)! - b.codePointAt(i)!;
      if (diff) return diff;
    }
    return a.length - b.length;
  });
  console.warn(
    `laya: ${where} has temperature_by_options key(s) no question can ask for: ${unknown.map(pyRepr).join(", ")}; ` +
      "these entries never apply. A bucket is '<choice|score|noul>:<2|3-5|6-10|11+>' (see common.temp_bucket).",
  );
}

export interface BinningEntry {
  bins: number;
  values: number[];
}

export type BinningMap = Record<string, BinningEntry>;

/**
 * Validate a histogram-binning recalibration map.
 *
 * Keys are option-count bucket strings like "choice:2", "choice:3-5", "score:6-10", "noul:2".
 * Values are objects with an integer `bins >= 1` and a `values` array of length `bins`
 * where each number is in [0.0, 1.0].
 */
export function checkBinningMap(m: unknown): BinningMap {
  if (!m || typeof m !== "object" || Array.isArray(m)) {
    throw new Error(`binning_map must be an object of bucket -> {bins, values}, got ${pyRepr(m)}`);
  }
  const out: BinningMap = {};
  for (const [name, entry] of Object.entries(m as Record<string, unknown>)) {
    if (!BUCKET_KEY.test(name)) {
      throw new Error(`binning_map key ${pyRepr(name)} is not a bucket like "choice:2" or "score:3-5"`);
    }
    if (!entry || typeof entry !== "object" || Array.isArray(entry)) {
      throw new Error(`binning_map[${pyRepr(name)}] must be an object with "bins" and "values", got ${pyRepr(entry)}`);
    }
    const rec = entry as Record<string, unknown>;
    const nBins = rec.bins;
    const values = rec.values;
    if (typeof nBins === "boolean" || typeof nBins !== "number" || !Number.isInteger(nBins) || nBins < 1) {
      throw new Error(`binning_map[${pyRepr(name)}] must have an integer "bins" >= 1, got ${pyRepr(nBins)}`);
    }
    if (!Array.isArray(values) || values.length !== nBins) {
      throw new Error(`binning_map[${pyRepr(name)}] must have "values" of length "bins" (${nBins})`);
    }
    const parsedValues: number[] = [];
    for (const v of values) {
      if (typeof v === "boolean" || typeof v !== "number" || !Number.isFinite(v) || v < 0.0 || v > 1.0) {
        throw new Error(`binning_map[${pyRepr(name)}] values must be numbers in [0, 1], got ${pyRepr(v)}`);
      }
      parsedValues.push(v);
    }
    out[name] = { bins: nBins, values: parsedValues };
  }
  return out;
}

/** Python `laya.calibrate.CALIBRATION_VERSION`: files from this version record their checkpoint. */
export const CALIBRATION_VERSION = 2;

/** The checkpoint a calibration belongs to: Python's `(model_id_or_path, subfolder, config)`. */
export interface CalibrationIdentity {
  modelIdOrPath: unknown;
  subfolder: unknown;
  config: unknown;
}

/** Python's `==` over values `JSON.parse` returns: `1 == True`, and dict key order is ignored. */
function pyJsonEquals(a: unknown, b: unknown): boolean {
  if (a === null || a === undefined || b === null || b === undefined) return (a ?? null) === (b ?? null);
  if (typeof a === "boolean" || typeof a === "number") {
    return (typeof b === "boolean" || typeof b === "number") && Number(a) === Number(b);
  }
  if (typeof a !== "object" || typeof b !== "object") return a === b;
  if (Array.isArray(a) || Array.isArray(b)) {
    return Array.isArray(a) && Array.isArray(b) && a.length === b.length && a.every((v, i) => pyJsonEquals(v, b[i]));
  }
  const left = a as Record<string, unknown>;
  const right = b as Record<string, unknown>;
  const keys = Object.keys(left);
  return keys.length === Object.keys(right).length &&
    keys.every((k) => Object.hasOwn(right, k) && pyJsonEquals(left[k], right[k]));
}

/** Python `calibrate._warn_if_identity_mismatch`: the file still loads. */
export function warnCalibrationIdentityMismatch(recorded: CalibrationIdentity, current: CalibrationIdentity): void {
  const sameConfig = pyJsonEquals(recorded.config, current.config);
  if (sameConfig && pyJsonEquals(recorded.modelIdOrPath, current.modelIdOrPath) &&
      pyJsonEquals(recorded.subfolder, current.subfolder)) {
    return;
  }
  console.warn(
    `calibration was fitted for model_id_or_path=${pyRepr(recorded.modelIdOrPath)} ` +
      `subfolder=${pyRepr(recorded.subfolder)} but this agent is model_id_or_path=${pyRepr(current.modelIdOrPath)} ` +
      `subfolder=${pyRepr(current.subfolder)}.${sameConfig ? "" : " Checkpoint config identity differs."} ` +
      "Loading the temperatures anyway.",
  );
}

/** A calibration file `laya.Agent.save_calibration` writes, read by `readCalibrationPayload`. */
export interface CalibrationPayload {
  /** `int(payload.get("version", 1))`, an absent or null version being 1. */
  version: number;
  /** The checkpoint the map was fitted for; only compared from `CALIBRATION_VERSION` on. */
  recorded: CalibrationIdentity;
  temperature: unknown[];
  temperatureByOptions: Record<string, unknown>;
  binningMap: BinningMap | null;
}

/**
 * What Python's `int()` reads from a str: an optional sign, decimal digits of any script with
 * single underscores between, padded with `PY_SPACE`.
 */
const PY_INT_STRING = new RegExp(`^${PY_SPACE}*[+-]?\\p{Nd}+(?:_\\p{Nd}+)*${PY_SPACE}*$`, "u");

/** Python's `isinstance(x, dict)` for a value `JSON.parse` returns. */
const isJsonObject = (x: unknown): x is Record<string, unknown> =>
  typeof x === "object" && x !== null && !Array.isArray(x);

/** Python's `type(x).__name__` for a value `JSON.parse` returns. */
function pyTypeName(v: unknown): string {
  if (v === null || v === undefined) return "NoneType";
  if (typeof v === "boolean") return "bool";
  if (typeof v === "number") return Number.isInteger(v) ? "int" : "float";
  if (typeof v === "string") return "str";
  return Array.isArray(v) ? "list" : "dict";
}

/**
 * Validate a parsed calibration file the way `laya.calibrate.apply_calibration_payload` does,
 * refusing a bad shape with the same message. The values are returned raw: temperatures are
 * clamped by whoever installs them, while a binning value is refused here, since nothing could
 * stand in for it. A payload with no `binning_map` reads as null, which clears an installed map.
 */
export function readCalibrationPayload(payload: unknown): CalibrationPayload {
  if (!isJsonObject(payload)) {
    throw new Error(`calibration JSON must be an object, got ${pyTypeName(payload)}`);
  }
  const version = payload.version;
  const versionError = () => new Error(`calibration JSON version must be an integer, got ${pyRepr(version)}`);
  if (version !== undefined && version !== null) {
    if (typeof version === "number") {
      if (!Number.isInteger(version)) throw versionError();
    } else if (typeof version !== "string" || !PY_INT_STRING.test(version)) {
      throw versionError();
    }
  }
  const temps = payload.temperature;
  if (!Array.isArray(temps) || temps.length !== 3) {
    throw new Error("calibration JSON must contain temperature: [3 floats]");
  }
  const byOptions = payload.temperature_by_options ?? {};
  if (!isJsonObject(byOptions)) {
    throw new Error(
      `calibration JSON temperature_by_options must be an object of bucket -> float, got ${pyTypeName(byOptions)}`,
    );
  }
  const binning = payload.binning_map ?? null;
  if (binning !== null) {
    if (!isJsonObject(binning)) {
      throw new Error(
        `calibration JSON binning_map must be an object of bucket -> {bins, values}, got ${pyTypeName(binning)}`,
      );
    }
    for (const [name, entry] of Object.entries(binning)) {
      const at = `calibration JSON binning_map[${pyRepr(name)}]`;
      if (!isJsonObject(entry)) {
        throw new Error(`${at} must be an object with "bins" and "values", got ${pyTypeName(entry)}`);
      }
      const nBins = entry.bins;
      const values = entry.values;
      if (typeof nBins !== "number" || !Number.isInteger(nBins) || nBins < 1) {
        throw new Error(`${at} must have an integer "bins" >= 1, got ${pyRepr(nBins)}`);
      }
      if (!Array.isArray(values) || values.length !== nBins) {
        throw new Error(`${at} must have "values" of length "bins" (${nBins})`);
      }
      if (values.some((v) => typeof v !== "number")) {
        throw new Error(`${at} values must be numbers, got ${pyRepr(values)}`);
      }
      for (const v of values as number[]) {
        if (!Number.isFinite(v)) throw new Error(`${at} values must be finite, got ${pyRepr(values)}`);
        if (v < 0 || v > 1) throw new Error(`${at} values must be in [0, 1], got ${pyRepr(values)}`);
      }
    }
  }
  return {
    version: typeof version === "string" ? floatFromText(version)! : ((version as number | null | undefined) ?? 1),
    recorded: { modelIdOrPath: payload.model_id_or_path, subfolder: payload.subfolder, config: payload.config },
    temperature: [...temps],
    temperatureByOptions: { ...byOptions },
    binningMap: binning as BinningMap | null,
  };
}

/**
 * Whether `raw` is not the number `clampTemperature` turned into `applied` (Python
 * `common.temperature_rejected`): a bool, or anything that does not read as a number, always is.
 */
export function temperatureRejected(raw: unknown, applied: number): boolean {
  if (typeof raw === "number" || typeof raw === "bigint") return Number(raw) !== applied;
  if (typeof raw === "string") {
    const f = floatFromText(raw);
    return f === null || f !== applied;
  }
  return true;
}

/**
 * Recalibrate one `answer_confidence` for its option-count `bucket` (tempBucket).
 *
 * Returns the confidence unchanged when the map has no entry for the bucket, so a bucket the map
 * was not fit for passes through rather than being forced to a wrong value.
 */
export function applyBinningMap(
  confidence: number,
  bucket: string,
  binningMap?: BinningMap | null,
): number {
  const entry = binningMap?.[bucket];
  if (!entry) {
    return confidence;
  }
  const bins = entry.bins;
  const scaled = confidence * bins;
  if (Number.isNaN(scaled)) throw new Error("cannot convert float NaN to integer");
  if (!Number.isFinite(scaled)) throw new Error("cannot convert float infinity to integer");
  const b = Math.min(bins - 1, Math.max(0, Math.trunc(scaled)));
  return entry.values[b];
}
/** Max of a length list without spread (Math.max(...arr) throws RangeError past ~100k args). */
export function maxOf(values: ArrayLike<number>, fallback = 0): number {
  let m = fallback;
  for (let i = 0; i < values.length; i++) if (values[i] > m) m = values[i];
  return m;
}
export interface CollateItem {
  ids: number[];
  markers: number[];
  qtype: number;
  label?: number;
  target?: number[];
  [k: string]: unknown;
}
export interface CollatedBatch {
  inputIds: number[][];
  attentionMask: number[][];
  markerPos: number[][];
  markerMask: boolean[][];
  qtype: number[];
  label: number[];
  meta: Record<string, unknown>[];
  target?: number[][];
}
/** TS parity of py `collate_items(batch, pad_id)`: batch = list of groups. */
export function collateItems(batch: CollateItem[][], padId: number): CollatedBatch | null {
  const items = (batch ?? []).flat();
  if (items.length === 0) return null;
  let L = 0;
  let K = 0;
  for (const it of items) {
    if (it.ids.length > L) L = it.ids.length;
    if (it.markers.length > K) K = it.markers.length;
  }
  const hasTarget = items.some((it) => "target" in it);
  const inputIds = items.map((it) => [...it.ids, ...Array(L - it.ids.length).fill(padId)]);
  const attentionMask = items.map((it) => [...Array(it.ids.length).fill(1), ...Array(L - it.ids.length).fill(0)]);
  const markerPos = items.map((it) => [...it.markers, ...Array(K - it.markers.length).fill(0)]);
  const markerMask = items.map((it) => [...it.markers.map(() => true), ...Array(K - it.markers.length).fill(false)]);
  const qtype = items.map((it) => it.qtype);
  const label = items.map((it) => (typeof it.label === "number" ? it.label : -1));
  const meta = items.map((it) => {
    const { ids: _ids, markers: _markers, target: _target, ...m } = it;
    return m;
  });
  const out: CollatedBatch = { inputIds, attentionMask, markerPos, markerMask, qtype, label, meta };
  if (hasTarget) {
    out.target = items.map((it, i) => {
      const t = Array.isArray(it.target) ? (it.target as number[]) : [];
      const k = it.markers.length;
      if (t.length > k) {
        // Same guard as py collate_items: the limit is this item's own marker count, not the
        // batch-wide K — a wider sibling row must not legitimise extra entries (#311).
        throw new Error(
          `collateItems: item ${i} has ${t.length} target entries but only ${k} marker positions; ` +
            "a target needs one entry per option",
        );
      }
      return [...t, ...Array(K - t.length).fill(0)];
    });
  }
  return out;
}

/**
 * Validate the per-call `batchSize` cap, as `laya/common.py::check_batch_size` does. `null` and
 * `undefined` mean no cap (Python's `None`); `0` and a negative integer are not refused, they mean
 * the same. A boolean, a string, a fractional number or a non-finite one is refused by name, since
 * the count is spent as a chunk size. Returns the count (or `null`).
 */
export function checkBatchSize(batchSize: unknown): number | null {
  if (batchSize === null || batchSize === undefined) return null;
  if (typeof batchSize === "bigint") return Number(batchSize);
  if (typeof batchSize !== "number" || !Number.isInteger(batchSize)) {
    throw new Error(`batch_size must be an integer count of states, got ${pyRepr(batchSize)}`);
  }
  return batchSize;
}

/**
 * `json.loads` as Python reads it: the same documents, plus the bare `NaN`, `Infinity` and
 * `-Infinity` tokens that `JSON.parse` refuses. Throws on anything else that is not JSON.
 *
 * Only a token outside every string is rewritten, and it becomes a one-key marker object whose
 * key occurs nowhere in the input, so no string value or key can be mistaken for one. A token
 * where JSON wants a key turns into an object there, which `JSON.parse` refuses, as Python does.
 */
export function pyJsonLoads(text: string): unknown {
  const STRING_OR_TOKEN = /"(?:[^"\\]|\\.)*"|-?Infinity|NaN/g;
  // The marker key must not occur in any key or string the input decodes to, escaped or not.
  const decoded: string[] = [];
  for (const m of text.match(STRING_OR_TOKEN) ?? []) {
    if (!m.startsWith('"')) continue;
    try {
      decoded.push(JSON.parse(m) as string);
    } catch {
      // An invalid literal makes the whole document invalid; the final parse refuses it.
    }
  }
  let marker = "__laya_py_json";
  while (text.includes(marker) || decoded.some((d) => d.includes(marker))) marker += "_";
  const swapped = text.replace(STRING_OR_TOKEN, (m) => (m.startsWith('"') ? m : `{"${marker}":"${m}"}`));
  const walk = (v: unknown): unknown => {
    if (Array.isArray(v)) return v.map(walk);
    if (v !== null && typeof v === "object") {
      const keys = Object.keys(v as object);
      if (keys.length === 1 && keys[0] === marker) {
        const tok = (v as Record<string, unknown>)[marker];
        return tok === "NaN" ? NaN : tok === "Infinity" ? Infinity : -Infinity;
      }
      // defineProperty, not assignment: `out["__proto__"] = x` would set the prototype and drop
      // the key, where `JSON.parse` and Python keep it as an ordinary key.
      const out: Record<string, unknown> = {};
      for (const k of keys) {
        Object.defineProperty(out, k, {
          value: walk((v as Record<string, unknown>)[k]), enumerable: true, writable: true, configurable: true,
        });
      }
      return out;
    }
    return v;
  };
  return walk(JSON.parse(swapped));
}
