import { analyse, validateExplain, type AnalyseOptions, type AnalyseResult } from "./lang.js";
import { checkQuestion, type PredictOptions, type QuestionDef, type SystemOneResult } from "./agent.js";
import { skippedLongResult, validateLongOptions, validateLongResult, type LongPredictOptions, type LongResult } from "./predict-long.js";
import { applyConfidenceGate, checkMaxLoaded, checkMinConfidence, pyJsonLoads, pyRepr, pyStrip, setOwn } from "./common.js";
import { decide, decideBatch, type DecideOptions, type DecideBatchOptions, type DecisionResult } from "./structured.js";
import {
  HookRegistry,
  PredictContext,
  aggregateUsage,
  composeHooks,
  dispatch,
  markDefaultsRan,
  dispatchAsync,
  normaliseHooks,
  validateHooksTimeout,
  type Hook,
  type HookArg,
  type PredictHookArg,
} from "./hooks.js";

export const BUNDLE_REPO = "convaiinnovations/laya";

export interface ModelSpec {
  repo: string;
  subfolder: string | null;
}

export const DEFAULT_MODELS: Record<string, ModelSpec> = {
  english: { repo: BUNDLE_REPO, subfolder: null },
  multilingual: { repo: BUNDLE_REPO, subfolder: "multilingual" },
  "typed-decisions": { repo: BUNDLE_REPO, subfolder: "typed-decisions" },
};

export const STANDALONE_MODELS: Record<string, string> = {
  english: "convaiinnovations/laya",
  multilingual: "convaiinnovations/laya-multilingual",
  "typed-decisions": "convaiinnovations/laya-typed-decisions",
};

// The three built-ins, or any name registered with `Router.register` / `new Router({ models })`.
export type ModelName = "english" | "multilingual" | "typed-decisions" | (string & {});

const ALIASES: Record<string, ModelName> = {
  en: "english",
  laya: "english",
  default: "english",
  multi: "multilingual",
  ml: "multilingual",
  "laya-multilingual": "multilingual",
  typed: "typed-decisions",
  typed_decisions: "typed-decisions",
  "laya-typed-decisions": "typed-decisions",
  decisions: "typed-decisions",
};

export function normaliseName(name: string): ModelName {
  const raw = String(name).trim().toLowerCase();
  const key = ALIASES[raw] ?? raw;
  if (!(key in DEFAULT_MODELS)) {
    throw new Error(
      `unknown model ${pyRepr(name)}; choose one of ${pyRepr(
        Object.keys(DEFAULT_MODELS).sort(),
      )} (or an alias: ${pyRepr(Object.keys(ALIASES).sort())})`,
    );
  }
  return key as ModelName;
}

const hasOwn = (obj: object, key: string): boolean => Object.prototype.hasOwnProperty.call(obj, key);

// Python's `str.strip()` whitespace (not `String.prototype.trim`, which also strips U+FEFF and
// misses U+001C-U+001F and U+0085).
const PY_WHITESPACE = "\\t-\\r\\x1c-\\x20\\x85\\xa0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000";
const PY_STRIP = new RegExp(`^[${PY_WHITESPACE}]+|[${PY_WHITESPACE}]+$`, "g");

/**
 * Trim, lowercase and resolve an alias, without asking whether the result names a checkpoint
 * (Python `canonical_name`). `Router.resolve` applies it and then checks the Router's own registry.
 */
export function canonicalName(name: unknown): string {
  const key = (name === null || name === undefined ? "None" : String(name)).replace(PY_STRIP, "").toLowerCase();
  return hasOwn(ALIASES, key) ? ALIASES[key] : key;
}

// What a caller may name a checkpoint of their own, once `canonicalName` has trimmed and lowercased
// it: letters, digits, `.`, `_` and `-`, starting with a letter or digit. No `/`, because a Hub id
// or a path is a source, not a name.
const NAME_RE = /^[a-z0-9][a-z0-9._-]*$/;

// An adjacent transposition counts as one edit, so `enlgish` is one away from `english`.
function editDistance(left: string, right: string): number {
  if (left === right) return 0;
  const a = Array.from(left);
  const b = Array.from(right);
  const n = a.length;
  const m = b.length;
  let prev2: number[] | null = null;
  let prev: number[] = Array.from({ length: m + 1 }, (_, j) => j);
  for (let i = 1; i <= n; i++) {
    const cur = [i];
    const lc = a[i - 1];
    for (let j = 1; j <= m; j++) {
      const rc = b[j - 1];
      let best = Math.min(cur[j - 1] + 1, prev[j] + 1, prev[j - 1] + (lc === rc ? 0 : 1));
      if (prev2 !== null && j > 1 && lc === b[j - 2] && a[i - 2] === rc) best = Math.min(best, prev2[j - 2] + 1);
      cur.push(best);
    }
    prev2 = prev;
    prev = cur;
  }
  return prev[m];
}

/** Built-in name within one edit of `key` (names only, not aliases), or null. */
function nearBuiltin(key: string): string | null {
  const length = Array.from(key).length;
  for (const name of Object.keys(DEFAULT_MODELS)) {
    if (Math.abs(length - name.length) > 1) continue;
    if (editDistance(key, name) === 1) return name;
  }
  return null;
}

function pyTypeName(v: unknown): string {
  if (v === null || v === undefined) return "NoneType";
  if (typeof v === "boolean") return "bool";
  if (typeof v === "number") return Number.isInteger(v) ? "int" : "float";
  if (typeof v === "bigint") return "int";
  if (typeof v === "string") return "str";
  if (Array.isArray(v)) return "list";
  if (typeof v === "object") return "dict";
  return typeof v;
}

const TYPED_DECISION_WORKFLOWS: Record<string, Set<string>> = {
  agent_trace_observability: new Set(["action", "needs_review", "outcome", "risk", "urgency"]),
  customer_service: new Set(["action", "category", "churn_risk", "needs_human", "urgency"]),
  invoice_processing: new Set(["discrepancy_severity", "disposition", "duplicate", "matches_order", "urgency"]),
  security_incidents: new Set(["credential_compromise", "disposition", "severity", "true_positive", "urgency"]),
};

export function matchTypedDecisionsWorkflow(
  questions: Record<string, unknown> | null | undefined,
): string | null {
  const ids = new Set(Object.keys(questions ?? {}));
  for (const [wf, sig] of Object.entries(TYPED_DECISION_WORKFLOWS)) {
    if (sig.size === ids.size && [...sig].every((id) => ids.has(id))) return wf;
  }
  return null;
}

const ENGLISH_SUBTAGS = new Set(["en", "eng", "english"]);

// Valid `$LANG` values that name no language, so they answer nothing about the state: `C`,
// `POSIX` and `C.UTF-8` (the official Python image's default), plus the ISO 639-2 special codes
// `und` (undetermined), `zxx` (no linguistic content) and `mul` (multiple). They abstain like a
// blank code instead of forcing the multilingual checkpoint on English text (Python parity).
const LANGUAGE_AGNOSTIC_CODES = new Set(["c", "posix", "und", "zxx", "mul"]);

export function englishFromCode(value: unknown): boolean | null {
  if (value === null || value === undefined) return null;
  let code = String(value).trim().toLowerCase();
  if (!code) return null;
  code = code.split(".", 1)[0]; // en_US.UTF-8 -> en_US
  const primary = code.replace(/_/g, "-").split("-", 1)[0]; // en_US -> en
  if (!primary || LANGUAGE_AGNOSTIC_CODES.has(primary)) return null;
  return ENGLISH_SUBTAGS.has(primary);
}

/** Parity alias for the Python `_english_from_code` name. */
export const _englishFromCode = englishFromCode;

export interface RouteDecision {
  model: ModelName;
  /** The checkpoint's source, or null for a name attached without one. */
  repo: string | null;
  reason: string;
  detection: AnalyseResult | null;
  workflow: string | null;
}

export type RoutedResult = SystemOneResult & { routing: RouteDecision };
export type RoutedLongResult = LongResult & { routing: RouteDecision };
export type RoutedLongPredictOptions = RouteOptions & LongPredictOptions;

function validLongRouting(routing: RouteDecision | undefined): boolean {
  if (!routing || typeof routing !== "object" || Array.isArray(routing) ||
      typeof routing.model !== "string" || (routing.repo !== null && typeof routing.repo !== "string") ||
      typeof routing.reason !== "string" ||
      (routing.workflow !== null && typeof routing.workflow !== "string")) return false;
  const d = routing.detection;
  return d === null || (typeof d === "object" && !Array.isArray(d) &&
    typeof d.script === "string" && (d.language === null || typeof d.language === "string") &&
    typeof d.isEnglish === "boolean" && typeof d.languageUndecided === "boolean" &&
    Number.isFinite(d.diacriticRate) && Number.isFinite(d.nonLatinFraction) &&
    (d.mixedSegment === null || typeof d.mixedSegment === "string") &&
    d.scriptProfile !== null && typeof d.scriptProfile === "object" && !Array.isArray(d.scriptProfile) &&
    Object.values(d.scriptProfile).every((value) => typeof value === "number" && Number.isFinite(value)));
}

export type LangGuess = string | null | undefined | ((state: unknown) => unknown);

export type AgentLoader = (name: ModelName, spec: ModelSpec) => unknown | Promise<unknown>;

export interface RouterOptions {
  models?: Record<string, string | ModelSpec | [string, string | null]>;
  device?: string | null;
  token?: string | null;
  maxLoaded?: number;
  max_loaded?: number;
  /** Fallback for unidentified text. Defaults to "multilingual", matching Python 0.4.0. */
  default?: string;
  autoTaskDetection?: boolean;
  auto_task_detection?: boolean;
  standaloneRepos?: boolean;
  standalone_repos?: boolean;
  preload?: boolean | string[];
  langGuess?: LangGuess;
  lang_guess?: LangGuess;
  loader?: AgentLoader;
  /** Optional hub revision (commit SHA/branch/tag) applied to every checkpoint load. */
  revision?: string | null;
  /** Per-model revision overrides, keyed by model name or alias. */
  revisions?: Record<string, string | null>;
  /** Per-model artifact SHA-256 digest maps, keyed by model name or alias. */
  sha256Digests?: Record<string, Record<string, string> | null> | null;
  /** Python-parity snake_case alias for `sha256Digests`. */
  sha256_digests?: Record<string, Record<string, string> | null> | null;
  hooks?: HookArg;
  onPredictStart?: PredictHookArg;
  onPredictEnd?: PredictHookArg;
  hooksRaise?: boolean;
  /**
   * Per-hook time limit in seconds, applied to every hook this Router waits for; null or absent
   * means no limit. Python's `Router(hooks_timeout=...)`, the same bound `Agent` applies.
   */
  hooksTimeout?: number | null;
  /** Python-parity snake_case alias for `hooksTimeout`. */
  hooks_timeout?: number | null;
}

export interface RouteOptions {
  model?: string | null;
  task?: string | null;
  lang?: string | null;
  langGuess?: LangGuess;
  lang_guess?: LangGuess;
  hooks?: HookArg;
  hooksRaise?: boolean;
  /**
   * Per-call limit in seconds for this call's hooks (null/absent = the Router's `hooksTimeout`), as
   * Python's `hooks_timeout=`; validated the same way, so a bad value is refused even with no hook
   * installed. It only bounds a hook that can be waited on: `Router.predictBatch` and `predict` race
   * their async start, end and error hooks against it. `route` and `routeBatch` are synchronous, so
   * they validate the value but cannot interrupt a synchronous `onRoute` hook.
   */
  hooksTimeout?: number | null;
  /** Python-parity snake_case alias for `hooksTimeout`. */
  hooks_timeout?: number | null;
}

/**
 * Per-call options for `Router.predictBatch` / `predictMany`; `Router.routeBatch` takes the
 * same bag less the threshold, as `RouteBatchOptions`.
 * `hooks`, `onPredictStart` and `onPredictEnd` are composed the same way as on `predict`:
 * `setDefaultHooks` defaults, then installed hooks, then this call's hooks.
 * `null`, `undefined` and `[]` add nothing.
 * `hooksRaise` overrides the Router's policy for this call, including `onRoute`.
 * The start and end callables apply to each request's predict lifecycle, not to routing.
 * `minConfidence` (Python's `min_confidence`, #361/#394) is the opt-in abstention threshold
 * `predict` takes: either a number in [0.0, 1.0] or a per-bucket map. Every request's answers
 * below it come back marked `low_confidence: true`, and each request's `onPredictEnd` hooks see
 * the mark. `null` or absent writes nothing, exactly as on `predict`.
 */
export interface PredictBatchOptions {
  hooks?: HookArg;
  onPredictStart?: PredictHookArg;
  onPredictEnd?: PredictHookArg;
  hooksRaise?: boolean;
  /**
   * Per-call limit in seconds for this call's hooks (null/absent = the Router's `hooksTimeout`), as
   * Python's `hooks_timeout=`; validated the same way, so a bad value is refused even with no hook
   * installed. It only bounds a hook that can be waited on: `Router.predictBatch` and `predict` race
   * their async start, end and error hooks against it. `route` and `routeBatch` are synchronous, so
   * they validate the value but cannot interrupt a synchronous `onRoute` hook.
   */
  hooksTimeout?: number | null;
  /** Python-parity snake_case alias for `hooksTimeout`. */
  hooks_timeout?: number | null;
  minConfidence?: PredictOptions["minConfidence"];
  /** Python parity alias for minConfidence. */
  min_confidence?: PredictOptions["min_confidence"];
  /**
   * Forwarded to every `Agent.predictBatch` call, so each question group pads to a shorter maximum
   * (see `PredictOptions.sortByLength`). Results keep input order. Dropped for an Agent-like object
   * that only implements `systemOne`.
   */
  sortByLength?: boolean;
  /**
   * Receives `sort_by_length: { groups, reordered, smallest, largest }` once the batch has run:
   * how many question groups reached an agent, how many of those could reorder, and the smallest
   * and largest group size (`null` until a group ran). Untouched when `sortByLength` is false or
   * the batch is empty or fails.
   */
  diagnostics?: Record<string, unknown> | null;
}

/**
 * What `Router.routeBatch` takes: `PredictBatchOptions` without the abstention threshold.
 * Routing runs no inference, so there is nothing there for a threshold to gate, and Python's
 * `route_batch` takes no `min_confidence` either. The type says so, rather than letting
 * `router.routeBatch(requests, { minConfidence: 0.8 })` read like a request for gating that
 * silently asked for none.
 */
export type RouteBatchOptions = Omit<PredictBatchOptions, "minConfidence" | "min_confidence"> & AnalyseOptions;

/** One item of a Router.predictBatch/routeBatch batch: state, questions, route and budget overrides. */
export interface BatchRequest {
  state: unknown;
  questions: Record<string, QuestionDef>;
  model?: string | null;
  task?: string | null;
  lang?: string | null;
  langGuess?: LangGuess;
  lang_guess?: LangGuess;
  /** Per-request token budgets; null = agent config. Start hooks may override them. */
  maxLen?: number | null;
  headMaxLen?: number | null;
}

function questionSchema(questions: Record<string, unknown>): string {
  // Python groups on json.dumps(sort_keys=False, default=str): insertion order is significant
  // at every nesting level because options are positional in the rendered sequence, so two
  // equal schemas with different key orders must not share a forward pass. JSON.stringify
  // preserves insertion order for string keys; the replacer stands in for default=str on
  // the few value types JSON cannot represent.
  return JSON.stringify(questions, (_key, value) =>
    typeof value === "function" || typeof value === "symbol" || typeof value === "bigint"
      ? String(value)
      : value,
  );
}

// Index the grouping dimensions separately: no separators to escape in a language or schema,
// and an omitted budget stays distinct from zero. Keep the old === comparison for NaN.
function groupIndex<K, T, V>(index: Map<K, Map<T, V>>, key: K): Map<T, V> {
  if (Number.isNaN(key)) return new Map();
  let child = index.get(key);
  if (!child) {
    child = new Map();
    index.set(key, child);
  }
  return child;
}

/** Turn `LAYA_SHA256_DIGESTS` into per-checkpoint digest maps when it names models. */
export function digestsFromEnv(
  models: Record<string, unknown>,
  resolve: (name: string) => string = normaliseName,
): Record<string, Record<string, string> | null> {
  if (typeof process === "undefined" || !process.env) return {};
  const raw = pyStrip(process.env["LAYA_SHA256_DIGESTS"] ?? "");
  if (!raw) return {};
  let data: unknown;
  try {
    data = pyJsonLoads(raw);
  } catch {
    return {};
  }
  if (typeof data !== "object" || data === null || Array.isArray(data)) return {};
  const entries = Object.entries(data);
  if (entries.length === 0) return {};
  const values = entries.map(([, v]) => v);
  if (values.every((v) => typeof v === "string")) {
    return {}; // flat: providers already applies it
  }
  if (!values.every((v) => typeof v === "object" && v !== null && !Array.isArray(v))) {
    throw new Error(
      `LAYA_SHA256_DIGESTS must be either {artifact: digest} for every checkpoint or {model: {artifact: digest}} per checkpoint; ${pyRepr(Object.keys(data).sort())} mixes the two or holds a value that is neither`,
    );
  }
  const perModel: Record<string, Record<string, string> | null> = {};
  for (const [k, v] of entries) {
    setOwn(perModel, resolve(k), v as Record<string, string>);
  }
  for (const name of Object.keys(models)) {
    const norm = resolve(name);
    if (!hasOwn(perModel, norm)) {
      setOwn(perModel, norm, {});
    }
  }
  return perModel;
}

export const _digestsFromEnv = digestsFromEnv;
export const _digests_from_env = digestsFromEnv;

// Unset and blank are the same answer, as `_revision_pin` reads them in laya/router.py: neither is
// a commit anything can be pinned to.
function revisionPin(value: string | null | undefined): string | null {
  return value != null && String(value).trim() ? value : null;
}

function toSpec(spec: string | ModelSpec | [string, string | null]): ModelSpec {
  if (typeof spec === "string") return { repo: spec, subfolder: null };
  if (Array.isArray(spec)) {
    const [repo, sub] = [...spec, null].slice(0, 2) as [string, string | null];
    return { repo, subfolder: sub ?? null };
  }
  return { repo: spec.repo, subfolder: spec.subfolder ?? null };
}

function repoStr(spec: ModelSpec | null | undefined): string | null {
  if (spec === null || spec === undefined) return null;
  return spec.subfolder ? `${spec.repo}/${spec.subfolder}` : spec.repo;
}

// A tuple's repr, as Python prints a `(repo, subfolder)` pair in a refusal.
function pyTupleRepr(parts: unknown[]): string {
  return `(${parts.map((part) => pyRepr(part)).join(", ")}${parts.length === 1 ? "," : ""})`;
}

// `os.path.expanduser` for the home of the current user: `~` and `~/...` (`~user` is left alone).
function expandUser(path: string): string {
  if (typeof process === "undefined") return path;
  if (path !== "~" && !path.startsWith("~/") && !path.startsWith("~\\")) return path;
  const home = process.env?.["HOME"] ?? process.env?.["USERPROFILE"];
  return home ? home + path.slice(1) : path;
}

export class Router extends HookRegistry {
  hooksRaise: boolean;
  hooksTimeout: number | null;
  models: Record<string, ModelSpec | null>;
  /** Free text per registered checkpoint, reported by `registered`. */
  descriptions: Record<string, string> = {};
  device: string | null;
  token: string | null | undefined;
  revision: string | null;
  revisions: Record<string, string | null>;
  sha256Digests: Record<string, Record<string, string> | null>;
  get sha256_digests(): Record<string, Record<string, string> | null> {
    return this.sha256Digests;
  }
  maxLoaded: number;
  default: string;
  autoTaskDetection: boolean;
  langGuess: LangGuess;
  loader: AgentLoader | null;
  _agents: Map<string, unknown> = new Map();
  _order: string[] = []; // least-recently-used first
  // Only the promise still registered under a name can publish a new resident.
  private readonly _loading = new Map<string, Promise<unknown>>();
  // The shape each source was registered in (a string, a pair, none), which `register` compares to
  // tell a changed registration from a repeated one: Python's `"x" != ("x", None)`.
  private readonly _sigs: Record<string, string> = {};

  constructor(opts: RouterOptions = {}) {
    super();
    // Hooks are opt-in; an unset hook list is a no-op. Router-level onPredictStart /
    // onPredictEnd hooks wrap the whole route+infer call and see ctx.decision; see hooks.ts.
    this.hooks = normaliseHooks(opts.hooks, opts.onPredictStart, opts.onPredictEnd);
    this.hooksRaise = opts.hooksRaise ?? true;
    // `None if hooks_timeout is None else validate_timeout(hooks_timeout)` (laya/router.py): read
    // the limit on the constructor line, so a caller who sets a deadline knows now that it is one.
    this.hooksTimeout = validateHooksTimeout(opts.hooksTimeout ?? opts.hooks_timeout ?? null);
    // The registry: built-in names first, then whatever the caller adds. A key that is a built-in
    // name re-points that checkpoint; any other key registers a checkpoint of the caller's own.
    this.models = {};
    if (opts.standaloneRepos ?? opts.standalone_repos) {
      for (const [k, v] of Object.entries(STANDALONE_MODELS)) {
        this.models[k] = toSpec(v);
        this._sigs[k] = JSON.stringify(v);
      }
    } else {
      for (const [k, v] of Object.entries(DEFAULT_MODELS)) {
        this.models[k] = { ...v };
        this._sigs[k] = JSON.stringify([v.repo, v.subfolder]);
      }
    }
    if (opts.models) {
      for (const [k, v] of Object.entries(opts.models)) {
        this._add(k, v);
      }
    }
    this.device = opts.device ?? null;
    this.token = opts.token ?? (typeof process !== "undefined" ? process.env?.["HF_TOKEN"] : undefined);
    // Optional hub revision applied to every checkpoint load. Per-model overrides support
    // standalone repositories whose reviewed commits differ.
    this.revision = opts.revision ?? null;
    this.revisions = {};
    for (const [name, value] of Object.entries(opts.revisions ?? {})) {
      setOwn(this.revisions, this.resolve(name), value);
    }
    // Per checkpoint SHA-256 map: seeded from a model-named LAYA_SHA256_DIGESTS, then
    // overridden checkpoint by checkpoint by the argument. Keyed and normalised exactly like
    // revisions, so a misspelled model name fails here rather than leaving that checkpoint
    // unverified.
    this.sha256Digests = digestsFromEnv(this.models, (name) => this.resolve(name));
    const rawDigests = opts.sha256Digests ?? opts.sha256_digests;
    if (rawDigests) {
      for (const [name, val] of Object.entries(rawDigests)) {
        setOwn(this.sha256Digests, this.resolve(name), val);
      }
    }
    // `max(1, int(max_loaded))`, read the way `int()` reads: a cap `Number()` turns into NaN would
    // leave `_evict`'s `length > maxLoaded` forever false, so check it instead of disabling it.
    this.maxLoaded = checkMaxLoaded(opts.maxLoaded ?? opts.max_loaded ?? 2);
    this.default = this.resolve(opts.default ?? "multilingual");
    this.autoTaskDetection = Boolean(opts.autoTaskDetection ?? opts.auto_task_detection ?? false);
    this.langGuess = opts.langGuess ?? opts.lang_guess ?? null;
    this.loader = opts.loader ?? null;
    if (opts.preload === true) {
      void this.preload();
    } else if (Array.isArray(opts.preload)) {
      void this.preload(opts.preload);
    }
  }

  /**
   * `self.hooks_timeout if hooks_timeout is None else validate_timeout(hooks_timeout)`: a per-call
   * value replaces the Router's and is validated even when no hook is installed.
   */
  private _callTimeout(opts: { hooksTimeout?: number | null; hooks_timeout?: number | null }): number | null {
    return validateHooksTimeout(opts.hooksTimeout ?? opts.hooks_timeout ?? this.hooksTimeout);
  }

  /** `hooksTimeout` in the milliseconds `dispatchAsync` races against; null starts no timer. */
  private get hooksTimeoutMs(): number | null {
    return this.hooksTimeout === null ? null : this.hooksTimeout * 1000;
  }

  /**
   * Canonical key of a checkpoint this Router knows: built-in, aliased, or registered. The
   * instance counterpart of `normaliseName`; everything on the Router that takes a checkpoint name
   * goes through here (Python `Router.resolve`).
   */
  resolve(name: unknown): string {
    const key = canonicalName(name);
    if (hasOwn(this.models, key)) return key;
    throw new Error(
      `unknown model ${pyRepr(name)}; choose one of ${pyRepr(Object.keys(this.models).sort())} ` +
        `(or an alias: ${pyRepr(Object.keys(ALIASES).sort())})`,
    );
  }

  /**
   * Add a checkpoint under `name`, to be served beside the built-in ones; returns its canonical name.
   *
   * `source` is what `Agent.load` accepts: a Hub repo id, a local directory holding the exported
   * checkpoint, or a `[repo, subfolder]` pair (or `{ repo, subfolder }`). Nothing is downloaded or
   * built here; the checkpoint loads on first use like the built-ins, is evicted and unloaded like
   * them, and counts toward `maxLoaded`. `description` is free text reported by `registered`.
   *
   * A name within one edit of a built-in is still registered, with a warning. A nested
   * `LAYA_SHA256_DIGESTS` entry for this name is picked up here. Registering an existing name with a
   * changed source replaces it and unloads the resident Agent, so the next load builds from the new
   * source. A refused registration leaves the Router as it was. The registry changes before this
   * returns its promise and a refusal throws synchronously; the promise settles once an unloaded
   * Agent's `onEvict` hooks have run.
   */
  register(name: string, source: unknown, description?: string | null): Promise<string> {
    let key = canonicalName(name);
    const snap = (table: Record<string, unknown>) => (hasOwn(table, key) ? { v: table[key] } : null);
    const before = {
      model: snap(this.models),
      digest: snap(this.sha256Digests),
      description: snap(this.descriptions),
      sig: snap(this._sigs),
    };
    try {
      key = this._add(name, source);
      if (!hasOwn(this.sha256Digests, key)) {
        // A nested LAYA_SHA256_DIGESTS names no file of this checkpoint: the `{}` placeholder the
        // constructor gives every model keeps `verifyDigests` off the nested map.
        const fromEnv = digestsFromEnv({ [key]: true }, canonicalName);
        if (hasOwn(fromEnv, key)) setOwn(this.sha256Digests, key, fromEnv[key]);
      }
      if (description !== null && description !== undefined) setOwn(this.descriptions, key, String(description));
    } catch (err) { // a refused register() leaves the router as it was
      const tables: Array<[Record<string, unknown>, { v: unknown } | null]> = [
        [this.models, before.model],
        [this.sha256Digests, before.digest],
        [this.descriptions, before.description],
        [this._sigs, before.sig],
      ];
      for (const [table, old] of tables) {
        if (old === null) delete table[key];
        else setOwn(table, key, old.v);
      }
      throw err;
    }
    if (before.sig === null || before.sig.v === this._sigs[key]) return Promise.resolve(key);
    const { pending, freed } = this._retire(key);
    return this._afterRetire(pending, freed).then(() => key);
  }

  /**
   * Remove a registered checkpoint: its source, description, revision and digest entries, and its
   * resident Agent (`onEvict` fires for it). A built-in name, the Router's default and a name the
   * Router does not know are refused, synchronously. A build still in flight finishes for the
   * request that holds it, but is not cached; a request that names the checkpoint afterwards gets
   * the usual unknown-model error.
   */
  unregister(name: string): Promise<void> {
    const key = this.resolve(name);
    if (hasOwn(DEFAULT_MODELS, key)) {
      throw new Error(`${pyRepr(key)} is a built-in checkpoint and cannot be unregistered`);
    }
    if (key === this.default) {
      throw new Error(
        `${pyRepr(key)} is this Router's default checkpoint; set another default before unregistering it`,
      );
    }
    for (const table of [this.models, this.descriptions, this.sha256Digests, this.revisions, this._sigs]) {
      delete (table as Record<string, unknown>)[key];
    }
    const { pending, freed } = this._retire(key);
    return this._afterRetire(pending, freed);
  }

  // Detach the resident before the name can be reused. A pending build stays awaitable but can no
  // longer publish into the replacement's cache.
  private _retire(key: string): { pending: Promise<unknown> | null; freed: string[] } {
    const pending = this._loading.get(key) ?? null;
    this._loading.delete(key);
    let freed: string[] = [];
    if (this._agents.has(key)) {
      this._agents.delete(key);
      const i = this._order.indexOf(key);
      if (i !== -1) this._order.splice(i, 1);
      freed = [key];
    }
    return { pending, freed };
  }

  private async _afterRetire(pending: Promise<unknown> | null, freed: string[]): Promise<void> {
    if (pending !== null) await pending.then(() => undefined, () => undefined);
    await this._fireEvict(freed);
  }

  /** The checkpoints registered beside the built-ins: name to source and description. JSON-serialisable. */
  get registered(): Record<string, { source: string | null; description: string | null }> {
    const out: Record<string, { source: string | null; description: string | null }> = {};
    for (const [name, spec] of Object.entries(this.models)) {
      if (hasOwn(DEFAULT_MODELS, name)) continue;
      setOwn(out, name, {
        source: repoStr(spec),
        description: hasOwn(this.descriptions, name) ? this.descriptions[name] : null,
      });
    }
    return out;
  }

  /** `register` without the bookkeeping, for the constructor. */
  private _add(name: unknown, source: unknown): string {
    const key = canonicalName(name);
    if (!hasOwn(DEFAULT_MODELS, key)) {
      if (typeof name !== "string" || !NAME_RE.test(key)) {
        throw new Error(
          `invalid checkpoint name ${pyRepr(name)}: use lowercase letters, digits, '.', '_' or '-', ` +
            "starting with a letter or digit",
        );
      }
      if (key === "auto") {
        throw new Error(
          `invalid checkpoint name ${pyRepr(name)}: 'auto' means automatic routing in every model= argument`,
        );
      }
      if (key === "vega") {
        throw new Error(
          `invalid checkpoint name ${pyRepr(name)}: it names the vega lane; pass Router(vega=...) to configure it`,
        );
      }
    }
    let spec: ModelSpec | null = null;
    let sig = "null";
    const objectSource = source !== null && typeof source === "object" && !Array.isArray(source)
      ? (source as { repo?: unknown; subfolder?: unknown })
      : null;
    if (source === null || source === undefined) {
      // an attached Agent has no source
    } else if (typeof source === "string") {
      const path = source.startsWith("~") ? expandUser(source) : source;
      spec = { repo: path, subfolder: null };
      sig = JSON.stringify(source);
    } else if (
      objectSource !== null && typeof objectSource.repo === "string" &&
      (objectSource.subfolder === undefined || objectSource.subfolder === null || typeof objectSource.subfolder === "string")
    ) {
      spec = { repo: objectSource.repo, subfolder: objectSource.subfolder ?? null };
      sig = JSON.stringify([spec.repo, spec.subfolder]);
    } else if (!Array.isArray(source)) {
      throw new TypeError(
        `checkpoint source for ${pyRepr(name)} must be a repo id, a local path or a (repo, subfolder) pair, ` +
          `got ${pyTypeName(source)}`,
      );
    } else {
      // The sequence half of that sentence was never opened: refuse the shape here, where the name
      // is known, so nothing is stored and no later call has to guess what the pair meant. (Python
      // also accepts a pair whose repo is None; a ModelSpec cannot hold one, so it is refused.)
      const [repo, sub] = source as unknown[];
      if (
        source.length < 1 || source.length > 2 ||
        typeof repo !== "string" || (sub !== undefined && sub !== null && typeof sub !== "string")
      ) {
        throw new TypeError(
          `checkpoint source for ${pyRepr(name)} must be a repo id, a local path or a (repo, subfolder) ` +
            `pair of strings, got ${pyTupleRepr(source)}`,
        );
      }
      // Stored as given: Python expands `~` only for a plain string source, never inside a pair.
      spec = { repo, subfolder: (sub as string | null | undefined) ?? null };
      sig = JSON.stringify(source);
    }
    // After every check that can refuse the registration, and before the write. Built-in names and
    // their aliases re-point that checkpoint, so they are not typos of themselves.
    if (!hasOwn(DEFAULT_MODELS, key)) {
      const near = nearBuiltin(key);
      if (near !== null) {
        console.warn(
          `laya: checkpoint name ${pyRepr(key)} is one edit from the built-in ${pyRepr(near)}; it is ` +
            `registered as a separate checkpoint and ${pyRepr(near)} is unchanged.`,
        );
      }
    }
    setOwn(this.models, key, spec);
    setOwn(this._sigs, key, sig);
    return key;
  }

  async load(name: string): Promise<unknown> {
    const key = this.resolve(name);
    if (this._agents.has(key)) {
      this._touch(key);
      return this._agents.get(key);
    }
    const loading = this._loading.get(key);
    if (loading) return loading;
    // Capture the registration before waiting. Even a second replacement must not change the
    // source or pins of a request already queued for this one.
    const spec = this.models[key];
    if (spec === null) {
      throw new Error(
        `checkpoint ${pyRepr(key)} has no source to load from: it was attached as a built Agent and is ` +
          "no longer resident; attach it again, or register a path or repo",
      );
    }
    const pinned = hasOwn(this.revisions, key) ? this.revisions[key] : null;
    const digests = hasOwn(this.sha256Digests, key) ? { v: this.sha256Digests[key] } : null;
    // Start in a microtask so even a synchronous loader sees its in-flight entry.
    const pending: Promise<unknown> = Promise.resolve().then(async () => {
      // attach() can supply the Agent before the loader starts or while it awaits I/O.
      if (this._loading.get(key) === pending && this._agents.has(key)) {
        this._touch(key);
        return this._agents.get(key);
      }
      let agent: unknown;
      if (this.loader) {
        agent = await this.loader(key, spec);
      } else {
        const { Agent } = await import("./agent.js");
        // A null or blank entry in `revisions` is no pin of its own, so the checkpoint inherits
        // `revision` instead of dropping it.
        const revision = revisionPin(pinned) ?? revisionPin(this.revision);
        const opts: Record<string, unknown> = {
          subfolder: spec.subfolder,
          device: this.device ?? undefined,
          token: this.token ?? undefined,
        };
        if (revision) opts.revision = revision;
        if (digests !== null) {
          opts.expectedSha256 = digests.v ?? {};
        }
        agent = await (Agent as unknown as {
          load(repo: string, opts?: Record<string, unknown>): Promise<unknown>;
        }).load(spec.repo, opts);
      }
      // Retired builds belong only to their original callers. Finish tracking a live build
      // before dispatch: a hook may await unregister() or register() on this very name.
      if (this._loading.get(key) !== pending) return agent;
      this._loading.delete(key);
      if (this._agents.has(key)) {
        this._touch(key);
        return this._agents.get(key);
      }
      this._agents.set(key, agent);
      this._order.push(key);
      const evicted = this._evict();
      // Lifecycle hooks fire after the maps settle, so a hook can safely call the Router.
      for (const victim of evicted) {
        await dispatchAsync(
          composeHooks(this.hooks),
          "onEvict",
          new PredictContext({ states: [], questions: {}, model: victim, router: this }),
          { raiseErrors: this.hooksRaise, timeoutMs: this.hooksTimeoutMs },
        );
      }
      await dispatchAsync(
        composeHooks(this.hooks),
        "onLoad",
        new PredictContext({ states: [], questions: {}, model: key, agent, router: this }),
        { raiseErrors: this.hooksRaise, timeoutMs: this.hooksTimeoutMs },
      );
      return agent;
    });
    this._loading.set(key, pending);
    try {
      return await pending;
    } finally {
      if (this._loading.get(key) === pending) this._loading.delete(key);
    }
  }

  _touch(key: string): void {
    const i = this._order.indexOf(key);
    if (i !== -1) this._order.splice(i, 1);
    this._order.push(key);
  }

  /** Drop least-recently-used agents until `maxLoaded` holds. Returns evicted names. */
  _evict(): string[] {
    const evicted: string[] = [];
    while (this._order.length > this.maxLoaded) {
      const victim = this._order.shift()!;
      if (this._agents.delete(victim)) evicted.push(victim);
    }
    // Keep the two views consistent.
    if (this._order.length < this._agents.size) {
      for (const k of [...this._agents.keys()]) {
        if (!this._order.includes(k)) {
          this._agents.delete(k);
          evicted.push(k);
        }
      }
    }
    // An attached Agent can be evicted while its original loader is still running.
    for (const key of evicted) this._loading.delete(key);
    return evicted;
  }

  /**
   * Register an already-built Agent under `name` instead of loading a second copy. A name the
   * Router does not know yet is registered on the spot, with no source: the agent serves under
   * that name while resident, and loading it again after an unload needs `register(name, source)`.
   */
  attach(name: string, agent: unknown): unknown {
    let key: string;
    try {
      key = this.resolve(name);
    } catch {
      key = this._add(name, null);
    }
    this._agents.set(key, agent);
    this._touch(key);
    this.maxLoaded = Math.max(this.maxLoaded, this._agents.size);
    return agent;
  }

  async preload(names?: string[]): Promise<this> {
    // Without names, every checkpoint that has a source to build from; an `attach`ed agent registered
    // without one is resident already and would fail here once evicted.
    const keys = (names ?? Object.keys(this.models).filter((n) => this.models[n] !== null)).map((n) =>
      this.resolve(n),
    );
    this.maxLoaded = Math.max(this.maxLoaded, new Set([...keys, ...this._agents.keys()]).size);
    for (const n of keys) {
      if (!this._agents.has(n)) await this.load(n);
    }
    return this;
  }

  /** Free one model, or all of them; `onEvict` fires once per checkpoint actually freed, as in
   * Python. The models are gone before this returns its promise, so a caller that does not
   * await it still sees `loaded` updated; await it for pending builds and `onEvict` hooks. An
   * unknown name still throws synchronously, before anything is freed. */
  unload(name?: string | null): Promise<void> {
    if (name !== null && name !== undefined) {
      const { pending, freed } = this._retire(this.resolve(name));
      return this._afterRetire(pending, freed);
    }
    const pending = [...this._loading.values()];
    this._loading.clear();
    const freed = [...new Set(this._order)].filter((key) => this._agents.has(key));
    this._agents.clear();
    this._order = [];
    return this._afterRetire(pending.length ? Promise.allSettled(pending) : null, freed);
  }

  private async _fireEvict(freed: string[]): Promise<void> {
    for (const victim of freed) {
      await dispatchAsync(
        composeHooks(this.hooks),
        "onEvict",
        new PredictContext({ states: [], questions: {}, model: victim, router: this }),
        { raiseErrors: this.hooksRaise, timeoutMs: this.hooksTimeoutMs },
      );
    }
  }

  get loaded(): string[] {
    return [...this._order];
  }

  /** Commit SHA each resident agent was loaded from (null for local paths). */
  get loadedRevisions(): Record<string, string | null> {
    const out: Record<string, string | null> = {};
    for (const [name, agent] of this._agents) {
      const revision = (agent as { revision?: unknown } | null)?.revision;
      setOwn(out, name, typeof revision === "string" ? revision : null);
    }
    return out;
  }

  _resolveHint(hint: LangGuess, state: unknown): boolean | null {
    if (hint === null || hint === undefined) return null;
    const value = typeof hint === "function" ? (hint as (s: unknown) => unknown)(state) : hint;
    return englishFromCode(value);
  }

  /**
   * Decide which checkpoint to use, then let `onRoute` hooks observe or replace the decision.
   *
   * `ctx.decision` is the RouteDecision; a hook may replace it (for example to pin a
   * checkpoint) and the replacement is what gets returned and used. `opts.hooks` are
   * per-call hooks, appended after any installed on the Router.
   */
  route(
    state: unknown,
    questions: Record<string, unknown> | null = null,
    opts: RouteOptions & AnalyseOptions = {},
  ): RouteDecision {
    if (questions !== null && questions !== undefined) {
      if (typeof questions !== "object" || Array.isArray(questions)) {
        throw new TypeError(
          `questions must be a dict of question id -> definition, got ${Array.isArray(questions) ? "Array" : typeof questions}`,
        );
      }
    }
    const decision = this._route(state, questions, opts);
    const raiseErrors = opts.hooksRaise ?? this.hooksRaise;
    const active = composeHooks(this.hooks, opts.hooks);
    // Validated after routing and after composing the hooks, in Python's `route` order. The
    // dispatch below is synchronous, so the value cannot interrupt a hook; it is refused when invalid.
    this._callTimeout(opts);
    const ctx = new PredictContext({
      states: [state],
      questions: (questions ?? {}) as Record<string, unknown>,
      decision: decision as unknown as Record<string, unknown>,
      router: this,
    });
    dispatch(active, "onRoute", ctx, { raiseErrors });
    return ctx.decision as unknown as RouteDecision;
  }

  /** Decide which checkpoint to use, without loading, running, or hooking anything. */
  _route(
    state: unknown,
    questions: Record<string, unknown> | null = null,
    opts: RouteOptions & AnalyseOptions = {},
  ): RouteDecision {
    const explain = validateExplain(opts.explain);
    const { model = null, task = null, lang = null } = opts;
    const langGuessOpt = opts.langGuess ?? opts.lang_guess ?? null;

    if (model !== null && model !== undefined) {
      const key = this.resolve(model);
      return {
        model: key,
        repo: repoStr(this.models[key]),
        reason: `explicit model=${pyRepr(model)}`,
        detection: null,
        workflow: null,
      };
    }

    if (task !== null && task !== undefined) {
      const key = this.resolve(task);
      return {
        model: key,
        repo: repoStr(this.models[key]),
        reason: `explicit task=${pyRepr(task)}`,
        detection: null,
        workflow: null,
      };
    }

    const workflow = matchTypedDecisionsWorkflow(questions ?? {});
    if (workflow && this.autoTaskDetection) {
      return {
        model: "typed-decisions",
        repo: repoStr(this.models["typed-decisions"]),
        reason: `question ids match the ${pyRepr(workflow)} typed-decisions workflow`,
        detection: null,
        workflow,
      };
    }

    // An explicit `lang` is decisive only when the code names a language. Blank or whitespace
    // resolves to no usable hint, so it falls through to langGuess/detection exactly as an
    // abstaining hint does (Python parity); real English/non-English codes still route now.
    const resolvedLang = englishFromCode(lang);
    if (resolvedLang !== null) {
      const key: ModelName = resolvedLang ? "english" : "multilingual";
      return {
        model: key,
        repo: repoStr(this.models[key]),
        reason: `explicit lang=${pyRepr(lang)}`,
        detection: null,
        workflow,
      };
    }

    const hints: Array<[string, LangGuess]> = [
      ["lang_guess", langGuessOpt],
      ["Router(lang_guess=...)", this.langGuess],
    ];
    for (const [source, hint] of hints) {
      const resolved = this._resolveHint(hint, state);
      if (resolved !== null && resolved !== undefined) {
        const key: ModelName = resolved ? "english" : "multilingual";
        return {
          model: key,
          repo: repoStr(this.models[key]),
          reason: `${source}: the caller identified this as ${resolved ? "English" : "non-English"} text`,
          detection: null,
          workflow,
        };
      }
    }

    const det = analyse(state, { explain });
    let key: ModelName;
    let reason: string;
    if (det.script === "unknown") {
      key = this.default;
      reason = `no letters detected in state; using default (${key})`;
    } else if (det.script !== "latin") {
      key = "multilingual";
      reason =
        `non-Latin script (${det.script}, ${Math.round(100 * det.nonLatinFraction)}% of letters); ` +
        "the English checkpoint cannot read it";
    } else if (!det.isEnglish) {
      key = "multilingual";
      if (det.mixedSegment) {
        const snippet = Array.from(det.mixedSegment).slice(0, 60).join("");
        reason =
          `Latin script, mostly English, but a line or field reads as ${pyRepr(det.language)} ` +
          `(${pyRepr(snippet)}); the English checkpoint cannot read it`;
      } else if (det.language) {
        reason = `Latin script but language looks like ${pyRepr(det.language)}, not English`;
      } else {
        reason =
          `Latin script, language not identified but ${Math.round(100 * det.diacriticRate)}% ` +
          "non-English letters; not safe for the English checkpoint";
      }
    } else if (det.languageUndecided) {
      key = this.default;
      reason = `Latin script, language not identified and no non-English letters; using default (${key})`;
    } else {
      key = "english";
      reason = "English Latin text";
    }
    return { model: key, repo: repoStr(this.models[key]), reason, detection: det, workflow };
  }

  /**
   * Route, then answer every question in one forward pass on the chosen checkpoint.
   *
   * The result is the usual systemOne payload plus a `routing` key recording the decision.
   * Router-level `onPredictStart` / `onPredictEnd` hooks wrap the whole route+infer call and
   * see `ctx.decision`; see hooks.ts.
   */
  async predict(
    state: unknown,
    questions: Record<string, QuestionDef>,
    opts: RouteOptions & PredictOptions = {},
  ): Promise<RoutedResult> {
    return this._predict(state, questions, opts) as Promise<RoutedResult>;
  }

  /** Route the document once, then scan it using the selected Agent's window budget. */
  async predictLong(
    state: unknown,
    questions: Record<string, QuestionDef>,
    opts: RoutedLongPredictOptions = {},
  ): Promise<RoutedLongResult> {
    validateLongOptions(opts);
    return this._predict(state, questions, opts, opts) as Promise<RoutedLongResult>;
  }

  private async _predict(
    state: unknown,
    questions: Record<string, QuestionDef>,
    opts: RouteOptions & PredictOptions,
    scan?: LongPredictOptions,
  ): Promise<RoutedResult | RoutedLongResult> {
    if (state === null || state === undefined) {
      // Python's Router names its media keywords here even though laya-ts has none, so a caller
      // matching on the reference's text sees the same message (laya/router.py).
      throw new TypeError("state must not be None; pass a string, dict, or list (or image=, audio=, video=)");
    }
    if (typeof questions !== "object" || questions === null || Array.isArray(questions)) {
      throw new TypeError(
        `questions must be a dict of question id -> definition, got ${questions === null ? "null" : Array.isArray(questions) ? "Array" : typeof questions}`,
      );
    }
    const mcOpt = scan ? undefined : opts.minConfidence ?? opts.min_confidence;
    const mc = mcOpt !== undefined && mcOpt !== null ? checkMinConfidence(mcOpt) : null;
    const active = composeHooks(this.hooks, opts.hooks, opts.onPredictStart, opts.onPredictEnd);
    const raiseErrors = opts.hooksRaise ?? this.hooksRaise;
    // `self.hooks_timeout if hooks_timeout is None else validate_timeout(hooks_timeout)`
    // (laya/router.py predict): a per-call limit replaces the Router's, it does not shorten it.
    // One read covers both paths because `predictLong` hands the same object as `opts` and `scan`,
    // and it gives the long path the Router default it did not have -- before, a limit there came
    // only from `scan.hooksTimeout`, never from the Router the caller built.
    const hooksTimeout = this._callTimeout(opts);
    const timeoutMs = hooksTimeout === null ? null : hooksTimeout * 1000;
    const hasStart = active.some((h) => typeof h.onPredictStart === "function");
    // The per-call token-budget overrides seed the context, so a start hook can read and rewrite
    // them exactly as it can `states`/`questions`; the values it leaves are what reaches the agent
    // below. Python's Router.predict builds its context the same way (router.py: `PredictContext(
    // ..., max_len=max_len, head_max_len=head_max_len)`).
    const ctx = new PredictContext({
      states: [state],
      questions: questions as Record<string, unknown>,
      decision: null,
      model: null,
      agent: null,
      router: this,
      maxLen: scan ? null : opts.maxLen ?? null,
      headMaxLen: scan ? null : opts.headMaxLen ?? null,
    });
    try {
      // Per-call hooks apply to the whole call, including onRoute inside route().
      const decision = this.route(state, questions, opts);
      ctx.decision = { ...decision } as unknown as Record<string, unknown>;
      ctx.model = decision.model;
      const agent = (await this.load(decision.model)) as {
        systemOne(
          s: unknown,
          q: Record<string, QuestionDef>,
          opts?: PredictOptions,
        ): Promise<SystemOneResult>;
      };
      ctx.agent = agent;

      await dispatchAsync(active, "onPredictStart", ctx, { raiseErrors, timeoutMs });
      if (ctx.results === null) {
        if (hasStart) {
          if (typeof ctx.questions !== "object" || ctx.questions === null || Array.isArray(ctx.questions)) {
            throw new TypeError(
              `questions must be a dict of question id -> definition, got ${ctx.questions === null ? "null" : Array.isArray(ctx.questions) ? "Array" : typeof ctx.questions}`,
            );
          }
        }
        for (const [qid, qdef] of Object.entries(ctx.questions as Record<string, QuestionDef>)) {
          checkQuestion(qid, qdef);
        }
        // Python parity (router.py predict): the request's language also shapes the answer
        // distribution through the agent's lang_temperatures. An explicit lang wins; otherwise
        // forward the language the router detected for the routing decision, "en" included --
        // Python's `analyse` names English "en" too (laya/lang.py, `_latin_profile`), and
        // `lang_temperatures` may carry an "en" entry, so replacing it with null made that
        // override dead code on this path while the same agent honoured it when called directly.
        const detected = decision.detection?.language;
        const effectiveLang = opts.lang ?? detected ?? null;
        const agentOpts: PredictOptions = { lang: effectiveLang };
        if (mc !== null) agentOpts.minConfidence = mc;
        // Forwarded only when set, as Python does: an absent override means "the agent's own
        // config", and `null`/`undefined` must not overwrite a deployment's configured budget.
        if (ctx.maxLen !== null && ctx.maxLen !== undefined) agentOpts.maxLen = ctx.maxLen;
        if (ctx.headMaxLen !== null && ctx.headMaxLen !== undefined) agentOpts.headMaxLen = ctx.headMaxLen;
        markDefaultsRan(agentOpts);
        let result: RoutedResult | RoutedLongResult;
        if (scan) {
          // Read the context after start hooks, but run inference outside hook dispatch. A
          // timeout or suppressed hook error must never turn a scan into one truncated pass.
          const runner = ctx.agent as { predictLong?: (s: unknown, q: Record<string, QuestionDef>, o: LongPredictOptions) => Promise<LongResult> } | null;
          if (typeof runner?.predictLong !== "function") {
            throw new TypeError("Router.predictLong requires the routed agent to implement predictLong");
          }
          const detection = ctx.decision?.detection as AnalyseResult | null | undefined;
          const longOpts: LongPredictOptions = {
            window: scan.window, stride: scan.stride, aggregate: scan.aggregate,
            batchSize: scan.batchSize, lang: scan.lang ?? detection?.language ?? null,
          };
          markDefaultsRan(longOpts);
          const scanned = await runner.predictLong(ctx.states[0], ctx.questions as Record<string, QuestionDef>, longOpts);
          validateLongResult(scanned, "Router.predictLong agent result");
          result = { ...scanned, routing: (scanned as RoutedLongResult).routing ?? { ...decision } };
        } else {
          result = (await agent.systemOne(ctx.states[0], ctx.questions as Record<string, QuestionDef>, agentOpts)) as RoutedResult;
          result.routing = { ...decision };
        }
        ctx.results = [result as unknown as Record<string, unknown>];
      } else {
        if (scan) {
          if (!Array.isArray(ctx.results) || ctx.results.length !== 1) {
            throw new Error("Router.predictLong: a skipping hook must return exactly one document result");
          }
          ctx.results = [skippedLongResult(ctx.results[0]) as unknown as Record<string, unknown>];
          console.warn("laya: Router.predictLong: a start hook answered the document without scanning; usage.windows is 0");
        }
        // A cache hit short-circuits inference, but predict still promises a `routing` key.
        // Add it without overwriting a routing the cached payload already has.
        for (const result of ctx.results) {
          if (result && typeof result === "object" && !("routing" in result)) {
            (result as unknown as RoutedResult).routing = { ...decision };
          }
        }
      }
    } catch (err) {
      ctx.error = err;
      try {
        await dispatchAsync(active, "onError", ctx, { raiseErrors, timeoutMs });
      } catch {
        // A failing onError hook must not hide the failure that triggered it.
      }
      throw err;
    } finally {
      ctx.markElapsed();
      if (ctx.results !== null && (!scan || Array.isArray(ctx.results))) {
        ctx.usage = aggregateUsage(ctx.results);
        applyConfidenceGate(ctx.results as unknown as Record<string, unknown>[], mc);
      }
      try {
        await dispatchAsync(active, "onPredictEnd", ctx, { raiseErrors, timeoutMs });
      } catch (hookErr) {
        // End hooks run on the failure path too; do not let one mask the real error.
        if (ctx.error === null) throw hookErr;
      }
    }
    if (scan) {
      if (!Array.isArray(ctx.results) || ctx.results.length !== 1) {
        throw new Error("Router.predictLong must return exactly one document result");
      }
      validateLongResult(ctx.results[0], "Router.predictLong result");
      const routing = ctx.results[0].routing as RouteDecision | undefined;
      if (!validLongRouting(routing)) {
        throw new TypeError("Router.predictLong result must include a valid routing decision");
      }
    }
    return (ctx.results as unknown as (RoutedResult | RoutedLongResult)[])[0];
  }

  /**
   * Answer `state` against a JSON schema (or explicit `opts.questions`) and return typed
   * values — see `structured.ts`. Routing options (`model`, `task`, ...) are forwarded to
   * `predict`.
   */
  async decide(
    state: unknown,
    schema: unknown,
    opts: DecideOptions & RouteOptions & PredictOptions & { returnDetails: true },
  ): Promise<DecisionResult>;
  async decide(
    state: unknown,
    schema?: unknown,
    opts?: DecideOptions & RouteOptions & PredictOptions,
  ): Promise<Record<string, unknown>>;
  async decide(
    state: unknown,
    schema?: unknown,
    opts: DecideOptions & RouteOptions & PredictOptions = {},
  ): Promise<Record<string, unknown> | DecisionResult> {
    return decide(this, state, schema, opts);
  }

  /**
   * Answer many states against one schema in one batched call (Python `Router.decide_batch` parity).
   * Requests route per state and evaluate through `predictBatch` (grouped forward passes, results
   * in input order). See `structured.ts`.
   */
  async decideBatch(
    states: unknown[],
    schema: unknown,
    opts: DecideBatchOptions & RouteOptions & PredictOptions & { returnDetails: true },
  ): Promise<DecisionResult[]>;
  async decideBatch(
    states: unknown[],
    schema?: unknown,
    opts?: DecideBatchOptions & RouteOptions & PredictOptions,
  ): Promise<Record<string, unknown>[]>;
  async decideBatch(
    states: unknown[],
    schema?: unknown,
    opts: DecideBatchOptions & RouteOptions & PredictOptions = {},
  ): Promise<Record<string, unknown>[] | DecisionResult[]> {
    return decideBatch(this, states, schema, opts);
  }

  async systemOne(
    state: unknown,
    questions: Record<string, QuestionDef>,
    opts: RouteOptions & PredictOptions = {},
  ): Promise<RoutedResult> {
    return this.predict(state, questions, opts);
  }

  /**
   * Route many requests in one call (Python `Router.route_batch` parity). Every request is
   * validated before anything loads, so a malformed batch fails fast. Entries keep input
   * order; routing is deterministic, so repeated batches route identically.
   */
  routeBatch(requests: BatchRequest[], opts: RouteBatchOptions = {}): RouteDecision[] {
    const explain = validateExplain(opts.explain);
    if (!Array.isArray(requests)) {
      throw new TypeError("requests must be an array of request objects");
    }
    // Python: an empty batch returns before the limit is read; otherwise it is refused here, before
    // any request routes. Each `route` call below receives it, as Python's `route_batch` forwards it.
    if (requests.length > 0) this._callTimeout(opts);
    const decisions: RouteDecision[] = [];
    for (let i = 0; i < requests.length; i++) {
      const request = requests[i];
      if (typeof request !== "object" || request === null || Array.isArray(request)) {
        const got = Array.isArray(request) ? "list" : request === null ? "null" : typeof request;
        throw new TypeError(`request ${i} must be an object, got ${got}`);
      }
      if (!("state" in request)) {
        throw new Error(`request ${i} is missing required key 'state'`);
      }
      if (request.state === null || request.state === undefined) {
        throw new TypeError(`request ${i} 'state' must not be None; pass a string, dict, or list`);
      }
      if (!("questions" in request)) {
        throw new Error(`request ${i} is missing required key 'questions'`);
      }
      const questions = request.questions;
      if (typeof questions !== "object" || questions === null || Array.isArray(questions)) {
        const got =
          Array.isArray(questions) ? "list" : questions === null ? "null" : typeof questions;
        throw new TypeError(`request ${i} 'questions' must be an object, got ${got}`);
      }
      decisions.push(
        this.route(request.state, questions, {
          model: request.model ?? null,
          task: request.task ?? null,
          lang: request.lang ?? null,
          langGuess: request.langGuess ?? request.lang_guess ?? null,
          hooks: opts.hooks,
          hooksRaise: opts.hooksRaise,
          hooksTimeout: opts.hooksTimeout,
          hooks_timeout: opts.hooks_timeout,
          explain,
        }),
      );
    }
    return decisions;
  }

  /**
   * Route and run many requests in one call (Python `Router.predict_batch` parity).
   * Requests are routed first, then grouped by checkpoint so each loaded Agent scores its
   * requests in as few forward passes as possible; results are restored to input order.
   * The group key is the resolved checkpoint, so an `onRoute` pin that spells it as an alias
   * ("ml") shares the canonical group's pass instead of splitting into a second forward pass.
   * Requests routed to the same checkpoint still split into separate `predictBatch` calls
   * when their question schemas differ (order-sensitively), when per-request start hooks
   * set different maxLen/headMaxLen overrides, or — for an agent carrying
   * `lang_temperatures` — when their languages differ: each request's effective language
   * (an explicit `lang`, otherwise the detected non-English one) is forwarded so the
   * batched path scores exactly like `predict`.
   *
   * Router-level predict hooks run per request: each request gets its own PredictContext
   * carrying `decision`; `onPredictStart` may rewrite a request or `ctx.skip()` it, and
   * `onPredictEnd` runs once per started request even when the batch fails.
   * `opts.hooks`, `opts.onPredictStart` and `opts.onPredictEnd` are composed the way `predict`
   * composes them: `setDefaultHooks` defaults, then installed hooks, then this call's hooks.
   * `null` and `[]` add nothing. `hooks`
   * also run `onRoute`. `opts.hooksRaise` overrides the Router's policy for this call, the way
   * `predict` uses `opts.hooksRaise ?? this.hooksRaise`.
   * `opts.minConfidence` (or `min_confidence`) is the abstention threshold `predict` takes, and it
   * gates this call the same way: validated on the entry line, before anything routes or loads,
   * and applied to every request's answers before its `onPredictEnd` runs. A batch is not a
   * second-class entry point for it -- an audit hook on either path sees the same marker.
   * `opts.sortByLength` and `opts.diagnostics` are Python's `sort_by_length` and `diagnostics`.
   */
  async predictBatch(
    requests: BatchRequest[],
    batchSize: number | null = null,
    opts: PredictBatchOptions = {},
  ): Promise<RoutedResult[]> {
    // Validated on the entry line, before `routeBatch`, as Python does: a threshold the caller
    // cannot gate at must not cost a routing pass, an `onRoute` hook or a checkpoint load.
    const mcOpt = opts.minConfidence ?? opts.min_confidence;
    const mc = mcOpt !== undefined && mcOpt !== null ? checkMinConfidence(mcOpt) : null;
    const decisions = this.routeBatch(requests, opts);
    if (decisions.length === 0) return [];

    const groups = new Map<string, number[]>();
    for (let i = 0; i < decisions.length; i++) {
      // Indexed, not typed off `RouteDecision.model`: an `onRoute` hook may replace the decision
      // with a plain object, which `predict` accepts too. Resolved, because such a hook may name
      // the checkpoint by an alias ("ml") and that request must share its checkpoint's forward
      // pass -- reading the raw spelling split it into a second `predictBatch` call on the same
      // Agent. `resolve` is what `load` uses, so a pin naming a checkpoint this Router does
      // not know is refused here, before any group loads or runs.
      const model = this.resolve(decisions[i].model);
      const bucket = groups.get(model);
      if (bucket) bucket.push(i);
      else groups.set(model, [i]);
    }

    const results: (RoutedResult | null)[] = new Array(requests.length).fill(null);
    // The per-group sort outcome, kept only for a caller that asked for it (Python #1111).
    const sortByLength = opts.sortByLength === true;
    const sortReport: { groups: number; reordered: number; smallest: number | null; largest: number | null } | null =
      sortByLength && opts.diagnostics !== undefined && opts.diagnostics !== null
        ? { groups: 0, reordered: 0, smallest: null, largest: null }
        : null;
    // `composeHooks`, not `this.hooks`: `setDefaultHooks` defaults, then installed hooks,
    // then per-call `opts.hooks`, then `opts.onPredictStart` / `opts.onPredictEnd`. The instance
    // list alone would drop every default `predict` keeps. `routeBatch` has already validated
    // `opts.hooks`; start and end are validated here, after routing and before a checkpoint loads.
    const active = composeHooks(this.hooks, opts.hooks, opts.onPredictStart, opts.onPredictEnd);
    const raiseErrors = opts.hooksRaise ?? this.hooksRaise;
    // Python reads it here, after `route_batch`: the start, end and error hooks below are awaited
    // against it, replacing the Router's value for this call.
    const hooksTimeout = this._callTimeout(opts);
    const timeoutMs = hooksTimeout === null ? null : hooksTimeout * 1000;
    // Marks every request that has results, once its group settles and before any end hook runs,
    // so a request skipped by a start hook and one that just ran through inference read the same
    // `low_confidence` the caller does. Python's `Router.predict_batch` gates `ctx.results` from
    // both paths -- the two `apply_confidence_gate(ctx.results, mc)` calls around `_end_contexts`
    // in `laya/router.py`. With no threshold named this writes nothing: an ungated batch returns
    // exactly the answers it returned before, marker absent rather than marker false.
    const gate = (contexts: PredictContext[]): void => {
      if (mc === null) return;
      for (const ctx of contexts) {
        if (ctx.results !== null) applyConfidenceGate(ctx.results, mc);
      }
    };

    for (const [modelName, indices] of groups) {
      const agent = (await this.load(modelName)) as {
        predictBatch?(
          states: unknown[],
          questions: Record<string, QuestionDef>,
          opts?: {
            batchSize?: number | null;
            maxLen?: number | null;
            headMaxLen?: number | null;
            lang?: string | null;
          },
        ): Promise<SystemOneResult[]>;
        systemOne(
          state: unknown,
          questions: Record<string, QuestionDef>,
          opts?: { lang?: string | null; maxLen?: number | null; headMaxLen?: number | null },
        ): Promise<SystemOneResult>;
        langTemperatures?: Record<string, unknown>;
      };
      const started: PredictContext[] = [];
      try {
        for (const i of indices) {
          const ctx = new PredictContext({
            states: [requests[i].state],
            questions: requests[i].questions as Record<string, unknown>,
            decision: { ...decisions[i] } as unknown as Record<string, unknown>,
            model: modelName,
            agent,
            router: this,
            maxLen: requests[i].maxLen ?? null,
            headMaxLen: requests[i].headMaxLen ?? null,
          });
          started.push(ctx);
          await dispatchAsync(active, "onPredictStart", ctx, { raiseErrors, timeoutMs });
        }

        // Order-sensitive at every nesting level (#166): options are positional, so two
        // equal schemas with different key orders must not share a group.
        //
        // Python parity (router.py predict_batch): `predict` forwards the request's language so
        // the agent can apply its per-language temperatures; the batched path forwarded only the
        // token budgets, so the same request scored differently depending on the entry point.
        // Only computed for an agent that actually carries overrides: `lang` is otherwise
        // unused, and adding it to the group key would split a group that shares one forward
        // pass today.
        const hasLangOverrides = Object.keys(agent.langTemperatures ?? {}).length > 0;
        type QuestionGroup = {
          questions: Record<string, unknown>;
          maxLen: number | null;
          headMaxLen: number | null;
          lang: string | null;
          items: [number, PredictContext][];
        };
        // The index finds a group, but the array keeps first-seen order across all its keys.
        type ByLanguage = Map<string | null, Map<string, QuestionGroup>>;
        const byBudget = new Map<number | null, Map<number | null, ByLanguage>>();
        const questionGroups: QuestionGroup[] = [];
        let lastQuestions: Record<string, unknown> | undefined;
        let schema = "";
        for (let s = 0; s < indices.length; s++) {
          const i = indices[s];
          const ctx = started[s];
          if (ctx.results !== null) {
            // A cache hit short-circuits inference, but predict still promises a `routing`
            // key. Add it without overwriting a routing the cached payload already has.
            for (const result of ctx.results) {
              if (result && typeof result === "object" && !("routing" in result)) {
                (result as unknown as RoutedResult).routing = { ...decisions[i] };
              }
            }
            continue;
          }
          // An explicit `lang` wins; otherwise forward the language the router detected for the
          // routing decision, "en" included, exactly as `predict` and Python's predict_batch do.
          const detectedLang = decisions[i].detection?.language ?? null;
          const effectiveLang = requests[i].lang ?? detectedLang;
          const langKey = hasLangOverrides ? effectiveLang : null;
          // All start hooks have run. Like Python, reuse the previous signature only for
          // the same questions object, never across calls or checkpoint groups.
          if (ctx.questions !== lastQuestions) {
            schema = questionSchema(ctx.questions);
            lastQuestions = ctx.questions;
          }
          const byHead = groupIndex(byBudget, ctx.maxLen);
          const byLanguage = groupIndex(byHead, ctx.headMaxLen);
          const bySchema = groupIndex(byLanguage, langKey);
          let group = bySchema.get(schema);
          if (!group) {
            group = {
              questions: ctx.questions,
              maxLen: ctx.maxLen,
              headMaxLen: ctx.headMaxLen,
              lang: langKey,
              items: [],
            };
            bySchema.set(schema, group);
            questionGroups.push(group);
          }
          group.items.push([i, ctx]);
        }

        for (const group of questionGroups) {
          const agentOpts: {
            batchSize: number | null;
            sortByLength?: boolean;
            maxLen?: number;
            headMaxLen?: number;
            lang?: string;
          } = { batchSize };
          // Only pass overrides when set, so an Agent-like object that does not accept
          // them still works.
          if (group.maxLen !== null) agentOpts.maxLen = group.maxLen;
          if (group.headMaxLen !== null) agentOpts.headMaxLen = group.headMaxLen;
          if (group.lang !== null) agentOpts.lang = group.lang;
          // Only to an agent whose `predictBatch` exists, as Python only passes the knob to a
          // `predict_batch` that takes it.
          const forwardsSort = sortByLength && typeof agent.predictBatch === "function";
          if (forwardsSort) agentOpts.sortByLength = true;
          markDefaultsRan(agentOpts);
          let batchResults: SystemOneResult[];
          if (typeof agent.predictBatch === "function") {
            batchResults = await agent.predictBatch(
              group.items.map(([, ctx]) => ctx.states[0]),
              group.questions as Record<string, QuestionDef>,
              agentOpts,
            );
          } else {
            // Agent-like objects that only implement systemOne (light wrappers, tests)
            // still work; their states simply share no forward pass.
            batchResults = [];
            for (const [, ctx] of group.items) {
              const singleOpts: { lang?: string; maxLen?: number; headMaxLen?: number } =
                group.lang === null ? {} : { lang: group.lang };
              if (group.maxLen !== null) singleOpts.maxLen = group.maxLen;
              if (group.headMaxLen !== null) singleOpts.headMaxLen = group.headMaxLen;
              markDefaultsRan(singleOpts);
              batchResults.push(
                await agent.systemOne(
                  ctx.states[0],
                  group.questions as Record<string, QuestionDef>,
                  singleOpts,
                ),
              );
            }
          }
          if (batchResults.length !== group.items.length) {
            throw new Error(
              `internal error: Agent.predictBatch returned ${batchResults.length} results for ${group.items.length} states`,
            );
          }
          if (sortReport !== null) {
            // What this group did with the knob: the agent reorders only when `batchSize` clears
            // its own `1 < chunk < len(states)` gate over this group's states.
            const n = group.items.length;
            const reorders = forwardsSort && !!batchSize && batchSize > 1 && batchSize < n;
            sortReport.groups += 1;
            sortReport.reordered += reorders ? 1 : 0;
            if (sortReport.smallest === null || n < sortReport.smallest) sortReport.smallest = n;
            if (sortReport.largest === null || n > sortReport.largest) sortReport.largest = n;
          }
          for (let s = 0; s < group.items.length; s++) {
            const [i, ctx] = group.items[s];
            const result = batchResults[s] as RoutedResult;
            result.routing = { ...decisions[i] };
            ctx.results = [result as unknown as Record<string, unknown>];
          }
        }
      } catch (err) {
        gate(started);
        // A failed checkpoint returns none of its results, even for a request
        // that hit the cache or whose question group already finished.
        await this._endContexts(active, started, raiseErrors, timeoutMs, { error: err });
        throw err;
      }
      gate(started);
      await this._endContexts(active, started, raiseErrors, timeoutMs);
      for (let s = 0; s < indices.length; s++) {
        results[indices[s]] = started[s].results![0] as unknown as RoutedResult;
      }
    }

    if (results.some((r) => r === null)) {
      throw new Error("internal error: batch execution did not produce every result");
    }
    if (sortReport !== null) opts.diagnostics!["sort_by_length"] = sortReport;
    return results as RoutedResult[];
  }

  /** Alias of predictBatch, mirroring Python's `Router.predict_many`. */
  async predictMany(
    requests: BatchRequest[],
    batchSize: number | null = null,
    opts: PredictBatchOptions = {},
  ): Promise<RoutedResult[]> {
    return this.predictBatch(requests, batchSize, opts);
  }

  /**
   * Run onPredictEnd for every started per-request context and raise the first hook
   * failure, if any. Elapsed and usage are stamped on every context before any end hook
   * runs, so one request's end hooks never inflate another request's elapsed time.
   *
   * The end hooks run in REVERSE start order, because every request started before any
   * ended: a hook that opens something in start and closes it in end (a tracing span, an
   * `AsyncLocalStorage` frame, an in-flight counter) must unwind the last one first, or it
   * closes the wrong frame and every request after the first inherits a corrupted context.
   * Python's `Router.predict_batch` ends its contexts the same way and says so
   * (`laya/router.py::_end_contexts`). With `failed`, every context fails with that error and
   * gets `onError` before its `onPredictEnd`, per context in the same reverse order; a hook
   * failure on a failed context is chained onto the batch error as `cause`, last one winning
   * as `__context__` does, and the batch error is still the one the caller receives.
   */
  private async _endContexts(
    active: Hook[],
    contexts: PredictContext[],
    raiseErrors: boolean,
    timeoutMs: number | null,
    failed?: { error: unknown },
  ): Promise<void> {
    for (const ctx of contexts) {
      ctx.markElapsed();
      if (failed) ctx.error = failed.error;
      else if (ctx.results !== null) ctx.usage = aggregateUsage(ctx.results);
    }
    let firstError: unknown = null;
    for (const ctx of [...contexts].reverse()) {
      for (const event of ctx.error !== null ? (["onError", "onPredictEnd"] as const) : (["onPredictEnd"] as const)) {
        try {
          await dispatchAsync(active, event, ctx, { raiseErrors, timeoutMs });
        } catch (hookErr) {
          if (ctx.error !== null) {
            // On a failed context a raising hook is chained onto its error (Python sets
            // `ctx.error.__context__`), never raised instead of it.
            if (ctx.error !== null && typeof ctx.error === "object" && ctx.error !== hookErr) {
              try {
                (ctx.error as { cause?: unknown }).cause = hookErr;
              } catch {
                // a frozen error cannot carry the chain
              }
            }
          } else if (firstError === null) {
            firstError = hookErr;
          }
        }
      }
    }
    if (firstError !== null) throw firstError;
  }
}
