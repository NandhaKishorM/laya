import {
  TEMP_MAX,
  TEMP_MIN,
  applyBinningMap,
  buildQuestionPrefix,
  checkBinningMap,
  choiceEntries,
  clampTemperature,
  collateItems,
  collapsedOptions,
  confidenceFromProbs,
  answerConfidence,
  checkMinConfidence,
  applyConfidenceGate,
  renderCriterion,
  renderOptions,
  sequenceWithState,
  serializeState,
  setOwn,
  softmax,
  tempBucket,
  unpermuteProbs,
  warnUnreachableTemperatureBuckets,
  round4 as r4,
} from "./common.js";
import type { BinningMap, GateState, InternalQ, MinConfidence, OptionStats, SequenceStats } from "./common.js";
import type { Batch, SessionProvider } from "./providers.js";
import type { OptionStabilityReport } from "./option-stability.js";
import { predictLong, recordLongResults, finishLongResults, isLongCall, type LongPredictOptions, type LongResult } from "./predict-long.js";
import {
  checkBatchSize, pyRepr, readCalibrationPayload, refuseUnsupportedOptionLayout, temperatureRejected, type CalibrationPayload,
  CALIBRATION_VERSION, warnCalibrationIdentityMismatch, type CalibrationIdentity,
} from "./common.js";
export type { LongPredictOptions, LongResult, LongUsage, LongAnswer, LongWindow } from "./predict-long.js";
import { encodeWithData, parseTokenizerJson, type TokenizerLike } from "./tokenizer.js";
import { decide, decideBatch, type DecideOptions, type DecideBatchOptions, type DecisionResult } from "./structured.js";
import {
  HookRegistry,
  PredictContext,
  aggregateUsage,
  composeHooks,
  defaultsAlreadyRan,
  dispatchAsync,
  normaliseHooks,
  validateHooksTimeout,
  type HookArg,
  type PredictHookArg,
} from "./hooks.js";

export const QTYPES = Object.freeze({ choice: 0, score: 1, noul: 2 } as const);
export const QTYPE_NAMES = Object.freeze({ 0: "choice", 1: "score", 2: "noul" } as const);

export interface QuestionDef {
  type: string;
  instructions?: unknown;
  criteria?: unknown;
  [k: string]: unknown;
}

export interface ActionInfo {
  act_probability: number;
}

export interface ChoiceAnswer {
  type: "choice";
  choice: string;
  probabilities: Record<string, number>;
  confidence: number;
  answer_confidence: number;
  action: ActionInfo;
  low_confidence?: boolean;
  abstention?: GateState;
  abstention_threshold?: number;
  reliability?: OptionStabilityReport;
}

export interface ScoreAnswer {
  type: "score";
  score: number;
  legend: Record<string, string>;
  probabilities: Record<string, number>;
  confidence: number;
  answer_confidence: number;
  action: ActionInfo;
  low_confidence?: boolean;
  abstention?: GateState;
  abstention_threshold?: number;
}

export interface NoulAnswer {
  type: "noul";
  noul: number;
  confidence: number;
  answer_confidence: number;
  action: ActionInfo;
  low_confidence?: boolean;
  abstention?: GateState;
  abstention_threshold?: number;
}

export type SystemAnswer = ChoiceAnswer | ScoreAnswer | NoulAnswer;

export interface SystemUsage {
  input_tokens: number;
  output_tokens: number;
  /** State-fit reporting (issue #174, mirrors Python #181). Present on inference results;
   * absent on hook-supplied (skipped) results and empty-question early returns. */
  state_tokens?: number;
  /** Worst case across the questions, which share one state but not one head budget. */
  state_tokens_dropped?: number;
  truncated?: boolean;
  truncated_questions?: string[];
  /** Present only when some question's options no longer have a token span each (issue #538,
   * Python `collapsed_options`), keyed by question id. Absent when every option kept its own. */
  options?: Record<string, OptionStats>;
}

export interface SystemOneResult {
  model: string;
  answers: Record<string, SystemAnswer>;
  usage: SystemUsage;
}

export interface AgentCfg {
  max_len?: number;
  head_max_len?: number;
  temperature?: unknown;
  temperature_by_options?: Record<string, unknown>;
  binning_map?: BinningMap | null;
  [k: string]: unknown;
}

export interface AgentOptions {
  provider: SessionProvider;
  tok?: TokenizerLike;
  cfg?: AgentCfg;
  /**
   * The repo id or directory the checkpoint came from, named in load-time refusals as Python's
   * `model_id_or_path` is. `Agent.load` sets it; a directly constructed Agent may leave it out.
   */
  modelIdOrPath?: string | null;
  /** Subfolder of that repo or directory; with `modelIdOrPath`, what a calibration file is compared against. */
  subfolder?: string | null;
  /** Commit SHA the artifacts were loaded from (pinned/requested or `x-repo-commit`); null for local dirs. */
  revision?: string | null;
  max_len?: number;
  head_max_len?: number;
  temperature?: unknown;
  temperature_by_options?: Record<string, unknown>;
  /** Optional histogram-binning map applied to answer_confidence. */
  binning_map?: BinningMap | null;
  binningMap?: BinningMap | null;
  /**
   * A parsed calibration file, as Python's `Agent.save_calibration` writes it (`JSON.parse` the
   * file and pass the value). Installed last, as Python's `load_calibration` is: its
   * `temperature`, `temperature_by_options` and `binning_map` replace the checkpoint's and any
   * given above, a file with no `binning_map` clears the map, and language overrides keep the
   * checkpoint's temperatures. A bad shape or binning value throws with Python's message; an
   * unusable temperature is clamped with a warning. A version-2 file fitted for another
   * checkpoint (`modelIdOrPath`, `subfolder`, `cfg`) warns and still loads.
   * `Agent.loadCalibration` does the same to an agent already built.
   */
  calibration?: unknown;
  /**
   * Per-language temperature overrides, keyed by language code; keys are normalised to
   * their base subtag (`de-AT` -> `de`), matching Python `Agent(lang_temperatures=...)`.
   * Each entry may carry a `temperature` list of 3 floats (default: the base raw
   * temperature) and/or a `temperature_by_options` map (default: none). A matching
   * override replaces the scale wholesale — see the note at the decode site.
   */
  lang_temperatures?: Record<
    string,
    { temperature?: unknown; temperature_by_options?: Record<string, unknown> } | null
  >;
  hooks?: HookArg;
  onPredictStart?: PredictHookArg;
  onPredictEnd?: PredictHookArg;
  hooksRaise?: boolean;
  /** Timeout for each hook call in seconds (null = no limit). */
  hooksTimeout?: number | null;
}

/** Per-call options shared by Agent.systemOne/predict and Router.predict. */
export interface PredictOptions {
  /**
   * Language of the request (e.g. "de"); when the Agent has a matching
   * `lang_temperatures` override it selects that language's temperature, exactly like
   * Python `system_one(..., lang=...)`. Routing alone never sets this.
   */
  lang?: string | null;
  hooks?: HookArg;
  onPredictStart?: PredictHookArg;
  onPredictEnd?: PredictHookArg;
  hooksRaise?: boolean;
  /**
   * Timeout for each hook call in seconds (null = no limit). Applies on the paths that wait for
   * their hooks -- `Agent.systemOne`/`predict` and `Router.load`/`Router.predict`/`predictBatch`.
   * `Router.route`/`routeBatch` are synchronous and dispatch `onRoute` without waiting for a
   * promise, so a limit there is validated but is not a deadline the request can miss.
   */
  hooksTimeout?: number | null;
  /** Per-call token-budget overrides; null = agent config. A start hook may also set them. */
  maxLen?: number | null;
  headMaxLen?: number | null;
  /** predictBatch: cap on states per shared forward pass; null sends them all in one pass. */
  batchSize?: number | null;
  /**
   * predictBatch: group similarly sized encoded states inside windows of eight batches so a pass
   * pads to a shorter maximum (Python `sort_by_length`). Needs a `batchSize` above one and below
   * the number of states, else it has no effect. Results keep input order.
   */
  sortByLength?: boolean;
  /** Minimum confidence threshold in [0.0, 1.0] or per-bucket map. Low confidence answers get `low_confidence: true`. */
  minConfidence?: MinConfidence | null;
  /** Python parity alias for minConfidence. */
  min_confidence?: MinConfidence | null;
}

function qidStr(qid: string): string {
  return JSON.stringify(qid);
}

/** How many options a validated question definition renders to -- `laya.agent._option_count`
 * (`laya/agent.py:321-330`): a choice has one per criterion, a score one per level, a noul is always
 * the pair [false, true]. */
function optionCount(qdef: Record<string, unknown>): number {
  if (qdef["type"] === "noul") return 2;
  const crit = qdef["criteria"];
  return Array.isArray(crit) || (typeof crit === "object" && crit !== null) ? Object.keys(crit).length : 0;
}

export function checkQuestion(qid: string, qdef: unknown): void {
  if (typeof qid !== "string" || !qid.trim()) {
    throw new Error(`question id must be a non-empty string, got ${qidStr(qid)}`);
  }
  if (typeof qdef !== "object" || qdef === null || Array.isArray(qdef)) {
    const got = Array.isArray(qdef) ? "list" : qdef === null ? "NoneType" : typeof qdef;
    throw new Error(`question ${qidStr(qid)}: definition must be a dict, got ${got}`);
  }
  const q = qdef as Record<string, unknown>;
  const t = q["type"];
  if (t !== "choice" && t !== "score" && t !== "noul") {
    throw new Error(
      `question ${qidStr(qid)}: unknown type ${JSON.stringify(t)}; use one of ${JSON.stringify(Object.keys(QTYPES).sort())}`,
    );
  }
  if (!("instructions" in q)) {
    throw new Error(`question ${qidStr(qid)}: no 'instructions'; add the text the model should answer`);
  }
  // `instructions` is the text the model is asked, so a null or empty one is not a weak question
  // but a question with nothing to answer. Only the key's presence was checked, and `toInternal`
  // then serialised whatever it found, so a null reached the model as the literal prompt "null",
  // an empty dict as "{}", and a blank string stayed blank -- the caller's error answered
  // silently. Python's `Agent._check_question` rejects all of these; these are the same three
  // rejections in the same order.
  const ins = q["instructions"];
  if (ins === null || ins === undefined) {
    throw new Error(
      `question ${qidStr(qid)}: 'instructions' must not be None; add the text the model should answer`,
    );
  }
  if (typeof ins === "string" && !ins.trim()) {
    throw new Error(
      `question ${qidStr(qid)}: 'instructions' must not be empty; add the text the model should answer`,
    );
  }
  // An object here is a list or a dict, and both are empty exactly when they own no keys.
  if (typeof ins === "object" && Object.keys(ins as object).length === 0) {
    throw new Error(
      `question ${qidStr(qid)}: 'instructions' must not be empty; add the text the model should answer`,
    );
  }
  // Python allows str, dict, list, int and float. A bool is an int there, so it passes as well;
  // a function or a symbol is nothing either side can turn into a question.
  if (!["string", "object", "number", "bigint", "boolean"].includes(typeof ins)) {
    throw new Error(
      `question ${qidStr(qid)}: 'instructions' must be a string, dict, or list, got ${typeof ins}`,
    );
  }
  const crit = q["criteria"];
  if (t === "choice") {
    if (typeof crit !== "object" || crit === null) {
      throw new Error(
        `question ${qidStr(qid)}: a choice question takes 'criteria' as a dict of label -> description, or a list of labels`,
      );
    }
    if (Object.keys(crit as object).length === 0) {
      throw new Error(`question ${qidStr(qid)}: a choice question needs at least one criterion`);
    }
    if (Array.isArray(crit)) {
      // An indexed loop, not forEach: a hole in a sparse list is an undefined label too.
      for (let i = 0; i < crit.length; i++) {
        const label: unknown = crit[i];
        if (label === null || label === undefined) {
          // A null label becomes the answer key "null", which a client cannot tell apart from
          // the string "null", and `criteria[choice]` never finds it. Python rejects it (#508).
          throw new Error(
            `question ${qidStr(qid)}: choice label ${i} is null; a label is rendered as option text and used ` +
              `as the answer key, so it must be a string, number or bool`,
          );
        }
        if (typeof label !== "object") continue;
        throw new Error(
          `question ${qidStr(qid)}: choice label ${i} is a ${Array.isArray(label) ? "list" : "dict"}; a label is ` +
            `rendered as option text and used as the answer key, so it must be a scalar (a string, number or ` +
            `bool), got ${JSON.stringify(label)}`,
        );
      }
      // toInternal turns the list into an object, so each label's String() is its answer key;
      // two labels on one key would silently drop an option. Python rejects them (#496).
      const seen = new Map<string, number>();
      crit.forEach((label: unknown, i) => {
        const key = String(label);
        const first = seen.get(key);
        if (first === undefined) {
          seen.set(key, i);
          return;
        }
        throw new Error(
          `question ${qidStr(qid)}: choice label ${i} (${JSON.stringify(label)}) repeats label ${first}; the ` +
            `labels are the answer keys, so every option needs its own (1 and "1" are one key)`,
        );
      });
    }
  } else if (t === "score") {
    if (!Array.isArray(crit)) {
      throw new Error(
        `question ${qidStr(qid)}: a score question takes 'criteria' as a list of level descriptions, index 0 first`,
      );
    }
    if (crit.length === 0) {
      throw new Error(`question ${qidStr(qid)}: a score question needs at least one level`);
    }
    const nullAt = crit.findIndex((c) => c === null || c === undefined);
    if (nullAt >= 0) {
      throw new Error(
        `question ${qidStr(qid)}: score level ${nullAt} is null; give every level a description, index 0 first`,
      );
    }
  } else if (crit !== undefined && crit !== null && (typeof crit !== "object" || Array.isArray(crit))) {
    throw new Error(
      `question ${qidStr(qid)}: a noul question takes 'criteria' as a dict with optional 'true'/'false' descriptions, or omits it`,
    );
  } else if (crit && typeof crit === "object" && !Array.isArray(crit)) {
    const invalid = Object.keys(crit as Record<string, unknown>).filter((key) => key.toLowerCase() !== "true" && key.toLowerCase() !== "false");
    if (invalid.length > 0) {
      throw new Error(
        `question ${qidStr(qid)}: noul criteria may contain only 'true' and 'false'; got ${JSON.stringify(invalid)}`,
      );
    }
  }
  // Slot `s` of the head's row shows option `order[s]`, so an order that is not a permutation of the
  // option indices would either drop an option or show one twice. Python refuses it here
  // (`laya/agent.py:1088-1099`) rather than let it reach the encoder, and the same numbers say why:
  // the decoder un-permutes by the same list, so a short order leaves slots unmapped.
  if (Object.hasOwn(q, "option_order")) {
    const order = q["option_order"];
    const n = optionCount(q);
    const ints = Array.isArray(order)
      // Python keeps `isinstance(i, int) and not isinstance(i, bool)`, which rejects a float option
      // index; JavaScript has one number type, so an integral value is the closest match, and
      // `[1.0, 0.0]` is not a value a caller can even write here.
      ? order.filter((i) => typeof i === "number" && Number.isInteger(i))
      : null;
    const isPermutation =
      ints !== null && ints.length === n &&
      [...ints].sort((a, b) => a - b).join(",") === Array.from({ length: n }, (_, i) => i).join(",");
    if (!isPermutation) {
      throw new Error(
        `question ${qidStr(qid)}: 'option_order' must be a permutation of range(${n}) -- one slot per ` +
          `option, each option once -- got ${JSON.stringify(order)}`,
      );
    }
  }
  if ("labels" in q && t !== "noul") {
    throw new Error(`question ${qidStr(qid)}: 'labels' is only supported for noul questions`);
  }
  if (t === "noul" && q["labels"] !== null && q["labels"] !== undefined) {
    const labels = q["labels"];
    if (typeof labels !== "object" || labels === null || Array.isArray(labels)) {
      throw new Error(`question ${qidStr(qid)}: noul labels must be an object with 'false' and 'true'`);
    }
    const entries = Object.entries(labels as Record<string, unknown>);
    const keys = entries.map(([key]) => key).sort();
    if (keys.length !== 2 || keys[0] !== "false" || keys[1] !== "true" ||
        entries.some(([, value]) => typeof value !== "string" || value.trim() === "")) {
      throw new Error(`question ${qidStr(qid)}: noul labels must map exactly 'false' and 'true' to distinct non-empty strings`);
    }
    const falseLabel = String((labels as Record<string, unknown>)["false"]).trim();
    const trueLabel = String((labels as Record<string, unknown>)["true"]).trim();
    if (falseLabel === trueLabel) {
      throw new Error(`question ${qidStr(qid)}: noul labels must be distinct`);
    }
  }
}

function isPlainDict(o: unknown): o is Record<string, unknown> {
  if (typeof o !== "object" || o === null || Array.isArray(o)) return false;
  const proto = Object.getPrototypeOf(o);
  return proto === null || proto === Object.prototype;
}

/** Whether a `temperature_by_options` value means "no override" in Python.
 *
 * `cfg.get("temperature_by_options") or {}` turns every Python-falsy value into `{}`, and the
 * two languages disagree about which values those are: an empty array is truthy in JavaScript,
 * and NaN is falsy here while truthy in Python. So the set is named rather than inferred from
 * JavaScript truthiness. Python's own falsy values are `[]`, `{}`, `0`, `0.0`, `False`, `None`
 * and `""`; `{}` needs no case here because a dict is accepted either way.
 */
function isEmptyOverride(v: unknown): boolean {
  if (v === null || v === undefined || v === false || v === "") return true;
  if (v === 0) return true; // `===`, not Object.is: that distinguishes -0 from 0
  return Array.isArray(v) && v.length === 0; // [] -- truthy in JavaScript
}

export function toInternal(qdef: QuestionDef): InternalQ {
  const t = qdef["type"] as "choice" | "score" | "noul";
  let crit: unknown = qdef["criteria"];
  if (t === "choice" && Array.isArray(crit)) {
    const map = new Map<unknown, null>();
    const seen = new Set<string>();
    for (const c of crit) {
      const k = String(c);
      if (seen.has(k)) continue;
      seen.add(k);
      map.set(c, null);
    }
    crit = map;
  } else if (t === "noul" && crit !== null && crit !== undefined && typeof crit === "object" && !Array.isArray(crit)) {
    crit = Object.fromEntries(Object.entries(crit as Record<string, unknown>).map(([k, v]) => [String(k).toLowerCase(), v]));
  }
  let ins: unknown = qdef["instructions"];
  if (typeof ins !== "string") ins = serializeState(ins);
  const out: InternalQ = {
    t, ins: ins as string, crit,
  };
  if (t === "noul" && qdef["labels"] && typeof qdef["labels"] === "object" && !Array.isArray(qdef["labels"])) {
    const labels = qdef["labels"] as Record<string, unknown>;
    out.labels = { false: String(labels["false"]).trim(), true: String(labels["true"]).trim() };
  }
  // `Agent._to_internal` carries the validated order onto the internal question (`laya/agent.py:1128-1129`),
  // which is what lets one object drive both halves: `_encodeItems` presents options in it and
  // `_decodeRow` inverts the row back out of it.
  if (Object.hasOwn(qdef, "option_order")) {
    out.optionOrder = (qdef["option_order"] as number[]).map((i) => Math.trunc(Number(i)));
  }
  return out;
}

export function defaultTokenizer(): TokenizerLike {
  return {
    clsId: 101,
    sepId: 102,
    maskId: 103,
    padId: 0,
    maskToken: "[MASK]",
    encode(text: string): number[] {
      return text
        .split(/\s+/)
        .filter(Boolean)
        .map((w, i) => 1000 + ((w.length * 31 + i * 7) % 20000));
    },
  };
}

function tokenizerFromHF(tokenizerJson: unknown): TokenizerLike | null {
  const data = parseTokenizerJson(tokenizerJson);
  if (!data) return null;
  return {
    clsId: data.ids.cls,
    sepId: data.ids.sep,
    maskId: data.ids.mask,
    padId: data.ids.pad,
    maskToken: data.maskToken,
    encode: (text: string) => encodeWithData(data, text),
    ...(data.decode ? { decode: data.decode } : {}),
  };
}

// Python rounds every reported field with `round(x, 4)` (laya/agent.py:1487-1527), which
// rounds the double's own decimal expansion and breaks a real tie to even. `Math.round(v * 1e4)`
// disagrees on 632 of 10,015 sampled values -- see `round4` in common.ts for why.

export class Agent extends HookRegistry {
  hooksRaise: boolean;
  hooksTimeout?: number | null;
  cfg: AgentCfg;
  provider: SessionProvider;
  revision: string | null;
  tok: TokenizerLike;
  maxLen: number;
  headMaxLen: number;
  /** Python's `(model_id_or_path, subfolder, _config_identity(cfg))`, fixed at construction. */
  private readonly calibrationIdentity: CalibrationIdentity;
  temperatureRaw: unknown;
  temperatureByOptionsRaw: Record<string, unknown>;
  temperature: number[];
  temperatureByOptions: Record<string, number>;
  readonly binningMap: BinningMap | null;
  langTemperatures: Record<
    string,
    { temperature: number[]; temperatureByOptions: Record<string, number> }
  >;

  constructor(opts: AgentOptions) {
    super();
    if (!opts || !opts.provider) throw new Error("Agent needs a provider");
    this.provider = opts.provider;
    this.revision = opts.revision ?? null;
    // Hooks are opt-in; an unset hook list is a no-op. See hooks.ts.
    this.hooks = normaliseHooks(opts.hooks, opts.onPredictStart, opts.onPredictEnd);
    this.hooksRaise = opts.hooksRaise ?? true;
    this.hooksTimeout = validateHooksTimeout(opts.hooksTimeout ?? null);
    const cfg = { ...(opts.cfg ?? {}) } as AgentCfg;
    if (opts.max_len !== undefined) cfg.max_len = opts.max_len;
    if (opts.head_max_len !== undefined) cfg.head_max_len = opts.head_max_len;
    if (opts.temperature !== undefined) cfg.temperature = opts.temperature;
    if (opts.temperature_by_options !== undefined) cfg.temperature_by_options = opts.temperature_by_options;
    if (opts.binning_map !== undefined) cfg.binning_map = opts.binning_map;
    if (opts.binningMap !== undefined) cfg.binning_map = opts.binningMap;
    this.cfg = cfg;
    // The checkpoint's own config, so option overrides above never read as another checkpoint.
    const { temperature: _t, temperature_by_options: _b, ...config } = (opts.cfg ?? {}) as Record<string, unknown>;
    this.calibrationIdentity = {
      modelIdOrPath: opts.modelIdOrPath ?? null, subfolder: opts.subfolder ?? null, config,
    };
    // Python's ONNX agent refuses the layout right after reading the config, before the
    // temperature shape; `Agent.load` already checked it in the loader, this covers a cfg passed in.
    refuseUnsupportedOptionLayout(cfg);
    this.maxLen = Number(cfg.max_len ?? 512);
    this.headMaxLen = Number(cfg.head_max_len ?? 192);
    this.tok = opts.tok ?? defaultTokenizer();
    const bmapRaw = cfg.binning_map;
    this.binningMap = bmapRaw !== undefined && bmapRaw !== null ? checkBinningMap(bmapRaw) : null;
    // `cfg.get("temperature", [1.0, 1.0, 1.0])`: only an absent key defaults; an explicit null is refused below.
    const raw = (cfg.temperature === undefined ? [1.0, 1.0, 1.0] : cfg.temperature) as unknown;
    this.temperatureRaw = raw;
    // The decode indexes this by question type, so refuse any other shape here, as Python's
    // Agent.__init__ does (#502): a short list silently fell back to 1.0 per missing type.
    if (!Array.isArray(raw) || raw.length !== 3) {
      // Python: "Incompatible model: %r temperature must be a list of 3 floats, got %r" with
      // model_id_or_path first. A directly constructed Agent has no id, so it reads as None.
      throw new Error(
        `Incompatible model: ${pyRepr(opts.modelIdOrPath ?? null)} temperature must be a list of 3 floats, ` +
          `got ${pyRepr(raw)}`,
      );
    }
    const rawList: unknown[] = raw;
    this.temperature = rawList.map((t) => clampTemperature(t));
    this.temperatureByOptionsRaw = (cfg.temperature_by_options ?? {}) as Record<string, unknown>;
    warnUnreachableTemperatureBuckets(this.temperatureByOptionsRaw, "this checkpoint");
    this.temperatureByOptions = Object.fromEntries(
      Object.entries(this.temperatureByOptionsRaw).map(([k, v]) => [k, clampTemperature(v)]),
    );
    const entries: Array<[string, unknown, number]> = [
      ...Object.entries(this.temperatureByOptionsRaw).map(
        ([k, v]) => [k, v, this.temperatureByOptions[k]] as [string, unknown, number],
      ),
      ...[0, 1, 2].map(
        (i) => [`temperature[${i}]`, rawList[i], this.temperature[i]] as [string, unknown, number],
      ),
    ];
    const rejected: string[] = [];
    for (const [name, rawV, applied] of entries) {
      // `clampTemperature` refuses a bool and installs the neutral 1.0, and `Number(true)` is
      // exactly that 1.0, so comparing the two numbers alone read a JSON `true` as an accepted
      // temperature and loaded it in silence. `false` was reported only because it floats to 0.0.
      if (!temperatureRejected(rawV, applied)) continue;
      rejected.push(`${name}=${JSON.stringify(rawV) ?? String(rawV)} -> ${applied}`);
    }
    if (rejected.length > 0) {
      console.warn(
        `laya: this checkpoint ships invalid temperatures or values outside [${TEMP_MIN}, ${TEMP_MAX}]; ` +
          `using ${rejected.join(", ")}. Treat confidence from the affected entries as uncalibrated.`,
      );
    }
    // Mirrors resolve_lang_temperatures (common.py): keys normalise to the base subtag, a null
    // entry is an empty override, an omitted temperature defaults to the base raw temperature,
    // and every clamped/replaced value in the override itself is reported once per language.
    this.langTemperatures = {};
    for (const [l, lc] of Object.entries(opts.lang_temperatures ?? {})) {
      const normL = l.split("-")[0].toLowerCase();
      if (lc !== null && lc !== undefined && !isPlainDict(lc)) {
        throw new Error(
          `Language override ${JSON.stringify(l)} must be a mapping, got ${Array.isArray(lc) ? "list" : typeof lc}`,
        );
      }
      const entry = lc ?? {};
      const inherited = entry.temperature === undefined || entry.temperature === null;
      const tRaw = inherited ? rawList : entry.temperature;
      if (!Array.isArray(tRaw) || tRaw.length !== 3) {
        throw new Error(
          `Language override ${JSON.stringify(l)} temperature must be a list of 3 floats, got ${pyRepr(tRaw)}`,
        );
      }
      const tboRaw: unknown = entry.temperature_by_options;
      // Python: `cfg.get("temperature_by_options") or {}`, then `isinstance(..., dict)`. So a
      // Python-falsy value is an empty override, a dict is kept, and anything else is rejected
      // naming the language. isPlainDict is the module's own mapping test, so a Map, Set or Date
      // is refused instead of being read as {} by Object.entries -- a configured override that
      // silently does nothing is the same failure as no override at all.
      if (!isEmptyOverride(tboRaw) && !isPlainDict(tboRaw)) {
        throw new Error(
          `Language override ${JSON.stringify(l)} temperature_by_options must be a mapping of ` +
            `bucket -> float, got ${Array.isArray(tboRaw) ? "list" : typeof tboRaw}`,
        );
      }
      const tboDict: Record<string, unknown> = isPlainDict(tboRaw) ? tboRaw : {};
      warnUnreachableTemperatureBuckets(tboDict, `language override ${pyRepr(l)}`);
      const temperature = [0, 1, 2].map((i) => clampTemperature(tRaw[i]));
      const temperatureByOptions = Object.fromEntries(
        Object.entries(tboDict).map(([k, v]) => [k, clampTemperature(v)]),
      );
      // Inherited base temperatures were already reported by the checkpoint loader above.
      const langEntries: Array<[string, unknown, number]> = [
        ...(inherited
          ? []
          : [0, 1, 2].map(
              (i) => [`temperature[${i}]`, tRaw[i], temperature[i]] as [string, unknown, number],
            )),
        ...Object.entries(tboDict).map(
          ([k, v]) => [k, v, temperatureByOptions[k]] as [string, unknown, number],
        ),
      ];
      const langRejected = langEntries
        .filter(([, rawV, applied]) => temperatureRejected(rawV, applied))
        .map(([name, rawV, applied]) => `${name}=${pyRepr(rawV)} -> ${applied}`);
      if (langRejected.length > 0) {
        console.warn(
          `laya: language override ${pyRepr(l)} ships invalid temperatures or values outside [${TEMP_MIN}, ${TEMP_MAX}]; ` +
            `using ${langRejected.join(", ")}. Treat confidence from the affected entries as uncalibrated.`,
        );
      }
      this.langTemperatures[normL] = { temperature, temperatureByOptions };
    }
    if (opts.calibration !== undefined) this.loadCalibration(opts.calibration);
  }

  /**
   * Python `Agent.load_calibration`, taking the parsed file (`JSON.parse` it). It replaces
   * `temperature`, `temperature_by_options` and `binningMap` as a whole, so a file with no
   * `binning_map` clears the map; `lang_temperatures` overrides are kept. A refused payload
   * throws and leaves the agent as it was.
   */
  loadCalibration(calibration: unknown): void {
    this.installCalibration(readCalibrationPayload(calibration));
  }

  /** Python `calibrate._install_temperatures` plus the binning map, from a validated payload. */
  private installCalibration(cal: CalibrationPayload): void {
    if (cal.version >= CALIBRATION_VERSION) warnCalibrationIdentityMismatch(cal.recorded, this.calibrationIdentity);
    this.temperatureRaw = cal.temperature;
    this.temperature = cal.temperature.map((t) => clampTemperature(t));
    this.temperatureByOptionsRaw = cal.temperatureByOptions;
    warnUnreachableTemperatureBuckets(cal.temperatureByOptions, "this calibration JSON");
    this.temperatureByOptions = Object.fromEntries(
      Object.entries(cal.temperatureByOptions).map(([k, v]) => [k, clampTemperature(v)]),
    );
    (this as { binningMap: BinningMap | null }).binningMap = cal.binningMap;
    const entries: Array<[string, unknown, number]> = [
      ...cal.temperature.map((t, i) => [`temperature[${i}]`, t, this.temperature[i]] as [string, unknown, number]),
      ...Object.entries(cal.temperatureByOptions).map(
        ([k, v]) => [k, v, this.temperatureByOptions[k]] as [string, unknown, number],
      ),
    ];
    const rejected = entries
      .filter(([, raw, applied]) => temperatureRejected(raw, applied))
      .map(([name, raw, applied]) => `${name}=${pyRepr(raw)} -> ${applied}`);
    if (rejected.length > 0) {
      console.warn(
        `laya: calibration temperatures are invalid or outside [${TEMP_MIN}, ${TEMP_MAX}]; ` +
          `using ${rejected.join(", ")}. Treat confidence from the affected entries as uncalibrated.`,
      );
    }
  }

  /**
   * Evaluate typed questions across one state in a single forward pass.
   *
   * `hooks` / `onPredictStart` / `onPredictEnd` observe or shape the prediction, appended
   * after any hooks installed on the Agent; a start hook may rewrite the state/questions or
   * call `ctx.skip(...)` to short-circuit inference, an end hook may rewrite the results.
   * See hooks.ts. `hooksRaise` overrides the Agent's setting for this call.
   */
  async systemOne(
    state: unknown,
    questions: Record<string, QuestionDef>,
    opts: PredictOptions = {},
  ): Promise<SystemOneResult> {
    return (await this._predictHooked([state], questions, opts))[0];
  }

  private async _predictHooked(
    states: unknown[],
    questions: Record<string, QuestionDef>,
    opts: PredictOptions,
    batched = false,
  ): Promise<SystemOneResult[]> {
    const mcOpt = opts.minConfidence ?? opts.min_confidence;
    const mc = mcOpt !== undefined && mcOpt !== null ? checkMinConfidence(mcOpt) : null;
    // Python's `predict_batch` validates the cap on the entry line, after the threshold and before
    // any hook runs; `system_one` takes no `batch_size`, so only the batch entry does it.
    const batchSize = batched ? checkBatchSize(opts.batchSize) : null;
    const active = defaultsAlreadyRan(opts)
      ? [...this.hooks, ...normaliseHooks(opts.hooks, opts.onPredictStart, opts.onPredictEnd)]
      : composeHooks(this.hooks, opts.hooks, opts.onPredictStart, opts.onPredictEnd);
    const raiseErrors = opts.hooksRaise ?? this.hooksRaise;
    const hooksTimeout = validateHooksTimeout(opts.hooksTimeout ?? this.hooksTimeout);
    const timeoutMs = hooksTimeout === null ? null : hooksTimeout * 1000;
    const ctx = new PredictContext({
      states,
      questions: questions as Record<string, unknown>,
      agent: this,
      maxLen: opts.maxLen ?? null,
      headMaxLen: opts.headMaxLen ?? null,
    });
    try {
      await dispatchAsync(active, "onPredictStart", ctx, { raiseErrors, timeoutMs });
      if (ctx.results === null) {
        if (!Array.isArray(ctx.states)) {
          throw new TypeError(
            "predictBatch expects an array of states; pass a single state to predict()/systemOne().",
          );
        }
        if (!isPlainDict(ctx.questions)) {
          const typeName =
            ctx.questions === null
              ? "NoneType"
              : Array.isArray(ctx.questions)
              ? "list"
              : typeof ctx.questions === "object"
              ? ((ctx.questions as object).constructor?.name ?? "object")
              : typeof ctx.questions;
          throw new TypeError(
            `questions must be a dict of question id -> definition, got ${typeName}`,
          );
        }
        for (const st of ctx.states) {
          if (st === null || st === undefined) {
            throw new TypeError("state must not be None; pass a string, dict, or list");
          }
        }
        const out = await this._systemOneMany(ctx.states, ctx.questions as Record<string, QuestionDef>, {
          maxLen: ctx.maxLen,
          headMaxLen: ctx.headMaxLen,
          batchSize,
          sortByLength: batched && opts.sortByLength === true,
          lang: opts.lang ?? null,
        });
        ctx.results = out as unknown as Record<string, unknown>[];
        ctx.model ??= out[0]?.model ?? null;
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
      if (ctx.results !== null && (!isLongCall(opts) || Array.isArray(ctx.results))) {
        ctx.usage = aggregateUsage(ctx.results);
        applyConfidenceGate(ctx.results as unknown as Record<string, unknown>[], mc);
        recordLongResults(opts, ctx);
      }
      try {
        await dispatchAsync(active, "onPredictEnd", ctx, { raiseErrors, timeoutMs });
      } catch (hookErr) {
        // End hooks run on the failure path too; do not let one mask the real error.
        if (ctx.error === null) throw hookErr;
      }
    }
    finishLongResults(opts, ctx);
    return ctx.results as unknown as SystemOneResult[];
  }

  /** Encode one state into one sequence row per question; the state text is tokenized once. */
  private _encodeItems(
    state: unknown,
    ids: string[],
    internals: InternalQ[],
    maxLen: number,
    headMaxLen: number,
  ): { items: { ids: number[]; markers: number[]; qtype: number }[]; nTokens: number; stats: SequenceStats[] } {
    // The state text is shared by every question and is usually the longest text in the
    // sequence — encode it once and compose the per-question prefixes onto it.
    const stAll = this.tok.encode(serializeState(state).split(this.tok.maskToken).join(" "));
    const items: { ids: number[]; markers: number[]; qtype: number }[] = [];
    const stats: SequenceStats[] = [];
    for (let qi = 0; qi < ids.length; qi++) {
      const qid = ids[qi];
      const q = internals[qi];
      const prefix = buildQuestionPrefix(this.tok, q, maxLen, headMaxLen, q.optionOrder);
      const seq = sequenceWithState(
        prefix,
        stAll,
        this.tok.sepId,
        maxLen,
        Array.isArray(state),
      );
      if (seq.markers.length !== renderOptions(q).length) {
        throw new Error(`question ${qidStr(qid)} options exceed head_max_len=${headMaxLen}`);
      }
      items.push({ ids: seq.ids, markers: seq.markers, qtype: QTYPES[q.t] });
      stats.push(seq.stats);
    }
    return { items, nTokens: items.reduce((a, it) => a + it.ids.length, 0), stats };
  }

  /**
   * Evaluate one shared question schema over many states. Each chunk of up to `batchSize`
   * states is collated into a single encoder+head forward pass; results align with `states`
   * by index. With `sortByLength`, states are ordered by their longest encoded question row inside
   * lookahead windows of eight batches (Python `Agent.predict_batch` parity); results keep input order.
   */
  private async _systemOneMany(
    states: unknown[],
    questions: Record<string, QuestionDef>,
    opts: {
      maxLen?: number | null;
      headMaxLen?: number | null;
      batchSize?: number | null;
      sortByLength?: boolean;
      lang?: string | null;
    } = {},
  ): Promise<SystemOneResult[]> {
    if (states.length === 0) return [];
    const ids = Object.keys(questions ?? {});
    if (ids.length === 0) {
      return states.map(() => ({
        model: "laya-rl-agent",
        answers: {},
        usage: { input_tokens: 0, output_tokens: 0 },
      }));
    }
    const maxLen = opts.maxLen ?? this.maxLen;
    const headMaxLen = opts.headMaxLen ?? this.headMaxLen;
    const internals = ids.map((qid) => {
      checkQuestion(qid, questions[qid]);
      return toInternal(questions[qid]);
    });
    const chunkSize = opts.batchSize && opts.batchSize > 0 ? opts.batchSize : states.length;
    const reorder = opts.sortByLength === true && 1 < chunkSize && chunkSize < states.length;
    // Bound the tokenized lookahead independently of the input size: sort within windows of eight
    // batches, by each state's longest encoded question row (Python `_infer_batch`).
    const windowSize = reorder ? chunkSize * 8 : chunkSize;
    const out: SystemOneResult[] = [];
    for (let wstart = 0; wstart < states.length; wstart += windowSize) {
      const part = states.slice(wstart, wstart + windowSize);
      const encoded = part.map((st) => this._encodeItems(st, ids, internals, maxLen, headMaxLen));
      const order = part.map((_, i) => i);
      if (reorder) {
        const longest = encoded.map((e) => e.items.reduce((m, it) => Math.max(m, it.ids.length), 0));
        order.sort((a, b) => longest[a] - longest[b]);
      }
      const windowOut: (SystemOneResult | null)[] = new Array(part.length).fill(null);
      for (let offset = 0; offset < order.length; offset += chunkSize) {
        const indices = order.slice(offset, offset + chunkSize);
        const chunk = indices.map((i) => part[i]);
        const built = indices.map((i) => encoded[i]);
        const collated = collateItems(built.map((b) => b.items), this.tok.padId);
        if (!collated) throw new Error("no items to collate");
        const batch: Batch = collated;
        const { lastHidden } = await this.provider.runEncoder(batch);
        const { logits, act } = await this.provider.runHead(lastHidden, batch);
        const rows = chunk.length * ids.length;
        if (!Array.isArray(logits) || !Array.isArray(act) || logits.length < rows || act.length < rows) {
          throw new Error("model provider returned fewer output rows than input items");
        }
        for (let s = 0; s < chunk.length; s++) {
          for (let qi = 0; qi < ids.length; qi++) {
            const r = s * ids.length + qi;
            const k = built[s].items[qi].markers.length;
            const logitRow = logits[r] as number[];
            const actRow = act[r] as number[];
            if (
              !Array.isArray(logitRow) || logitRow.length < k ||
              !Array.isArray(actRow) || actRow.length === 0 ||
              logitRow.some((v) => !Number.isFinite(v)) || actRow.some((v) => !Number.isFinite(v))
            ) {
              throw new Error(`model provider returned invalid output for question ${ids[qi]}`);
            }
          }
        }

        let row = 0;
        for (let s = 0; s < chunk.length; s++) {
          const answers: Record<string, SystemAnswer> = {};
          for (let qi = 0; qi < ids.length; qi++) {
            setOwn(answers, ids[qi], this._decodeRow(
              logits[row] as number[],
              // The action head is normalised here, at the model boundary, as `laya/agent.py`'s
              // `_forward` (agent.py:1329) and `laya/onnx_agent.py` (onnx_agent.py:805) do: the decode
              // layer's contract -- the Java decoder's `actionProbabilities`, and the `act` rows in
              // `laya-java/fixtures/decode.json` -- is a probability row. Softmaxing it a second time
              // inside `_decodeRow` reported 0.6899 for the row `[0.9, 0.1]`, where the reference
              // reports 0.9.
              softmax((act[row] as number[]) ?? [1, 0]),
              internals[qi],
              built[s].items[qi].markers.length,
              opts.lang ?? null,
            ));
            row++;
          }
          // How much of the state actually reached the encoder. Truncation is a token budget, so it
          // moves with maxLen, headMaxLen and each question's rendered head — a caller cannot infer
          // it from the length of the state it sent (issue #174, Python #181 parity).
          const st = built[s].stats;
          const dropped = st.reduce((a, x) => Math.max(a, x.state_tokens_dropped), 0);
          // Only when a question actually lost options to the head budget, as Python's
          // `Agent.predict_batch` does: an answer chosen from 42 distinguishable spans of 58 has a
          // ceiling the caller cannot otherwise see.
          const collapsed = collapsedOptions(ids, st);
          windowOut[indices[s]] = {
            model: "laya-rl-agent",
            answers,
            usage: {
              input_tokens: built[s].nTokens,
              output_tokens: 0,
              state_tokens: st[0]?.state_tokens ?? 0,
              state_tokens_dropped: dropped,
              truncated: dropped > 0,
              truncated_questions: ids.filter((_, qi) => st[qi].truncated),
              ...(Object.keys(collapsed).length ? { options: collapsed } : {}),
            },
          };
        }
      }
      out.push(...(windowOut as SystemOneResult[]));
    }
    return out;
  }

  /**
   * Decode one head row into the answer for its question. `actRow` is the model boundary's
   * normalised action-probability row, so its first entry is the reported `act_probability` --
   * exactly what `Agent._decode_answers` reads as `act[r, 0]`.
   */
  private _decodeRow(
    logitsRow: number[],
    actRow: number[],
    q: InternalQ,
    k: number,
    lang: string | null = null,
  ): SystemAnswer {
    const qt = QTYPES[q.t];
    const bucket = tempBucket(qt, k);
    // Python parity (_decode_answers): a matching lang override replaces the scale
    // wholesale — its own temperature_by_options first, then its 3-slot temperature —
    // so an override without buckets intentionally ignores the base per-bucket entries.
    const langCfg = lang ? this.langTemperatures[lang.split("-")[0].toLowerCase()] : undefined;
    const scale = langCfg
      ? (langCfg.temperatureByOptions[bucket] ?? langCfg.temperature[qt] ?? 1.0)
      : (this.temperatureByOptions[bucket] ?? this.temperature[qt] ?? 1.0);
    const z = logitsRow.slice(0, k).map((v) => v / scale);
    // The row comes back in slot order and everything below indexes by option, so invert it
    // here -- `p.argmax()`/`keys[best]`, `i * p[i]` and `p[1]` are all option-indexed. Same
    // position as `laya/agent.py:1350`, immediately after the softmax.
    const p = unpermuteProbs(softmax(z), q.optionOrder);
    // Read, not re-normalised: the row arrives as probabilities. The `slice(0, Math.max(2, ...))`
    // this replaces could only pad an Act row that validation had already refused for being empty.
    const ext = { act_probability: r4(actRow[0]) };
    // Same quantity on every question type (max(p)), so callers can gate across types on
    // one number; `confidence` stays as-is for existing callers (entropy for choice/score).
    // Histogram-binning recalibration (issue #871, Python parity) recalibrates ans_raw
    // per temp_bucket unless a language override is active.
    const ansRaw = answerConfidence(p);
    const langOverride = Boolean(lang && lang.split("-")[0].toLowerCase() in this.langTemperatures);
    const ansConf = r4(
      this.binningMap && !langOverride
        ? applyBinningMap(ansRaw, bucket, this.binningMap)
        : ansRaw,
    );
    if (q.t === "choice") {
      const keys = choiceEntries(q.crit).map(([k]) => k);
      let best = 0;
      for (let i = 1; i < p.length; i++) if (p[i] > p[best]) best = i;
      return {
        type: "choice",
        choice: keys[best],
        probabilities: Object.fromEntries(keys.map((kk, i) => [kk, r4(p[i] ?? 0)])),
        confidence: r4(confidenceFromProbs(p)),
        answer_confidence: ansConf,
        action: ext,
      };
    }
    if (q.t === "score") {
      const exp = p.reduce((a, v, i) => a + i * v, 0);
      return {
        type: "score",
        score: r4(exp),
        // `renderCriterion`, not the raw `c`: a legend maps an index to the TEXT of a level, and
        // the keys are already strings. A numeric scale written directly used to come back with
        // the caller's own JSON types (`{"0": 1}`), so a client that reads a level as a string
        // had to handle a number, a boolean and null as well -- and `{"0": null}` is not even
        // parseable by a Jev client (#302). Same change as the Python `agent.py` and
        // `onnx_agent.py` legends, so the two runtimes return the same value types.
        legend: Object.fromEntries(
          (q.crit as unknown[]).map((c, i) => [String(i), renderCriterion(c)]),
        ),
        probabilities: Object.fromEntries(p.map((v, i) => [String(i), r4(v)])),
        confidence: r4(confidenceFromProbs(p)),
        answer_confidence: ansConf,
        action: ext,
      };
    }
    const pt = p[1] ?? 0;
    return {
      type: "noul",
      noul: r4(pt),
      confidence: r4(Math.max(pt, 1 - pt)),
      // over two options max(p_true, 1 - p_true) is max(p): identical to confidence here
      answer_confidence: ansConf,
      action: ext,
    };
  }

  async predict(
    state: unknown,
    questions: Record<string, QuestionDef>,
    opts: PredictOptions = {},
  ): Promise<SystemOneResult> {
    return this.systemOne(state, questions, opts);
  }
  /**
   * Evaluate the same questions over many states, packing each chunk of up to
   * `opts.batchSize` states into one shared forward pass (Python `Agent.predict_batch`
   * parity). This is the throughput path: `systemOne`/`predict` run one state per forward
   * pass, which leaves most of the batch dimension idle on GPU. Results align with
   * `states` by index and are identical in shape to `systemOne`'s output.
   *
   * `opts.maxLen` / `opts.headMaxLen` override the agent config for this call; a start
   * hook may also set `ctx.maxLen` / `ctx.headMaxLen` or call `ctx.skip(results)`.
   * `opts.sortByLength` is Python's `sort_by_length`: states are grouped by encoded length inside
   * windows of eight batches, needs `batchSize` above one and below `states.length`, and results
   * keep input order. `batchSize` must be an integer count (`checkBatchSize`); `null`, `0` and a
   * negative integer mean no cap.
   */
  async predictBatch(
    states: unknown[],
    questions: Record<string, QuestionDef>,
    opts: PredictOptions = {},
  ): Promise<SystemOneResult[]> {
    return this._predictHooked(states, questions, opts, true);
  }

  /** Scan overlapping token windows locally and keep each question's strongest answer.
   * Attribution refers to the original candidate token slice; decoding and re-encoding can
   * change its length. Confidence belongs to the winning window, not the whole document.
   * Agent hooks wrap one batch of windows. A hook budget change is checked after inference.
   */
  async predictLong(
    state: unknown,
    questions: Record<string, QuestionDef>,
    opts: LongPredictOptions = {},
  ): Promise<LongResult> {
    return predictLong(this, state, questions, opts);
  }

  /**
   * Answer `state` against a JSON schema (or explicit `opts.questions`) and return typed
   * values — see `structured.ts`. Pass exactly one of `schema` or `opts.questions`; other
   * options are forwarded to `predict`.
   */
  async decide(
    state: unknown,
    schema: unknown,
    opts: DecideOptions & PredictOptions & { returnDetails: true },
  ): Promise<DecisionResult>;
  async decide(
    state: unknown,
    schema?: unknown,
    opts?: DecideOptions & PredictOptions,
  ): Promise<Record<string, unknown>>;
  async decide(
    state: unknown,
    schema?: unknown,
    opts: DecideOptions & PredictOptions = {},
  ): Promise<Record<string, unknown> | DecisionResult> {
    return decide(this, state, schema, opts);
  }

  /**
   * Answer many states against one schema in one batched call, in input order.
   *
   * The throughput form of `decide`: the schema is planned once and evaluated
   * over every state through `predictBatch` (shared forward passes, results in input order).
   * See `structured.ts`.
   */
  async decideBatch(
    states: unknown[],
    schema: unknown,
    opts: DecideBatchOptions & PredictOptions & { returnDetails: true },
  ): Promise<DecisionResult[]>;
  async decideBatch(
    states: unknown[],
    schema?: unknown,
    opts?: DecideBatchOptions & PredictOptions,
  ): Promise<Record<string, unknown>[]>;
  async decideBatch(
    states: unknown[],
    schema?: unknown,
    opts: DecideBatchOptions & PredictOptions = {},
  ): Promise<Record<string, unknown>[] | DecisionResult[]> {
    return decideBatch(this, states, schema, opts);
  }

  static async load(
    modelDirOrRepo: string,
    opts?: {
      device?: string;
      subfolder?: string | null;
      localDir?: string;
      token?: string | null;
      numThreads?: number;
      /** Per-language temperature overrides; see AgentOptions.lang_temperatures. */
      lang_temperatures?: AgentOptions["lang_temperatures"];
      /** A parsed calibration file; see AgentOptions.calibration. */
      calibration?: unknown;
      /** Optional commit SHA/branch/tag to fetch; omitted uses the Hub default and existing cache. */
      revision?: string | null;
      /**
       * Opt-in `{artifact name: SHA-256 hexdigest}` check before any artifact is parsed
       * or executed. A missing artifact or digest mismatch throws and loading is refused.
       */
      expectedSha256?: Record<string, string>;
      signal?: AbortSignal | null;
      onProgress?: ((done: number, total: number, file: string) => void) | null;
    },
  ): Promise<Agent> {
    const sub = opts?.subfolder ?? null;
    const isBrowser =
      typeof (globalThis as unknown as { window?: unknown }).window !== "undefined";
    let cfg: AgentCfg = {};
    let tokenizerJson: unknown | null = null;
    let dir = opts?.localDir ?? modelDirOrRepo;
    let revision: string | null = null;
    let provider: SessionProvider;
    if (isBrowser) {
      const { loadWebBundle, createWebProvider } = await import("./providers.js");
      const bundle = await loadWebBundle(modelDirOrRepo, {
        subfolder: sub,
        revision: opts?.revision,
        expectedSha256: opts?.expectedSha256,
        signal: opts?.signal,
        onProgress: opts?.onProgress,
      });
      cfg = bundle.cfg;
      tokenizerJson = bundle.tokenizerJson;
      dir = bundle.dir;
      revision = bundle.revision;
      provider = await createWebProvider(dir, {
        signal: opts?.signal,
        onProgress: opts?.onProgress,
        numThreads: opts?.numThreads,
        expectedSha256: opts?.expectedSha256,
      });
    } else {
      const { loadNodeBundle, createNodeProvider } = await import("./providers.js");
      const bundle = await loadNodeBundle(modelDirOrRepo, {
        subfolder: sub,
        localDir: opts?.localDir,
        token: opts?.token,
        revision: opts?.revision,
        expectedSha256: opts?.expectedSha256,
        signal: opts?.signal,
        onProgress: opts?.onProgress,
      });
      cfg = bundle.cfg;
      tokenizerJson = bundle.tokenizerJson;
      dir = bundle.dir;
      revision = bundle.revision;
      provider = await createNodeProvider(dir, {
        device: opts?.device, numThreads: opts?.numThreads, expectedSha256: opts?.expectedSha256,
      });
    }
    if (!tokenizerJson) {
      throw new Error(
        `Incompatible model: tokenizer.json is missing or invalid in ${JSON.stringify(dir)}`,
      );
    }
    let tok: TokenizerLike;
    try {
      const parsed = tokenizerFromHF(tokenizerJson);
      if (!parsed) throw new Error("unsupported tokenizer.json format");
      tok = parsed;
    } catch (error) {
      throw new Error(
        `Incompatible model: tokenizer.json is missing or invalid in ${JSON.stringify(dir)}: ${String(error)}`,
      );
    }
    return new Agent({
      provider, tok, cfg, revision, lang_temperatures: opts?.lang_temperatures, calibration: opts?.calibration,
      modelIdOrPath: modelDirOrRepo, subfolder: sub,
    });
  }
}
