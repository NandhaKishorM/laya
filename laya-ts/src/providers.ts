import { pyJsonLoads, pyRepr, pyStrip } from "./common.js";

/** ONNX session shim: Node (onnxruntime-node) + browser (onnxruntime-web).
 * Lazy imports only — unit tests with a fake provider never touch onnxruntime. */
import { refuseUnsupportedOptionLayout } from "./common.js";

/** Opt-in reviewed commit SHAs of the published checkpoints (mirror of laya/revisions.py).
 * They are not applied implicitly, so existing Hub/offline caches keep working. */
export const PINNED_REVISIONS: Record<string, string> = {
  "convaiinnovations/laya": "55cf4c4ebb4ebe31b2550e8bdf3bd21b99753851",
  "convaiinnovations/laya-multilingual": "e4e9ddf21a7b1903b7acffd8814ad4307bf63a67",
  "convaiinnovations/laya-typed-decisions": "1a793eb568e6718f15941d08f85432581df534e3",
};

/** The word `LAYA_REVISION` / `revision=` use for "the reviewed SHA of the repository being loaded". */
export const REVIEWED = "reviewed";

/** An environment variable, or undefined where there is no `process` (browsers). */
function readEnv(name: string): string | undefined {
  try {
    return typeof process !== "undefined" ? process.env?.[name] : undefined;
  } catch {
    return undefined;
  }
}

/** Python's `str(v)` for a digest value: a string as itself, anything else as its repr. */
function pyStr(v: unknown): string {
  return typeof v === "string" ? v : pyRepr(v);
}

/** The reviewed SHA for `repoOrId`, matching repo ids case-insensitively (revisions._reviewed_pin). */
function reviewedPin(repoOrId: string): string | null {
  if (Object.prototype.hasOwnProperty.call(PINNED_REVISIONS, repoOrId)) return PINNED_REVISIONS[repoOrId];
  const wanted = repoOrId.toLowerCase();
  for (const [repo, sha] of Object.entries(PINNED_REVISIONS)) {
    if (repo.toLowerCase() === wanted) return sha;
  }
  return null;
}

/**
 * Pick the revision to download (revisions.resolve_revision). The argument and `LAYA_REVISION` are
 * both stripped and a truthy argument wins, so a blank one ("   ") suppresses the environment.
 * `reviewed` looks the repo up in `PINNED_REVISIONS`, case-insensitively, and refuses an unknown one.
 */
export function resolveRevision(repoOrId: string, revision?: string | null): string | null {
  const value = pyStrip(String(revision || readEnv("LAYA_REVISION") || ""));
  if (!value) return null;
  if (value === REVIEWED) {
    const pinned = reviewedPin(repoOrId);
    if (pinned === null) {
      if (revision) {
        throw new Error(
          `laya: revision= asked for 'reviewed', but ${pyRepr(repoOrId)} has no reviewed SHA in ` +
            "PINNED_REVISIONS; pass a commit, branch or tag in revision= instead",
        );
      }
      throw new Error(
        `laya: LAYA_REVISION=reviewed, but ${pyRepr(repoOrId)} has no reviewed SHA in ` +
          "PINNED_REVISIONS; set LAYA_REVISION to a commit or unset it",
      );
    }
    return pinned;
  }
  return value;
}

/** SHA-256 hex via Web Crypto (browsers and modern Node expose globalThis.crypto). */
async function sha256Hex(data: ArrayBuffer | Uint8Array): Promise<string> {
  const subtle = (globalThis as { crypto?: { subtle?: any } }).crypto?.subtle;
  if (!subtle) {
    throw new Error("laya-ts: SHA-256 verification requires Web Crypto (globalThis.crypto.subtle)");
  }
  const digest = await subtle.digest("SHA-256", data);
  return Array.from(new Uint8Array(digest as ArrayBuffer), (b) => b.toString(16).padStart(2, "0")).join("");
}

/** Python's `ntpath.splitdrive(part)[0]` is non-empty: a second character of ":". */
function hasDrive(part: string): boolean {
  return Array.from(part)[1] === ":";
}

/** Reject absolute, escaping or drive-anchored digest paths before they ever reach the filesystem. */
function normaliseDigestPath(rel: string): string {
  const raw = String(rel).replace(/\\/g, "/");
  if (raw.startsWith("/") || /^[^/]:\//u.test(raw)) {
    throw new Error(`laya: unsafe absolute path in expected digests: ${pyRepr(rel)}`);
  }
  const norm = raw;
  if (!norm || norm === ".." || norm.startsWith("../") || norm.includes("/../")) {
    throw new Error(`laya: unsafe path in expected digests: ${pyRepr(rel)}`);
  }
  // `C:evil` is not absolute, but ntpath.join resets to the drive the moment one appears.
  if (norm.split("/").some(hasDrive)) {
    throw new Error(`laya: unsafe drive-anchored path in expected digests: ${pyRepr(rel)}`);
  }
  return norm;
}

/**
 * Refuse a pin that could never verify anything. A number, boolean, bare digest string or
 * array reads back no artifact keys, so the loaders below would silently skip the integrity
 * check they were asked to perform. `undefined`/`null` stays the documented "not asked for".
 */
function assertDigestMap(expected: unknown): void {
  if (expected === undefined || expected === null) return;
  if (typeof expected !== "object" || Array.isArray(expected)) {
    throw new Error("expected_sha256 must be a mapping of artifact paths to digests");
  }
}

/**
 * `LAYA_SHA256_DIGESTS` as `verify_digests` reads it when no map was passed: undefined when unset
 * or blank, the parsed map otherwise. Not JSON refuses with the variable's own text; JSON that is
 * not an object refuses as any other non-mapping pin does. Never reads `process` in a browser.
 */
function digestsFromEnvVar(): Record<string, unknown> | undefined {
  const raw = pyStrip(readEnv("LAYA_SHA256_DIGESTS") ?? "");
  if (!raw) return undefined;
  let parsed: unknown;
  try {
    parsed = pyJsonLoads(raw);
  } catch {
    throw new Error("LAYA_SHA256_DIGESTS must be a JSON object of artifact->sha256");
  }
  if (parsed === null || typeof parsed !== "object" || Array.isArray(parsed)) {
    throw new Error("expected_sha256 must be a mapping of artifact paths to digests");
  }
  return parsed as Record<string, unknown>;
}

/** The digest map a loader enforces: the one passed, else `LAYA_SHA256_DIGESTS` (`{}` masks it). */
function effectiveDigests(expected: Record<string, string> | null | undefined): Record<string, string> | undefined {
  assertDigestMap(expected);
  return expected ?? (digestsFromEnvVar() as Record<string, string> | undefined);
}

function digestMismatch(rel: string, want: unknown, got: string): Error {
  return new Error(
    `laya: SHA-256 mismatch for ${rel}: expected ${pyStr(want)}, got ${got}. The artifact does ` +
      "not match the reviewed digest; refusing to load it.",
  );
}

/** Raised when a digest names a file that is not there (Python's FileNotFoundError). */
export class DigestFileNotFoundError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "FileNotFoundError";
  }
}

/** Verify `data` against expectedSha256[rel]; artifacts not listed are left unchecked. */
async function expectDigest(
  rel: string,
  data: ArrayBuffer | Uint8Array,
  expected: Record<string, string>,
): Promise<void> {
  const want = expected[rel] ?? expected[normaliseDigestPath(rel)];
  if (want === undefined) return;
  const got = await sha256Hex(data);
  if (got.toLowerCase() !== pyStr(want).trim().toLowerCase()) throw digestMismatch(rel, want, got);
}

/**
 * Verify SHA-256 digests of files under `modelDir` against {relpath: hexdigest}
 * (revisions.verify_digests). `expected` null/undefined falls back to `LAYA_SHA256_DIGESTS`; `{}`
 * masks it. Runs before any weight is parsed. Node only: it reads the filesystem.
 */
export async function verifyDigests(
  modelDir: string,
  expected?: Record<string, string> | null,
  onnxPath?: string | null,
): Promise<void> {
  const map = effectiveDigests(expected);
  if (map === undefined) return;
  const fs: typeof import("node:fs/promises") = await import("node:fs/promises");
  const path: typeof import("node:path") = await import("node:path");
  const { createHash } = await import("node:crypto");
  for (const [rel, want] of Object.entries(map)) {
    let file: string;
    if ((rel === "onnx" || rel === "onnx_path") && onnxPath) {
      file = onnxPath;
    } else {
      file = path.join(modelDir, normaliseDigestPath(rel));
    }
    let buf: Uint8Array;
    // One handle for the check and the read, so the file verified is the file that was checked.
    let handle: import("node:fs/promises").FileHandle | undefined;
    try {
      handle = await fs.open(file, "r");
      if (!(await handle.stat()).isFile()) throw new Error("not a file");
      buf = new Uint8Array(await handle.readFile());
    } catch {
      await handle?.close().catch(() => {});
      throw new DigestFileNotFoundError(`laya: cannot verify ${pyRepr(rel)}: no such file under ${modelDir}`);
    }
    await handle?.close();
    const got = createHash("sha256").update(buf).digest("hex");
    if (got.toLowerCase() !== pyStr(want).trim().toLowerCase()) throw digestMismatch(rel, want, got);
  }
}

export interface Batch {
  inputIds: number[][];
  attentionMask: number[][];
  markerPos: number[][];
  markerMask: boolean[][];
  qtype: number[];
}

export interface SessionProvider {
  runEncoder(batch: Batch): Promise<{ lastHidden: number[][][] }>;
  runHead(hidden: number[][][] | unknown, batch: Batch): Promise<{ logits: number[][]; act: number[][] }>;
}

function toNested(data: ArrayLike<number | bigint | boolean>, dims: number[]): any {
  // Single-pass copy + precomputed steps; no per-node slice/reduce.
  let total = 1;
  for (const d of dims) total *= d;
  const flat = new Array(total);
  for (let i = 0; i < total; i++) {
    const v = (data as any)[i];
    flat[i] = typeof v === "bigint" ? Number(v) : v;
  }
  if (dims.length === 0) return flat[0];
  const steps: number[] = new Array(dims.length);
  for (let d = 0; d < dims.length; d++) {
    let s = 1;
    for (let k = d + 1; k < dims.length; k++) s *= dims[k];
    steps[d] = s;
  }
  const rec = (d: number, off: number): any => {
    if (d === dims.length - 1) return flat.slice(off, off + dims[d]);
    const out: any[] = new Array(dims[d]);
    for (let i = 0; i < dims[d]; i++) out[i] = rec(d + 1, off + i * steps[d]);
    return out;
  };
  return rec(0, 0);
}

function i64(ort: any, arr: number[] | number[][], dims: number[]): any {
  // Rank <= 2 by construction; direct loop avoids flat(Infinity) intermediates.
  const out = new BigInt64Array(dims.reduce((a, b) => a * b, 1));
  let p = 0;
  if (Array.isArray((arr as any)[0])) {
    for (const row of arr as number[][]) for (const v of row) out[p++] = BigInt(Math.trunc(v));
  } else {
    for (const v of arr as number[]) out[p++] = BigInt(Math.trunc(v));
  }
  return new ort.Tensor("int64", out, dims);
}

/** Encoder feeds: input_ids + attention_mask (int64). */
export function feed(ort: any, b: Batch): Record<string, any> {
  const n = b.inputIds.length;
  let L = 1;
  for (const r of b.inputIds) if (r.length > L) L = r.length;
  return {
    input_ids: i64(ort, b.inputIds, [n, L]),
    attention_mask: i64(ort, b.attentionMask, [n, L]),
  };
}

/** Head feeds: encoder hidden + marker_pos/mask + qtype. */
export function feedHead(ort: any, hidden: number[][][] | any, b: Batch): Record<string, any> {
  const n = b.markerPos.length;
  let k = 1;
  for (const r of b.markerPos) if (r.length > k) k = r.length;
  // Direct flatten into typed arrays; no flat(Infinity)+map intermediates.
  const nH = (hidden as any).length ?? n;
  const S = (hidden as any)[0]?.length ?? 1;
  const Hd = (hidden as any)[0]?.[0]?.length ?? 1;
  const flatH = new Float32Array(nH * S * Hd);
  let p = 0;
  for (let i = 0; i < nH; i++) {
    const bi = (hidden as any)[i] ?? [];
    for (let j = 0; j < S; j++) {
      const hj = bi[j] ?? [];
      for (let h = 0; h < Hd; h++) flatH[p++] = Number(hj[h] ?? 0);
    }
  }
  const H = new ort.Tensor("float32", flatH, [nH, S, Hd]);
  // Pad/trim mask rows to S so the mask always matches hidden_states even
  // if a caller passes unpadded rows.
  const maskRows = b.attentionMask.map((r) => {
    const row = r.slice(0, S);
    while (row.length < S) row.push(0);
    return row;
  });
  return {
    hidden_states: H,
    marker_pos: i64(ort, b.markerPos, [n, k]),
    marker_mask: new ort.Tensor("bool", (() => {
      const out = new Uint8Array(n * k);
      let q = 0;
      for (const row of b.markerMask as unknown as boolean[][])
        for (let j = 0; j < k; j++) out[q++] = row[j] ? 1 : 0;
      return out;
    })(), [n, k]),
    qtype: i64(ort, b.qtype.map((v) => [v]), [n, 1]),
    // Padding mask for the head transformer (py DecisionModel.forward).
    // Without it, batch mates of unequal length corrupt each other's markers.
    attention_mask: i64(ort, maskRows, [n, S]),
  };
}

function pickOutput(out: Record<string, any>, names: string[]): any {
  for (const n of names) if (out[n] !== undefined) return out[n];
  const vals = Object.values(out);
  return vals[0];
}

export interface ProviderOptions {
  device?: string;
  numThreads?: number;
  /** Opt-in {artifact name: SHA-256 hexdigest} check for fetched ONNX files (web). */
  expectedSha256?: Record<string, string>;
  signal?: AbortSignal | null;
  onProgress?: ((done: number, total: number, file: string) => void) | null;
}

function applyNumThreads(ort: any, numThreads?: number): void {
  try {
    const raw =
      numThreads ??
      (typeof process !== "undefined" ? Number((process as any).env?.["LAYA_THREADS"]) : NaN);
    if (Number.isFinite(raw) && (raw as number) > 0 && ort?.env) {
      ort.env.numThreads = Math.trunc(raw as number);
    }
  } catch {
    /* best-effort only */
  }
}

function isOomError(e: unknown): boolean {
  const m = String((e as any)?.message ?? e).toLowerCase();
  return m.includes("memory") || m.includes("cuda") || m.includes("out of memory") || m.includes("oom");
}

const CACHE_KEY = "laya-ts";
const TOKENIZER_CANDIDATES = ["tokenizer.json", "tokenizer/tokenizer.json"];

// A cancelled transfer must not turn into a retry, an offline hit or a missing file.
function rethrowAbort(error: unknown, signal?: AbortSignal | null): void {
  signal?.throwIfAborted();
  if ((error as Error)?.name === "AbortError") throw error;
}

function retryDelay(ms: number, signal?: AbortSignal | null): Promise<void> {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", cancel);
      resolve();
    }, ms);
    function cancel() {
      clearTimeout(timer);
      reject(signal?.reason);
    }
    signal?.addEventListener("abort", cancel, { once: true });
  });
}

/** fetch with 2 retries on network errors + 429/5xx; 404s fail fast. */
async function fetchWithRetry(url: string, init?: RequestInit, retries = 2): Promise<Response> {
  const signal = init?.signal;
  for (let attempt = 0; ; attempt++) {
    signal?.throwIfAborted();
    if (attempt > 0) {
      await retryDelay(100 * attempt, signal);
      signal?.throwIfAborted();
    }
    try {
      const res = await fetch(url, init);
      const retryable = res.status === 429 || res.status >= 500;
      if (res.ok || !retryable || attempt >= retries) return res;
    } catch (e) {
      rethrowAbort(e, signal);
      if (attempt >= retries) throw e;
    }
  }
}

/** Online-first fetch: try network, cache on success, fall back to CacheStorage. */
async function fetchArrayBuffer(
  url: string,
  opts?: { signal?: AbortSignal | null; onHeaders?: (response: Response) => void },
): Promise<ArrayBuffer> {
  const signal = opts?.signal;
  signal?.throwIfAborted();
  let cache: Cache | undefined;
  let hit: Response | undefined;
  try {
    cache = await globalThis.caches?.open(CACHE_KEY);
    hit = await cache?.match(url);
  } catch {
    /* CacheStorage may be blocked, including access to the property itself. */
  }

  try {
    const res = await fetchWithRetry(url, { signal });
    signal?.throwIfAborted();
    opts?.onHeaders?.(res);
    if (!res.ok) throw new Error(`fetch failed for ${url}: ${res.status}`);
    if (cache) {
      try {
        await cache.put(url, res.clone());
      } catch {
        /* cache full/blocked: still return network bytes */
      }
      signal?.throwIfAborted();
    }
    const buf = await res.arrayBuffer();
    signal?.throwIfAborted();
    return buf;
  } catch (e) {
    rethrowAbort(e, signal);
    if (hit) {
      try {
        const buf = await hit.arrayBuffer();
        signal?.throwIfAborted();
        return buf;
      } catch (cacheError) {
        rethrowAbort(cacheError, signal);
        // If the cached response is unreadable, keep the original network error.
      }
    }
    throw e;
  }
}

export interface NodeBundle {
  dir: string;
  cfg: any;
  tokenizerJson: unknown | null;
  /** Commit SHA the artifacts came from (pinned/requested, or the hub's `x-repo-commit`); null for local dirs. */
  revision: string | null;
}

export async function loadNodeBundle(
  modelDirOrRepo: string,
  opts?: {
    subfolder?: string | null;
    localDir?: string;
    token?: string | null;
    revision?: string | null;
    expectedSha256?: Record<string, string>;
    signal?: AbortSignal | null;
    onProgress?: ((done: number, total: number, file: string) => void) | null;
  },
): Promise<NodeBundle> {
  assertDigestMap(opts?.expectedSha256);
  const fs: typeof import("node:fs/promises") = await import("node:fs/promises");
  const path: typeof import("node:path") = await import("node:path");
  const os: typeof import("node:os") = await import("node:os");
  const sub = opts?.subfolder ?? null;
  let dir = opts?.localDir ?? modelDirOrRepo;
  let resolvedRevision: string | null = null;
  try {
    const st = await fs.stat(sub ? path.join(dir, sub) : dir);
    if (st.isDirectory()) dir = sub ? path.join(dir, sub) : dir;
    else dir = path.dirname(dir);
  } catch {
    // An explicit revision joins the cache key so differently-pinned artifacts never collide;
    // otherwise the existing Hub-default cache is reused.
    const revision = resolveRevision(modelDirOrRepo, opts?.revision);
    resolvedRevision = revision;
    const cache = path.join(
      os.homedir(),
      ".cache",
      "laya-ts",
      "hf",
      modelDirOrRepo.replace(/\//g, "__"),
      sub ?? "root",
      ...(revision && revision !== "main" ? [revision] : []),
    );
    await fs.mkdir(cache, { recursive: true });
    const token =
      opts?.token ?? (typeof process !== "undefined" ? (process as any).env?.["HF_TOKEN"] : undefined);
    const files = ["rl_agent_config.json", "tokenizer.json", "tokenizer/tokenizer.json", "encoder.onnx", "head.onnx"];
    let done = 0;
    for (const f of files) {
      try {
        await fs.stat(path.join(cache, f));
      } catch {
        const url = `https://huggingface.co/${modelDirOrRepo}/resolve/${revision ?? "main"}/${sub ? sub + "/" : ""}${f}`;
        const res = await fetchWithRetry(
          url,
          {
            ...(token ? { headers: { Authorization: `Bearer ${token}` } } : {}),
            signal: opts?.signal ?? undefined,
          },
        );
        const commit = res.headers?.get?.("x-repo-commit");
        if (commit) resolvedRevision = commit;
        if (!res.ok) {
          if (f === "rl_agent_config.json") {
            throw new Error(
              `Incompatible model: ${JSON.stringify(modelDirOrRepo)} does not contain 'rl_agent_config.json'.`,
            );
          }
          continue;
        }
        const target = path.join(cache, f);
        await fs.mkdir(path.dirname(target), { recursive: true });
        // Write-then-rename so an interrupted download never leaves a truncated
        // artifact that later loads treat as complete.
        const tmp = `${target}.tmp-${typeof process !== "undefined" ? process.pid : 0}`;
        await fs.writeFile(tmp, new Uint8Array(await res.arrayBuffer()));
        await fs.rename(tmp, target);
      }
      done++;
      opts?.onProgress?.(done, files.length, f);
    }
    dir = cache;
  }
  // Opt-in integrity check over the resolved directory (covers local dirs, warm cache,
  // and fresh downloads alike) before any artifact is parsed or executed.
  await verifyDigests(dir, opts?.expectedSha256);
  let cfg: any = {};
  try {
    cfg = JSON.parse(await fs.readFile(path.join(dir, "rl_agent_config.json"), "utf8"));
  } catch {
    throw new Error(
      `Incompatible model: ${JSON.stringify(modelDirOrRepo)} does not contain 'rl_agent_config.json'.`,
    );
  }
  // As Python's ONNX agent does right after reading the config, before any graph is opened.
  refuseUnsupportedOptionLayout(cfg);
  let tokenizerJson: unknown | null = null;
  for (const candidate of TOKENIZER_CANDIDATES) {
    try {
      tokenizerJson = JSON.parse(await fs.readFile(path.join(dir, candidate), "utf8"));
      break;
    } catch {
      // Try the next supported Hugging Face layout.
    }
  }
  return { dir, cfg, tokenizerJson, revision: resolvedRevision };
}

export interface WebBundle {
  dir: string;
  cfg: any;
  tokenizerJson: unknown | null;
  /** Pinned/requested commit SHA, if any (full-URL sources have no implicit revision). */
  revision: string | null;
}

// Scanning from the ends avoids quadratic backtracking over interior slash runs.
function trimSlashes(value: string, leading = false): string {
  let start = 0;
  let end = value.length;
  if (leading) while (start < end && value[start] === "/") start++;
  while (end > start && value[end - 1] === "/") end--;
  return value.slice(start, end);
}

function baseUrlFor(repoOrUrl: string, subfolder?: string | null, revision?: string | null): string {
  const sub = subfolder ? `/${trimSlashes(subfolder, true)}` : "";
  if (/^[a-zA-Z][a-zA-Z0-9+.-]*:\/\//.test(repoOrUrl)) {
    return `${trimSlashes(repoOrUrl)}${sub}`;
  }
  return `https://huggingface.co/${repoOrUrl}/resolve/${revision ?? "main"}${sub}`;
}

export async function loadWebBundle(
  repoOrUrl: string,
  opts?: {
    subfolder?: string | null;
    revision?: string | null;
    expectedSha256?: Record<string, string>;
    signal?: AbortSignal | null;
    onProgress?: ((done: number, total: number, file: string) => void) | null;
  },
): Promise<WebBundle> {
  const expectedSha256 = effectiveDigests(opts?.expectedSha256);
  const revision = resolveRevision(repoOrUrl, opts?.revision);
  const base = baseUrlFor(repoOrUrl, opts?.subfolder ?? null, revision);
  let reportedRevision = revision;
  const fetchVerifiedJson = async (rel: string): Promise<unknown> => {
    const buf = await fetchArrayBuffer(`${base}/${rel}`, {
      signal: opts?.signal ?? undefined,
      onHeaders: (response) => {
        const commit = response.headers?.get?.("x-repo-commit");
        if (commit) reportedRevision = commit;
      },
    });
    if (expectedSha256) await expectDigest(rel, buf, expectedSha256);
    opts?.signal?.throwIfAborted();
    return JSON.parse(new TextDecoder().decode(buf));
  };
  let cfg: any;
  try {
    cfg = await fetchVerifiedJson("rl_agent_config.json");
  } catch (e) {
    if (e instanceof Error && e.message.startsWith("laya: SHA-256 mismatch")) throw e;
    rethrowAbort(e, opts?.signal);
    throw new Error(`Incompatible model: ${JSON.stringify(repoOrUrl)} does not contain 'rl_agent_config.json'.`);
  }
  refuseUnsupportedOptionLayout(cfg);
  opts?.onProgress?.(1, 2, "rl_agent_config.json");
  let tokenizerJson: unknown | null = null;
  for (const candidate of TOKENIZER_CANDIDATES) {
    try {
      tokenizerJson = await fetchVerifiedJson(candidate);
      break;
    } catch (e) {
      if (e instanceof Error && e.message.startsWith("laya: SHA-256 mismatch")) throw e;
      rethrowAbort(e, opts?.signal);
      // Try the next supported Hugging Face layout.
    }
  }
  opts?.onProgress?.(2, 2, "tokenizer.json");
  return { dir: base, cfg, tokenizerJson, revision: reportedRevision };
}

export async function createNodeProvider(
  modelDir: string,
  opts?: ProviderOptions,
): Promise<SessionProvider> {
  const expectedSha256 = effectiveDigests(opts?.expectedSha256);
  const fs: typeof import("node:fs/promises") = await import("node:fs/promises");
  const path: typeof import("node:path") = await import("node:path");
  // Verify the artifacts and their digests BEFORE importing the native runtime. `onnxruntime-node`
  // is an optional dependency, so a caller that names a bad or missing artifact must still get that
  // error on a machine where npm skipped the native module; importing it first masked the digest
  // check with `Cannot find package 'onnxruntime-node'` (an intermittent `laya-ts` CI failure). A
  // mismatch also should not pay for loading the runtime.
  for (const f of ["encoder.onnx", "head.onnx"]) {
    const p = path.join(modelDir, f);
    // One handle for the existence check and the digest read (no check-then-read race).
    let handle: import("node:fs/promises").FileHandle;
    try {
      handle = await fs.open(p, "r");
    } catch {
      throw new Error(`Incompatible model: '${f}' not found in ${JSON.stringify(modelDir)} (expected ${p}).`);
    }
    try {
      if (expectedSha256) await expectDigest(f, await handle.readFile(), expectedSha256);
    } finally {
      await handle.close();
    }
  }
  const spec = "onnxruntime-" + "node";
  const ort: any = await import(/* @vite-ignore */ spec);
  applyNumThreads(ort, opts?.numThreads);
  const dev = String(opts?.device ?? "cpu").toLowerCase();
  const want = dev === "cuda" ? "cuda" : dev === "dml" ? "dml" : "cpu";
  const make = async (ep: string) => {
    const e = await ort.InferenceSession.create(`${modelDir}/encoder.onnx`, {
      executionProviders: [ep],
    });
    const h = await ort.InferenceSession.create(`${modelDir}/head.onnx`, {
      executionProviders: ["cpu"],
    });
    return { e, h };
  };
  let enc: any;
  let head: any;
  let activeEP = want;
  try {
    ({ e: enc, h: head } = await make(want));
  } catch (e) {
    if (want !== "cpu") {
      console.warn(`Warning: ${want.toUpperCase()} requested but not available. Falling back to CPU.`);
      ({ e: enc, h: head } = await make("cpu"));
      activeEP = "cpu";
    } else {
      throw e;
    }
  }
  let cpuEnc: any = null;
  let cpuHead: any = null;
  const ensureCpu = async () => {
    if (!cpuEnc) {
      cpuEnc = await ort.InferenceSession.create(`${modelDir}/encoder.onnx`, {
        executionProviders: ["cpu"],
      });
      cpuHead = await ort.InferenceSession.create(`${modelDir}/head.onnx`, {
        executionProviders: ["cpu"],
      });
    }
    return { cpuEnc, cpuHead };
  };
  const runWithCpuFallback = async <T>(fn: (e: any, h: any) => Promise<T>): Promise<T> => {
    try {
      return await fn(enc, head);
    } catch (e) {
      if (activeEP !== "cpu" && isOomError(e)) {
        console.warn("Warning: GPU memory exceeded during inference. Falling back to CPU...");
        const { cpuEnc: ce, cpuHead: ch } = await ensureCpu();
        enc = ce;
        head = ch;
        activeEP = "cpu";
        return await fn(enc, head);
      }
      if (isOomError(e)) {
        throw new Error(`${(e as Error).message} (GPU out of memory; try device: "cpu")`);
      }
      throw e;
    }
  };
  return {
    runEncoder: async (b) =>
      runWithCpuFallback(async (e) => {
        const out = await e.run(feed(ort, b));
        const t = pickOutput(out, ["last_hidden_state", "lastHidden", "hidden_states"]);
        return { lastHidden: toNested(t.data, t.dims) };
      }),
    runHead: async (h, b) =>
      runWithCpuFallback(async (_e, hd) => {
        const out = await hd.run(feedHead(ort, h, b));
        const vals = Object.values(out) as any[];
        const lt = pickOutput(out, ["logits"]);
        const at = pickOutput(out, ["act_logits", "act"]) ?? vals[1] ?? vals[0];
        return { logits: toNested(lt.data, lt.dims), act: toNested(at.data, at.dims) };
      }),
  };
}

/** Best-effort fetch of a `<model>.data` sidecar; null when the model is single-file. */
async function fetchSidecar(url: string, signal?: AbortSignal | null): Promise<{ path: string; data: Uint8Array } | null> {
  const name = `${url.split("/").pop()}.data`;
  const sidecarUrl = `${trimSlashes(url).split("/").slice(0, -1).join("/")}/${name}`;
  try {
    const buf = await fetchArrayBuffer(sidecarUrl, { signal });
    return { path: name, data: new Uint8Array(buf) };
  } catch (e) {
    rethrowAbort(e, signal);
    return null;
  }
}

export async function createWebProvider(
  modelUrl: string,
  opts?: ProviderOptions,
): Promise<SessionProvider> {
  opts?.signal?.throwIfAborted();
  const expectedSha256 = effectiveDigests(opts?.expectedSha256);
  const spec = "onnxruntime-" + "web";
  const ort: any = await import(/* @vite-ignore */ spec);
  applyNumThreads(ort, opts?.numThreads);
  const base = trimSlashes(modelUrl);
  const encUrl = `${base}/encoder.onnx`;
  const headUrl = `${base}/head.onnx`;
  // (Re-)read through fetchArrayBuffer so repeat reads hit CacheStorage.
  // Nothing pin-worthy is retained: after each create, buffers are droppable.
  const readEncoderParts = async (signal?: AbortSignal | null) => {
    const buf = await fetchArrayBuffer(encUrl, { signal: signal ?? undefined });
    const sidecar = await fetchSidecar(encUrl, signal);
    return { buf, extra: sidecar ? { externalData: [sidecar] } : {} };
  };
  let encBuf: ArrayBuffer;
  let encExtra: Record<string, unknown>;
  try {
    ({ buf: encBuf, extra: encExtra } = await readEncoderParts(opts?.signal));
  } catch (e) {
    rethrowAbort(e, opts?.signal);
    throw new Error(`Incompatible model: 'encoder.onnx' not found (expected ${encUrl}).`);
  }
  opts?.onProgress?.(1, 2, "encoder.onnx");
  let headBuf: ArrayBuffer;
  try {
    headBuf = await fetchArrayBuffer(headUrl, { signal: opts?.signal ?? undefined });
  } catch (e) {
    rethrowAbort(e, opts?.signal);
    throw new Error(`Incompatible model: 'head.onnx' not found (expected ${headUrl}).`);
  }
  // Verify before the bytes reach the runtime: a tampered ONNX never becomes a session.
  if (expectedSha256) {
    await expectDigest("encoder.onnx", encBuf, expectedSha256);
    await expectDigest("head.onnx", headBuf, expectedSha256);
  }
  // Split ONNX references its weights relatively ("encoder.onnx.data"); buffered
  // sessions have no filesystem, so mount the sidecar via externalData.
  const headSidecar = await fetchSidecar(headUrl, opts?.signal);
  opts?.onProgress?.(2, 2, "head.onnx");
  const headExtra = headSidecar ? { externalData: [headSidecar] } : {};
  // ORT cannot interrupt a pending create. Check after each one and release
  // anything we built if the caller can no longer take ownership of it.
  let enc: any;
  let head: any;
  try {
    opts?.signal?.throwIfAborted();
    try {
      // "basic" skips the Skip+LayerNorm fusion whose fused Beta shape the
      // WebGPU kernel rejects; unfused LayerNormalization runs fine on GPU.
      enc = await ort.InferenceSession.create(new Uint8Array(encBuf), {
        executionProviders: ["webgpu", "wasm"],
        graphOptimizationLevel: "basic",
        ...encExtra,
      });
    } catch (e) {
      rethrowAbort(e, opts?.signal);
      enc = await ort.InferenceSession.create(new Uint8Array(encBuf), {
        executionProviders: ["wasm"],
        ...encExtra,
      });
    }
    opts?.signal?.throwIfAborted();
    head = await ort.InferenceSession.create(new Uint8Array(headBuf), {
      executionProviders: ["wasm"],
      ...headExtra,
    });
    opts?.signal?.throwIfAborted();
  } catch (e) {
    const failure = opts?.signal?.aborted ? opts.signal.reason : e;
    for (const session of [head, enc]) {
      try {
        await session?.release();
      } catch {
        // Preserve the load failure and still try the other session.
      }
    }
    throw failure;
  }
  // Lazy WASM encoder: some graphs pass WebGPU session creation but hit an
  // unsupported kernel at run time (e.g. SkipLayerNormalization shape gaps).
  // On the first such failure we build a WASM session and stick with it.
  let encWasm: any = null;
  const runEncoderOn = async (session: any, b: Batch) => {
    const out = await session.run(feed(ort, b));
    const t = pickOutput(out, ["last_hidden_state", "lastHidden", "hidden_states"]);
    return { lastHidden: toNested(t.data, t.dims) };
  };
  return {
    runEncoder: async (b) => {
      if (encWasm) {
        try {
          return await runEncoderOn(encWasm, b);
        } catch (e) {
          if (isOomError(e)) throw new Error(`${(e as Error).message} (out of memory; try fewer questions per call)`);
          throw e;
        }
      }
      try {
        return await runEncoderOn(enc, b);
      } catch (e) {
        if (isOomError(e)) throw new Error(`${(e as Error).message} (WebGPU out of memory; WASM fallback already active)`);
        if (/\[webgpu\]/i.test(String((e as Error)?.message ?? e))) {
          console.warn(
            `laya: WebGPU encoder run failed (${String((e as Error)?.message ?? e)}); falling back to WASM.`,
          );
          if (!encWasm) {
            // Re-read through the cache instead of pinning 1GB+ for the agent's life.
            let parts;
            try {
              parts = await readEncoderParts();
            } catch {
              throw e;
            }
            encWasm = await ort.InferenceSession.create(new Uint8Array(parts.buf), {
              executionProviders: ["wasm"],
              ...parts.extra,
            });
          }
          try {
            return await runEncoderOn(encWasm, b);
          } catch (e2) {
            if (isOomError(e2)) throw new Error(`${(e2 as Error).message} (out of memory; try fewer questions per call)`);
            throw e2;
          }
        }
        throw e;
      }
    },
    runHead: async (h, b) => {
      try {
        const out = await head.run(feedHead(ort, h, b));
        const vals = Object.values(out) as any[];
        const lt = pickOutput(out, ["logits"]);
        const at = pickOutput(out, ["act_logits", "act"]) ?? vals[1] ?? vals[0];
        return { logits: toNested(lt.data, lt.dims), act: toNested(at.data, at.dims) };
      } catch (e) {
        if (isOomError(e)) throw new Error(`${(e as Error).message} (out of memory; try fewer questions per call)`);
        throw e;
      }
    },
  };
}
