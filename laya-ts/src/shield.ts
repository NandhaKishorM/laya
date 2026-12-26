/**
 * Shield: a firewall against attacks by AI agents on your own site and API, ported from Python `laya/shield.py`.
 * It remembers what every account, device, address and payee did before and answers `allow_now`,
 * `require_approval` or `block`. Fixed rules and memory: no model, no checkpoint, no dependency.
 *
 * Checking needs nothing from Node, so it runs in a browser too; keeping the memory in a file needs Node.
 */
import { PY_SPACE, pyJsonLoads, pyRepr, pyStrip, pythonSum } from "./common.js";

const MINUTE = 60, HOUR = 3600, DAY = 86400;

export const ACTIONS = Object.freeze([
  "login", "read", "payment", "add_payee", "change_contact", "change_password", "change_limit", "other",
] as const);
const CHANGES: readonly string[] = ["payment", "add_payee", "change_contact", "change_password", "change_limit"];
// Signs that it may not be the customer who is acting. Amounts alone say nothing about that.
const WHO = new Set((
  "new_device session_used_from_another_device session_in_two_places source_was_reported right_after_many_wrong_passwords " +
  "account_was_reported contact_changed_lately password_changed_lately faster_than_a_person many_strange_logins_right_now"
).split(" "));
const ASK = 3, HOLD = 7; // points at which a second step is asked for, and at which even that is not enough
const REMEMBER = 3 * DAY; // how long a changed phone number, password or limit keeps mattering
const OLD_CONTACT = 30 * DAY; // how long a code must not go to a changed phone number alone

/** One thing a caller wants to do (Python `Event`). Leave out what you do not know. */
export interface ShieldEvent {
  action?: string;
  /** the login that acts */
  account?: string;
  /** customer, business or staff */
  role?: string;
  /** your own session id, set after login */
  session?: string;
  ip?: string;
  /** a long-lived cookie or app id that you set yourself */
  device?: string;
  /** login: was the password right? read: was the record found and allowed? */
  ok?: boolean | null;
  /** what is opened: an account number, a statement id, a path */
  resource?: string;
  /** whose record that is, if you know */
  owner?: string;
  /** of a payment, or the new limit */
  amount?: number;
  /** account that is paid or added */
  to?: string;
  balance?: number | null;
  /** path, query and body as they arrived */
  text?: string;
}

export interface ShieldAnswer {
  checkId: string;
  verdict: "allow_now" | "require_approval" | "block";
  allow: boolean;
  reasons: string[];
  score: number;
  /** the phone number or email is new: ask on the one from before, or call */
  useOldContact: boolean;
}

export interface ShieldOptions {
  /** decoys that no customer ever opens: whoever touches one is stopped */
  traps?: Iterable<string>;
  /** the file that `save` writes and that is read again at the start (Node) */
  statePath?: string | null;
  maxAccounts?: number;
  /** false stops the second step at a first login from an unknown device */
  askNewDevice?: boolean;
}

type Event = Required<ShieldEvent>;
type Verdict = [ShieldAnswer["verdict"], string[], number];
type Points = Map<string, number>;

const FIELDS = [
  "action", "account", "role", "session", "ip", "device", "ok", "resource", "owner", "amount", "to", "balance", "text",
];

/**
 * A copy with every field filled in. A field it does not know is refused, as Python's `Event(...)` refuses it:
 * a misspelt `payee` would otherwise be a payment to nobody. Only `ok` and `balance` may be `null`: Python does
 * not read `None` as left out, so reading `null` that way could let through what it would stop.
 */
function fill(e: ShieldEvent): Event {
  for (const [name, value] of Object.entries(e)) {
    if (!FIELDS.includes(name)) throw new Error(`Event.__init__() got an unexpected keyword argument '${name}'`);
    if (value === null && name !== "ok" && name !== "balance") {
      throw new Error(name === "action" ? `action must be one of ${ACTIONS.join(", ")}` : `${name} must not be null`);
    }
  }
  return {
    action: e.action ?? "other", account: e.account ?? "", role: e.role ?? "customer", session: e.session ?? "", ip: e.ip ?? "", device: e.device ?? "",
    ok: e.ok ?? null, resource: e.resource ?? "", owner: e.owner ?? "", amount: e.amount ?? 0, to: e.to ?? "",
    balance: e.balance ?? null, text: e.text ?? "",
  };
}

// ---------------------------------------------------------------------------------------------- Python's habits

// Python's max and min of two keep the first unless the second is strictly beyond it, NaN included.
const pyMax = (a: number, b: number) => (b > a ? b : a);
const pyMin = (a: number, b: number) => (b < a ? b : a);
// Python's max(values, default=0.0).
function largest(values: number[]): number {
  let best: number | undefined;
  for (const v of values) if (best === undefined || v > best) best = v;
  return best ?? 0;
}
// A float is true unless it is zero; NaN is true, unlike in JavaScript.
const truthy = (v: number) => v !== 0;

const length = (s: string) => {
  let n = 0;
  for (const _ of s) n++;
  return n;
};

// Python's \w, \d, \s, case folding and repeat counts work on code points and differ from JavaScript's. Outside
// ASCII no pattern names a character, so each code point is replaced by one of its class: a space, a digit no
// pattern names, a letter no pattern names, or neither.
const SPACE = new RegExp(PY_SPACE, "u");
function fold(text: string): string {
  return text.replace(/[^\x00-\x1b\x20-\x7f]/gu, (ch) => {
    const cp = ch.codePointAt(0)!;
    if (cp === 0x130 || cp === 0x131) return "i"; // the only ones outside ASCII that IGNORECASE matches to a letter
    if (cp === 0x17f) return "s";
    if (cp === 0x212a) return "k";
    if (SPACE.test(ch)) return " ";
    if (/\p{Nd}/u.test(ch)) return "9";
    return /[\p{L}\p{Nl}\p{No}]/u.test(ch) ? "j" : "\u00a7";
  });
}

// Code where a value should be. Every repeat is bounded, so a long text can not make this slow.
const CODE = new RegExp(
  String.raw`\b(?:eval|exec|shell_exec|passthru|proc_open|popen|system)\s*\(|\bchild_process\b|` +
    String.raw`\bUNION\s+(?:ALL\s+)?SELECT\b|\bDROP\s+TABLE\b|\bWAITFOR\s+DELAY\b|\bxp_cmdshell\b|'\s*OR\s+'?1'?\s*=\s*'?1|` +
    String.raw`/etc/(?:passwd|shadow)\b|\brm\s+-rf\b|\b(?:curl|wget)\s[^|\n]{1,300}\|\s*(?:ba|z)?sh\b|` +
    String.raw`\{\{[^{}\n]{0,300}(?:__class__|__mro__|__globals__|__import__)[^{}\n]{0,300}\}\}`,
  "i",
);
const TRAVERSAL = /(?:\.\.[/\\]|%2e%2e(?:%2f|%5c|\/)|%252e){1}/i;
const SQL = /'\s*(?:or|and)\s+[\w'"]+\s*(?:=|like)\s*[\w'"]+|;\s*(?:drop|insert|update|delete)\s|\/\*!?\d*\s*union/i;

function looksForHoles(text: string): boolean {
  const folded = fold(text);
  return CODE.test(folded) || TRAVERSAL.test(folded) || SQL.test(folded);
}

/** Statement 22116541-2026-10 and account 22116541 belong to the same person: keep the longest number. */
function recordNumber(resource: string): string {
  let best = "";
  for (const found of resource.match(/\p{Nd}+/gu) ?? []) if (length(found) > length(best)) best = found;
  return best;
}

/** The neighbourhood of an address. Phones change addresses all day, but rarely the first half. */
function net(ip: string): string {
  return ip.includes(":") ? ip.split(":").slice(0, 3).join(":") : ip.split(".").slice(0, 2).join(".");
}

const PAYEE_NOISE = new RegExp(`${PY_SPACE}|-`, "gu");

// ---------------------------------------------------------------------------------------------- fingerprints

// HMAC-SHA256 by hand: node:crypto is not in a browser and Web Crypto is asynchronous, while `check` is not.
const K = new Uint32Array([
  0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
  0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
  0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
  0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
  0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
  0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
  0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
  0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
]);

function sha256(data: Uint8Array): Uint8Array {
  const size = ((data.length + 72) >> 6) << 6;
  const bytes = new Uint8Array(size);
  bytes.set(data);
  bytes[data.length] = 0x80;
  const view = new DataView(bytes.buffer);
  view.setUint32(size - 8, Math.floor(data.length / 0x20000000));
  view.setUint32(size - 4, (data.length << 3) >>> 0);
  const h = new Uint32Array([0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19]);
  const w = new Uint32Array(64);
  const rot = (x: number, n: number) => (x >>> n) | (x << (32 - n));
  for (let at = 0; at < size; at += 64) {
    for (let i = 0; i < 16; i++) w[i] = view.getUint32(at + 4 * i);
    for (let i = 16; i < 64; i++) {
      const x = w[i - 15], y = w[i - 2];
      w[i] = w[i - 16] + (rot(x, 7) ^ rot(x, 18) ^ (x >>> 3)) + w[i - 7] + (rot(y, 17) ^ rot(y, 19) ^ (y >>> 10));
    }
    let [a, b, c, d, e, f, g, last] = h;
    for (let i = 0; i < 64; i++) {
      const one = (last + (rot(e, 6) ^ rot(e, 11) ^ rot(e, 25)) + ((e & f) ^ (~e & g)) + K[i] + w[i]) | 0;
      const two = ((rot(a, 2) ^ rot(a, 13) ^ rot(a, 22)) + ((a & b) ^ (a & c) ^ (b & c))) | 0;
      [last, g, f, e, d, c, b, a] = [g, f, e, (d + one) >>> 0, c, b, a, (one + two) >>> 0];
    }
    [a, b, c, d, e, f, g, last].forEach((v, i) => (h[i] += v));
  }
  const out = new Uint8Array(32);
  h.forEach((v, i) => new DataView(out.buffer).setUint32(4 * i, v));
  return out;
}

function hmacSha256(key: Uint8Array, message: Uint8Array): Uint8Array {
  const block = new Uint8Array(64);
  block.set(key.length > 64 ? sha256(key) : key);
  const inner = new Uint8Array(64 + message.length);
  const outer = new Uint8Array(96);
  for (let i = 0; i < 64; i++) {
    inner[i] = block[i] ^ 0x36;
    outer[i] = block[i] ^ 0x5c;
  }
  inner.set(message, 64);
  outer.set(sha256(inner), 64);
  return sha256(outer);
}

const hex = (bytes: Uint8Array) => Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
const randomBytes = (n: number) => globalThis.crypto.getRandomValues(new Uint8Array(n));
const newCheckId = () => "chk_" + hex(randomBytes(12));
const utf8 = new TextEncoder();

// ---------------------------------------------------------------------------------------------- memory

/** An address or a device. */
class Source {
  fails: [number, string][] = [];
  good: [number, string][] = [];
  probes: number[] = [];
  blockedUntil = 0;
  reported = 0;
}

class Account {
  since = 0;
  devices = new Map<string, number[]>(); // id -> [first, last, confirmed]
  payees = new Map<string, number[]>(); // id -> [first paid or added, last paid, largest, confirmed]
  amounts: [number, number][] = [];
  fresh: [number, number, string][] = []; // payments to new payees
  fails: number[] = [];
  marks = new Map<string, number>(); // contact, password, limit, reported, guessed
  records = new Map<string, number>(); // whose records this account opens -> first time
  reads = new Map<string, number>(); // records opened in the last day
  denied = new Map<string, number>(); // record numbers that were refused in the last day
  busiest = 0; // most records opened in one day so far
  day = 0; // start of the current day
  login = 0; // last time somebody signed in
}

class Session {
  account = "";
  device = "";
  net = "";
  start = 0;
  confirmed = 0;
  passes = 0; // second steps passed in this session
  moved = false;
  hops: number[] = []; // jumps between two places
  blocked = false;
}

class Payee {
  payers = new Map<string, [number, boolean]>(); // account -> [first time, was it a risky payment]
  reported = 0;
}

/** Python's `OrderedDict` with a limit: the first entry is dropped once there are too many. */
class Box<V> {
  readonly map = new Map<string, V>();
  // A live iterator: whatever it has passed was evicted, so its next key is the first one. Asking the map for
  // `keys().next()` each time would walk over everything deleted before.
  private first?: Iterator<string>;

  constructor(private readonly limit: number) {}

  /** A new key goes last and may push the first out; a known one keeps its place. */
  set(key: string, value: V): void {
    this.map.set(key, value);
    if (this.map.size > this.limit) {
      this.first ??= this.map.keys();
      const oldest = this.first.next();
      if (oldest.done) this.first = undefined;
      else this.map.delete(oldest.value);
    }
  }

  /** `_Box.of`: the entry, made if absent, and now the most recently used. */
  of(key: string, make: () => V): V {
    let found = this.map.get(key);
    if (found === undefined) {
      this.set(key, (found = make()));
    } else {
      this.map.delete(key);
      this.map.set(key, found);
    }
    return found;
  }

  clear(): void {
    this.map.clear();
    this.first = undefined;
  }
}

/** Append and keep the last `most`. */
function add<T>(items: T[], item: T, most: number): void {
  items.push(item);
  if (items.length > most) items.shift();
}

const recent = (times: number[], now: number, window: number) => times.reduce((n, t) => n + (now - t <= window ? 1 : 0), 0);

// Python's min(d, key=...): the first of the smallest.
function oldest(entries: Map<string, number[]>, age: (v: number[]) => number): string {
  let found: string | undefined, least = 0;
  for (const [key, value] of entries) {
    const t = age(value);
    if (found === undefined || t < least) [found, least] = [key, t];
  }
  return found!;
}

// ---------------------------------------------------------------------------------------------- the state file

/** Python's `repr` of a float, as `json.dumps` writes it. */
function num(v: number): string {
  if (Number.isNaN(v)) return "NaN";
  if (!Number.isFinite(v)) return v > 0 ? "Infinity" : "-Infinity";
  if (Object.is(v, -0)) return "-0.0";
  const [digits, exponent] = v.toExponential().split("e");
  const e = Number(exponent);
  if (e < -4 || e >= 16) return `${digits}e${e < 0 ? "-" : "+"}${String(Math.abs(e)).padStart(2, "0")}`;
  const plain = String(v);
  return plain.includes(".") ? plain : `${plain}.0`;
}

// json.dumps with ensure_ascii.
const quote = (s: string) =>
  JSON.stringify(s).replace(/[\u007f-\uffff]/g, (c) => `\\u${c.charCodeAt(0).toString(16).padStart(4, "0")}`);
const list = <T>(items: T[], write: (item: T) => string) => `[${items.map(write).join(",")}]`;
const object = <V>(entries: Map<string, V>, write: (v: V) => string) =>
  `{${Array.from(entries, ([k, v]) => `${quote(k)}:${write(v)}`).join(",")}}`;
const numbers = (items: number[]) => list(items, num);

// The row writers return "" for an entry that holds nothing worth keeping.
const accountRow = (a: Account): string =>
  truthy(a.since)
    ? `[${num(a.since)},${object(a.devices, numbers)},${object(a.payees, numbers)},${list(a.amounts, numbers)},` +
      `${list(a.fresh, ([t, amount, to]) => `[${num(t)},${num(amount)},${quote(to)}]`)},${numbers(a.fails)},` +
      `${object(a.marks, num)},${num(a.busiest)},${object(a.records, num)}]`
    : "";
const payeeRow = (p: Payee): string => `[${object(p.payers, ([t, risky]) => `[${num(t)},${risky}]`)},${num(p.reported)}]`;
const sourceRow = (s: Source): string =>
  truthy(s.blockedUntil) || truthy(s.reported) ? `[${num(s.blockedUntil)},${num(s.reported)}]` : "";

const notAState = () => new Error("this is not a shield state file");

function asObject(value: unknown): [string, unknown][] {
  if (value === null || typeof value !== "object" || Array.isArray(value)) throw notAState();
  return Object.entries(value);
}

function asRow(value: unknown, size?: number): any[] {
  if (!Array.isArray(value) || (size !== undefined && value.length !== size)) throw notAState();
  return value;
}

const table = <V>(value: unknown, read: (v: unknown) => V) =>
  new Map<string, V>(asObject(value).map(([k, v]) => [k, read(v)]));

/** Node's file system, asked for only when a state file is used, so that a browser build never imports it. */
function nodeFs(): typeof import("node:fs") {
  if (typeof process === "undefined" || typeof process.getBuiltinModule !== "function") {
    throw new Error("a shield state file needs Node 20.16 or later");
  }
  return process.getBuiltinModule("node:fs");
}

const WHITE = (c: number) => c === 32 || c === 10 || c === 13 || c === 9;

/**
 * Walks a JSON document a piece at a time, so that a state file larger than V8's longest string still loads.
 * Objects are stepped through with `members`; `value` returns the text of one value for `JSON.parse`.
 */
class JsonPieces {
  private readonly buffer = new Uint8Array(1 << 16);
  private at = 0;
  private end = 0;
  private readonly decoder = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true });

  constructor(private readonly refill: (into: Uint8Array) => number) {}

  private more(): boolean {
    this.at = 0;
    this.end = this.refill(this.buffer);
    return this.end > 0;
  }

  /** The next byte that is not white space, left in place; -1 at the end. */
  peek(): number {
    for (;;) {
      if (this.at === this.end && !this.more()) return -1;
      if (!WHITE(this.buffer[this.at])) return this.buffer[this.at];
      this.at++;
    }
  }

  private take(byte: string): boolean {
    if (this.peek() !== byte.charCodeAt(0)) return false;
    this.at++;
    return true;
  }

  value(): string {
    this.peek();
    let start = this.at, depth = 0, quoted = false, escaped = false, text = "";
    // Bytes of a structural character never occur inside a longer UTF-8 sequence.
    for (;;) {
      if (this.at === this.end) {
        text += this.decoder.decode(this.buffer.subarray(start, this.end), { stream: true });
        start = 0;
        if (!this.more()) break;
      }
      const c = this.buffer[this.at];
      if (quoted) {
        if (escaped) escaped = false;
        else if (c === 92) escaped = true;
        else if (c === 34) {
          quoted = false;
          if (depth === 0) {
            this.at++;
            break;
          }
        }
      } else if (c === 34) quoted = true;
      else if (c === 123 || c === 91) depth++;
      else if (c === 125 || c === 93) {
        if (depth === 0) break;
        if (--depth === 0) {
          this.at++;
          break;
        }
      } else if (depth === 0 && (c === 44 || c === 58 || WHITE(c))) break;
      this.at++;
    }
    return text + this.decoder.decode(this.buffer.subarray(start, this.at));
  }

  /** `each` must read the value of the member it is given. */
  members(each: (name: string) => void): void {
    if (!this.take("{")) throw notAState();
    if (this.take("}")) return;
    do {
      if (this.peek() !== 34) throw notAState();
      const name = JSON.parse(this.value()) as string;
      if (!this.take(":")) throw notAState();
      each(name);
    } while (this.take(","));
    if (!this.take("}")) throw notAState();
  }
}

// JSON.parse is much the quicker and refuses only what Python writes for NaN and the infinities.
function parse(text: string): unknown {
  try {
    return JSON.parse(text);
  } catch {
    return pyJsonLoads(text);
  }
}

// bytes.fromhex: pairs of digits, with ASCII whitespace allowed between them.
function fromHex(text: string): Uint8Array {
  if (!/^(?:[0-9a-fA-F]{2}|[ \t\n\v\f\r])*$/.test(text)) throw new Error("the shield's key file is not hexadecimal");
  return Uint8Array.from(text.match(/[0-9a-fA-F]{2}/g) ?? [], (pair) => parseInt(pair, 16));
}

// ---------------------------------------------------------------------------------------------- the shield

/**
 * Remembers what callers did and says whether the next step may go on (Python `Shield`).
 *
 * Keep one instance per process and send an account always to the same one. A state file is the same as
 * Python's, with its key in `<path>.key`.
 */
export class Shield {
  private readonly askNewDevice: boolean;
  private readonly traps: Set<string>;
  private readonly accounts: Box<Account>;
  private readonly sources: Box<Source>;
  private readonly sessions: Box<Session>;
  private readonly payees: Box<Payee>;
  private readonly owners: Box<[string, number]>; // record -> account that opened it first
  private readonly checks = new Box<[Event, number, boolean, string]>(50_000);
  private readonly strange: number[] = []; // wrong passwords from devices nobody knows
  private usual = 0; // how many of those a quiet ten minutes has
  private usualIsWhole = false; // Python holds an int then, and saves it as one
  private usualAt = 0;
  private key: Uint8Array = randomBytes(32);
  private readonly path: string | null;
  private saving: Promise<void> = Promise.resolve();

  constructor(options: ShieldOptions = {}) {
    const max = options.maxAccounts ?? 200_000;
    this.askNewDevice = options.askNewDevice ?? true;
    this.traps = new Set(Array.from(options.traps ?? []).filter((t) => t));
    this.accounts = new Box(max);
    this.sources = new Box(max);
    this.sessions = new Box(max);
    this.payees = new Box(max);
    this.owners = new Box(2 * max);
    this.path = options.statePath ?? null;
    if (this.path && nodeFs().existsSync(this.path)) this.load(this.path);
  }

  /** Names, numbers and addresses are only kept as keyed fingerprints. */
  private id(kind: string, value: string): string {
    const kept = kind === "payee" ? String(value).replace(PAYEE_NOISE, "").toLowerCase() : String(value);
    if (!kept) return "";
    // Python refuses a lone surrogate (UnicodeEncodeError); TextEncoder would replace it.
    if (/\p{Surrogate}/u.test(kept)) throw new Error("surrogates not allowed");
    return hex(hmacSha256(this.key, utf8.encode(`${kind}:${kept}`)).subarray(0, 12));
  }

  // ------------------------------------------------------------------ the check

  /**
   * Ask before you carry a step out. Send only what your own server knows, never what the caller claims.
   * `now` is in seconds since 1970; the clock when left out.
   */
  check(event: ShieldEvent, now: number = Date.now() / 1000): ShieldAnswer {
    const e = fill(event);
    if (!(ACTIONS as readonly string[]).includes(e.action)) throw new Error(`action must be one of ${ACTIONS.join(", ")}`);
    const [verdict, reasons, score] = this.judge(e, now);
    const checkId = newCheckId();
    this.checks.set(checkId, [e, now, reasons.some((r) => WHO.has(r)), verdict]);
    const acc = e.account ? this.accounts.map.get(this.id("account", e.account)) : undefined;
    const changed = acc !== undefined && now - (acc.marks.get("contact") ?? -1e18) <= OLD_CONTACT;
    return {
      checkId,
      verdict,
      allow: verdict === "allow_now",
      reasons,
      score: Math.round(score * 100) / 100,
      useOldContact: verdict === "require_approval" && changed,
    };
  }

  private judge(e: Event, now: number): Verdict {
    const ip = e.ip ? this.sources.of(this.id("ip", e.ip), () => new Source()) : undefined;
    const dev = e.device ? this.sources.of(this.id("device", e.device), () => new Source()) : undefined;
    const acc = e.account ? this.accounts.of(this.id("account", e.account), () => new Account()) : undefined;
    const ses = e.session ? this.sessions.of(this.id("session", e.session), () => new Session()) : undefined;
    const known = this.knownDevice(acc, e.device, now);

    // What is plainly wrong, whoever does it.
    if (this.trapped(e)) {
      for (const s of [ip, dev]) if (s) s.blockedUntil = pyMax(s.blockedUntil, now + DAY);
      if (ses) ses.blocked = true;
      return ["block", ["touched_a_trap"], 10];
    }
    if (e.text && looksForHoles(e.text)) {
      for (const s of [ip, dev]) {
        if (!s) continue;
        add(s.probes, now, 20);
        if (recent(s.probes, now, HOUR) >= 3) s.blockedUntil = pyMax(s.blockedUntil, now + HOUR);
      }
      return ["block", ["looks_for_holes"], 10];
    }
    if (ses?.blocked) return ["block", ["session_was_stopped"], 10];
    // A shared address must not lock out the customers whose devices are known.
    if ((dev && dev.blockedUntil > now) || (ip && ip.blockedUntil > now && !known)) {
      return ["block", ["source_was_stopped"], 10];
    }

    if (e.action === "login") return this.login(e, acc, ip, dev, known, now);
    if (ses) this.follow(ses, e, now);
    if (e.action === "read") return this.read(e, acc, ses, now);
    if (e.action === "change_password" && e.ok === false) return this.login(e, acc, ip, dev, known, now);
    if (CHANGES.includes(e.action)) return this.change(e, acc, ses, ip, dev, known, now);
    return ["allow_now", [], 0];
  }

  private trapped(e: Event): boolean {
    for (const t of this.traps) {
      if (t === e.resource || t === e.to || t === e.account || (length(t) >= 6 && e.text.includes(t))) return true;
    }
    return false;
  }

  private knownDevice(acc: Account | undefined, device: string, now: number): boolean {
    const seen = acc && device ? acc.devices.get(this.id("device", device)) : undefined;
    return seen !== undefined && (seen[2] > 0 || now - seen[0] >= DAY || seen[0] === acc!.since);
  }

  private hasHistory(acc: Account | undefined, now: number): boolean {
    return acc !== undefined && acc.since > 0 && now - acc.since >= 3 * DAY;
  }

  // ------------------------------------------------------------------ logging in

  private login(
    e: Event, acc: Account | undefined, ip: Source | undefined, dev: Source | undefined, known: boolean, now: number,
  ): Verdict {
    const who = this.id("account", e.account);
    const storm = this.storm(now);
    if (e.ok === false) {
      if (acc) add(acc.fails, now, 60);
      if (!known) add(this.strange, now, 2000);
      for (const s of [ip, dev]) if (s) add(s.fails, [now, who], 200);
      const reasons: string[] = [];
      if (dev && this.sprays(dev, now, 10, 4)) {
        dev.blockedUntil = now + HOUR;
        reasons.push("tries_many_accounts");
      }
      if (ip && this.sprays(ip, now, 20, 8)) {
        ip.blockedUntil = now + HOUR;
        reasons.push("tries_many_accounts");
      }
      if (acc && !known && recent(acc.fails, now, 15 * MINUTE) >= 10) reasons.push("too_many_wrong_passwords");
      return reasons.length ? ["block", [...new Set(reasons)].sort(), 8] : ["allow_now", [], 0];
    }

    // The password was right. Is it the right person?
    const points: Points = new Map();
    if (acc) acc.login = now;
    if (acc && !known) {
      if (this.askNewDevice && this.hasHistory(acc, now)) points.set("new_device", 3);
      if (recent(acc.fails, now, HOUR) >= 5 || recent(acc.fails, now, DAY) >= 12) {
        points.set("right_after_many_wrong_passwords", 3);
        acc.marks.set("guessed", now);
      }
      if (storm) points.set("many_strange_logins_right_now", 3);
      const others = (tries: [number, string][]) =>
        new Set(tries.filter(([t, a]) => now - t <= DAY && a !== who).map(([, a]) => a)).size;
      for (const [s, many] of [[dev, 3], [ip, 6]] as const) {
        if (s && others(s.fails) >= many) points.set("tried_other_accounts_before", 3);
        if (s && truthy(s.reported) && now - s.reported <= 30 * DAY) points.set("source_was_reported", 3);
      }
      if (dev && others(dev.good) >= 3) points.set("one_device_many_accounts", 3);
    }
    const score = total(points);
    if (score >= ASK) return ["require_approval", [...points.keys()].sort(), score];
    this.letIn(acc, e, now);
    for (const s of [ip, dev]) if (s) add(s.good, [now, who], 200);
    return ["allow_now", [], score];
  }

  private sprays(s: Source, now: number, tries: number, accounts: number): boolean {
    const fails = s.fails.filter(([t]) => now - t <= HOUR);
    return (
      fails.length >= tries &&
      new Set(fails.map(([, a]) => a)).size >= accounts &&
      fails.length > 1.5 * recent(s.good.map(([t]) => t), now, HOUR)
    );
  }

  /** Far more wrong passwords from strangers than usual, however many addresses they come from. */
  private storm(now: number): boolean {
    const burst = recent(this.strange, now, 10 * MINUTE);
    const slow = recent(this.strange, now, HOUR);
    if (now - this.usualAt >= 10 * MINUTE) {
      this.usualIsWhole = !truthy(this.usualAt);
      this.usual = this.usualIsWhole ? burst : 0.9 * this.usual + 0.1 * pyMin(burst, 3 * this.usual + 5);
      this.usualAt = now;
    }
    return burst >= 25 + 5 * this.usual || slow >= 40 + 20 * this.usual;
  }

  private letIn(acc: Account | undefined, e: Event, now: number): void {
    if (!acc) return;
    if (!truthy(acc.since)) acc.since = now;
    if (!e.device) return;
    const id = this.id("device", e.device);
    let seen = acc.devices.get(id);
    if (!seen) acc.devices.set(id, (seen = [now, now, 0]));
    seen[1] = now;
    if (acc.devices.size > 20) acc.devices.delete(oldest(acc.devices, (v) => v[1]));
  }

  // ------------------------------------------------------------------ a session

  private follow(ses: Session, e: Event, now: number): void {
    const dev = this.id("device", e.device);
    const here = net(e.ip);
    if (!truthy(ses.start)) {
      ses.start = now;
      ses.device = dev;
      ses.net = here;
      ses.account = this.id("account", e.account);
    } else if (
      (dev && ses.device && dev !== ses.device) ||
      (e.account && ses.account && this.id("account", e.account) !== ses.account)
    ) {
      ses.moved = true;
    }
    // Walking out of the door changes the network once. Two people in one session change it again and again.
    if (here && ses.net && here !== ses.net) add(ses.hops, now, 12);
    if (here) ses.net = here;
  }

  private read(e: Event, acc: Account | undefined, ses: Session | undefined, now: number): Verdict {
    if (!acc) return ["allow_now", [], 0];
    const staff = e.role === "staff", me = this.id("account", e.account);
    if (e.owner && e.owner !== e.account && !staff) return ["block", ["not_their_record"], 8];
    const number = recordNumber(e.resource);
    if (length(number) < 3) return ["allow_now", [], 0];
    if (now - acc.day >= DAY) {
      acc.busiest = pyMax(0.98 * acc.busiest, pyMin(acc.reads.size, 2 * acc.busiest + 20));
      acc.day = now;
      acc.reads = new Map();
    }
    const whose = this.id("record", number);
    if (e.ok === false) {
      acc.denied = new Map([...acc.denied].filter(([, t]) => now - t <= HOUR));
      acc.denied.set(whose, now);
      const wrong = acc.denied.size;
      if (wrong >= (staff ? 30 : 10)) return ["block", ["guesses_record_numbers"], 8];
      if (wrong >= (staff ? 15 : 5)) return ["require_approval", ["guesses_record_numbers"], 4];
      return ["allow_now", [], 0];
    }
    let isNew = false;
    if (!acc.records.has(whose)) {
      isNew = this.hasHistory(acc, now) || acc.records.size >= 4;
      if (acc.records.size < 3000) acc.records.set(whose, now);
    }
    if (acc.reads.size < 5000) acc.reads.set(whose, isNew ? now : (acc.reads.get(whose) ?? 0));
    const many = acc.reads.size;
    let strangers = 0;
    for (const t of acc.reads.values()) if (truthy(t)) strangers++;
    if (!this.owners.map.has(whose)) this.owners.set(whose, [me, now]);
    let others = 0;
    for (const [record, t] of acc.reads) {
      if (truthy(t) && (this.owners.map.get(record)?.[0] ?? me) !== me) others++;
    }
    // Every second step they pass doubles what they may open, so an honest person is asked a few times, not blocked.
    const passed = ses && now - ses.confirmed <= HOUR ? 2 ** Math.min(ses.passes, 8) : 1;
    const limit = passed * pyMax(staff ? 120 : 5, 2 * acc.busiest);
    const opened = staff ? many : strangers;
    if (!staff && others >= 3 * passed) return ["require_approval", ["opens_records_of_others"], 4];
    if (passed === 1 && opened > 3 * limit) return ["block", ["opens_far_too_many_records"], 8];
    if (opened > limit) return ["require_approval", ["opens_too_many_records"], 4];
    return ["allow_now", [], 0];
  }

  // ------------------------------------------------------------------ changes and payments

  private change(
    e: Event, account: Account | undefined, ses: Session | undefined, ip: Source | undefined, dev: Source | undefined,
    known: boolean, now: number,
  ): Verdict {
    const points: Points = new Map();
    const acc = account ?? new Account();
    const old = this.hasHistory(acc, now);
    const freshOk = ses !== undefined && truthy(ses.confirmed) && now - ses.confirmed <= 30 * MINUTE;

    // Who is doing this?
    if (!known && old && !freshOk) points.set("new_device", 2);
    if (ses?.moved && !freshOk) points.set("session_used_from_another_device", 3);
    for (const s of [dev, known ? undefined : ip]) {
      if (s && truthy(s.reported) && now - s.reported <= 30 * DAY) points.set("source_was_reported", 3);
    }
    const since = (mark: string) => now - (acc.marks.get(mark) ?? -1e18);
    if (since("guessed") <= DAY) points.set("right_after_many_wrong_passwords", 2);
    if (since("reported") <= 7 * DAY) points.set("account_was_reported", 2);
    if (e.action !== "change_contact" && since("contact") <= REMEMBER) points.set("contact_changed_lately", 2);
    if (e.action !== "change_password" && since("password") <= REMEMBER) points.set("password_changed_lately", 1);
    if (ses) {
      if (recent(ses.hops, now, 10 * MINUTE) >= 3) points.set("session_in_two_places", 3);
      if (
        now - pyMax(acc.login, 0) < 3 &&
        (e.action === "payment" || e.action === "add_payee" || e.action === "change_limit") &&
        e.role === "customer"
      ) {
        points.set("faster_than_a_person", 1);
      }
    }

    if (e.action === "payment") {
      const stop = this.payment(e, acc, points, old, now);
      if (stop) return ["block", [stop], 10];
    } else if (e.action === "add_payee") {
      const payee = this.payees.map.get(this.id("payee", e.to));
      if (payee && truthy(payee.reported)) return ["block", ["payee_was_reported"], 10];
      points.set("new_payee", 1);
    } else if (e.action === "change_contact" || e.action === "change_password") {
      points.set("changes_how_to_get_in", 1);
      if (!known && this.storm(now)) points.set("many_strange_logins_right_now", 3);
    } else if (e.action === "change_limit") {
      const biggest = largest(acc.amounts.map(([, a]) => a));
      if (old && truthy(biggest) && e.amount > 10 * biggest) points.set("much_higher_limit", 1);
    }

    let score = total(points);
    if (
      freshOk && !points.has("session_in_two_places") && !points.has("session_used_from_another_device") &&
      !points.has("collects_from_many_accounts")
    ) {
      score = pyMax(0, score - 2); // they passed a second step minutes ago
    }
    // A code sent to a phone number that was changed yesterday proves nothing.
    if (score >= HOLD && (points.has("contact_changed_lately") || points.has("account_was_reported"))) {
      return ["block", [...points.keys()].sort(), score];
    }
    if (score >= ASK) return ["require_approval", [...points.keys()].sort(), score];
    this.accept(e, acc, now, [...points.keys()].some((r) => WHO.has(r)));
    return ["allow_now", [], score];
  }

  private payment(e: Event, acc: Account, points: Points, old: boolean, now: number): string {
    const to = this.id("payee", e.to);
    const payee = to ? this.payees.of(to, () => new Payee()) : new Payee();
    if (truthy(payee.reported)) return "payee_was_reported";
    const mine = acc.payees.get(to);
    const trusted =
      mine !== undefined &&
      (mine[3] > 0 || (mine[2] > 0 && now - mine[0] >= 2 * DAY)) &&
      e.amount <= pyMax(3 * mine[2], 50);
    if (trusted) {
      // An old friend. Only a clearly stolen session is worth a question.
      for (const small of ["new_device", "password_changed_lately", "faster_than_a_person"]) {
        const p = points.get(small);
        if (p !== undefined) points.set(small, pyMin(p, 1));
      }
      return "";
    }
    points.set("new_payee", 1);
    const me = this.id("account", e.account);
    let risky = 0;
    for (const [a, [t, r]] of payee.payers) if (a !== me && now - t <= 14 * DAY && r) risky++;
    if (risky >= 2) points.set("collects_from_many_accounts", 3);
    const usual = largest(acc.amounts.filter(([t]) => now - t >= HOUR).map(([, a]) => a));
    const today = e.amount + pythonSum(acc.fresh.filter(([t]) => now - t <= DAY).map(([, a]) => a));
    if (old && truthy(usual)) {
      if (today > 8 * usual) points.set("far_more_than_usual", 2);
      else if (today > 3 * usual) points.set("more_than_usual", 1);
    }
    if (old && e.role !== "customer" && truthy(usual) && e.amount >= 0.25 * usual) points.set("large_first_payment", 2);
    if (e.balance !== null && truthy(e.balance) && today >= 0.7 * (e.balance + today - e.amount)) {
      points.set("empties_the_account", 1);
    }
    if (new Set([...acc.fresh.filter(([t]) => now - t <= DAY).map(([, , p]) => p), to]).size >= 4) {
      points.set("many_new_payees", 1);
    }
    if (now - (acc.marks.get("limit") ?? -1e18) <= REMEMBER) {
      points.set("limit_raised_then_used", e.role === "staff" ? 3 : 1);
    }
    return "";
  }

  /** The step goes through, so it becomes part of what is normal here. */
  private accept(e: Event, acc: Account, now: number, risky = false, confirmed = false): void {
    if (!truthy(acc.since)) acc.since = now;
    const to = this.id("payee", e.to);
    if ((e.action === "payment" || e.action === "add_payee") && to) {
      let mine = acc.payees.get(to);
      if (!mine) acc.payees.set(to, (mine = [now, 0, 0, 0]));
      if (confirmed) mine[3] = now;
      if (e.action === "payment") {
        if (!truthy(mine[1]) || now - mine[0] < 2 * DAY) add(acc.fresh, [now, e.amount, to], 60);
        mine[1] = now;
        mine[2] = pyMax(mine[2], e.amount);
        add(acc.amounts, [now, e.amount], 60);
        const payers = this.payees.of(to, () => new Payee()).payers;
        if (payers.size < 500) {
          const who = this.id("account", e.account);
          if (!payers.has(who)) payers.set(who, [now, risky]);
        }
      }
      if (acc.payees.size > 500) acc.payees.delete(oldest(acc.payees, (v) => pyMax(v[0], v[1])));
    }
    const mark = e.action === "change_contact" ? "contact"
      : e.action === "change_password" ? "password"
      : e.action === "change_limit" ? "limit" : "";
    if (mark && !(confirmed && mark !== "contact")) acc.marks.set(mark, now);
  }

  // ------------------------------------------------------------------ people

  /** The second step worked, so carry it out. Never call this for the caller's own word. */
  confirm(checkId: string, now: number = Date.now() / 1000): boolean {
    const found = this.checks.map.get(checkId);
    if (!found || now - found[1] > HOUR || found[3] === "block") return false;
    this.checks.map.delete(checkId);
    const [e, , risky] = found;
    const acc = this.accounts.of(this.id("account", e.account), () => new Account());
    if (e.action === "login") acc.fails.length = 0;
    this.letIn(acc, e, now);
    if (e.device) acc.devices.get(this.id("device", e.device))![2] = now;
    acc.marks.delete("guessed");
    if (e.session) {
      const ses = this.sessions.of(this.id("session", e.session), () => new Session());
      ses.confirmed = now;
      ses.moved = false;
      ses.passes += 1;
      ses.device = this.id("device", e.device) || ses.device;
    }
    if (CHANGES.includes(e.action)) this.accept(e, acc, now, risky, true);
    return true;
  }

  /**
   * Your team says what it was. One `attack` protects every account from that payee, device and session.
   *
   * Takes a check id, or an event for something older: `{ action: "payment", account, to }`.
   * `safe` takes an `attack` back, and makes the step normal for that account.
   */
  report(check: string | ShieldEvent, label: "attack" | "safe", now: number = Date.now() / 1000): boolean {
    const given = typeof check === "string" ? undefined : fill(check); // Python builds the Event before the call
    if (label !== "attack" && label !== "safe") throw new Error("label must be attack or safe");
    const e = typeof check === "string" ? this.checks.map.get(check)?.[0] : given;
    if (!e) return false;
    const acc = e.account ? this.accounts.of(this.id("account", e.account), () => new Account()) : new Account();
    const to = this.id("payee", e.to), dev = this.id("device", e.device);
    if (label === "safe") {
      if (to) this.payees.of(to, () => new Payee()).reported = 0;
      const sources: Source[] = [];
      for (const [kind, value] of [["device", e.device], ["ip", e.ip]]) {
        if (value) sources.push(this.sources.of(this.id(kind, value), () => new Source()));
      }
      for (const s of sources) {
        s.reported = 0;
        s.blockedUntil = 0;
      }
      acc.marks.delete("reported");
      if (e.session) this.sessions.of(this.id("session", e.session), () => new Session()).blocked = false;
      if (e.account) {
        const checkId = typeof check === "string" ? check : newCheckId();
        this.checks.map.set(checkId, [e, now, false, ""]);
        this.confirm(checkId, now);
      }
      return true;
    }
    if (to && (e.action === "payment" || e.action === "add_payee")) {
      this.payees.of(to, () => new Payee()).reported = now;
      acc.payees.delete(to);
    }
    const known = this.knownDevice(acc, e.device, now);
    const sources: Source[] = [];
    if (dev && !known) sources.push(this.sources.of(dev, () => new Source()));
    if (e.ip && !known) sources.push(this.sources.of(this.id("ip", e.ip), () => new Source()));
    for (const s of sources) s.reported = now;
    if (!known) acc.devices.delete(dev);
    acc.marks.set("reported", now);
    if (e.session) this.sessions.of(this.id("session", e.session), () => new Session()).blocked = true;
    return true;
  }

  // ------------------------------------------------------------------ keeping it

  /**
   * Accounts, devices and payees as fingerprints, with amounts and times. The key is kept in a file of its own.
   * Does nothing without a path. Needs Node. Checks go on while it writes; a second save waits for the first.
   */
  save(path?: string | null): Promise<void> {
    const to = path || this.path;
    if (!to) return Promise.resolve();
    const run = this.saving.then(() => this.write(to));
    this.saving = run.catch(() => {});
    return run;
  }

  private async write(path: string): Promise<void> {
    const fs = nodeFs().promises;
    await fs.writeFile(`${path}.key.part`, hex(this.key), { mode: 0o600 });
    const file = await fs.open(`${path}.part`, "w", 0o600);
    try {
      // Written as it is built: the whole state can be longer than the longest string V8 can hold.
      let pending = "";
      const put = async (text: string): Promise<void> => {
        pending += text;
        if (pending.length < 1 << 16) return;
        const piece = pending;
        pending = "";
        await file.writeFile(piece);
      };
      // In small steps, so that a check never waits for the whole file. Each entry is whole in itself.
      const rows = async <V>(box: Box<V>, row: (v: V) => string): Promise<void> => {
        const names = [...box.map.keys()];
        let comma = "";
        for (let i = 0; i < names.length; i++) {
          if (i && i % 200 === 0) await new Promise((resume) => setImmediate(resume));
          const entry = box.map.get(names[i]);
          const text = entry === undefined ? "" : row(entry);
          if (!text) continue;
          await put(`${comma}${quote(names[i])}:${text}`);
          comma = ",";
        }
      };
      await put(`{"v":1,"accounts":{`);
      await rows(this.accounts, accountRow);
      await put(`},"payees":{`);
      await rows(this.payees, payeeRow);
      await put(`},"sources":{`);
      await rows(this.sources, sourceRow);
      const usual = this.usualIsWhole ? String(this.usual) : num(this.usual);
      await put(`},"usual":[${usual}, ${num(this.usualAt)}]}`);
      await file.writeFile(pending);
    } finally {
      await file.close();
    }
    // Both are whole before either takes its place: a new key beside an old state would lose every fingerprint.
    await fs.rename(`${path}.key.part`, `${path}.key`);
    await fs.rename(`${path}.part`, path);
  }

  private load(path: string): void {
    const fs = nodeFs();
    this.key = fromHex(pyStrip(fs.readFileSync(`${path}.key`, "utf8")));
    const file = fs.openSync(path, "r");
    try {
      this.readState(new JsonPieces((into) => fs.readSync(file, into, 0, into.length, null)));
    } finally {
      fs.closeSync(file);
    }
  }

  // One row at a time, keeping what `json.load` would have made of the whole: a repeated key has its first place
  // and its last value, a repeated section replaces the earlier one, only what remains has to be a row, and the
  // limits are applied to what is left.
  private readState(json: JsonPieces): void {
    const sections = new Map<string, Map<string, object> | null>(); // null: not an object
    let usual: string | undefined;
    const rows = <V extends object>(section: string, read: (row: unknown) => V): void => {
      if (json.peek() !== 123) {
        parse(json.value());
        sections.set(section, null);
        return;
      }
      const found = new Map<string, V | Error>();
      json.members((name) => {
        const row = parse(json.value());
        try {
          found.set(name, read(row));
        } catch (error) {
          found.set(name, error as Error); // raised only if no later value replaces it
        }
      });
      sections.set(section, found);
    };
    json.members((section) => {
      if (section === "accounts") rows(section, readAccount);
      else if (section === "payees") rows(section, readPayee);
      else if (section === "sources") rows(section, readSource);
      else if (section === "usual") usual = json.value();
      else parse(json.value());
    });
    if (json.peek() !== -1 || usual === undefined) throw notAState();
    const apply = <V extends object>(section: string, box: Box<V>): void => {
      const found = sections.get(section);
      if (!found) throw notAState();
      for (const [name, value] of found) {
        if (value instanceof Error) throw value;
        box.set(name, value as V);
      }
    };
    apply("accounts", this.accounts);
    apply("payees", this.payees);
    apply("sources", this.sources);
    [this.usual, this.usualAt] = asRow(parse(usual), 2);
    this.usualIsWhole = /^\[\s*-?\d+\s*,/.test(usual);
  }
}

function readAccount(row: unknown): Account {
  const [since, devices, payees, amounts, fresh, fails, marks, busiest, records] = asRow(row, 9);
  const a = new Account();
  a.since = since;
  a.devices = table(devices, (v) => asRow(v, 3));
  a.payees = table(payees, (v) => asRow(v, 4));
  a.marks = table(marks, (v) => v as number);
  a.busiest = busiest;
  a.records = table(records, (v) => v as number);
  a.amounts = asRow(amounts).map((v) => asRow(v, 2) as [number, number]);
  a.fresh = asRow(fresh).map((v) => asRow(v, 3) as [number, number, string]);
  a.fails = asRow(fails);
  return a;
}

function readPayee(row: unknown): Payee {
  const [payers, reported] = asRow(row, 2);
  const p = new Payee();
  p.payers = table(payers, (v) => asRow(v) as [number, boolean]);
  p.reported = reported;
  return p;
}

function readSource(row: unknown): Source {
  const s = new Source();
  [s.blockedUntil, s.reported] = asRow(row, 2);
  return s;
}

// Python's sum() of the points, which are whole numbers.
function total(points: Points): number {
  let sum = 0;
  for (const p of points.values()) sum += p;
  return sum;
}

// ---------------------------------------------------------------------------------------------- from outside

// Longest text per field, in code points, in the order Python checks them.
const TEXT_LIMITS = [
  ["account", 256], ["session", 256], ["ip", 64], ["device", 256], ["resource", 2048], ["owner", 256], ["to", 256],
  ["text", 20_000],
] as const;

// Python orders strings by code point; `<` orders them by UTF-16 unit.
function byCodePoint(a: string, b: string): number {
  const left = Array.from(a), right = Array.from(b);
  for (let i = 0; i < left.length && i < right.length; i++) {
    const d = left[i].codePointAt(0)! - right[i].codePointAt(0)!;
    if (d) return d;
  }
  return left.length - right.length;
}

/**
 * An event from a decoded JSON object (Python `event_from_json`). Throws with a sentence a caller can act on.
 *
 * A field it does not know is refused, because a misspelt `payee` would otherwise be a payment to nobody.
 */
export function eventFromJson(data: unknown): Required<ShieldEvent> {
  if (data === null || typeof data !== "object" || Array.isArray(data)) throw new Error("an event must be a JSON object");
  const map = new Map<string, unknown>(Object.entries(data));
  const unknown = [...map.keys()].filter((k) => !FIELDS.includes(k)).sort(byCodePoint);
  if (unknown.length) {
    const name = Array.from(unknown[0]).slice(0, 40).join("");
    throw new Error(`unknown field ${pyRepr(name)}; use ${FIELDS.join(", ")}`);
  }
  const action = map.get("action");
  if (!(ACTIONS as readonly unknown[]).includes(action)) throw new Error(`action must be one of ${ACTIONS.join(", ")}`);
  const role = map.get("role") === undefined ? "customer" : map.get("role");
  if (role !== "customer" && role !== "business" && role !== "staff") {
    throw new Error("role must be customer, business or staff");
  }
  for (const [name, most] of TEXT_LIMITS) {
    const value = map.get(name) === undefined ? "" : map.get(name);
    if (typeof value !== "string" || length(value) > most) {
      throw new Error(`${name} must be a text of at most ${most} characters`);
    }
  }
  const ok = map.get("ok");
  if (ok !== undefined && ok !== null && typeof ok !== "boolean") throw new Error("ok must be true, false or left out");
  for (const name of ["amount", "balance"]) {
    const value = map.get(name);
    if (value === undefined || (value === null && name === "balance")) continue;
    if (typeof value !== "number" || !Number.isFinite(value) || (name === "amount" && value < 0)) {
      throw new Error(`${name} must be a number${name === "amount" ? ", 0 or more" : ""}`);
    }
  }
  return fill(data as ShieldEvent);
}
