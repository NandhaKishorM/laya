// Replays `laya-dotnet/tests/Laya.Tests/golden/routing/register_probe.json`, recorded from Python's own
// `Router` (`register`, `unregister`, `registered`, `attach`, `load`, `preload`, `unload`, `resolve`,
// `route`) over a stub in place of `laya.Agent`; corpus `laya-dotnet/tools/router_register_cases.py`.
// Every scenario runs through `Router` with `Agent.load` stubbed: results, error texts, the registry
// after each step, the onLoad / onEvict events and the near-typo warnings must equal the recorded ones.
// No model, no network.
import { readFileSync } from "node:fs";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { Agent } from "../src/agent.js";
import { Router, type RouterOptions } from "../src/router.js";

type Json = null | boolean | number | string | Json[] | { [key: string]: Json };
interface Step {
  op: string;
  args: Record<string, Json>;
  result: { ok?: Json; error_type?: string; error_message?: string };
  state: Record<string, Json>;
}
interface Scenario {
  label: string;
  router: Record<string, Json>;
  env: Record<string, string> | null;
  built: { ok?: boolean; warnings?: string[]; error_type?: string; error_message?: string };
  steps: Step[];
}

const probe = JSON.parse(
  readFileSync(
    new URL("../../laya-dotnet/tests/Laya.Tests/golden/routing/register_probe.json", import.meta.url),
    "utf8",
  ),
) as { cases: Scenario[] };

const ENV_NAMES = ["LAYA_SHA256_DIGESTS", "LAYA_REVISION", "LAYA_ONNX_DIR", "LAYA_ONNX_ROOT"];
const STATE_TEXT = "Please refund the duplicate charge on invoice 4411";

// Every probe input a typed Router can be given is replayed: a source of any other type reaches
// `register(name, source: unknown)` as Python's `TypeError` and is refused with the same text. The
// scenarios skipped (none today) would be pinned here with a reason.
const SKIPPED = 0;

function optionsOf(kwargs: Record<string, Json>, events: string[][]): RouterOptions {
  const options: RouterOptions = {
    hooks: [
      { onLoad: (ctx) => { events.push(["on_load", String(ctx.model)]); } },
      { onEvict: (ctx) => { events.push(["on_evict", String(ctx.model)]); } },
    ],
  };
  for (const [name, value] of Object.entries(kwargs)) {
    switch (name) {
      case "models": options.models = value as unknown as RouterOptions["models"]; break;
      case "default": options.default = value as string; break;
      case "max_loaded": options.maxLoaded = value as number; break;
      case "standalone_repos": options.standaloneRepos = value as boolean; break;
      case "revision": options.revision = value as string | null; break;
      case "revisions": options.revisions = value as Record<string, string | null>; break;
      case "sha256_digests":
        options.sha256Digests = value as Record<string, Record<string, string> | null>;
        break;
      default: throw new Error(`unknown router argument ${name}`);
    }
  }
  return options;
}

async function outcome(label: string, want: Step["result"], run: () => unknown): Promise<unknown> {
  let got: unknown;
  let failure: unknown;
  try {
    got = await run();
  } catch (err) {
    failure = err;
  }
  if (want.error_type === undefined) {
    expect(failure, `${label}: unexpected ${String(failure)}`).toBeUndefined();
    return got;
  }
  expect(failure, `${label}: Python raised ${want.error_type}`).toBeInstanceOf(Error);
  // A refused source type is Python's TypeError; every other refusal here is its ValueError.
  expect((failure as Error).constructor, label).toBe(want.error_type === "TypeError" ? TypeError : Error);
  expect((failure as Error).message, label).toBe(want.error_message);
  return undefined;
}

describe("register_probe.json", () => {
  let saved: Record<string, string | undefined>;
  let warnings: string[];
  let built: Array<{ repo: string; subfolder: string | null; revision: string | null; expected_sha256: unknown }>;

  beforeEach(() => {
    saved = {};
    for (const name of ENV_NAMES) { saved[name] = process.env[name]; delete process.env[name]; }
    warnings = [];
    vi.spyOn(console, "warn").mockImplementation((message?: unknown) => {
      if (String(message).startsWith("laya: checkpoint name")) warnings.push(String(message));
    });
    built = [];
    vi.spyOn(Agent, "load").mockImplementation(((repo: string, opts?: Record<string, unknown>) => {
      const record = {
        repo,
        subfolder: (opts?.subfolder as string | null | undefined) ?? null,
        revision: (opts?.revision as string | undefined) ?? null,
        expected_sha256: opts?.expectedSha256 ?? null,
      };
      built.push(record);
      return Promise.resolve({ built: record });
    }) as unknown as typeof Agent.load);
  });

  afterEach(() => {
    vi.restoreAllMocks();
    for (const name of ENV_NAMES) {
      if (saved[name] === undefined) delete process.env[name];
      else process.env[name] = saved[name];
    }
  });

  it("has the corpus the .NET and Rust ports replay", () => {
    expect(probe.cases.length).toBeGreaterThanOrEqual(50);
    expect(probe.cases.reduce((n, c) => n + c.steps.length, 0)).toBeGreaterThanOrEqual(250);
    expect(SKIPPED).toBe(0);
  });

  it.each(probe.cases.map((c) => [c.label, c] as const))("%s", async (_label, scenario) => {
    for (const [name, value] of Object.entries(scenario.env ?? {})) process.env[name] = value;
    const events: string[][] = [];
    const options = optionsOf(scenario.router, events);

    let router: Router | undefined;
    warnings.length = 0;
    try {
      router = new Router(options);
    } catch (err) {
      expect(scenario.built.error_type, `${scenario.label}/constructor: ${String(err)}`).toBeDefined();
      expect((err as Error).constructor).toBe(scenario.built.error_type === "TypeError" ? TypeError : Error);
      expect((err as Error).message).toBe(scenario.built.error_message);
      return;
    }
    expect(scenario.built.ok, `${scenario.label}/constructor built a Router Python refused`).toBe(true);
    expect(warnings).toEqual(scenario.built.warnings);
    events.length = 0;

    let index = 0;
    for (const step of scenario.steps) {
      const label = `${scenario.label}/${index}:${step.op}`;
      const name = step.args["name"] as string;
      warnings.length = 0;
      const r = router;
      switch (step.op) {
        case "register": {
          const description = step.args["description"] as string | null | undefined;
          const got = await outcome(label, step.result, () => r.register(name, step.args["source"], description));
          if (step.result.error_type === undefined) expect(got, label).toBe(step.result.ok);
          break;
        }
        case "unregister": await outcome(label, step.result, () => r.unregister(name)); break;
        case "resolve": {
          const got = await outcome(label, step.result, () => r.resolve(name));
          if (step.result.error_type === undefined) expect(got, label).toBe(step.result.ok);
          break;
        }
        case "route": {
          const state = (step.args["state"] as string | undefined) ?? STATE_TEXT;
          const got = await outcome(label, step.result, () => {
            const decision = r.route(state, null, {
              model: (step.args["model"] as string | null | undefined) ?? null,
              task: (step.args["task"] as string | null | undefined) ?? null,
            });
            return { model: decision.model, reason: decision.reason };
          });
          if (step.result.error_type === undefined) expect(got, label).toEqual(step.result.ok);
          break;
        }
        case "attach":
          await outcome(label, step.result, () => { r.attach(name, { resident: name }); return null; });
          break;
        case "load": {
          const got = await outcome(label, step.result, async () => {
            const agent = (await r.load(name)) as { built?: unknown; resident?: string };
            return agent.built ?? { resident: agent.resident };
          });
          if (step.result.error_type === undefined) {
            const want = step.result.ok as Record<string, Json>;
            // Python's `subfolder` of "" and None both mean the repo root.
            const norm = (v: unknown) => {
              const o = { ...(v as Record<string, unknown>) };
              if ("subfolder" in o && o["subfolder"] === "") o["subfolder"] = null;
              return o;
            };
            expect(norm(got), label).toEqual(norm(want));
          }
          break;
        }
        case "preload":
          await outcome(label, step.result, async () => {
            await r.preload((step.args["names"] as string[] | null) ?? undefined);
            return null;
          });
          break;
        case "unload":
          await outcome(label, step.result, async () => {
            await r.unload((step.args["name"] as string | null) ?? null);
            return null;
          });
          break;
        case "setenv":
          if (step.args["value"] === null) delete process.env[name];
          else process.env[name] = step.args["value"] as string;
          break;
        default: throw new Error(`unknown op ${step.op}`);
      }

      const want = step.state;
      const registered = Object.entries(router.registered).map(([n, v]) => [n, v.source, v.description]);
      // A JS object lists integer-like keys ("9") first, where Python's dict keeps insertion order;
      // only the order of such a name differs, so a scenario that registers one compares sorted.
      const ordered = <T>(rows: T[], key: (row: T) => string): T[] =>
        rows.some((row) => /^(0|[1-9]\d*)$/.test(key(row))) ? [...rows].sort((a, b) => key(a).localeCompare(key(b))) : rows;
      expect(ordered(registered, (row) => String(row[0])), `${label}/registered`).toEqual(
        ordered(want["registered"] as Json[][], (row) => String(row[0])),
      );
      expect(ordered(Object.keys(router.models), String), `${label}/models`).toEqual(
        ordered(want["models"] as string[], String),
      );
      expect(router.loaded, `${label}/loaded`).toEqual(want["loaded"]);
      expect(router.default, `${label}/default`).toBe(want["default"]);
      expect(router.revisions, `${label}/revisions`).toEqual(want["revisions"]);
      expect(router.sha256Digests, `${label}/sha256_digests`).toEqual(want["sha256_digests"]);
      expect(events, `${label}/events`).toEqual(want["events"]);
      expect(warnings, `${label}/warnings`).toEqual(want["warnings"]);
      events.length = 0;
      index++;
    }
  });
});
