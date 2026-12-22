import { afterEach, describe, expect, it } from "vitest";
import * as fs from "node:fs";
import * as path from "node:path";
import { fileURLToPath } from "node:url";
import { DigestFileNotFoundError, PINNED_REVISIONS, REVIEWED, resolveRevision, verifyDigests } from "../src/providers.js";
import { digestsFromEnv } from "../src/router.js";

// `revision_probe.json` is Python's own `laya.revisions.resolve_revision` / `verify_digests` and
// `laya.router._digests_from_env` / `_merge_expected_digests` over `laya-dotnet/tools/revision_cases.py`,
// shared with the .NET and Rust SDKs and read from the .NET path (never regenerated here). Every
// `resolve`, `verify` and `digests_from_env` entry is replayed. The 11 `merge` entries are not: that is
// `Router`'s merge of `agent_kwargs["expected_sha256"]` with a per-checkpoint map, and this Router has no
// shared `agentKwargs` channel to merge.
const toolsDir = fileURLToPath(new URL("../../laya-dotnet/tools/", import.meta.url));
const probe = JSON.parse(
  fs.readFileSync(
    new URL("../../laya-dotnet/tests/Laya.Tests/golden/routing/revision_probe.json", import.meta.url),
    "utf8",
  ),
);
const MERGE_ENTRIES_NOT_REPLAYED = 11;

const NAMES = ["LAYA_REVISION", "LAYA_SHA256_DIGESTS"] as const;
const saved = Object.fromEntries(NAMES.map((n) => [n, process.env[n]]));
function setEnv(revision: string | null, digests: string | null): void {
  for (const [name, value] of [["LAYA_REVISION", revision], ["LAYA_SHA256_DIGESTS", digests]] as const) {
    if (value === null) delete process.env[name];
    else process.env[name] = value;
  }
}
afterEach(() => {
  for (const n of NAMES) {
    if (saved[n] === undefined) delete process.env[n];
    else process.env[n] = saved[n];
  }
});

/** Either the value, or the thrown error's name and text, shaped like the recorded `result`. */
async function outcome(fn: () => unknown, dir?: string): Promise<{ ok: unknown } | { error_type: string; error_message: string }> {
  try {
    return { ok: (await fn()) ?? null };
  } catch (e) {
    const err = e as Error;
    let text = err.message;
    if (dir) text = text.split(dir).join("{dir}");
    return { error_type: err.name === "FileNotFoundError" ? "FileNotFoundError" : "ValueError", error_message: text };
  }
}

describe("revision_probe.json", () => {
  it("replays the recorded corpus with the merge entries counted as skipped", () => {
    expect(probe.resolve.length).toBe(33);
    expect(probe.verify.length).toBe(64);
    expect(probe.digests_from_env.length).toBe(24);
    expect(probe.merge.length).toBe(MERGE_ENTRIES_NOT_REPLAYED);
  });

  it("pinned table and the reviewed word equal the recorded ones", () => {
    expect(PINNED_REVISIONS).toEqual(probe.pinned_revisions);
    expect(REVIEWED).toBe(probe.reviewed);
  });

  it("resolveRevision replays every recorded case", async () => {
    for (const e of probe.resolve) {
      setEnv(e.env, null);
      expect(await outcome(() => resolveRevision(e.model, e.revision)), e.label).toEqual(e.result);
    }
  });

  it("verifyDigests replays every recorded case", async () => {
    for (const e of probe.verify) {
      const dir = path.join(toolsDir, ...String(e.dir).split("/"));
      const onnx = e.onnx_path === null ? null : path.join(dir, e.onnx_path);
      setEnv(null, e.env);
      const got = await outcome(() => verifyDigests(dir, e.expected, onnx), dir);
      expect(got, e.label).toEqual(e.result);
    }
  });

  it("a missing file is the FileNotFoundError kind", async () => {
    await expect(verifyDigests(toolsDir, { "nope.bin": "00" })).rejects.toBeInstanceOf(DigestFileNotFoundError);
  });

  it("digestsFromEnv replays every recorded case", async () => {
    const models = (names: string[]) => Object.fromEntries(names.map((n) => [n, {}]));
    for (const e of probe.digests_from_env) {
      setEnv(null, e.env);
      const got = await outcome(() => digestsFromEnv(models(e.models)));
      expect(got, e.label).toEqual(e.result);
    }
  });
});
