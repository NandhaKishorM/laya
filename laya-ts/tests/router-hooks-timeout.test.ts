import { describe, expect, it } from "vitest";
import { Router } from "../src/router.js";
import type { BatchRequest } from "../src/index.js";

// Per-call `hooks_timeout` on Router.route / route_batch / predict_batch (laya/router.py):
// `timeout = self.hooks_timeout if hooks_timeout is None else validate_timeout(hooks_timeout)`.
// route and routeBatch are synchronous, so they validate the value but cannot interrupt a hook.
describe("Router per-call hooksTimeout", () => {
  const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));
  const noul = { q: { type: "noul", instructions: "?" } };
  const stubAgent = {
    systemOne: async () => ({ model: "stub", answers: { q: "yes" }, usage: {} }),
  };
  const make = (opts: Record<string, unknown> = {}) =>
    new Router({ loader: async () => stubAgent, ...opts });
  const batch = (): BatchRequest[] => [{ state: "text", questions: noul } as unknown as BatchRequest];
  const BOOL = /hooks_timeout must be a positive finite number or None, not a bool; got True/;
  const NONPOS = /hooks_timeout must be a positive finite number or None; got -1/;

  it("refuses an invalid per-call value on route, routeBatch and predictBatch, with no hook installed", async () => {
    const router = make();
    expect(() => router.route("text", noul, { hooksTimeout: true as never })).toThrow(BOOL);
    expect(() => router.route("text", noul, { hooksTimeout: -1 })).toThrow(NONPOS);
    expect(() => router.route("text", noul, { hooks_timeout: -1 })).toThrow(NONPOS);
    expect(() => router.routeBatch(batch(), { hooksTimeout: true as never })).toThrow(BOOL);
    expect(() => router.routeBatch(batch(), { hooksTimeout: -1 })).toThrow(NONPOS);
    await expect(router.predictBatch(batch(), null, { hooksTimeout: true as never })).rejects.toThrow(BOOL);
    await expect(router.predictBatch(batch(), null, { hooksTimeout: -1 })).rejects.toThrow(NONPOS);
    // An empty batch returns before the value is read, as in Python's route_batch.
    expect(router.routeBatch([], { hooksTimeout: -1 })).toEqual([]);
  });

  it("route composes the hooks before validating the timeout, in Python's order", () => {
    const router = make();
    expect(() => router.route("text", noul, { hooks: 42 as never, hooksTimeout: -1 })).toThrow(TypeError);
    expect(() => router.route("text", noul, { hooks: 42 as never, hooksTimeout: -1 })).toThrow(/hooks must be Hook objects/);
  });

  it("falls back to the Router's value for a null or absent per-call value", async () => {
    const router = make({ hooksTimeout: 0.01 });
    const slow = async () => { await sleep(200); };
    for (const hooksTimeout of [null, undefined]) {
      await expect(
        router.predictBatch(batch(), null, { hooksTimeout, onPredictStart: slow }),
      ).rejects.toThrow(/exceeded 0\.01s/);
    }
    expect(() => router.route("text", noul, { hooksTimeout: null })).not.toThrow();
    expect(router.routeBatch(batch(), { hooksTimeout: null })).toHaveLength(1);
  });

  it("enforces the per-call limit on predictBatch start and end hooks", async () => {
    const router = make();
    await expect(
      router.predictBatch(batch(), null, { hooksTimeout: 0.01, onPredictStart: async () => { await sleep(200); } }),
    ).rejects.toThrow(/exceeded 0\.01s/);
    await expect(
      router.predictBatch(batch(), null, { hooksTimeout: 0.01, onPredictEnd: async () => { await sleep(200); } }),
    ).rejects.toThrow(/exceeded 0\.01s/);
    // With no per-call value and no Router value, nothing is bounded.
    await expect(
      router.predictBatch(batch(), null, { onPredictStart: async () => { await sleep(50); } }),
    ).resolves.toHaveLength(1);
  });

  it("enforces the Router-wide limit on predictBatch when no per-call value is given", async () => {
    const router = make({ hooksTimeout: 0.01 });
    await expect(
      router.predictBatch(batch(), null, { onPredictStart: async () => { await sleep(200); } }),
    ).rejects.toThrow(/exceeded 0\.01s/);
    await expect(
      router.predictBatch(batch(), null, { onPredictEnd: async () => { await sleep(200); } }),
    ).rejects.toThrow(/exceeded 0\.01s/);
  });

  it("lets a per-call limit replace the Router's, looser or tighter", async () => {
    const tight = make({ hooksTimeout: 0.01 });
    await expect(
      tight.predictBatch(batch(), null, { hooksTimeout: 1, onPredictStart: async () => { await sleep(50); } }),
    ).resolves.toHaveLength(1);
    await expect(
      tight.predictBatch(batch(), null, { hooksTimeout: 1, onPredictEnd: async () => { await sleep(50); } }),
    ).resolves.toHaveLength(1);
    const loose = make({ hooksTimeout: 1 });
    await expect(
      loose.predictBatch(batch(), null, { hooksTimeout: 0.01, onPredictStart: async () => { await sleep(200); } }),
    ).rejects.toThrow(/exceeded 0\.01s/);
  });

  it("reports a timed-out batch hook instead of raising when hooksRaise is false", async () => {
    const router = make({ hooksTimeout: 0.01, hooksRaise: false });
    const results = await router.predictBatch(batch(), null, {
      onPredictStart: async () => { await sleep(200); },
    });
    expect(results).toHaveLength(1);
    expect(results[0]).toMatchObject({ model: "stub" });
  });
});
