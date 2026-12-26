import { describe, expect, it, vi } from "vitest";
import { Router } from "../src/router.js";

function gate() {
  let open!: () => void;
  const wait = new Promise<void>((resolve) => { open = resolve; });
  return { wait, open };
}

describe("Router load lifecycle", () => {
  it("keeps the attached Agent for a cold load and its waiters, with one LRU entry", async () => {
    const started = gate(), release = gate();
    const loader = vi.fn(async () => {
      started.open();
      await release.wait;
      return { revision: "downloaded" };
    });
    const onLoad = vi.fn(), onEvict = vi.fn();
    const router = new Router({ loader, maxLoaded: 1, hooks: [{ onLoad, onEvict }] });
    const first = router.load("english");
    const joined = router.load("en");
    await started.wait;
    const attached = { revision: "local" };
    router.attach("en", attached);
    release.open();

    expect(await first).toBe(attached);
    expect(await joined).toBe(attached);
    expect(await router.load("english")).toBe(attached);
    expect(loader).toHaveBeenCalledTimes(1);
    expect(router.loaded).toEqual(["english"]);
    expect(router.loadedRevisions).toEqual({ english: "local" });
    expect(onLoad).not.toHaveBeenCalled();
    expect(onEvict).not.toHaveBeenCalled();
  });

  it("skips the queued loader if an Agent was already attached in the same turn", async () => {
    const loader = vi.fn();
    const router = new Router({ loader });
    const first = router.load("en");
    const attached = router.attach("english", {});
    expect(await first).toBe(attached);
    expect(loader).not.toHaveBeenCalled();
  });

  it("does not put an evicted attachment back when its old loader finishes", async () => {
    const started = gate(), release = gate();
    const router = new Router({
      maxLoaded: 1,
      loader: async (name) => {
        if (name === "english") {
          started.open();
          await release.wait;
        }
        return { name };
      },
    });
    const first = router.load("en");
    await started.wait;
    router.attach("english", {});
    await router.load("ml");
    release.open();
    await first;
    expect(router.loaded).toEqual(["multilingual"]);
  });

  it.each(["en", null])("unload(%s) waits for the old build without dropping its replacement", async (name) => {
    const started = gate(), release = gate();
    const old = {}, next = {};
    const loader = vi.fn().mockImplementationOnce(async () => {
      started.open();
      await release.wait;
      return old;
    }).mockResolvedValue(next);
    const onLoad = vi.fn(), onEvict = vi.fn();
    const router = new Router({ loader, hooks: [{ onLoad, onEvict }] });
    const first = router.load("english");
    await started.wait;
    const done = vi.fn();
    const unloading = router.unload(name).then(done);
    expect(await router.load("english")).toBe(next);
    expect(done).not.toHaveBeenCalled();
    release.open();

    expect(await first).toBe(old);
    await unloading;
    expect(await router.load("en")).toBe(next);
    expect(router.loaded).toEqual(["english"]);
    expect(onLoad).toHaveBeenCalledTimes(1);
    expect(onLoad.mock.calls[0][0].agent).toBe(next);
    expect(onEvict).not.toHaveBeenCalled();
  });

  it("a retired failure cannot clear a newer build under the same name", async () => {
    const releaseOld = gate(), releaseNew = gate();
    const loader = vi.fn()
      .mockImplementationOnce(async () => { await releaseOld.wait; throw new Error("v1"); })
      .mockImplementationOnce(async () => { await releaseNew.wait; return {}; });
    const router = new Router({ loader });
    const first = router.load("en");
    const unloading = router.unload("english");
    const second = router.load("english");
    const failed = expect(first).rejects.toThrow("v1");
    releaseOld.open();
    await failed;
    await unloading;
    const joined = router.load("en");
    releaseNew.open();
    expect(await joined).toBe(await second);
    expect(loader).toHaveBeenCalledTimes(2);
  });

  it("unloading a failed build neither rejects nor waits for an unrelated checkpoint", async () => {
    const release = gate(), other = gate();
    const router = new Router({
      loader: async (name) => {
        if (name === "multilingual") return other.wait;
        await release.wait;
        throw new Error("missing weights");
      },
    });
    const unrelated = router.load("ml");
    const first = router.load("en");
    const error = expect(first).rejects.toThrow("missing weights");
    const unload = router.unload("english");
    release.open();
    await unload;
    await error;
    expect(router.loaded).toEqual([]);
    other.open();
    await unrelated;
    expect(router.loaded).toEqual(["multilingual"]);
  });

  it("lets an onLoad hook replace the checkpoint it just loaded", async () => {
    const events: string[] = [];
    const router = new Router({
      models: { tone: "/v1" },
      loader: (_name, spec) => ({ revision: spec.repo }),
      hooksRaise: true,
      hooksTimeout: 1,
      hooks: [{
        async onLoad(ctx) {
          const { revision } = ctx.agent as { revision: string };
          events.push(`load:${revision}`);
          if (revision === "/v1") await router.register("tone", "/v2");
        },
        onEvict(ctx) { events.push(`evict:${ctx.model}`); },
      }],
    });
    expect(await router.load("tone")).toEqual({ revision: "/v1" });
    expect(await router.load("tone")).toEqual({ revision: "/v2" });
    expect(events).toEqual(["load:/v1", "evict:tone", "load:/v2"]);
  });
});
