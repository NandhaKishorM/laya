import { afterEach, describe, expect, it, vi } from "vitest";
import { Router, type ModelSpec } from "../src/router.js";

const QUESTIONS = { q: { type: "noul", instructions: "?" } } as const;

function stub(name: string) {
  return {
    name,
    revision: null as string | null,
    async systemOne() {
      return { model: name, answers: {}, usage: { input_tokens: 1, output_tokens: 0 } };
    },
  };
}

function build(extra: Record<string, unknown> = {}) {
  const events: string[] = [];
  const loader = vi.fn(async (name: string, _spec: ModelSpec) => stub(name));
  const router = new Router({
    loader,
    maxLoaded: 3,
    hooks: [
      {
        onLoad: (ctx) => { events.push(`load:${String(ctx.model)}`); },
        onEvict: (ctx) => { events.push(`evict:${String(ctx.model)}`); },
      },
    ],
    ...extra,
  });
  return { router, loader, events };
}

afterEach(() => {
  vi.restoreAllMocks();
  delete process.env["LAYA_SHA256_DIGESTS"];
});

describe("Router.register", () => {
  it("returns the canonical name and serves the checkpoint through the loader", async () => {
    const { router, loader } = build();
    expect(await router.register(" Papers.V2 ", "/tmp/papers", "reads papers")).toBe("papers.v2");
    expect(router.resolve("PAPERS.v2")).toBe("papers.v2");
    const out = await router.predict("hello", QUESTIONS, { model: "papers.v2" });
    expect(out.routing).toMatchObject({ model: "papers.v2", repo: "/tmp/papers" });
    expect(loader).toHaveBeenCalledWith("papers.v2", { repo: "/tmp/papers", subfolder: null });
    expect(router.loaded).toEqual(["papers.v2"]);
  });

  it("expands ~ in a plain path source but keeps a pair's repo as given, as Python does", async () => {
    const { router } = build();
    await router.register("p", ["~/m", "s"]);
    expect(router.registered.p.source).toBe("~/m/s");
    expect(router.models.p).toEqual({ repo: "~/m", subfolder: "s" });
    await router.register("q", "~/m");
    expect(String(router.registered.q.source).startsWith("~")).toBe(false);
  });

  it("accepts a (repo, subfolder) pair and an explicit task=", async () => {
    const { router, loader } = build();
    await router.register("tone", ["acme/laya-tone", "v2"]);
    const out = await router.predict("hello", QUESTIONS, { task: "tone" });
    expect(out.routing.repo).toBe("acme/laya-tone/v2");
    expect(loader).toHaveBeenCalledWith("tone", { repo: "acme/laya-tone", subfolder: "v2" });
  });

  it("replacing a source unloads the resident Agent and fires onEvict; the same source keeps it", async () => {
    const { router, loader, events } = build();
    await router.register("tone", "/a");
    await router.load("tone");
    await router.register("tone", "/a");
    expect(router.loaded).toEqual(["tone"]);
    await router.register("tone", "/b");
    expect(router.loaded).toEqual([]);
    expect(events).toEqual(["load:tone", "evict:tone"]);
    await router.load("tone");
    expect(loader).toHaveBeenLastCalledWith("tone", { repo: "/b", subfolder: null });
  });

  it("a build in flight when its source is replaced is not cached under the new source", async () => {
    let release!: () => void;
    const gate = new Promise<void>((resolve) => { release = resolve; });
    const loader = vi.fn(async (name: string, spec: ModelSpec) => {
      if (spec.repo === "/a") await gate;
      return { ...stub(name), source: spec.repo };
    });
    const router = new Router({ loader });
    await router.register("tone", "/a");
    const first = router.load("tone");
    const replaced = router.register("tone", "/b");
    release();
    expect(((await first) as { source: string }).source).toBe("/a");
    await replaced;
    expect(router.loaded).toEqual([]);
    expect(((await router.load("tone")) as { source: string }).source).toBe("/b");
  });

  it.each([
    ["Bad/Name", "/x", Error, "invalid checkpoint name 'Bad/Name': use lowercase letters, digits, '.', '_' or '-', starting with a letter or digit"],
    ["AUTO", "/x", Error, "invalid checkpoint name 'AUTO': 'auto' means automatic routing in every model= argument"],
    ["vega", "/x", Error, "invalid checkpoint name 'vega': it names the vega lane; pass Router(vega=...) to configure it"],
    ["tone", 42, TypeError, "checkpoint source for 'tone' must be a repo id, a local path or a (repo, subfolder) pair, got int"],
    ["tone", { a: 1 }, TypeError, "checkpoint source for 'tone' must be a repo id, a local path or a (repo, subfolder) pair, got dict"],
    ["tone", ["a", "b", "c"], TypeError, "checkpoint source for 'tone' must be a repo id, a local path or a (repo, subfolder) pair of strings, got ('a', 'b', 'c')"],
    ["tone", [5], TypeError, "checkpoint source for 'tone' must be a repo id, a local path or a (repo, subfolder) pair of strings, got (5,)"],
  ])("refuses %j with %j synchronously and stores nothing", (name, source, type, message) => {
    const { router } = build();
    let thrown: unknown;
    try { void router.register(name, source); } catch (err) { thrown = err; }
    expect((thrown as Error).constructor).toBe(type);
    expect((thrown as Error).message).toBe(message);
    expect(router.registered).toEqual({});
    expect(Object.keys(router.models)).toEqual(["english", "multilingual", "typed-decisions"]);
  });

  it("rolls back to the old entry when a re-registration is refused", async () => {
    const { router } = build();
    await router.register("a", "/a", "A");
    expect(() => router.register("a", 42, "B")).toThrow(TypeError);
    expect(router.registered).toEqual({ a: { source: "/a", description: "A" } });
  });

  it("warns about a name one edit from a built-in, and still registers it", async () => {
    const warn = vi.spyOn(console, "warn").mockImplementation(() => undefined);
    const { router } = build();
    expect(await router.register("englsh", "/x")).toBe("englsh");
    expect(warn).toHaveBeenCalledWith(
      "laya: checkpoint name 'englsh' is one edit from the built-in 'english'; it is registered as a separate checkpoint and 'english' is unchanged.",
    );
    expect(router.models["english"]).toEqual({ repo: "convaiinnovations/laya", subfolder: null });
    warn.mockClear();
    await router.register("tone", "/x");
    await router.register("english", "/mine");
    expect(warn).not.toHaveBeenCalled();
  });

  it("picks up a nested LAYA_SHA256_DIGESTS entry for the name; a mixed value is refused and rolled back", async () => {
    const { router } = build();
    // set after construction: an entry for a name the constructor did not know fails there
    process.env["LAYA_SHA256_DIGESTS"] = JSON.stringify({ papers: { "model.safetensors": "a".repeat(64) } });
    await router.register("papers", "/p");
    expect(router.sha256Digests["papers"]).toEqual({ "model.safetensors": "a".repeat(64) });
    process.env["LAYA_SHA256_DIGESTS"] = JSON.stringify({ english: {}, multilingual: "x" });
    expect(() => router.register("later", "/l")).toThrow(/mixes the two/);
    expect(Object.keys(router.models)).not.toContain("later");
    expect(router.sha256Digests).not.toHaveProperty("later");
  });

  it("keeps a name such as `constructor` apart from Object.prototype", async () => {
    const { router } = build();
    expect(() => router.resolve("constructor")).toThrow(/unknown model 'constructor'/);
    await router.register("constructor", "/c");
    expect(router.resolve("constructor")).toBe("constructor");
    expect(router.registered["constructor"].source).toBe("/c");
  });
});

describe("Router.unregister", () => {
  it("refuses a built-in, the default, and a name it does not know", async () => {
    const { router } = build({ default: "papers", models: { papers: "/p" } });
    expect(() => router.unregister("ml")).toThrow("'multilingual' is a built-in checkpoint and cannot be unregistered");
    expect(() => router.unregister("Papers")).toThrow(
      "'papers' is this Router's default checkpoint; set another default before unregistering it",
    );
    expect(() => router.unregister("nope")).toThrow(/^unknown model 'nope'; choose one of \['english', 'multilingual', 'papers', 'typed-decisions'\]/);
    expect(Object.keys(router.registered)).toEqual(["papers"]);
  });

  it("unloads, fires onEvict and drops source, description, revision and digest entries", async () => {
    const { router, events } = build({
      models: { a: "/a" },
      revisions: { a: "abc" },
      sha256Digests: { a: { "model.safetensors": "a".repeat(64) } },
    });
    await router.register("a", "/a", "desc");
    await router.load("a");
    await router.unregister(" A ");
    expect(events).toEqual(["load:a", "evict:a"]);
    expect(router.loaded).toEqual([]);
    expect(router.registered).toEqual({});
    expect(router.descriptions).toEqual({});
    expect(router.revisions).toEqual({});
    expect(router.sha256Digests).toEqual({});
    expect(() => router.resolve("a")).toThrow(/unknown model 'a'/);
    expect(() => router.route("hi", null, { model: "a" })).toThrow(/unknown model 'a'/);
  });
});

describe("Router.registered and loadedRevisions", () => {
  it("excludes built-ins, reports sources and descriptions, and is JSON-serialisable", async () => {
    const { router } = build();
    expect(router.registered).toEqual({});
    await router.register("papers", "/p", "Papers");
    await router.register("tone", ["acme/tone", "v2"]);
    await router.register("english", "/mine", "ignored");
    const registered = router.registered;
    expect(registered).toEqual({
      papers: { source: "/p", description: "Papers" },
      tone: { source: "acme/tone/v2", description: null },
    });
    expect(JSON.parse(JSON.stringify(registered))).toEqual(registered);
  });

  it("an attached name has no source, is resident, and cannot be rebuilt once unloaded", async () => {
    const { router } = build();
    router.attach("adhoc", stub("adhoc"));
    expect(router.registered["adhoc"]).toEqual({ source: null, description: null });
    expect(router.route("hi", null, { model: "adhoc" }).repo).toBeNull();
    await router.unload("adhoc");
    await expect(router.load("adhoc")).rejects.toThrow(
      "checkpoint 'adhoc' has no source to load from: it was attached as a built Agent and is no longer resident; attach it again, or register a path or repo",
    );
  });

  it("loadedRevisions maps each resident name to its Agent revision or null", async () => {
    const loader = async (name: string) => ({ ...stub(name), revision: name === "english" ? "abc123" : null });
    const router = new Router({ loader, maxLoaded: 3 });
    expect(router.loadedRevisions).toEqual({});
    await router.register("papers", "/p");
    await router.load("english");
    await router.load("papers");
    expect(router.loadedRevisions).toEqual({ english: "abc123", papers: null });
    await router.unload("english");
    expect(router.loadedRevisions).toEqual({ papers: null });
  });
});
