import { describe, expect, it, vi, afterEach } from "vitest";

const ortMocks = vi.hoisted(() => ({ create: vi.fn() }));

vi.mock("onnxruntime-web", () => ({
  Tensor: class {
    constructor(
      public type: string,
      public data: unknown,
      public dims: number[],
    ) {}
  },
  env: {},
  InferenceSession: { create: (...args: unknown[]) => ortMocks.create(...args) },
}));

import { Agent } from "../src/agent.js";
import { createWebProvider, loadWebBundle } from "../src/providers.js";

const batch: any = {
  inputIds: [[1]],
  attentionMask: [[1]],
  markerPos: [[0]],
  markerMask: [[true]],
  qtype: [0],
};

function fetchStub() {
  const calls: string[] = [];
  const files: Record<string, Uint8Array> = {
    "https://example.com/m/encoder.onnx": new Uint8Array([1, 2, 3]),
    "https://example.com/m/encoder.onnx.data": new Uint8Array([4, 5]),
    "https://example.com/m/head.onnx": new Uint8Array([6]),
  };
  const fetchMock = vi.fn(async (url: string) => {
    calls.push(url);
    const body = files[url];
    if (!body) return { ok: false, status: 404, arrayBuffer: async () => new ArrayBuffer(0) };
    return { ok: true, status: 200, arrayBuffer: async () => body.buffer.slice(0) as ArrayBuffer };
  });
  vi.stubGlobal("fetch", fetchMock);
  return { calls, fetchMock };
}

afterEach(() => {
  vi.unstubAllGlobals();
  vi.clearAllMocks();
});

describe("Agent.load in the browser", () => {
  const base = "https://example.com/m";
  const files = [
    "rl_agent_config.json", "tokenizer.json",
    "encoder.onnx", "encoder.onnx.data", "head.onnx", "head.onnx.data",
  ];

  function browserFetch(controller: AbortController, stopAt?: string) {
    vi.stubGlobal("window", {});
    const requests: string[] = [];
    const signals: (AbortSignal | null | undefined)[] = [];
    vi.stubGlobal("fetch", async (url: string, init?: RequestInit) => {
      signals.push(init?.signal);
      const file = url.slice(base.length + 1);
      requests.push(file);
      if (file === stopAt) controller.abort(new Error("switched models"));
      init?.signal?.throwIfAborted();
      if (file === "tokenizer.json") return Response.json({ model: { vocab: { a: 1 }, merges: [] } });
      return Response.json({});
    });
    ortMocks.create.mockResolvedValue({});
    return { requests, signals };
  }

  it.each(files.slice(2))("cancels %s without starting another download or session", async (file) => {
    const c = new AbortController();
    const { requests } = browserFetch(c, file);
    const progress: string[] = [];
    await expect(Agent.load(base, {
      signal: c.signal,
      onProgress: (_done, _total, name) => progress.push(name),
    })).rejects.toThrow("switched models");
    expect(requests).toEqual(files.slice(0, files.indexOf(file) + 1));
    expect(progress).not.toContain(file.replace(/\.data$/, ""));
    expect(ortMocks.create).not.toHaveBeenCalled();
  });

  it("reports metadata and model progress once per logical file", async () => {
    const c = new AbortController();
    const { requests, signals } = browserFetch(c);
    const onProgress = vi.fn();
    await Agent.load(base, { signal: c.signal, onProgress });
    expect(requests).toEqual(files);
    for (const signal of signals) expect(signal).toBe(c.signal);
    expect(onProgress.mock.calls).toEqual([
      [1, 2, "rl_agent_config.json"], [2, 2, "tokenizer.json"],
      [1, 2, "encoder.onnx"], [2, 2, "head.onnx"],
    ]);
  });
});

describe("web session setup", () => {
  const base = "https://example.com/m";

  it.each([1, 2])("releases the sessions created when load is cancelled during create #%i", async (at) => {
    fetchStub();
    const c = new AbortController();
    const sessions = [{ release: vi.fn() }, { release: vi.fn() }];
    let created = 0;
    ortMocks.create.mockImplementation(async () => {
      const session = sessions[created++];
      if (created === at) c.abort();
      return session;
    });

    await expect(createWebProvider(base, { signal: c.signal })).rejects.toMatchObject({ name: "AbortError" });
    expect(created).toBe(at);
    expect(sessions[0].release).toHaveBeenCalledTimes(1);
    expect(sessions[1].release).toHaveBeenCalledTimes(at - 1);
  });

  it("does not start a WASM retry when the first create rejects after cancellation", async () => {
    fetchStub();
    const c = new AbortController();
    const reason = new Error("load cancelled");
    ortMocks.create.mockImplementationOnce(async () => {
      c.abort(reason);
      throw new Error("device lost");
    });
    await expect(createWebProvider(base, { signal: c.signal })).rejects.toBe(reason);
    expect(ortMocks.create).toHaveBeenCalledTimes(1);
  });

  it("preserves the head failure even if releasing the fallback encoder fails", async () => {
    fetchStub();
    const release = vi.fn().mockRejectedValue(new Error("cleanup failed"));
    const headError = new Error("bad head");
    ortMocks.create
      .mockRejectedValueOnce(new Error("WebGPU unavailable"))
      .mockResolvedValueOnce({ release })
      .mockRejectedValueOnce(headError);
    await expect(createWebProvider(base)).rejects.toBe(headError);
    expect(release).toHaveBeenCalledTimes(1);
  });
});

describe("web provider external data", () => {
  it("mounts the sidecar via externalData", async () => {
    fetchStub();
    ortMocks.create.mockImplementation(async (_buf: unknown, opts: any) => ({
      run: async () => ({ lastHidden: { data: new Float32Array([1, 2]), dims: [1, 1, 2] } }),
      usedOpts: opts,
    }));
    await createWebProvider("https://example.com/m");
    const encCall = ortMocks.create.mock.calls.find((c) =>
      (c[1] as any)?.executionProviders?.includes("webgpu"),
    );
    expect(encCall).toBeDefined();
    const ext = (encCall![1] as any).externalData;
    expect(ext).toHaveLength(1);
    expect(ext[0].path).toBe("encoder.onnx.data");
    expect(Array.from(ext[0].data as Uint8Array)).toEqual([4, 5]);
  });

  it("re-reads encoder bytes on a [WebGPU] run failure and sticks with WASM", async () => {
    const { calls } = fetchStub();
    const webgpuErr = new Error('[WebGPU] Kernel "SkipLayerNormalization" failed. Error: Beta must be 1D');
    const goodRun = async () => ({ lastHidden: { data: new Float32Array([1, 2]), dims: [1, 1, 2] } });
    ortMocks.create.mockImplementation(async (_buf: unknown, opts: any) =>
      (opts as any)?.executionProviders?.includes("webgpu")
        ? { run: async () => { throw webgpuErr; } }
        : { run: goodRun },
    );
    const c = new AbortController();
    const provider = await createWebProvider("https://example.com/m", { signal: c.signal });
    c.abort(); // A later inference-time fallback is independent of the completed load.
    const encFetches = () => calls.filter((u) => u === "https://example.com/m/encoder.onnx").length;
    expect(encFetches()).toBe(1);
    const out = await provider.runEncoder(batch);
    expect(out.lastHidden).toEqual([[[1, 2]]]);
    // Fallback re-reads instead of reusing 1GB+ retained buffers.
    expect(encFetches()).toBe(2);
    const wasmCreates = ortMocks.create.mock.calls.filter(
      (c) => !(c[1] as any)?.executionProviders?.includes("webgpu"),
    );
    expect(wasmCreates.length).toBeGreaterThanOrEqual(2); // head + fallback encoder
    const encWasm = wasmCreates.find((c) => (c[1] as any)?.externalData?.[0]?.path === "encoder.onnx.data");
    expect(encWasm).toBeDefined();
    // Second run goes straight to WASM: no new session, no new fetch.
    await provider.runEncoder(batch);
    expect(encFetches()).toBe(2);
  });
});

describe("web provider URL slashes", () => {
  function stubFiles() {
    const fetchMock = vi.fn(async (_url: string) => ({
      ok: true,
      status: 200,
      arrayBuffer: async () => new TextEncoder().encode("{}").buffer,
    }));
    vi.stubGlobal("fetch", fetchMock);
    ortMocks.create.mockResolvedValue({ run: async () => ({}) });
    return fetchMock;
  }

  it.each([
    ["https://example.com/m///", "/v1//child///", "https://example.com/m/v1//child"],
    ["https://example.com/m", "", "https://example.com/m"],
    ["https://example.com/m", null, "https://example.com/m"],
    ["https://example.com/m///", "///", "https://example.com/m/"],
    ["https://example.com/m/\n", "/sub/\n", "https://example.com/m/\n/sub/\n"],
    ["https://example.com/m", "/∕sub\\///", "https://example.com/m/∕sub\\"],
    ["owner/model", "/v1//child///", "https://huggingface.co/owner/model/resolve/pinned/v1//child"],
    ["owner/model", "///", "https://huggingface.co/owner/model/resolve/pinned/"],
  ])("keeps bundle URL semantics for %s and subfolder %s", async (repo, subfolder, base) => {
    const fetchMock = stubFiles();
    const bundle = await loadWebBundle(repo!, { subfolder, revision: "pinned" });
    expect(bundle.dir).toBe(base);
    expect(fetchMock.mock.calls.map(call => call[0])).toEqual([
      `${base}/rl_agent_config.json`, `${base}/tokenizer.json`,
    ]);
  });

  it.each([
    ["https://example.com/m///", "https://example.com/m"],
    ["//example.com/a//b///", "//example.com/a//b"],
    ["", ""],
    ["///", ""],
    ["https://example.com/m/\n", "https://example.com/m/\n"],
    ["https://example.com/m∕\\///", "https://example.com/m∕\\"],
  ])("keeps model and sidecar paths for %s", async (url, base) => {
    const fetchMock = stubFiles();
    await createWebProvider(url);
    expect(fetchMock.mock.calls.map(call => call[0])).toEqual([
      `${base}/encoder.onnx`, `${base}/encoder.onnx.data`,
      `${base}/head.onnx`, `${base}/head.onnx.data`,
    ]);
    expect(ortMocks.create.mock.calls.map(call => call[1].externalData[0].path))
      .toEqual(["encoder.onnx.data", "head.onnx.data"]);
  });

  it("handles long interior slash runs before a non-slash suffix", async () => {
    const fetchMock = stubFiles();
    const slashes = "/".repeat(100_000);
    const repo = `https://example.com/${slashes}model`;
    const subfolder = `${slashes}sub${slashes}leaf${slashes}`;
    const base = `${repo}/sub${slashes}leaf`;
    const bundle = await loadWebBundle(`${repo}${slashes}`, { subfolder });
    expect(bundle.dir).toBe(base);
    await createWebProvider(`${base}${slashes}`);
    expect(fetchMock.mock.calls.map(call => call[0])).toEqual([
      `${base}/rl_agent_config.json`, `${base}/tokenizer.json`,
      `${base}/encoder.onnx`, `${base}/encoder.onnx.data`,
      `${base}/head.onnx`, `${base}/head.onnx.data`,
    ]);
  });
});
