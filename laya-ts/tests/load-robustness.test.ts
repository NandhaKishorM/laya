import { describe, expect, it, vi, afterEach } from "vitest";
import { createWebProvider, loadWebBundle } from "../src/providers.js";

afterEach(() => vi.unstubAllGlobals());

function jsonResponse(obj: unknown, ok = true, status = 200) {
  const text = JSON.stringify(obj);
  const buf = new TextEncoder().encode(text).buffer as ArrayBuffer;
  return {
    ok,
    status,
    clone: () => jsonResponse(obj, ok, status),
    arrayBuffer: async () => buf.slice(0),
  };
}

describe("load robustness", () => {
  it("retries transient 503 then succeeds", async () => {
    const fetchMock = vi.fn()
      .mockResolvedValueOnce({ ok: false, status: 503, arrayBuffer: async () => new ArrayBuffer(0), clone: () => ({}) })
      .mockResolvedValueOnce(jsonResponse({ max_len: 512 }))
      .mockResolvedValueOnce(jsonResponse({ model: { vocab: {}, merges: [] }, added_tokens: [] }));
    vi.stubGlobal("fetch", fetchMock);
    const progress: string[] = [];
    const bundle = await loadWebBundle("https://example.com/m", {
      onProgress: (_d: number, _t: number, f: string) => progress.push(f),
    } as any);
    expect(bundle.cfg).toEqual({ max_len: 512 });
    expect(fetchMock.mock.calls.length).toBeGreaterThanOrEqual(3);
    expect(progress.length).toBeGreaterThan(0);
  });
  it("aborted signal throws without retry", async () => {
    const c = new AbortController();
    c.abort();
    vi.stubGlobal("fetch", vi.fn(async (_u: any, init: any) => {
      if (init?.signal?.aborted ?? c.signal.aborted) throw new DOMException("aborted", "AbortError");
      return jsonResponse({});
    }));
    await expect(loadWebBundle("https://example.com/m", { signal: c.signal } as any)).rejects.toThrow();
  });
});

describe("web provider downloads", () => {
  function onnxBytes() {
    return {
      ok: true,
      status: 200,
      clone: () => ({}),
      arrayBuffer: async () => new Uint8Array([0, 1, 2, 3]).buffer as ArrayBuffer,
    };
  }
  it("passes signal to the model fetches and reports per-file progress", async () => {
    const seen: Array<{ url: string; signal: unknown }> = [];
    vi.stubGlobal("fetch", vi.fn(async (url: string, init: any) => {
      seen.push({ url, signal: init?.signal ?? null });
      return onnxBytes();
    }));
    const progress: Array<[number, number, string]> = [];
    const c = new AbortController();
    // Garbage bytes: the real runtime rejects at session creation, after the
    // fetches already carried the signal and the progress fired.
    await expect(
      createWebProvider("https://example.com/m", {
        signal: c.signal,
        onProgress: (d: number, t: number, f: string) => progress.push([d, t, f]),
      } as any),
    ).rejects.toThrow();
    const encFetch = seen.find((s) => s.url.endsWith("encoder.onnx"));
    const headFetch = seen.find((s) => s.url.endsWith("head.onnx"));
    expect(encFetch?.signal).toBe(c.signal);
    expect(headFetch?.signal).toBe(c.signal);
    expect(progress).toEqual([
      [1, 2, "encoder.onnx"],
      [2, 2, "head.onnx"],
    ]);
  });
});

describe("load abort semantics", () => {
  it("cancels a pending retry delay and preserves the caller's reason", async () => {
    vi.useFakeTimers();
    try {
      const c = new AbortController();
      const fetchMock = vi.fn(async () => jsonResponse({}, false, 503));
      vi.stubGlobal("fetch", fetchMock);
      const pending = loadWebBundle("https://example.com/m", { signal: c.signal });
      await vi.advanceTimersByTimeAsync(0);
      expect(vi.getTimerCount()).toBe(1);
      const reason = new Error("no longer needed");
      const rejected = expect(pending).rejects.toBe(reason);
      c.abort(reason);
      const timers = vi.getTimerCount();
      await vi.runAllTimersAsync();
      await rejected;
      expect(timers).toBe(0);
      expect(fetchMock).toHaveBeenCalledTimes(1);
    } finally {
      vi.useRealTimers();
    }
  });

  it("does not substitute a warm cache entry for a cancelled request", async () => {
    const c = new AbortController();
    const match = vi.fn(async () => jsonResponse({}));
    vi.stubGlobal("caches", { open: async () => ({ match }) });
    const fetchMock = vi.fn(async () => {
      c.abort();
      throw c.signal.reason;
    });
    vi.stubGlobal("fetch", fetchMock);
    await expect(loadWebBundle("https://example.com/m", { signal: c.signal }))
      .rejects.toMatchObject({ name: "AbortError" });
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it("checks for cancellation while reading an offline response", async () => {
    const c = new AbortController();
    const reason = new Error("left the page");
    const hit = {
      arrayBuffer: async () => {
        c.abort(reason);
        return jsonResponse({}).arrayBuffer();
      },
    };
    vi.stubGlobal("caches", { open: async () => ({ match: async () => hit }) });
    vi.stubGlobal("fetch", vi.fn(async () => jsonResponse({}, false, 404)));
    await expect(loadWebBundle("https://example.com/m", { signal: c.signal })).rejects.toBe(reason);
  });

  it("still uses a warm cache on HTTP failure", async () => {
    const hit = { max_len: 512 };
    vi.stubGlobal("caches", { open: async () => ({ match: async () => jsonResponse(hit) }) });
    vi.stubGlobal("fetch", vi.fn(async () => jsonResponse({}, false, 404)));
    const bundle = await loadWebBundle("https://example.com/m");
    expect(bundle.cfg).toEqual(hit);
    expect(bundle.tokenizerJson).toEqual(hit);
  });

  it("does not probe another tokenizer layout or report success after abort", async () => {
    const progress = vi.fn();
    const fetchMock = vi.fn()
      .mockResolvedValueOnce(jsonResponse({}))
      .mockRejectedValueOnce(new DOMException("cancelled", "AbortError"))
      .mockResolvedValueOnce(jsonResponse({}));
    vi.stubGlobal("fetch", fetchMock);
    await expect(loadWebBundle("https://example.com/m", { onProgress: progress }))
      .rejects.toMatchObject({ name: "AbortError" });
    expect(fetchMock).toHaveBeenCalledTimes(2);
    expect(progress).toHaveBeenCalledTimes(1);
  });

  it("aborted signal surfaces AbortError, not Incompatible model", async () => {
    const c = new AbortController();
    c.abort();
    vi.stubGlobal("fetch", vi.fn(async (_u: any, init: any) => {
      if (init?.signal?.aborted ?? c.signal.aborted) throw new DOMException("aborted", "AbortError");
      return jsonResponse({});
    }));
    const err = await loadWebBundle("https://example.com/m", { signal: c.signal } as any).catch((e) => e);
    expect(err?.name).toBe("AbortError");
  });
});
