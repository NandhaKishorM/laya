import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { Agent } from "../src/agent.js";
import { refuseUnsupportedOptionLayout } from "../src/common.js";
import { loadNodeBundle, loadWebBundle } from "../src/providers.js";
import { Router } from "../src/router.js";

// Expected texts are Python's own, rendered from laya/common.py::uses_parallel_layout,
// laya/onnx_agent.py (option_layout and temperature refusals) and laya/router.py (null state).

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

const fakeProvider = () => ({
  async runEncoder(_b: any) { return { lastHidden: [[1, 0], [0, 1]] }; },
  async runHead(_h: any) { return { logits: [[2, 0]], act: [[3, 0]] }; },
});

const PARALLEL = "option_layout='parallel' is not supported by the ONNX runtime; load this checkpoint with laya.Agent";
const TYPOS: Array<[unknown, string]> = [
  ["Parallel", "'Parallel'"],
  ["paralel", "'paralel'"],
  [1, "1"],
  [null, "None"],
  [true, "True"],
  [["parallel"], "['parallel']"],
  [{ a: 1 }, "{'a': 1}"],
  [1.5, "1.5"],
  ["it's", `"it's"`],
];
const typoText = (repr: string) => `option_layout must be one of sequential, parallel, got ${repr}`;

describe("option_layout refusal", () => {
  it("refuses parallel and every value outside (sequential, parallel) with Python's text", () => {
    expect(() => refuseUnsupportedOptionLayout({ option_layout: "parallel" })).toThrow(PARALLEL);
    for (const [value, repr] of TYPOS) {
      let msg = "";
      try {
        refuseUnsupportedOptionLayout({ option_layout: value });
      } catch (e) {
        msg = (e as Error).message;
      }
      expect(msg).toBe(typoText(repr));
    }
  });

  it("loads an absent or sequential layout", () => {
    for (const cfg of [{}, { option_layout: "sequential" }]) {
      expect(() => refuseUnsupportedOptionLayout(cfg)).not.toThrow();
      expect(() => new Agent({ provider: fakeProvider(), cfg } as any)).not.toThrow();
    }
  });

  it("refuses at Agent construction, before the temperature shape", () => {
    expect(() => new Agent({ provider: fakeProvider(), cfg: { option_layout: "parallel" } } as any)).toThrow(PARALLEL);
    expect(
      () => new Agent({ provider: fakeProvider(), cfg: { option_layout: "paralel", temperature: [1] } } as any),
    ).toThrow(typoText("'paralel'"));
  });

  it("refuses in the Node loader before any graph is opened", async () => {
    const dir = mkdtempSync(join(tmpdir(), "laya-layout-"));
    try {
      writeFileSync(join(dir, "rl_agent_config.json"), JSON.stringify({ option_layout: "parallel" }));
      await expect(loadNodeBundle(dir)).rejects.toThrow(PARALLEL);
      await expect(Agent.load(dir)).rejects.toThrow(PARALLEL);
      writeFileSync(join(dir, "rl_agent_config.json"), JSON.stringify({ option_layout: "seq" }));
      await expect(loadNodeBundle(dir)).rejects.toThrow(typoText("'seq'"));
      writeFileSync(join(dir, "rl_agent_config.json"), JSON.stringify({ option_layout: "sequential" }));
      expect((await loadNodeBundle(dir)).cfg).toEqual({ option_layout: "sequential" });
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it("refuses in the web loader", async () => {
    const respond = (obj: unknown) => {
      const buf = new TextEncoder().encode(JSON.stringify(obj)).buffer as ArrayBuffer;
      const r = { ok: true, status: 200, arrayBuffer: async () => buf.slice(0), clone: () => r };
      return r;
    };
    vi.stubGlobal("fetch", vi.fn(async () => respond({ option_layout: "parallel" })));
    await expect(loadWebBundle("https://example.com/m")).rejects.toThrow(PARALLEL);
    vi.stubGlobal("fetch", vi.fn(async () => respond({ option_layout: 2 })));
    await expect(loadWebBundle("https://example.com/m")).rejects.toThrow(typoText("2"));
  });
});

describe("temperature shape refusal", () => {
  const message = (id: unknown, raw: unknown) => {
    try {
      new Agent({ provider: fakeProvider(), cfg: { temperature: raw }, modelIdOrPath: id } as any);
    } catch (e) {
      return (e as Error).message;
    }
    return "";
  };

  it("names the model and renders the value as Python's repr", () => {
    expect(message("convaiinnovations/laya", [1.5, 2.5])).toBe(
      "Incompatible model: 'convaiinnovations/laya' temperature must be a list of 3 floats, got [1.5, 2.5]",
    );
    expect(message("D:/m", "1")).toBe("Incompatible model: 'D:/m' temperature must be a list of 3 floats, got '1'");
    expect(message("x", null)).toBe("Incompatible model: 'x' temperature must be a list of 3 floats, got None");
    expect(message("x", 2)).toBe("Incompatible model: 'x' temperature must be a list of 3 floats, got 2");
    expect(message("x", true)).toBe("Incompatible model: 'x' temperature must be a list of 3 floats, got True");
    expect(message("x", { a: 1 })).toBe("Incompatible model: 'x' temperature must be a list of 3 floats, got {'a': 1}");
  });

  it("reads None for a directly constructed Agent, which has no model id", () => {
    expect(message(undefined, [1, 2])).toBe("Incompatible model: None temperature must be a list of 3 floats, got [1, 2]");
  });

  it("still defaults an absent temperature", () => {
    expect(new Agent({ provider: fakeProvider(), cfg: {} } as any).temperature).toEqual([1, 1, 1]);
  });
});

describe("Router null state", () => {
  it("names the media keywords as Python's Router does", async () => {
    const r = new Router({ loader: vi.fn() });
    const err = await r.predict(null, { q: { type: "noul", instructions: "?" } }).catch((e) => e);
    expect(err).toBeInstanceOf(TypeError);
    expect(err.message).toBe("state must not be None; pass a string, dict, or list (or image=, audio=, video=)");
  });
});
