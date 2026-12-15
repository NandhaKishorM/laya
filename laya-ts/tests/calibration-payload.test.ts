import { readFileSync } from "node:fs";
import { afterEach, describe, expect, it, vi } from "vitest";
import { Agent } from "../src/agent.js";
import { applyBinningMap } from "../src/common.js";

// `calibration_probe.json` is `laya.calibrate.apply_calibration_payload` over the synthetic inputs of `laya-dotnet/tools/calibration_cases.py`, shared with the .NET
// and Rust ports.
const probe = JSON.parse(
  readFileSync(
    new URL("../../laya-dotnet/tests/Laya.Tests/golden/routing/calibration_probe.json", import.meta.url),
    "utf8",
  ),
);

// Python reads these payloads with `json.load`, which keeps what `JSON.parse` loses: an integer
// apart from a whole float (Python refuses `bins: 2.0`, this port reads it as 2), integers past
// 2**53, and a repr that prints `5.0` rather than `5` in the refusal. The value this port is
// handed has already lost them, so it cannot answer these rows the way Python does.
const NOT_JS = new Set([
  "bins is a whole float",
  "bins is a huge integer",
  "bins is a negative huge integer",
  "a value is a huge integer",
  "a huge integer value after a bad one",
  "a bad value after a huge integer",
  "an out-of-range value before a finite one",
  "the second entry is the bad one",
  "the first entry is the bad one",
  "a refusal beats a temperature warning",
  "a refusal beats an identity warning",
]);

const IDENTITY = "calibration was fitted for model_id_or_path=";

function fakeProvider() {
  return {
    async runEncoder(_b: any) {
      return { lastHidden: [[1, 0], [0, 1]] };
    },
    async runHead(_h: any) {
      return { logits: [[2.0, 0.0]], act: [[3.0, 0.0]] }; // softmax([2, 0]) ~ 0.8808
    },
  };
}
const Q = { q: { type: "choice" as const, instructions: "Pick one", criteria: { a: "A", b: "B" } } };

afterEach(() => vi.restoreAllMocks());

describe("calibration_probe.json payloads", () => {
  for (const row of probe.payloads) {
    let payload: unknown;
    try {
      payload = JSON.parse(row.json);
    } catch {
      payload = undefined; // NaN, Infinity or 1e999: not JSON a JS caller can parse
    }
    const skip = payload === undefined || NOT_JS.has(row.label);
    it.skipIf(skip)(row.label, () => {
      const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
      const make = () => new Agent({ provider: fakeProvider(), cfg: row.identity.cfg, calibration: payload } as any);
      if (row.error_message !== undefined) {
        expect(make).toThrow(row.error_message);
        expect(warn).not.toHaveBeenCalled();
        return;
      }
      const agent = make();
      expect(agent.temperature).toEqual(row.result.temperature);
      expect(agent.temperatureByOptions).toEqual(row.result.temperature_by_options);
      expect(agent.binningMap).toEqual(row.result.binning_map);
      // The checkpoint identity warning has no TS equivalent: the port is not told the
      // model id or subfolder a Python agent compares against.
      const expected = row.warnings.map((w: any) => w.message).filter((m: string) => !m.startsWith(IDENTITY));
      // The shared probe predates #1674. The name warning precedes any value warning.
      if (row.label === "bucket names are not validated" || row.label === "a quote in a clamped bucket name") {
        const keys = row.label === "bucket names are not validated" ? "'', 'bogus'" : `"it's"`;
        expect(warn.mock.calls[0][0]).toBe(
          `laya: this calibration JSON has temperature_by_options key(s) no question can ask for: ${keys}; ` +
            "these entries never apply. A bucket is '<choice|score|noul>:<2|3-5|6-10|11+>' (see common.temp_bucket).",
        );
        expect(warn.mock.calls.length).toBe(expected.length + 1);
      } else {
        expect(warn.mock.calls.length).toBe(expected.length);
      }
    });
  }
});

function decodeFloat(v: number | string): number {
  if (v === "nan") return Number.NaN;
  if (v === "inf") return Number.POSITIVE_INFINITY;
  if (v === "-inf") return Number.NEGATIVE_INFINITY;
  return v as number;
}

describe("calibration_probe.json lookups", () => {
  for (const row of probe.lookups) {
    it(row.label, () => {
      const map = probe.maps[row.map];
      const confidence = decodeFloat(row.confidence);
      const call = () => applyBinningMap(confidence, row.bucket, map);
      if (row.error_message !== undefined) {
        expect(call).toThrow(row.error_message);
        return;
      }
      const expected = decodeFloat(row.result);
      if (Number.isNaN(expected)) expect(call()).toBeNaN();
      else expect(call()).toBe(expected);
    });
  }
});

describe("Agent calibration", () => {
  // Python's `int()` over each string, measured: it strips U+0085 and keeps the BOM, unlike JS `\s`.
  it.each([
    [" 2 ", true], ["+2", true], ["0_2", true], ["\uff12", true], ["\u0662", true], ["\u20282\u3000", true],
    ["\u00852", true], ["\ufeff2", false], ["1__2", false], ["1.5", false], ["", false], ["abc", false],
  ])("reads the version %j as Python's int() does", (version, accepted) => {
    const make = () => new Agent({ provider: fakeProvider(), calibration: { version, temperature: [1, 1, 1] } } as any);
    if (accepted) expect(make).not.toThrow();
    else expect(make).toThrow(/^calibration JSON version must be an integer, got /);
  });

  it("warns with Python's text for the temperatures it had to replace", () => {
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    new Agent({
      provider: fakeProvider(),
      calibration: { temperature: [9.5, 0.1, 1.25], temperature_by_options: { "noul:2": "abc" } },
    } as any);
    expect(warn).toHaveBeenCalledWith(
      "laya: calibration temperatures are invalid or outside [0.5, 5]; using temperature[0]=9.5 -> 5, " +
        "temperature[1]=0.1 -> 0.5, noul:2='abc' -> 1. Treat confidence from the affected entries as uncalibrated.",
    );
  });

  it("is what the decode reads, and a file without a binning map clears one", async () => {
    const binned = new Agent({
      provider: fakeProvider(),
      calibration: { temperature: [1, 1, 1], binning_map: { "choice:2": { bins: 2, values: [0.3, 0.55] } } },
    } as any);
    expect((await binned.systemOne("hello", Q)).answers.q.answer_confidence).toBe(0.55);

    const cleared = new Agent({
      provider: fakeProvider(),
      binningMap: { "choice:2": { bins: 2, values: [0.3, 0.55] } },
      calibration: { temperature: [1, 1, 1] },
    } as any);
    expect(cleared.binningMap).toBeNull();
    expect((await cleared.systemOne("hello", Q)).answers.q.answer_confidence).toBeCloseTo(0.8808, 4);
  });

  it("replaces the checkpoint's temperatures, leaving language overrides on the checkpoint's", () => {
    const agent = new Agent({
      provider: fakeProvider(),
      cfg: { temperature: [1.2, 1.3, 1.4], temperature_by_options: { "choice:2": 1.1 } },
      lang_temperatures: { de: {} },
      calibration: { temperature: [2, 3, 4] },
    } as any);
    expect(agent.temperature).toEqual([2, 3, 4]);
    expect(agent.temperatureByOptions).toEqual({});
    expect(agent.langTemperatures.de.temperature).toEqual([1.2, 1.3, 1.4]);
  });
});
