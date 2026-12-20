import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { jevConfidence } from "../src/index.js";

// `confidence_probe.json` is Python's own `laya.confidence` over the synthetic inputs of
// `laya-dotnet/tools/confidence_cases.py`, shared with the .NET port. The dumper encodes
// Python's non-finite floats as the strings "nan", "inf", and "-inf".
const probe = JSON.parse(
  readFileSync(
    new URL("../../laya-dotnet/tests/Laya.Tests/golden/routing/confidence_probe.json", import.meta.url),
    "utf8",
  ),
  (_key, value) => (value === "nan" ? NaN : value === "inf" ? Infinity : value === "-inf" ? -Infinity : value),
);

describe("confidence_probe.json jev cases", () => {
  it("replays all 96 recorded Python cases (both typed and untyped)", () => {
    expect(probe.jev.length).toBe(96);
    expect(probe.jev.filter((row: { typed: boolean }) => !row.typed).length).toBeGreaterThan(0);
    expect(probe.jev.filter((row: { name: string }) => row.name.startsWith("sum-differs-")).length).toBe(9);
  });

  for (const row of probe.jev) {
    it(row.name, () => {
      const got = jevConfidence(row.answer);
      if (row.result === null) {
        expect(got).toBeNull();
      } else {
        // Bit-for-bit exact against CPython 3.12 (Neumaier compensated sum).
        expect(got).toBe(row.result);
      }
    });
  }
});

describe("jevConfidence edge cases", () => {
  it("rescales finite weights whose sum overflows without mutating the input", () => {
    const cases: Array<[string, unknown[], number[]]> = [
      ["overflow-uniform", [1e308, 1e308], [1.0, 1.0]],
      ["overflow-skewed", [1e308, 8e307], [1.0, 0.8]],
      ["overflow-with-zero", [0.0, 1e308, 1e308], [0.0, 1.0, 1.0]],
      ["overflow-three", [1e308, 5e307, 5e307], [1.0, 0.5, 0.5]],
      ["overflow-bigints", [10n ** 308n, 10n ** 308n], [1.0, 1.0]],
      ["overflow-numeric-strings", ["1e308", "1e308"], [1.0, 1.0]],
      ["small-normal", [1e-308, 8e-309], [1.0, 0.8]],
      ["smallest-subnormal", [5e-324, 5e-324], [1.0, 1.0]],
      ["zero-total", [0.0, 0.0], [1.0, 1.0]],
    ];
    for (const [label, weights, reference] of cases) {
      for (const kind of ["choice", "score"] as const) {
        const toProbs = (vals: unknown[]) =>
          Object.fromEntries(vals.map((v, i) => [kind === "score" ? String(i) : `o${i}`, v]));
        const answer = { type: kind, probabilities: toProbs(weights) };
        const before = { type: kind, probabilities: { ...answer.probabilities } };
        const got = jevConfidence(answer);
        const want = jevConfidence({ type: kind, probabilities: toProbs(reference) });
        expect(got, `${kind}/${label}`).not.toBeNull();
        expect(got!, `${kind}/${label}`).toBeCloseTo(want!, 9);
        expect(got!).toBeGreaterThanOrEqual(0.0);
        expect(got!).toBeLessThanOrEqual(1.0);
        expect(answer).toEqual(before);
      }
    }
  });

  it("parses numeric strings as Python float() does and refuses non-numeric or non-finite strings", () => {
    expect(jevConfidence({ type: "choice", probabilities: { a: "0.9", b: "0.1" } })).toBeCloseTo(0.8, 12);
    expect(jevConfidence({ type: "choice", probabilities: { a: " 0.8 ", b: "+0.2" } })).toBeCloseTo(0.6, 12);
    expect(jevConfidence({ type: "choice", probabilities: { a: "nan", b: 0.5 } })).toBeNull();
    expect(jevConfidence({ type: "choice", probabilities: { a: "inf", b: 0.5 } })).toBeNull();
    expect(jevConfidence({ type: "choice", probabilities: { a: "-inf", b: 0.5 } })).toBeNull();
    expect(jevConfidence({ type: "choice", probabilities: { a: "1e400", b: 0.5 } })).toBeNull();
    expect(jevConfidence({ type: "choice", probabilities: { a: "-0.1", b: 0.5 } })).toBeNull();
    expect(jevConfidence({ type: "choice", probabilities: { a: "0x10", b: 0.5 } })).toBeNull();
    expect(jevConfidence({ type: "choice", probabilities: { a: "", b: 0.5 } })).toBeNull();
    expect(jevConfidence({ type: "choice", probabilities: { a: 10n ** 400n, b: 1 } })).toBeNull();
  });

  it("sorts score keys by Python int() and refuses non-integer score keys", () => {
    const levels: Record<string, number> = {};
    for (let i = 0; i <= 10; i++) levels[String(i)] = 0.0;
    levels["10"] = 1.0;
    expect(jevConfidence({ type: "score", probabilities: levels })).toBe(1.0);

    // Non-trivial ordering: "-1", "0", "2", "10" with peak at "10" vs "2"
    expect(
      jevConfidence({ type: "score", probabilities: { "10": 0.9, "2": 0.1, "-1": 0.0 } }),
    ).toBe(jevConfidence({ type: "score", probabilities: { "0": 0.0, "1": 0.1, "2": 0.9 } }));

    // Unicode decimal digits, sign, whitespace, underscore as Python int() accepts
    expect(
      jevConfidence({ type: "score", probabilities: { " 0 ": 0.0, "+1": 0.95, "\u0662": 0.05 } }),
    ).toBe(0.925);
    expect(
      jevConfidence({ type: "score", probabilities: { "0": 0.0, "1_0": 1.0 } }),
    ).toBe(1.0);

    // Non-integers refused
    expect(jevConfidence({ type: "score", probabilities: { "1.5": 0.5, "2": 0.5 } })).toBeNull();
    expect(jevConfidence({ type: "score", probabilities: { "1e2": 0.5, "2": 0.5 } })).toBeNull();
    expect(jevConfidence({ type: "score", probabilities: { "": 0.5, "2": 0.5 } })).toBeNull();
  });

  it("refuses non-dict answers, non-dict probabilities, and booleans in any position", () => {
    expect(jevConfidence(null)).toBeNull();
    expect(jevConfidence(undefined)).toBeNull();
    expect(jevConfidence([] as unknown as object)).toBeNull();
    expect(jevConfidence({ type: "choice", probabilities: [0.5, 0.5] })).toBeNull();
    expect(jevConfidence({ type: "choice", probabilities: { a: null, b: 0.5 } })).toBeNull();
    expect(jevConfidence({ type: "choice", probabilities: { a: {}, b: 0.5 } })).toBeNull();

    for (const k of [2, 3, 5]) {
      for (let i = 0; i < k; i++) {
        for (const flag of [true, false]) {
          const vals: unknown[] = Array(k).fill(1 / k);
          vals[i] = flag;
          const choiceProbs = Object.fromEntries(vals.map((v, idx) => [`o${idx}`, v]));
          const scoreProbs = Object.fromEntries(vals.map((v, idx) => [String(idx), v]));
          expect(jevConfidence({ type: "choice", probabilities: choiceProbs })).toBeNull();
          expect(jevConfidence({ type: "score", probabilities: scoreProbs })).toBeNull();
        }
      }
    }
  });
});
