import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { eceScore } from "../src/index.js";

type EceCase = {
  name: string;
  conf: number[];
  correct: (number | boolean)[];
  bins?: number;
  expected: number | "NaN";
};

type RefusalCase = {
  name: string;
  bins?: unknown;
  bins_special?: "NaN" | "Infinity" | "-Infinity";
  empty: boolean;
  error: string;
};

type EceFixture = {
  schema: string;
  cases: EceCase[];
  refusal_cases: RefusalCase[];
};

const fixture = JSON.parse(
  readFileSync(new URL("../fixtures/ece-score.json", import.meta.url), "utf8"),
) as EceFixture;

function decodeSpecial(spec: "NaN" | "Infinity" | "-Infinity"): number {
  if (spec === "NaN") return NaN;
  if (spec === "Infinity") return Infinity;
  return -Infinity;
}

/** Naive left-fold ECE reference used only to prove the corpus exercises pairwise summation. */
function naiveLeftFoldEce(
  conf: readonly number[],
  correct: readonly (number | boolean)[],
  bins: number = 15,
): number {
  if (conf.length === 0) return NaN;
  const step = 1.0 / bins;
  const edges = Array.from({ length: bins }, (_, k) => k * step);
  edges.push(1.0);
  let e = 0.0;
  for (let i = 0; i < bins; i++) {
    const lo = edges[i];
    const hi = edges[i + 1];
    let count = 0;
    let confSum = 0.0;
    let corrSum = 0.0;
    for (let j = 0; j < conf.length; j++) {
      const c = conf[j];
      if ((i === 0 ? c >= lo : c > lo) && c <= hi) {
        count += 1;
        confSum += c;
        const y = correct[j];
        corrSum += typeof y === "boolean" ? (y ? 1.0 : 0.0) : y;
      }
    }
    if (count > 0) {
      e += (count / conf.length) * Math.abs(confSum / count - corrSum / count);
    }
  }
  return e;
}

describe("eceScore Python parity fixtures", () => {
  it("uses the expected fixture schema", () => {
    expect(fixture.schema).toBe("laya-ece-score/1");
  });

  for (const c of fixture.cases) {
    it(`matches Python bit-for-bit: ${c.name}`, () => {
      const got = c.bins === undefined
        ? eceScore(c.conf, c.correct)
        : eceScore(c.conf, c.correct, c.bins);
      const want = c.expected === "NaN" ? NaN : c.expected;
      expect(Object.is(got, want)).toBe(true);
      expect(got).toBe(want);
    });
  }

  it("corpus includes a >128-element case where pairwise sum differs from naive left-fold", () => {
    const distinguishing = fixture.cases.filter((c) => {
      if (c.conf.length <= 128 || c.expected === "NaN") return false;
      const naive = c.bins === undefined
        ? naiveLeftFoldEce(c.conf, c.correct)
        : naiveLeftFoldEce(c.conf, c.correct, c.bins);
      return !Object.is(c.expected, naive);
    });
    expect(distinguishing.length).toBeGreaterThanOrEqual(1);
    for (const c of distinguishing) {
      const got = c.bins === undefined
        ? eceScore(c.conf, c.correct)
        : eceScore(c.conf, c.correct, c.bins);
      expect(Object.is(got, c.expected)).toBe(true);
    }
  });

  describe("refuses invalid bins with Python's exact error message", () => {
    for (const r of fixture.refusal_cases) {
      it(r.name, () => {
        const binsVal = r.bins_special !== undefined ? decodeSpecial(r.bins_special) : r.bins;
        const conf = r.empty ? [] : [0.9, 0.1];
        const correct = r.empty ? [] : [1, 0];
        expect(() => eceScore(conf, correct, binsVal as number)).toThrow(new Error(r.error));
      });
    }
  });

  describe("input length validation", () => {
    it("throws on mismatched non-empty lengths", () => {
      expect(() => eceScore([0.5, 0.8], [true])).toThrow(/same length.*2.*1/);
      expect(() => eceScore([0.5], [1, 0])).toThrow(/same length.*1.*2/);
    });

    it("throws when one array is empty and the other is non-empty", () => {
      expect(() => eceScore([], [true])).toThrow(/same length.*0.*1/);
      expect(() => eceScore([0.5], [])).toThrow(/same length.*1.*0/);
    });
  });

  describe("package index export and boolean/numeric equivalence", () => {
    it("treats boolean and 0/1 numeric correct arrays identically", () => {
      const conf = [0.1, 0.25, 0.5, 0.75, 0.9];
      const asBool = eceScore(conf, [false, false, true, true, true], 15);
      const asNum = eceScore(conf, [0, 0, 1, 1, 1], 15);
      expect(Object.is(asBool, asNum)).toBe(true);
    });
  });
});
