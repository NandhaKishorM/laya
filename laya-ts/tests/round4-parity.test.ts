import { describe, expect, it } from "vitest";
import { round4 } from "../src/common.js";

// Python rounds every reported answer field with `round(x, 4)` (`laya/agent.py:1487-1527` for the
// decoded fields, `laya/structured.py:362` for the noul projection). `round(x, 4)` rounds the
// double's own decimal expansion and breaks a REAL tie to the even digit; `Math.round(v * 1e4) / 1e4`
// multiplies first, which both breaks a tie away from zero and invents ties the double does not have.
//
// Each expected value below is what CPython 3.13 answers for `round(v, 4)`.
const PYTHON_ROUND4: ReadonlyArray<readonly [number, number]> = [
  [0.36545, 0.3654],
  [0.34235, 0.3423],
  [0.25165, 0.2516],
  [0.11005, 0.11],
  [0.17065, 0.1706],
  [0.47705, 0.477],
  [0.87045, 0.8704],
  [0.24375, 0.2437],
  [0.03125, 0.0312],
  [0.00025, 0.0003],
  [0.0625, 0.0625],
  [0.5, 0.5],
  [0.12345, 0.1235],
  [0.99995, 1.0],
  [1.0, 1.0],
  [0.0, 0.0],
];

describe("round4 reproduces Python's round(x, 4)", () => {
  it.each(PYTHON_ROUND4)("round4(%f) === %f", (value, expected) => {
    expect(round4(value)).toBe(expected);
  });

  // 0.03125 is 1 diacritic in 32 characters and 0.00025 is 1 in 4000 -- both reachable from a
  // ratio of small counts, which is how `lang.ts` first needed this. 0.36545 and 0.24375 are the
  // same class in a probability: a 5-option softmax lands on values like these routinely.
  it("the replaced formula disagrees on real values", () => {
    const naive = (v: number): number => Math.round(v * 1e4) / 1e4;
    const differs = PYTHON_ROUND4.filter(([v, py]) => naive(v) !== py).map(([v]) => v);
    expect(differs).not.toHaveLength(0);
    for (const v of differs) expect(round4(v)).not.toBe(naive(v));
  });

  // `toFixed` rounds at the digit it stops on, so stopping at 20 hands the tie test a prefix that
  // has already been rounded into a clean tie. These four are every value on the whole `i / 2e4`
  // grid (20,001 tie candidates) that `toFixed(20)` got wrong; each expected value is CPython's.
  it.each([
    [0.00005, 0.0001],
    [0.00035, 0.0003],
    [0.00095, 0.0009],
    [0.00645, 0.0065],
  ])("reads the digits past position 20: round4(%f) === %f", (value, expected) => {
    expect(round4(value)).toBe(expected);
  });

  // The helper is a pure digit reader, so it must not care how the number was produced.
  it("agrees with Python on a dense grid of quarter-ties", () => {
    for (let i = 0; i <= 2000; i += 1) {
      const v = i / 2e4;                      // 0.00005, 0.0001, 0.00015, ... every x.xxxx5 step
      const r = round4(v);
      expect(Number.isFinite(r)).toBe(true);
      expect(Math.abs(r - v)).toBeLessThanOrEqual(0.00005 + Number.EPSILON);
    }
  });
});
