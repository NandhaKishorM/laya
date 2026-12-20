import { describe, expect, it } from "vitest";
import { QTYPES, QTYPE_NAMES, analyse, detectLanguage } from "../src/index.js";

describe("exports parity (#1707)", () => {
  it("exports detectLanguage as the same function object as analyse", () => {
    expect(detectLanguage).toBe(analyse);
  });

  it("detectLanguage(x) deep-equals analyse(x) across inputs", () => {
    const english = "The customer asked for a refund on order #42.";
    const german = "Ich kann mich nicht anmelden und brauche Hilfe.";
    const structured = { subject: "Order issue", body: german };

    expect(detectLanguage(english)).toEqual(analyse(english));
    expect(detectLanguage(german)).toEqual(analyse(german));
    expect(detectLanguage(structured, { explain: true })).toEqual(analyse(structured, { explain: true }));
  });

  it("exports frozen QTYPES matching Python", () => {
    expect(QTYPES).toEqual({ choice: 0, score: 1, noul: 2 });
    expect(Object.isFrozen(QTYPES)).toBe(true);
  });

  it("exports frozen QTYPE_NAMES as the inverse of QTYPES", () => {
    expect(QTYPE_NAMES).toEqual({ 0: "choice", 1: "score", 2: "noul" });
    expect(Object.isFrozen(QTYPE_NAMES)).toBe(true);
  });
});
