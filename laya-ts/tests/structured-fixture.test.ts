import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { answersToJson, questionsFromJsonSchema } from "../src/structured.js";

// `laya-java/fixtures/structured.json` is what `laya/structured.py` answers for each schema,
// refusal and projection; this port reads the same rows.
const fixture = JSON.parse(
  readFileSync(new URL("../../laya-java/fixtures/structured.json", import.meta.url), "utf8"),
);

// Recorded before `_project` stopped passing an unknown label through (laya/structured.py, the
// choice branch): the reference now omits the field, as this port does.
const STALE = new Set(["choice-unknown-label-falls-back-to-the-label"]);

// Score bounds past 2^53 (#1740, #1741): Python's ints are exact at any size and laya-java keeps them
// as BigInteger, but `JSON.parse` turns these into doubles before this port sees them, so it cannot
// reproduce the exact digits. Matching them would need a BigInt-aware JSON reader.
const BEYOND_JS_NUMBER = new Set([
  "score-with-bounds-beyond-uint64",
  "score-straddling-int64-min",
  "score-straddling-int64-max",
  "maximum-below-minimum-beyond-uint64",
  "too-many-score-levels-huge-span",
  "score-projection-beyond-uint64",
  "score-projection-straddling-int64-min-to-long",
  "score-projection-straddling-int64-max-to-bigint",
]);

describe("structured.json", () => {
  for (const row of fixture.schemas) {
    it.skipIf(BEYOND_JS_NUMBER.has(row.case))(`schema ${row.case}`, () => {
      expect(questionsFromJsonSchema(row.schema)).toEqual(row.questions);
    });
  }
  for (const row of fixture.refusals) {
    it.skipIf(BEYOND_JS_NUMBER.has(row.case))(`refusal ${row.case}`, () => {
      expect(() => questionsFromJsonSchema(row.schema)).toThrow(row.error);
    });
  }
  // Python reads `{"anyOf": NaN}` as truthy, so it does not fall through to `oneOf`.
  it("a NaN anyOf is not a fallthrough", () => {
    const schema = { properties: { x: { anyOf: NaN, oneOf: [{ type: "boolean" }, { type: "null" }] } } };
    expect(() => questionsFromJsonSchema(schema)).toThrow("properties.x: unsupported schema {'anyOf': nan, ");
  });
  for (const row of fixture.projections) {
    it.skipIf(STALE.has(row.case) || BEYOND_JS_NUMBER.has(row.case))(`projection ${row.case}`, () => {
      expect(answersToJson(row.answers, row.schema)).toEqual(row.values);
    });
  }
});
