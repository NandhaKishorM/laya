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

describe("structured.json", () => {
  for (const row of fixture.schemas) {
    it(`schema ${row.case}`, () => {
      expect(questionsFromJsonSchema(row.schema)).toEqual(row.questions);
    });
  }
  for (const row of fixture.refusals) {
    it(`refusal ${row.case}`, () => {
      expect(() => questionsFromJsonSchema(row.schema)).toThrow(row.error);
    });
  }
  // Python reads `{"anyOf": NaN}` as truthy, so it does not fall through to `oneOf`.
  it("a NaN anyOf is not a fallthrough", () => {
    const schema = { properties: { x: { anyOf: NaN, oneOf: [{ type: "boolean" }, { type: "null" }] } } };
    expect(() => questionsFromJsonSchema(schema)).toThrow("properties.x: unsupported schema {'anyOf': nan, ");
  });
  for (const row of fixture.projections) {
    it.skipIf(STALE.has(row.case))(`projection ${row.case}`, () => {
      expect(answersToJson(row.answers, row.schema)).toEqual(row.values);
    });
  }
});
