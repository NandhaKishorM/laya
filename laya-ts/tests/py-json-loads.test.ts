import { describe, expect, it } from "vitest";
import { pyJsonLoads } from "../src/common.js";

// What Python's json.loads accepts and refuses (checked against CPython 3.12).
describe("pyJsonLoads", () => {
  it("reads the bare NaN, Infinity and -Infinity tokens Python accepts, in value positions", () => {
    expect(pyJsonLoads('{"a": NaN, "b": [Infinity, -Infinity], "c": 1}')).toEqual({
      a: NaN, b: [Infinity, -Infinity], c: 1,
    });
    expect(pyJsonLoads("NaN")).toBeNaN();
  });

  it("refuses a token where a key belongs, as Python does", () => {
    expect(() => pyJsonLoads('{NaN: "00"}')).toThrow();
    expect(() => pyJsonLoads('{Infinity: {"x": "y"}}')).toThrow();
  });

  it("leaves strings alone, including ones that spell a token or look like a marker", () => {
    expect(pyJsonLoads('{"NaN": "Infinity", "k": "-Infinity"}')).toEqual({ NaN: "Infinity", k: "-Infinity" });
    expect(pyJsonLoads('{"a": "\\ue000py:Infinity"}')).toEqual({ a: "\ue000py:Infinity" });
    expect(pyJsonLoads('{"a": {"__laya_py_json": "NaN"}}')).toEqual({ a: { __laya_py_json: "NaN" } });
  });

  it("refuses what is not JSON", () => {
    for (const bad of ["", "{", "nan", "{'a': 1}", "[1,]"]) expect(() => pyJsonLoads(bad)).toThrow();
  });
});

describe("LAYA_SHA256_DIGESTS whitespace", () => {
  it("strips what Python's str.strip() strips and keeps a BOM, so a BOM-led value is refused", async () => {
    const { pyStrip } = await import("../src/common.js");
    expect(pyStrip(" \t\x1c{}\u0085\n")).toBe("{}");
    expect(pyStrip("\ufeff{}")).toBe("\ufeff{}");
    expect(() => pyJsonLoads(pyStrip("\ufeff{}"))).toThrow();
  });
});

describe("pyJsonLoads keys", () => {
  it("keeps a __proto__ key as an ordinary own key, as JSON.parse and Python do", () => {
    const v = pyJsonLoads('{"__proto__": "x", "a": NaN}') as Record<string, unknown>;
    expect(Object.keys(v)).toEqual(["__proto__", "a"]);
    expect(Object.getOwnPropertyDescriptor(v, "__proto__")?.value).toBe("x");
    expect(Object.getPrototypeOf(v)).toBe(Object.prototype);
    const nested = pyJsonLoads('{"__proto__": {"encoder.onnx": "ab"}}') as Record<string, unknown>;
    expect(Object.keys(nested)).toEqual(["__proto__"]);
    expect((nested as any)["encoder.onnx"]).toBeUndefined();
  });

  it("cannot be forged by a key that decodes to the marker name", () => {
    expect(pyJsonLoads('{"\\u005f_laya_py_json": "NaN"}')).toEqual({ __laya_py_json: "NaN" });
    expect(pyJsonLoads('{"x": {"\\u005f_laya_py_json": "foo"}, "y": NaN}')).toEqual({
      x: { __laya_py_json: "foo" }, y: NaN,
    });
  });
});
