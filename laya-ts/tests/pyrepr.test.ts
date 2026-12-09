import { describe, expect, it } from "vitest";
import { pyRepr } from "../src/common.js";

// Every expected string below was recorded from CPython 3.12 (`repr(s)`).
// CPython's `repr(str)` escapes every code point where `str.isprintable()` is False —
// Unicode general categories Cc, Cf, Cs, Co, Cn, Zl, Zp, and Zs except ASCII space (U+0020) —
// using `\xhh` (< 0x100), `\uhhhh` (< 0x10000), or `\Uhhhhhhhh` (>= 0x10000).
const PYTHON_STR_REPR: ReadonlyArray<readonly [string, string, string]> = [
  ["ZWSP (Cf)", "x\u200by", "'x\\u200by'"],
  ["C1 start U+0080 (Cc)", "\x80", "'\\x80'"],
  ["C1 end U+009F (Cc)", "\x9f", "'\\x9f'"],
  ["NBSP U+00A0 (Zs)", "\xa0", "'\\xa0'"],
  ["soft hyphen U+00AD (Cf)", "\xad", "'\\xad'"],
  ["line separator U+2028 (Zl)", "\u2028", "'\\u2028'"],
  ["paragraph separator U+2029 (Zp)", "\u2029", "'\\u2029'"],
  ["lone high surrogate U+D800 (Cs)", "\ud800", "'\\ud800'"],
  ["lone high surrogate before ASCII", "\ud800a", "'\\ud800a'"],
  ["lone low surrogate U+DC00 (Cs)", "\udc00", "'\\udc00'"],
  ["adjacent lone high surrogates", "\ud800\ud800", "'\\ud800\\ud800'"],
  ["private use U+E000 (Co)", "\ue000", "'\\ue000'"],
  ["astral unassigned U+10FFFE (Cn)", "\u{10fffe}", "'\\U0010fffe'"],
  ["astral format U+E0001 (Cf)", "\u{e0001}", "'\\U000e0001'"],
  ["emoji U+1F600 (printable So)", "😀", "'😀'"],
  ["ASCII space U+0020 (printable Zs)", " ", "' '"],
  ["C0 controls and DEL (Cc)", "\x00\x07\x08\x0b\x0c\x1f\x7f", "'\\x00\\x07\\x08\\x0b\\x0c\\x1f\\x7f'"],
  ["named escapes (tab, LF, CR, backslash)", "\t\n\r\\", "'\\t\\n\\r\\\\'"],
  ["single quote flips to double quotes", "a'b", "\"a'b\""],
  ["both quotes keep single quotes and escape '", "a'\"b", "'a\\'\"b'"],
];

describe("pyRepr matches CPython's repr() on non-printable characters", () => {
  it.each(PYTHON_STR_REPR)("%s", (_label, input, expected) => {
    expect(pyRepr(input)).toBe(expected);
  });

  it("escapes all C1 control characters U+0080..U+009F as \\xhh", () => {
    for (let cp = 0x80; cp <= 0x9f; cp += 1) {
      const hex = cp.toString(16).padStart(2, "0");
      expect(pyRepr(String.fromCodePoint(cp))).toBe(`'\\x${hex}'`);
    }
  });

  it("escapes non-printable strings inside containers", () => {
    expect(pyRepr(["x\u200by", "\xa0"])).toBe("['x\\u200by', '\\xa0']");
    expect(pyRepr({ "\u2028": "\u{10fffe}" })).toBe("{'\\u2028': '\\U0010fffe'}");
  });
});
