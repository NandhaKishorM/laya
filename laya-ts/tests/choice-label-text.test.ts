import { describe, expect, it } from "vitest";
import { Agent, defaultTokenizer, toInternal } from "../src/agent.js";
import { renderOptions } from "../src/common.js";
import type { Batch, SessionProvider } from "../src/providers.js";
import { shortlistChoice } from "../src/shortlist.js";

const tok = {
  ...defaultTokenizer(),
  encode: (text: string) => Array.from(text, (c) => c.codePointAt(0)! + 200),
  decode: (ids: readonly number[]) => String.fromCodePoint(...ids.map((id) => id - 200)),
};

function makeAgent() {
  const batches: Batch[] = [];
  const provider: SessionProvider = {
    async runEncoder(batch) {
      batches.push(batch);
      return { lastHidden: batch.inputIds.map(() => [[0]]) };
    },
    async runHead(_hidden, batch) {
      return {
        logits: batch.qtype.map((_, i) => batch.markerPos[i].map((_, option) => (option === 1 ? 2 : 0))),
        act: batch.qtype.map(() => [0, 1]),
      };
    },
  };
  return { agent: new Agent({ provider, tok, max_len: 80, head_max_len: 32 }), batches };
}

describe("choice list non-string label option text", () => {
  it("renders boolean list labels as Python str() True/False", () => {
    expect(
      renderOptions(toInternal({ type: "choice", instructions: "x", criteria: [true, false] })),
    ).toEqual(["True", "False"]);
  });

  it("renders small-float list labels with Python float repr", () => {
    expect(
      renderOptions(toInternal({ type: "choice", instructions: "x", criteria: [1e-5, "a"] })),
    ).toEqual(["1e-05", "a"]);
  });

  it("renders mixed string, boolean, integer, and float list labels as Python str()", () => {
    expect(
      renderOptions(toInternal({ type: "choice", instructions: "x", criteria: ["yes", false, 2, 1.5] })),
    ).toEqual(["yes", "False", "2", "1.5"]);
  });

  it("embeds Python str() option texts in shortlistChoice while keeping String(label) keys", async () => {
    const seen: string[][] = [];
    const embed = (texts: string[]) => {
      seen.push(texts);
      return [
        [1, 0],
        [1, 0],
        [1, 1],
        [1, 2],
      ];
    };
    const top = await shortlistChoice("pay", [true, false, 1e-5], embed, 1);
    expect(seen).toEqual([["pay", "True", "False", "1e-05"]]);
    expect(top).toEqual(["true"]);
  });

  it("tokenizes True/False into Agent.predict prompt while keeping String(label) answer keys", async () => {
    const { agent, batches } = makeAgent();
    const result = await agent.predict("doc", {
      q: { type: "choice", instructions: "pick", criteria: [true, false] },
    });
    const ans = result.answers.q as { choice: string; probabilities: Record<string, number> };
    expect(["true", "false"]).toContain(ans.choice);
    expect(Object.keys(ans.probabilities)).toEqual(["true", "false"]);
    const promptText = tok.decode(batches[0].inputIds[0].filter((id) => id >= 200));
    expect(promptText).toContain("True");
    expect(promptText).toContain("False");
  });
});
