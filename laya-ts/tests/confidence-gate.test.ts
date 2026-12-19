import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { applyConfidenceGate, GATE_STATES } from "../src/common.js";
import { Agent } from "../src/agent.js";
import { Router } from "../src/router.js";
import { decide, decideBatch } from "../src/structured.js";

// `laya-java/fixtures/confidence_gate.json` is what `laya.confidence.apply_confidence_gate` writes
// for each case; JSON has no NaN, so the fixture spells it "__nan__".
const fixture = JSON.parse(
  readFileSync(new URL("../../laya-java/fixtures/confidence_gate.json", import.meta.url), "utf8"),
  (_k, v) => (v === "__nan__" ? NaN : v),
);

describe("confidence_gate.json", () => {
  it("names the same states", () => {
    expect([...GATE_STATES]).toEqual(fixture.states);
  });
  for (const row of fixture.cases) {
    it(row.case, () => {
      const results = [{ answers: structuredClone(row.before) }];
      applyConfidenceGate(results, row.min_confidence);
      expect(results[0].answers).toEqual(row.after);
    });
  }
});

describe("applyConfidenceGate input shapes", () => {
  it("skips an array answer and an array answers container, as Python's dict check does", () => {
    const arrayAnswer = { answers: { q: [0.1] } };
    const arrayContainer = { answers: [{ type: "choice", answer_confidence: 0.1 }] };
    applyConfidenceGate([arrayAnswer, arrayContainer], 0.5);
    expect(arrayAnswer.answers.q).toEqual([0.1]);
    expect(arrayContainer.answers[0]).toEqual({ type: "choice", answer_confidence: 0.1 });
  });

  it("takes the SDK's own result types, and an omitted threshold writes nothing", async () => {
    const result = await new Agent({ provider: fakeProvider() } as any).systemOne("hello", Q);
    applyConfidenceGate(result);
    expect(result.answers.q).not.toHaveProperty("abstention");
    applyConfidenceGate([result], 0.5);
    expect(result.answers.q).toMatchObject({ abstention: "passed", abstention_threshold: 0.5 });
  });
});

function fakeProvider() {
  return {
    async runEncoder(_b: any) {
      return { lastHidden: [[1, 0], [0, 1]] };
    },
    async runHead(_h: any) {
      return { logits: [[2.0, 0.0]], act: [[3.0, 0.0]] }; // softmax([2, 0]) ~ 0.88
    },
  };
}
const Q = { q: { type: "choice" as const, instructions: "Pick one", criteria: { a: "A", b: "B" } } };


describe("the gate state on every gated path", () => {
  it("Agent.systemOne reports it when a threshold is set, and writes nothing otherwise", async () => {
    const agent = new Agent({ provider: fakeProvider() } as any);
    const low = (await agent.systemOne("hello", Q, { minConfidence: 0.99 })).answers.q;
    expect(low).toMatchObject({ low_confidence: true, abstention: "abstained", abstention_threshold: 0.99 });
    const ok = (await agent.systemOne("hello", Q, { minConfidence: { "choice:2": 0.5 } })).answers.q;
    expect(ok).toMatchObject({ abstention: "passed", abstention_threshold: 0.5 });
    const ungated = (await agent.systemOne("hello", Q)).answers.q;
    expect(ungated).not.toHaveProperty("abstention");
    expect(ungated).not.toHaveProperty("abstention_threshold");
  });

  it("Router.predict and Router.predictBatch report it", async () => {
    const router = new Router({ loader: async () => new Agent({ provider: fakeProvider() } as any) } as any);
    const one = (await router.predict("hello", Q, { minConfidence: 0.99 })) as any;
    expect(one.answers.q).toMatchObject({ abstention: "abstained", abstention_threshold: 0.99 });
    const batch = (await router.predictBatch([{ state: "hello", questions: Q }], null, { minConfidence: 0.5 })) as any;
    expect(batch[0].answers.q).toMatchObject({ abstention: "passed", abstention_threshold: 0.5 });
  });

  it("decide and decideBatch report it on the raw answers", async () => {
    const agent = new Agent({ provider: fakeProvider() } as any);
    const one = await decide(agent, "hello", null, { questions: Q, returnDetails: true, minConfidence: 0.99 });
    expect(one.answers.q).toMatchObject({ abstention: "abstained", abstention_threshold: 0.99 });
    const [first] = await decideBatch(agent, ["hello"], null, { questions: Q, returnDetails: true, minConfidence: 0.5 });
    expect(first.answers.q).toMatchObject({ abstention: "passed", abstention_threshold: 0.5 });
  });
});
