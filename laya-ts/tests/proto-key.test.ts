import { describe, expect, it } from "vitest";
import {
  Agent,
  answersToJson,
  collapsedOptions,
  decide,
  defaultTokenizer,
  predictShortlist,
  type Batch,
  type DecideRunner,
  type QuestionDef,
  type SequenceStats,
  type SessionProvider,
} from "../src/index.js";

const tok = {
  ...defaultTokenizer(),
  encode: (text: string) => Array.from(text, (c) => c.codePointAt(0)! + 200),
  decode: (ids: readonly number[]) => String.fromCodePoint(...ids.map((id) => id - 200)),
};

function makeAgent() {
  const provider: SessionProvider = {
    async runEncoder(batch: Batch) {
      return { lastHidden: batch.inputIds.map(() => [[0]]) };
    },
    async runHead(_hidden, batch: Batch) {
      return {
        logits: batch.qtype.map((_, i) =>
          batch.markerPos[i].map((_, option) => (option === 1 ? 2 : 0)),
        ),
        act: batch.qtype.map(() => [0, 1]),
      };
    },
  };
  return new Agent({ provider, tok, max_len: 80, head_max_len: 32 });
}

describe("__proto__ as question id or schema field name", () => {
  it("Agent.predict keeps __proto__ as an own key in answers in order", async () => {
    const agent = makeAgent();
    const questions = JSON.parse(
      '{"__proto__":{"type":"noul","instructions":"true?"},"z":{"type":"noul","instructions":"true?"}}',
    ) as Record<string, QuestionDef>;

    const result = await agent.predict("hello", questions);

    expect(Object.keys(result.answers)).toEqual(["__proto__", "z"]);
    expect(Object.getPrototypeOf(result.answers)).toBe(Object.prototype);
    expect(result.answers["__proto__"].type).toBe("noul");
    expect((result.answers["__proto__"] as { noul: number }).noul).toBeGreaterThan(0.5);
    expect(result.answers["z"].type).toBe("noul");
  });

  it("answersToJson keeps __proto__ for boolean properties in order", () => {
    const schema = JSON.parse(
      '{"type":"object","properties":{"__proto__":{"type":"boolean"},"z":{"type":"boolean"}}}',
    );
    const answers = JSON.parse('{"__proto__":{"noul":0.9},"z":{"noul":0.9}}');

    const out = answersToJson(answers, schema);

    expect(Object.keys(out)).toEqual(["__proto__", "z"]);
    expect(Object.getPrototypeOf(out)).toBe(Object.prototype);
    expect(out["__proto__"]).toBe(true);
    expect(out["z"]).toBe(true);
  });

  it("answersToJson keeps __proto__ for enum choice property", () => {
    const schema = JSON.parse(
      '{"type":"object","properties":{"__proto__":{"type":"string","enum":["a","b"]}}}',
    );
    const answers = JSON.parse('{"__proto__":{"choice":"b"}}');

    const out = answersToJson(answers, schema);

    expect(Object.keys(out)).toEqual(["__proto__"]);
    expect(Object.getPrototypeOf(out)).toBe(Object.prototype);
    expect(out["__proto__"]).toBe("b");
  });

  it("answersToJson keeps __proto__ for integer score property", () => {
    const schema = JSON.parse(
      '{"type":"object","properties":{"__proto__":{"type":"integer","minimum":1,"maximum":3}}}',
    );
    const answers = JSON.parse('{"__proto__":{"score":1.0}}');

    const out = answersToJson(answers, schema);

    expect(Object.keys(out)).toEqual(["__proto__"]);
    expect(Object.getPrototypeOf(out)).toBe(Object.prototype);
    expect(out["__proto__"]).toBe(2);
  });

  it("answersToJson keeps __proto__ when low_confidence is true", () => {
    const schema = JSON.parse(
      '{"type":"object","properties":{"__proto__":{"type":"boolean"}}}',
    );
    const answers = JSON.parse('{"__proto__":{"noul":0.9,"low_confidence":true}}');

    const out = answersToJson(answers, schema);

    expect(Object.keys(out)).toEqual(["__proto__"]);
    expect(Object.getPrototypeOf(out)).toBe(Object.prototype);
    expect(out["__proto__"]).toBeNull();
  });

  it("decide(..., { returnDetails: true }) keeps __proto__ in confidence, answerConfidence and probabilities", async () => {
    const schema = JSON.parse(
      '{"type":"object","properties":{"__proto__":{"type":"boolean"},"z":{"type":"string","enum":["a","b"]}}}',
    );
    const runner: DecideRunner = {
      async predict() {
        return {
          answers: JSON.parse(
            '{"__proto__":{"type":"noul","noul":0.9,"confidence":0.8,"answer_confidence":0.9},"z":{"type":"choice","choice":"b","confidence":0.7,"answer_confidence":0.85,"probabilities":{"a":0.15,"b":0.85}}}',
          ),
        };
      },
    };

    const details = await decide(runner, "state", schema, { returnDetails: true });

    expect(Object.keys(details.values)).toEqual(["__proto__", "z"]);
    expect(Object.keys(details.confidence)).toEqual(["__proto__", "z"]);
    expect(Object.keys(details.answerConfidence)).toEqual(["__proto__", "z"]);
    expect(Object.keys(details.probabilities)).toEqual(["__proto__", "z"]);
    expect(details.confidence["__proto__"]).toBe(0.8);
    expect(details.answerConfidence["__proto__"]).toBe(0.9);
    expect(details.probabilities["__proto__"]).toEqual({ false: 0.1, true: 0.9 });
    expect(details.confidence["z"]).toBe(0.7);
    expect(details.answerConfidence["z"]).toBe(0.85);
    expect(details.probabilities["z"]).toEqual({ a: 0.15, b: 0.85 });

    const choiceSchema = JSON.parse(
      '{"type":"object","properties":{"__proto__":{"type":"string","enum":["a","b"]}}}',
    );
    const choiceRunner: DecideRunner = {
      async predict() {
        return {
          answers: JSON.parse(
            '{"__proto__":{"type":"choice","choice":"b","confidence":0.75,"answer_confidence":0.85,"probabilities":{"a":0.15,"b":0.85}}}',
          ),
        };
      },
    };
    const choiceDetails = await decide(choiceRunner, "state", choiceSchema, { returnDetails: true });
    expect(Object.keys(choiceDetails.probabilities)).toEqual(["__proto__"]);
    expect(choiceDetails.probabilities["__proto__"]).toEqual({ a: 0.15, b: 0.85 });
  });

  it("predictShortlist keeps a choice question named __proto__ when reduced", async () => {
    const agent = makeAgent();
    const questions = JSON.parse(
      '{"__proto__":{"type":"choice","instructions":"pick","criteria":{"a":"opt a","b":"opt b","c":"opt c"}},"z":{"type":"noul","instructions":"true?"}}',
    ) as Record<string, QuestionDef>;
    const embedFn = async (texts: string[]) =>
      texts.map((_, i) => [i === 0 ? 1 : 1 / (i + 1), i === 1 ? 1 : 0]);

    const result = await predictShortlist(agent, "hello", questions, embedFn, 2);

    expect(Object.keys(result.answers)).toEqual(["__proto__", "z"]);
    expect(Object.keys(result.shortlist)).toEqual(["__proto__"]);
    expect(Object.getPrototypeOf(result.shortlist)).toBe(Object.prototype);
    expect(result.shortlist["__proto__"].n).toBe(3);
    expect(result.shortlist["__proto__"].k).toBe(2);
    expect(result.shortlist["__proto__"].passthrough).toBe(false);
    expect(result.shortlist["__proto__"].labels).toHaveLength(2);
    expect(result.answers["__proto__"].type).toBe("choice");
  });

  it("collapsedOptions keeps __proto__ as an own key in order", () => {
    const stat: SequenceStats = {
      state_tokens: 10,
      state_tokens_used: 10,
      state_tokens_dropped: 0,
      truncated: false,
      options: { total: 10, distinct: 4, tokens_per_option: 2 },
    };

    const out = collapsedOptions(["__proto__", "z"], [stat, stat]);

    expect(Object.keys(out)).toEqual(["__proto__", "z"]);
    expect(Object.getPrototypeOf(out)).toBe(Object.prototype);
    expect(out["__proto__"]).toEqual({ total: 10, distinct: 4, tokens_per_option: 2 });
    expect(out["z"]).toEqual({ total: 10, distinct: 4, tokens_per_option: 2 });
  });
});
