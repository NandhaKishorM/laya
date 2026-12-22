import { describe, expect, it } from "vitest";
import { Agent } from "../src/agent.js";
import { checkBatchSize } from "../src/common.js";
import { Router } from "../src/router.js";

// Python reference: laya/onnx_agent.py `_infer_batch` (chunk, gate `1 < chunk < len(states)`, windows of
// eight batches, stable sort by the longest encoded question row), laya/common.py `check_batch_size`,
// laya/router.py `Router.predict_batch(sort_by_length=, diagnostics=)`.

const Q = { q: { type: "choice" as const, instructions: "Pick", criteria: { a: "A", b: "B" } } };
const Q2 = { r: { type: "choice" as const, instructions: "Other", criteria: { x: "X", y: "Y" } } };

/** A provider that records, per encoder pass, the real (unpadded) token ids of each row. */
function recordingProvider(passes: string[][]) {
  return {
    async runEncoder(b: any) {
      passes.push(
        b.inputIds.map((row: number[], r: number) =>
          row.slice(0, b.attentionMask[r].reduce((a: number, v: number) => a + v, 0)).join(","),
        ),
      );
      return { lastHidden: b.inputIds.map(() => [[1, 0], [0, 1]]) };
    },
    async runHead(_h: any, b: any) {
      return {
        logits: b.inputIds.map(() => [2, 0]),
        act: b.inputIds.map(() => [3, 0]),
      };
    },
  };
}

function make() {
  const passes: string[][] = [];
  const agent = new Agent({ provider: recordingProvider(passes) } as any);
  return { agent, passes };
}

/** Each state's row key and token length, read by running it alone. */
async function profile(states: string[]) {
  const { agent, passes } = make();
  const keys: string[] = [];
  for (const s of states) {
    passes.length = 0;
    await agent.predictBatch([s], Q);
    keys.push(passes[0][0]);
  }
  return { keys, lengths: keys.map((k) => k.split(",").length) };
}

/** Python's chunking, restated over lengths: the oracle for the expected passes (as state indices). */
function oracle(lengths: number[], batchSize: number | null, sort: boolean): number[][] {
  const n = lengths.length;
  const chunk = batchSize !== null && batchSize > 0 ? batchSize : n;
  const reorder = sort && 1 < chunk && chunk < n;
  const window = reorder ? chunk * 8 : chunk;
  const passes: number[][] = [];
  for (let start = 0; start < n; start += window) {
    const order = Array.from({ length: Math.min(window, n - start) }, (_, i) => start + i);
    if (reorder) order.sort((a, b) => lengths[a] - lengths[b]); // stable
    for (let o = 0; o < order.length; o += chunk) passes.push(order.slice(o, o + chunk));
  }
  return passes;
}

const words = (n: number, w = "w") => Array.from({ length: n }, () => w).join(" ");
// Lengths scrambled so a sort visibly moves states: 9 states.
const STATES = [7, 2, 9, 1, 5, 3, 8, 4, 6].map((n) => words(n));

async function run(states: string[], batchSize: number | null | undefined, sort: boolean | undefined) {
  const { agent, passes } = make();
  const results = await agent.predictBatch(states, Q, { batchSize: batchSize as any, sortByLength: sort });
  return { passes, results };
}

describe("Agent.predictBatch sortByLength", () => {
  it("matches the Python chunking over the gate edges", async () => {
    const { keys, lengths } = await profile(STATES);
    expect(new Set(keys).size).toBe(STATES.length);
    for (const batch of [1, 2, 3, 4, 8, 9, 10, 100, 0, -1, null, undefined]) {
      for (const sort of [true, false, undefined]) {
        const { passes } = await run(STATES, batch, sort);
        const want = oracle(lengths, batch ?? null, sort === true).map((p) => p.map((i) => keys[i]));
        expect(passes, `batch=${batch} sort=${sort}`).toEqual(want);
      }
    }
  });

  it("sorts only inside each window of eight batches, with a partial last window", async () => {
    const states = Array.from({ length: 21 }, (_, i) => words(((i * 7) % 21) + 1));
    const { keys, lengths } = await profile(states);
    // batch 2 -> windows of 16 then 5 states; the last window is partial and sorted on its own.
    const { passes } = await run(states, 2, true);
    expect(passes).toEqual(oracle(lengths, 2, true).map((p) => p.map((i) => keys[i])));
    const flat = passes.flat();
    expect(flat.slice(0, 16).every((k) => keys.slice(0, 16).includes(k))).toBe(true);
    expect(flat.slice(16).every((k) => keys.slice(16).includes(k))).toBe(true);
    expect(passes).toHaveLength(11);
  });

  it("keeps input order for equal lengths (stable sort)", async () => {
    const states = ["a b c", "d e f", "g h i", "j k l", "m n o"].concat(["p"]);
    const { keys, lengths } = await profile(states);
    expect(new Set(lengths.slice(0, 5)).size).toBe(1);
    const { passes } = await run(states, 2, true);
    // the short state moves first; the five ties follow in input order
    expect(passes.flat()).toEqual([keys[5], keys[0], keys[1], keys[2], keys[3], keys[4]]);
  });

  it("returns results in input order and with the same answers as an unsorted run", async () => {
    const sorted = await run(STATES, 2, true);
    const plain = await run(STATES, 2, false);
    expect(sorted.results).toEqual(plain.results);
    const sizes = sorted.results.map((r) => r.usage.input_tokens);
    expect(sizes).toEqual(plain.results.map((r) => r.usage.input_tokens));
    const { lengths } = await profile(STATES);
    expect(sizes).toEqual(lengths);
  });

  it("an empty state list and an empty question set are unaffected", async () => {
    const { agent } = make();
    expect(await agent.predictBatch([], Q, { batchSize: 2, sortByLength: true })).toEqual([]);
    expect(await agent.predictBatch(["a", "b", "c"], {}, { batchSize: 2, sortByLength: true })).toHaveLength(3);
  });
});

describe("checkBatchSize", () => {
  it("refuses a bool, a fraction and a string with Python's text", () => {
    expect(() => checkBatchSize(true)).toThrow("batch_size must be an integer count of states, got True");
    expect(() => checkBatchSize(false)).toThrow("got False");
    expect(() => checkBatchSize(2.5)).toThrow("batch_size must be an integer count of states, got 2.5");
    expect(() => checkBatchSize("3")).toThrow("batch_size must be an integer count of states, got '3'");
    expect(() => checkBatchSize(NaN)).toThrow("got nan");
    expect(() => checkBatchSize(Infinity)).toThrow("got inf");
  });
  it("lets None, zero, negatives and counts through", () => {
    expect(checkBatchSize(null)).toBeNull();
    expect(checkBatchSize(undefined)).toBeNull();
    expect(checkBatchSize(0)).toBe(0);
    expect(checkBatchSize(-1)).toBe(-1);
    expect(checkBatchSize(3)).toBe(3);
  });
  it("Agent.predictBatch refuses before running anything, and systemOne is unaffected", async () => {
    const { agent, passes } = make();
    for (const bad of [true, 2.5, "3"]) {
      await expect(agent.predictBatch(["a", "b"], Q, { batchSize: bad as any })).rejects.toThrow(
        "batch_size must be an integer count of states",
      );
    }
    expect(passes).toHaveLength(0);
    for (const ok of [null, 0, -1, 3]) {
      await expect(agent.predictBatch(["a", "b"], Q, { batchSize: ok })).resolves.toHaveLength(2);
    }
    await agent.systemOne("a", Q, { batchSize: 2.5 as any });
  });
});

function routerWith(passesByModel: Record<string, string[][]>) {
  const router = new Router();
  const agents: Record<string, Agent> = {};
  router.load = async (name: string) => {
    passesByModel[name] ??= [];
    return (agents[name] ??= new Agent({ provider: recordingProvider(passesByModel[name]) } as any));
  };
  return router;
}
const req = (state: string, model: string, questions: any = Q) => ({ state, model, questions });

describe("Router.predictBatch sortByLength and diagnostics", () => {
  const states = STATES.slice(0, 5);

  it("leaves diagnostics untouched when the knob is off", async () => {
    const diagnostics: Record<string, unknown> = {};
    await routerWith({}).predictBatch(states.map((s) => req(s, "english")), 2, { diagnostics });
    expect(diagnostics).toEqual({});
  });

  it("writes the exact report and sorts each group", async () => {
    const seen: Record<string, string[][]> = {};
    const diagnostics: Record<string, unknown> = {};
    const out = await routerWith(seen).predictBatch(
      states.map((s) => req(s, "english")), 2, { sortByLength: true, diagnostics });
    expect(diagnostics).toEqual({ sort_by_length: { groups: 1, reordered: 1, smallest: 5, largest: 5 } });
    expect(out).toHaveLength(5);
    const { keys, lengths } = await profile(states);
    expect(seen.english).toEqual(oracle(lengths, 2, true).map((p) => p.map((i) => keys[i])));
  });

  it("counts every question group, and reorders only where the gate clears", async () => {
    const diagnostics: Record<string, unknown> = {};
    const requests = [
      ...states.slice(0, 4).map((s) => req(s, "english")), // group of 4
      req(states[4], "english", Q2), // group of 1
      ...states.slice(0, 3).map((s) => req(s, "multilingual")), // group of 3
    ];
    const out = await routerWith({}).predictBatch(requests, 3, { sortByLength: true, diagnostics });
    expect(out).toHaveLength(8);
    // batch 3: gate 1 < 3 < n holds for the group of 4 only (3 < 3 is false, 3 < 1 is false)
    expect(diagnostics).toEqual({ sort_by_length: { groups: 3, reordered: 1, smallest: 1, largest: 4 } });
  });

  it("a batch size of 1 or none never reorders, and an all-cache batch still reports zero groups", async () => {
    for (const batch of [1, null, 0]) {
      const diagnostics: Record<string, unknown> = {};
      await routerWith({}).predictBatch(states.map((s) => req(s, "english")), batch, { sortByLength: true, diagnostics });
      expect(diagnostics).toEqual({ sort_by_length: { groups: 1, reordered: 0, smallest: 5, largest: 5 } });
    }
    const diagnostics: Record<string, unknown> = {};
    const cached = { model: "cache", answers: {}, usage: { input_tokens: 0, output_tokens: 0 } };
    await routerWith({}).predictBatch([req("s", "english")], 2, {
      sortByLength: true,
      diagnostics,
      onPredictStart: (ctx: any) => ctx.skip([structuredClone(cached)]),
    });
    expect(diagnostics).toEqual({ sort_by_length: { groups: 0, reordered: 0, smallest: null, largest: null } });
  });

  it("writes nothing when the batch fails or is empty", async () => {
    const diagnostics: Record<string, unknown> = {};
    await expect(
      routerWith({}).predictBatch(states.map((s) => req(s, "english")), 2.5 as any, { sortByLength: true, diagnostics }),
    ).rejects.toThrow("batch_size must be an integer count of states, got 2.5");
    expect(await routerWith({}).predictBatch([], 2, { sortByLength: true, diagnostics })).toEqual([]);
    expect(diagnostics).toEqual({});
  });

  it("an agent with only systemOne is reported as unsorted", async () => {
    const router = new Router();
    router.load = async () => ({
      async systemOne() {
        return { model: "x", answers: {}, usage: { input_tokens: 0, output_tokens: 0 } };
      },
    });
    const diagnostics: Record<string, unknown> = {};
    await router.predictBatch(states.map((s) => req(s, "english")), 2, { sortByLength: true, diagnostics });
    expect(diagnostics).toEqual({ sort_by_length: { groups: 1, reordered: 0, smallest: 5, largest: 5 } });
  });
});
