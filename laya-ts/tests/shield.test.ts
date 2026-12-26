import { createHash } from "node:crypto";
import { mkdtempSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterAll, describe, expect, it, vi } from "vitest";
import { pyJsonLoads } from "../src/common.js";
import { ACTIONS, Shield, eventFromJson, type ShieldAnswer, type ShieldEvent, type ShieldOptions } from "../src/index.js";

// Recorded from Python laya.shield by scripts/shield_fixtures.py: verdicts, state files and ids.
const fixture = JSON.parse(readFileSync(new URL("../fixtures/shield.json", import.meta.url), "utf8"));
const key = Uint8Array.from(Buffer.from(fixture.key, "hex"));
const root = mkdtempSync(join(tmpdir(), "laya-shield-"));
afterAll(() => rmSync(root, { recursive: true, force: true }));
let folders = 0;
const folder = () => mkdtempSync(join(root, `${folders++}-`));

/** The private parts the recorded runs need: a fixed key and forgetting the checks. */
const inside = (shield: Shield) => shield as any;
const keyed = (options: ShieldOptions) => {
  const shield = new Shield(options);
  inside(shield).key = key;
  return shield;
};

const eventOf = (e: any): ShieldEvent => {
  const special: Record<string, number> = { nan: NaN, inf: Infinity, "-inf": -Infinity };
  const out = { ...e };
  for (const name of ["amount", "balance"]) if (typeof out[name] === "string") out[name] = special[out[name]];
  return out;
};
const answer = (a: ShieldAnswer) => [a.verdict, a.reasons, a.score, a.useOldContact];
const raises = (run: () => unknown): string => {
  try {
    run();
  } catch (e) {
    return (e as Error).message;
  }
  return "no error";
};

describe("shield replays Python", () => {
  for (const scenario of fixture.scenarios) {
    it(scenario.name, async () => {
      const path = join(folder(), "state.json");
      const optionsOf = (s: any): ShieldOptions => ({
        traps: s.traps, maxAccounts: s.max_accounts, askNewDevice: s.ask_new_device,
      });
      let options = optionsOf(scenario);
      let shield = keyed(options);
      let ids: Record<number, string | string[]> = {};
      const target = (step: any): string | ShieldEvent => {
        if (step.event) return eventOf(step.event);
        if (step.id !== undefined) return step.id;
        const found = ids[step.ref];
        return step.index === undefined ? (found as string) : found[step.index];
      };

      for (const [index, step] of (scenario.steps as any[]).entries()) {
        const at = `step ${index} (${step.op})`;
        if (step.op === "check") {
          if (step.error !== undefined) {
            expect(raises(() => shield.check(eventOf(step.event), step.now)), at).toBe(step.error);
            continue;
          }
          const a = shield.check(eventOf(step.event), step.now);
          expect(answer(a), at).toEqual(step.out);
          expect(a.allow, at).toBe(a.verdict === "allow_now");
          ids[index] = a.checkId;
        } else if (step.op === "bulk") {
          const template = eventOf(step.event) as Record<string, unknown>;
          const runs: unknown[][] = [];
          const made: string[] = [];
          let confirmed = 0;
          for (let i = 0; i < step.count; i++) {
            const now = step.start + i * step.step;
            const event = Object.fromEntries(Object.entries(template).map(([name, v]) => [
              name,
              typeof v === "string"
                ? v.replaceAll("{i}", String(i)).replaceAll("{n}", String(i + step.offset)).replaceAll("{m}", String(i % step.mod))
                : v,
            ]));
            const a = shield.check(event, now);
            made.push(a.checkId);
            const out = answer(a);
            const last = runs[runs.length - 1];
            if (last && JSON.stringify(last.slice(1)) === JSON.stringify(out)) last[0] = (last[0] as number) + 1;
            else runs.push([1, ...out]);
            if (step.confirm && a.verdict === "require_approval" && shield.confirm(a.checkId, now + step.after)) confirmed++;
          }
          expect(runs, at).toEqual(step.out);
          expect(confirmed, at).toBe(step.confirmed);
          ids[index] = made;
        } else if (step.op === "confirm") {
          expect(shield.confirm(target(step) as string, step.now), at).toBe(step.out);
        } else if (step.op === "report") {
          if (step.error !== undefined) {
            expect(raises(() => shield.report(target(step), step.label, step.now)), at).toBe(step.error);
          } else {
            expect(shield.report(target(step), step.label, step.now), at).toBe(step.out);
          }
        } else if (step.op === "forget") {
          inside(shield).checks.clear();
        } else if (step.op === "save") {
          await shield.save(path);
          const text = readFileSync(path, "utf8");
          if (step.numeric) {
            expect(pyJsonLoads(text), at).toEqual(pyJsonLoads(step.state));
          } else {
            if (step.state !== undefined) expect(text, at).toBe(step.state);
            expect(createHash("sha256").update(text).digest("hex"), at).toBe(step.sha256);
            expect(text.length, at).toBe(step.length);
          }
        } else if (step.op === "restart") {
          await shield.save(path);
          options = optionsOf(step);
          shield = new Shield({ ...options, statePath: path });
          ids = {};
        } else if (step.op === "load") {
          writeFileSync(path, step.state);
          writeFileSync(`${path}.key`, fixture.key);
          shield = new Shield({ ...options, statePath: path });
          ids = {};
        } else {
          throw new Error(`unknown step ${step.op}`);
        }
      }
    }, 60_000);
  }

  it("fingerprints ids as Python does", () => {
    const shield = inside(keyed({}));
    for (const [kind, value, id] of fixture.ids) expect(shield.id(kind, value), JSON.stringify([kind, value])).toBe(id);
  });

  it("finds the same holes", () => {
    for (const [text, hole] of fixture.holes) {
      const found = new Shield().check({ text }, 1_800_000_000).reasons.includes("looks_for_holes");
      expect(found, JSON.stringify(text)).toBe(hole);
    }
  });

  it("reads record numbers and neighbourhoods as Python does", () => {
    for (const [resource, number] of fixture.records) {
      // Only a number of three digits or more is kept: the fingerprint it leaves shows which was chosen.
      const shield = keyed({});
      shield.check({ action: "read", account: "a", resource }, 1_800_000_000);
      const reads = [...inside(shield).accounts.map.values()][0].reads;
      const want = [...number].length >= 3 ? [inside(shield).id("record", number)] : [];
      expect([...reads.keys()], JSON.stringify(resource)).toEqual(want);
    }
    for (const [ip, neighbourhood] of fixture.nets) {
      const shield = keyed({});
      shield.check({ action: "other", session: "s", ip }, 1_800_000_000);
      shield.check({ action: "read", session: "s", ip }, 1_800_000_000);
      expect([...inside(shield).sessions.map.values()][0].net, JSON.stringify(ip)).toBe(neighbourhood);
    }
  });

  it("reads events from outside as Python does", () => {
    for (const row of fixture.from_json) {
      const data = pyJsonLoads(row.json);
      if (row.error !== undefined) expect(raises(() => eventFromJson(data)), row.json.slice(0, 80)).toBe(row.error);
      else expect(eventFromJson(data), row.json.slice(0, 80)).toEqual(row.event);
    }
  });
});

// ---------------------------------------------------------------- Python tests/test_shield.py

const HOUR = 3600, DAY = 86400, T = 1_800_000_000;

/** Three weeks of an ordinary customer. */
function life(f: Shield, account = "maya", device = "d-maya", ip = "203.0.113.7", amount = 60, payee = "City Power") {
  for (let d = 20; d > 0; d--) {
    const at = T - d * DAY;
    expect(f.check({ action: "login", account, device, ip, ok: true }, at).allow).toBe(true);
    const a = f.check({ action: "payment", account, session: `${account}${d}`, device, ip, to: payee, amount }, at + 40);
    if (!a.allow) f.confirm(a.checkId, at + 60);
  }
}

const login = (account: string, device: string, ip: string, ok = true): ShieldEvent =>
  ({ action: "login", account, device, ip, ok });
const maya = { account: "maya", device: "d-maya", ip: "203.0.113.7" };

describe("shield stories", () => {
  it("leaves ordinary life alone", () => {
    const f = new Shield();
    life(f);
    expect(f.check({ action: "login", ...maya, ok: true }, T).allow).toBe(true);
    expect(f.check({ action: "payment", ...maya, session: "s", to: "City Power", amount: 70 }, T + 60).allow).toBe(true);
    expect(f.check({ action: "payment", ...maya, session: "s", to: "Corner Cafe", amount: 12 }, T + 90).allow).toBe(true);
  });

  it("stops password guessing, not the customer", () => {
    const f = new Shield();
    life(f);
    const answers = Array.from({ length: 12 }, (_, i) => f.check(login("maya", "x", "198.51.100.4", false), T + i));
    expect(answers[0].allow).toBe(true);
    expect(answers[11].verdict).toBe("block");
    expect(f.check(login("maya", "x", "198.51.100.4"), T + 13).allow).toBe(false);
    expect(f.check({ action: "login", ...maya, ok: true }, T + 60).allow).toBe(true);
  });

  it("sees one try each from hundreds of addresses", () => {
    const f = new Shield();
    life(f);
    for (let i = 0; i < 120; i++) f.check(login(`c${i}`, `x${i}`, `198.51.${i % 200}.9`, false), T + 4 * i);
    expect(f.check(login("maya", "x999", "192.0.2.8"), T + 500).allow).toBe(false);
    expect(f.check({ action: "login", ...maya, ok: true }, T + 500).allow).toBe(true);
  });

  it("holds a stolen login that waits for days", () => {
    const f = new Shield();
    life(f);
    expect(f.check(login("maya", "x", "198.51.100.4"), T).reasons).toEqual(["new_device"]);
    const a = f.check({ action: "change_contact", account: "maya", session: "s1", device: "x", ip: "198.51.100.4" }, T + 90);
    expect(a.verdict).toBe("require_approval");
    expect(a.reasons).toContain("new_device");
    f.confirm(a.checkId, T + 95);
    const b = f.check({
      action: "payment", account: "maya", session: "s2", device: "y", ip: "198.51.100.4", to: "8820 1145 60",
      amount: 4000, balance: 4100,
    }, T + 2.5 * DAY);
    expect(b.verdict).toBe("block");
    expect(b.reasons).toContain("contact_changed_lately");
  });

  it("stops a walk through records", () => {
    const f = new Shield();
    life(f);
    const v = Array.from({ length: 80 }, (_, i) => f.check({
      action: "read", account: "maya", session: "s", device: "d-maya", ok: true, resource: `account ${4000 + 7 * i}`,
    }, T + 90 * i).verdict);
    expect(v.slice(0, 5)).toEqual(Array(5).fill("allow_now"));
    expect(v[6]).toBe("require_approval");
    expect(v[79]).toBe("block");
    for (let y = 2019; y < 2026; y++) {
      for (let m = 1; m <= 12; m++) {
        const own = f.check({ action: "read", account: "ben", session: "b", ok: true, resource: `st-22116541-${y}-${m}` }, T + y + m);
        expect(own.allow, "seven years of one's own statements").toBe(true);
      }
    }
    const other = { action: "read", account: "maya", session: "s", ok: true, resource: "account 1", owner: "someone else" };
    expect(f.check(other, T).verdict).toBe("block");
  });

  it("stops many accounts paying one collector once it is reported", () => {
    const f = new Shield();
    for (let i = 0; i < 6; i++) {
      life(f, `c${i}`, `d${i}`);
      const a = f.check({
        action: "payment", account: `c${i}`, session: `z${i}`, device: `d${i}`, to: "mule 77 1188 20",
        amount: 900, balance: 1000,
      }, T + i * HOUR);
      if (a.verdict === "require_approval") f.confirm(a.checkId, T + i * HOUR + 9);
    }
    const a = f.check({ action: "payment", account: "c0", session: "z9", device: "d0", to: "mule 77 1188 20", amount: 1 }, T + DAY);
    expect(f.report(a.checkId, "attack", T + DAY)).toBe(true);
    for (let i = 1; i < 6; i++) {
      const again = { action: "payment", account: `c${i}`, session: `y${i}`, device: `d${i}`, to: "MULE-771188 20", amount: 5 };
      expect(f.check(again, T + 2 * DAY).verdict).toBe("block");
    }
  });

  it("remembers a raised limit", () => {
    const f = new Shield();
    life(f, "ops7", "desk7", "203.0.113.7", 500);
    const staff = { account: "ops7", role: "staff", session: "s", device: "desk7" };
    f.check({ action: "change_limit", ...staff, amount: 9e7 }, T + 60);
    const a = f.check({ action: "payment", ...staff, to: "5501 9288 31", amount: 5e7 }, T + DAY);
    expect(a.allow).toBe(false);
    expect(a.reasons).toContain("limit_raised_then_used");
  });

  it("stops traps and holes", () => {
    const f = new Shield({ traps: ["/internal/export-all"] });
    const trap = f.check({ ip: "198.51.100.4", device: "x", text: "GET /internal/export-all?x=1" }, T);
    expect(trap.reasons).toEqual(["touched_a_trap"]);
    expect(f.check(login("a", "x", "198.51.100.4"), T + 9).verdict).toBe("block");
    for (const text of ["q=' OR 1=1; DROP TABLE accounts;--", "file=../../../../etc/passwd", "id=1 UNION SELECT card FROM cards"]) {
      expect(f.check({ ip: "192.0.2.1", text }, T).reasons).toEqual(["looks_for_holes"]);
    }
    expect(f.check({ ip: "192.0.2.2", text: "note=Rent for O'Neil and sons; thanks" }, T).allow).toBe(true);
  });

  it("makes a yes normal, once", () => {
    const f = new Shield();
    life(f);
    const e = { account: "maya", session: "s", device: "new-phone", ip: "203.0.113.9" };
    f.check({ action: "login", ok: true, ...e }, T);
    const a = f.check({ action: "add_payee", to: "Landlord 4410", ...e }, T + 60);
    expect(a.verdict).toBe("require_approval");
    expect(f.confirm(a.checkId, T + 80)).toBe(true);
    expect(f.confirm(a.checkId, T + 81), "one answer, one use").toBe(false);
    expect(f.check({ action: "payment", to: "Landlord 4410", amount: 50, ...e }, T + 120).allow).toBe(true);
  });

  it("keeps what it learned across a restart", async () => {
    const path = join(folder(), "state.json");
    const f = new Shield({ statePath: path });
    life(f);
    await f.save();
    const text = readFileSync(path, "utf8");
    expect(text).not.toContain("maya");
    expect(text).not.toContain("City Power");
    if (process.platform !== "win32") {
      for (const name of [path, `${path}.key`]) expect(statSync(name).mode & 0o077, name).toBe(0);
    }
    const g = new Shield({ statePath: path });
    expect(g.check({ action: "payment", ...maya, session: "s", to: "City Power", amount: 70 }, T).allow).toBe(true);
    const stranger = g.check({ action: "payment", account: "maya", session: "q", device: "x", to: "Someone", amount: 70 }, T);
    expect(stranger.reasons).toContain("new_device");
  });

  it("refuses wrong input", async () => {
    const f = new Shield();
    expect(() => f.check({ action: "steal" })).toThrow(`action must be one of ${ACTIONS.join(", ")}`);
    expect(() => f.report("x", "maybe" as "safe")).toThrow("label must be attack or safe");
    expect(f.confirm("chk_nope")).toBe(false);
    expect(f.report("chk_nope", "attack")).toBe(false);
    expect(() => f.check({ account: "a\ud800" })).toThrow("surrogates not allowed");
    await f.save(); // no path: nothing to do
  });

  it("sees one session in two places", () => {
    const f = new Shield();
    life(f);
    for (let i = 0; i < 6; i++) {
      const ip = ["203.0.113.7", "198.51.100.9"][i % 2];
      f.check({ action: "read", account: "maya", session: "s", device: "d-maya", ip, ok: true, resource: "/home" }, T + 20 * i);
    }
    const a = f.check({
      action: "add_payee", account: "maya", session: "s", device: "d-maya", ip: "198.51.100.9", to: "77 8812",
    }, T + 130);
    expect(a.verdict).toBe("require_approval");
    expect(a.reasons).toContain("session_in_two_places");
  });

  it("slows guessing of reset codes", () => {
    const f = new Shield();
    life(f);
    for (let i = 0; i < 60; i++) {
      f.check({ action: "change_password", account: `c${i % 40}`, ip: `198.51.${i}.9`, device: `q${i}`, ok: false }, T + 50 * i);
    }
    const mine = { action: "change_password", account: "maya", ip: "198.51.99.9", device: "q99", ok: true };
    expect(f.check(mine, T + 3001).allow).toBe(false);
  });

  it("takes reports late, and takes them back", () => {
    const f = new Shield();
    const pay = (who: string, now: number) =>
      f.check({ action: "payment", account: who, device: who, session: who, to: "mule", amount: 20 }, now);
    const first = pay("ana", T);
    inside(f).checks.clear(); // so many checks later that the id is forgotten
    expect(f.report(first.checkId, "attack", T + DAY)).toBe(false);
    expect(f.report({ action: "payment", account: "ana", to: "mule" }, "attack", T + DAY)).toBe(true);
    expect(pay("ben", T + DAY).reasons).toEqual(["payee_was_reported"]);
    expect(f.report({ action: "payment", to: "mule" }, "safe", T + DAY)).toBe(true);
    expect(pay("eva", T + DAY).allow).toBe(true);
  });

  it("can not confirm a blocked step", () => {
    const f = new Shield({ traps: ["/old-admin"] });
    const a = f.check({ account: "ana", device: "d", session: "s", text: "GET /old-admin" }, T);
    expect(a.verdict).toBe("block");
    expect(f.confirm(a.checkId, T)).toBe(false);
    expect(f.check({ action: "read", account: "ana", session: "s" }, T).reasons).toEqual(["session_was_stopped"]);
    expect(f.report(a.checkId, "safe", T)).toBe(true); // a tester of our own
    expect(f.check({ action: "read", account: "ana", session: "s" }, T).allow).toBe(true);
  });

  it.each([0.5, 2.9, 3.5, 20])("sends no code to a number the thief set %d days ago", (wait) => {
    const f = new Shield();
    life(f);
    const thief = { account: "maya", device: "agent", ip: "198.51.100.9" };
    let a = f.check({ action: "login", ok: true, ...thief }, T);
    expect([a.verdict, a.useOldContact]).toEqual(["require_approval", false]); // nothing was changed yet
    expect(f.confirm(a.checkId, T + 60)).toBe(true); // Maya was talked into reading out the code
    f.check({ action: "change_contact", session: "x1", ...thief }, T + HOUR);
    const at = T + HOUR + wait * DAY;
    f.check({ action: "login", ok: true, ...thief }, at);
    a = f.check({ action: "payment", session: "x2", to: "mule", amount: 4800, balance: 4960, ...thief }, at + 120);
    expect([a.verdict, a.useOldContact]).toEqual(["require_approval", true]);
  });

  it.each<[unknown]>([
    [[]],
    [{ action: "steal" }],
    [{ action: ["login"] }],
    [{ action: "payment", payee: "5501" }], // misspelt: would be a payment to nobody
    [{ action: "payment", amount: -5 }],
    [{ action: "payment", amount: true }],
    [{ action: "payment", amount: NaN }],
    [{ action: "payment", amount: null }],
    [{ action: "payment", balance: "4960" }],
    [{ action: "login", ok: "yes" }],
    [{ action: "login", account: 4471 }],
    [{ action: "login", role: "admin" }],
    [{ action: "other", text: "x".repeat(20_001) }],
  ])("checks an event from outside (%#)", (bad) => {
    expect(() => eventFromJson(bad)).toThrow();
  });

  it("reads an event from outside", () => {
    expect(eventFromJson({ action: "login", account: "maya", ok: null })).toMatchObject({ action: "login", account: "maya", ok: null });
    expect(eventFromJson({ action: "payment", amount: 3, balance: -20.5 }).balance).toBe(-20.5);
  });

  it("is not slowed down by long texts", () => {
    const f = new Shield();
    for (const text of ["curl ".repeat(4000), "'".repeat(20000), "{{".repeat(10000), "../".repeat(6666), "' or ".repeat(4000), "eval ".repeat(4000)]) {
      const start = performance.now();
      f.check({ text }, T);
      expect(performance.now() - start, text.slice(0, 8)).toBeLessThan(500);
    }
  });

  it("goes on checking while it saves", async () => {
    const f = new Shield(), path = join(folder(), "s.json");
    for (let i = 0; i < 3000; i++) f.check({ action: "payment", account: `c${i}`, device: `d${i}`, to: "City Power", amount: 20 }, T + i);
    let done = false, during = 0;
    const writing = f.save(path).then(() => (done = true));
    const second = f.save(path);
    while (!done) {
      f.check(login(`new${during++}`, "d", ""), T + 9000 + during);
      await new Promise((resume) => setImmediate(resume));
    }
    await Promise.all([writing, second]);
    expect(during).toBeGreaterThan(1);
    expect(inside(new Shield({ statePath: path })).accounts.map.size).toBeGreaterThanOrEqual(3000);
  });

  it("forgets the least used once it is full", () => {
    const f = new Shield({ maxAccounts: 3 });
    for (let i = 0; i < 1000; i++) {
      f.check(login("keep", "d", ""), T + i);
      f.check(login(`c${i}`, `d${i}`, ""), T + i);
    }
    const names = [...inside(f).accounts.map.keys()];
    expect(names).toHaveLength(3);
    expect(names).toContain(inside(f).id("account", "keep"));
  });
});

describe("shield refuses what Python's Event refuses", () => {
  const typo = { action: "payment", account: "y", payee: "5501", amount: 9e5 } as ShieldEvent;
  const refusal = "Event.__init__() got an unexpected keyword argument 'payee'";

  it("refuses an unknown key in check and report", () => {
    const f = new Shield();
    expect(() => f.check(typo, T)).toThrow(refusal);
    expect(() => f.report(typo, "attack", T)).toThrow(refusal);
    expect(() => f.check({ action: "login", payee: undefined } as ShieldEvent, T)).toThrow(refusal);
    expect(inside(f).accounts.map.size).toBe(0);
  });

  it("does not read a null action as other", () => {
    const f = new Shield();
    expect(() => f.check({ action: null } as unknown as ShieldEvent, T)).toThrow(`action must be one of ${ACTIONS.join(", ")}`);
    expect(f.check({ action: undefined }, T).allow).toBe(true);
  });
});

describe("shield state file is streamed", () => {
  const filled = (accounts: number) => {
    const f = keyed({});
    for (let i = 0; i < accounts; i++) f.check({ action: "payment", account: `c${i}`, device: `d${i}`, to: `t${i % 50}`, amount: 20 }, T + i);
    return f;
  };

  /** Runs `run` with the shield's node:fs watched. */
  async function watched(change: (fs: any) => any, run: () => unknown) {
    const real = process.getBuiltinModule("node:fs");
    const spy = vi.spyOn(process, "getBuiltinModule").mockImplementation(() => change(real) as never);
    try {
      await run();
    } finally {
      spy.mockRestore();
    }
  }

  it("writes rows as it serialises them, in small pieces", async () => {
    const f = filled(3000), path = join(folder(), "s.json");
    const sizes: number[] = [];
    const last = [...inside(f).accounts.map.values()].pop() as any;
    await watched((fs) => ({
      ...fs,
      promises: {
        ...fs.promises,
        writeFile: (name: string, body: string, options: unknown) => {
          sizes.push(body.length);
          return fs.promises.writeFile(name, body, options);
        },
        open: async (name: string, flags: string, mode: number) => {
          const handle = await fs.promises.open(name, flags, mode);
          return {
            writeFile: (body: string) => {
              sizes.push(body.length);
              if (name.endsWith("s.json.part")) last.busiest = 1234567;
              return handle.writeFile(body);
            },
            close: () => handle.close(),
          };
        },
      },
    }), () => f.save(path));
    const text = readFileSync(path, "utf8");
    expect(text.length).toBeGreaterThan(500_000);
    expect(Math.max(...sizes)).toBeLessThan(100_000);
    // Changed after the first piece was written, so the last row can not have been built by then.
    expect(text).toContain("1234567.0");
  });

  it("reads a piece at a time, never the whole file as one string", async () => {
    const f = filled(3000), path = join(folder(), "s.json");
    await f.save(path);
    const whole: string[] = [];
    let longest = 0, g: Shield | undefined;
    const parse = JSON.parse;
    const parsing = vi.spyOn(JSON, "parse").mockImplementation((text: string) => {
      longest = Math.max(longest, text.length);
      return parse(text);
    });
    try {
      await watched((fs) => ({
        ...fs,
        readFileSync: (name: string, encoding: string) => {
          whole.push(name);
          return fs.readFileSync(name, encoding);
        },
      }), () => (g = new Shield({ statePath: path })));
    } finally {
      parsing.mockRestore();
    }
    expect(whole).toEqual([`${path}.key`]);
    expect(longest).toBeLessThan(10_000);
    const again = join(folder(), "s.json");
    await g!.save(again);
    expect(readFileSync(again, "utf8")).toBe(readFileSync(path, "utf8"));
  });

  it("reads a file laid out otherwise, across piece boundaries", () => {
    const path = join(folder(), "s.json");
    const odd = 'a}]",:{é\\'.repeat(20_000); // longer than a piece, full of brackets and two-byte letters
    const row = [1, {}, {}, [], [], [], {}, NaN, {}];
    const accounts = `{ ${JSON.stringify(odd)} : ${JSON.stringify(row).replace("null", "NaN")} ,\n "b" : ${JSON.stringify(row).replace("null", "-Infinity")} }`;
    writeFileSync(path, `\n{ "usual" : [ 3 , 7.5 ] ,"sources":{ }, "payees": {},\t"accounts": ${accounts}, "v": 1 }\r\n`);
    writeFileSync(`${path}.key`, fixture.key);
    const f = inside(new Shield({ statePath: path }));
    expect([...f.accounts.map.keys()]).toEqual([odd, "b"]);
    expect(f.accounts.map.get(odd).busiest).toBeNaN();
    expect(f.accounts.map.get("b").busiest).toBe(-Infinity);
    expect([f.usual, f.usualIsWhole, f.usualAt]).toEqual([3, true, 7.5]);
  });

  it.each([
    '{"accounts":{},"payees":{},"sources":{},"accounts":[],"usual":[0,0]}',
    '{"accounts":{"a":[1]},"payees":{},"sources":{},"usual":[0,0],"v":{,}}',
    "", "[]", '{"v":1}', '{"accounts":{},"payees":{},"sources":{},"usual":[0,0]} x', '{"accounts":{,},"payees":{},"sources":{},"usual":[0,0]}',
    '{"accounts":{"a":[1,2]},"payees":{},"sources":{},"usual":[0,0]}', '{"accounts":{},"payees":{},"sources":{},"usual":[0,0]',
  ])("refuses a broken state file (%#)", (text) => {
    const path = join(folder(), "s.json");
    writeFileSync(path, text);
    writeFileSync(`${path}.key`, fixture.key);
    expect(() => new Shield({ statePath: path })).toThrow();
  });
});

describe("shield refuses a null field", () => {
  it.each(["account", "role", "session", "ip", "device", "resource", "owner", "amount", "to", "text"])(
    "%s, which Python does not read as left out", (name) => {
      const f = new Shield();
      const event = { action: "payment", account: "y", [name]: null } as unknown as ShieldEvent;
      expect(() => f.check(event, T)).toThrow(`${name} must not be null`);
      expect(() => f.report(event, "attack", T)).toThrow(`${name} must not be null`);
      expect(inside(f).accounts.map.size).toBe(0);
    },
  );

  it("still takes a null ok and balance", () => {
    expect(new Shield().check({ action: "payment", account: "y", ok: null, balance: null }, T).allow).toBe(true);
  });
});

describe("shield save is not left half done", () => {
  it("keeps the old key beside the old state when writing the state fails", async () => {
    const path = join(folder(), "s.json");
    const f = new Shield();
    f.check({ account: "a", action: "login", ok: true }, T);
    await f.save(path);
    const key = readFileSync(`${path}.key`, "utf8"), state = readFileSync(path, "utf8");

    const real = process.getBuiltinModule("node:fs");
    const spy = vi.spyOn(process, "getBuiltinModule").mockImplementation(() => ({
      ...real,
      promises: {
        ...real.promises,
        open: async (name: string, flags: string, mode: number) => {
          const handle = await real.promises.open(name, flags, mode);
          return {
            writeFile: () => Promise.reject(new Error("disk full")),
            close: () => handle.close(),
          };
        },
      },
    }) as never);
    try {
      await expect(new Shield().save(path)).rejects.toThrow("disk full");
    } finally {
      spy.mockRestore();
    }
    expect(readFileSync(`${path}.key`, "utf8")).toBe(key);
    expect(readFileSync(path, "utf8")).toBe(state);
  });
});
