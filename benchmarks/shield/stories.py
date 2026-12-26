"""Replays stories of bank customers and attackers through the shield, next to simple rules.

    python benchmarks/shield/stories.py STORIES.json [-v]

A story is a list of events with times. An attack counts as stopped when the shield asks for a second step or
blocks at or before the first event that does real harm. After a question, an honest person passes the second
step and goes on; an attacker does not, so that step is not carried out.
"""

import collections
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from laya.shield import Event, Shield  # noqa: E402

FIELDS = Event.__dataclass_fields__
CHANGES = {"payment", "add_payee", "change_contact", "change_password", "change_limit"}
T0 = 1_800_000_000.0


def replay(stories, verbose=False):
    n = collections.Counter()
    for s in stories:
        shield, first, asked, blocked = Shield(), None, [], []
        attack = s["kind"] == "attack"
        for i, e in enumerate(s["events"]):
            now, today = T0 + e["t"], e["t"] >= 0
            a = shield.check(Event(**{k: v for k, v in e.items() if k in FIELDS and v is not None}), now=now)
            if a.verdict == "require_approval" and not (attack and today):
                shield.confirm(a.check_id, now=now + 5)
            if today:
                n["steps"] += not attack
                if not a.allow:
                    (asked if a.verdict == "require_approval" else blocked).append((i, e["action"], a.reasons))
                    first = (i, a.verdict) if first is None else first
        if attack:
            stopped = first is not None and first[0] <= s["harm_from"]
            n["attacks"] += 1
            n["stopped"] += stopped
            n["stopped by a block"] += stopped and first[1] == "block"
            missed = not stopped
        else:
            n["honest"] += 1
            n["steps asked"] += len(asked)
            n["steps blocked"] += len(blocked)
            n["untouched"] += not asked and not blocked
            missed = bool(asked or blocked)
        if verbose and missed:
            print(
                s["id"], s["title"][:70], "| harm from", s["harm_from"], "| first answer", first, (asked + blocked)[:2]
            )
    return n


def rule(stories, stops):
    """The same count for a rule without the shield: `stops(event, memory)` says whether it steps in."""
    n = collections.Counter()
    for s in stories:
        memory, first = collections.defaultdict(set), None
        for i, e in enumerate(s["events"]):
            hit = stops(e, memory)
            if e["t"] >= 0:
                n["steps"] += s["kind"] == "honest"
                n["asked"] += hit and s["kind"] == "honest"
                first = i if hit and first is None else first
        n["stopped"] += s["kind"] == "attack" and first is not None and first <= s["harm_from"]
    return n


def new_device(e, memory):
    if e["action"] != "login" or not e.get("ok"):
        return False
    seen = memory[e.get("account")]
    new = bool(seen) and e.get("device") not in seen
    seen.add(e.get("device"))
    return new


def ten_tries(e, memory):
    if e["action"] != "login" or e.get("ok") is not False:
        return False
    memory[e.get("ip")].add(len(memory[e.get("ip")]))
    return len(memory[e.get("ip")]) >= 10


if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf-8") as f:
        data = json.load(f)
    n = replay(data, "-v" in sys.argv)
    print(
        f"{'Shield':46s} attacks stopped {n['stopped']} of {n['attacks']} ({n['stopped by a block']} blocked, "
        f"{n['stopped'] - n['stopped by a block']} held) | honest steps asked {n['steps asked']}, "
        f"blocked {n['steps blocked']}, of {n['steps']} | honest stories untouched {n['untouched']} of {n['honest']}"
    )
    for name, stops in (
        ("A code for every new device", new_device),
        ("10 wrong passwords per address", ten_tries),
        ("A code for every new device and every change", lambda e, m: new_device(e, m) or e["action"] in CHANGES),
    ):
        k = rule(data, stops)
        print(
            f"{name:46s} attacks stopped {k['stopped']} of {n['attacks']} | honest steps asked {k['asked']} of {k['steps']}"
        )
