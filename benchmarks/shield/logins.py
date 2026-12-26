"""The login part of the shield on a public set of logins (Wiefling and others, CC BY 4.0, zenodo.org/records/6782156).
   python benchmarks/shield/logins.py rba-dataset.csv [ROWS]

The set has no device cookies, so a device here is one person's browser. Attack addresses and takeovers are marked by its authors."""

import collections, csv, datetime, os, sys, time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from laya.shield import Event, Shield

rows = int(sys.argv[2]) if len(sys.argv) > 2 else 10**9
f = Shield(max_accounts=2_000_000)
n = collections.Counter()
why = collections.Counter()
start = time.time()
first = None
with open(sys.argv[1], newline="", encoding="utf-8", errors="replace") as h:
    for i, r in enumerate(csv.DictReader(h)):
        if i >= rows:
            break
        try:
            at = datetime.datetime.fromisoformat(r["Login Timestamp"]).replace(tzinfo=datetime.timezone.utc).timestamp()
        except (ValueError, TypeError):
            continue
        first = first or at
        ok = r["Login Successful"] == "True"
        bad = r["Is Attack IP"] == "True"
        taken = r["Is Account Takeover"] == "True"
        a = f.check(
            Event(
                "login", account=r["User ID"], ip=r["IP Address"], device=r["User ID"] + r["User Agent String"], ok=ok
            ),
            now=at,
        )
        if at - first < 2 * 86400:
            continue  # two days to get used to things
        kind = (
            "takeover"
            if taken
            else ("attack address" if bad else "ordinary") + (", right password" if ok else ", wrong password")
        )
        n[kind, a.verdict] += 1
        if kind == "ordinary, right password" and not a.allow:
            why.update(a.reasons)
        if a.verdict == "require_approval" and not bad and not taken:
            f.confirm(a.check_id, now=at + 5)
print(i, "logins,", round((at - first) / 86400, 1), "days,", round(time.time() - start), "s")
for k in sorted({k for k, _ in n}):
    t = sum(v for (a, _), v in n.items() if a == k)
    print(
        f"{k:32s} {t:8d}  let through {n[k, 'allow_now'] / t:7.2%}  second step {n[k, 'require_approval'] / t:7.2%}  blocked {n[k, 'block'] / t:7.2%}"
    )
print("why ordinary logins were stopped:", dict(why))
