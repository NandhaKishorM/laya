# Shield benchmark

Whole stories of bank customers and attackers, replayed through [`laya.shield`](../../docs/shield.md).

```bash
python benchmarks/shield/make_final.py                        # writes final.json: 50 attacks, 50 honest stories
python benchmarks/shield/stories.py benchmarks/shield/final.json
```

`final.json` was written by an AI from a brief, without seeing the rules, and was kept away until the rules
were finished. Its first run is the published one. `make_practice.py` writes the 60 stories the rules were
made with, so its results say nothing about new attacks.

An attack counts as stopped if the shield asks for a second step or blocks at or before the first event
that does real harm. An honest person passes the second step and goes on; an attacker does not.

| | Attacks stopped | Honest steps asked about |
|---|---|---|
| Shield | 43 of 50 (2 blocked, 41 held) | 435 of 4,273, none blocked |
| A code for every new device | 32 of 50 | 122 of 4,273 |
| 10 wrong passwords per address | 4 of 50 | 155 of 4,273 |
| A code for every new device and every change | 44 of 50 | 1,502 of 4,273 |

The honest stories were written to be hard. 39 of the 50 met at least one question from the shield.

`logins.py` runs only the login part on the [public login data set](https://zenodo.org/records/6782156)
of Wiefling and others (CC BY 4.0, not included here). On its first 2.5 million logins:

| | Let through | Second step | Blocked |
|---|---|---|---|
| Ordinary address, right password | 89.23% | 10.75% | 0.02% |
| Known attack address, wrong password | | | 71.51% |
| Known attack address, right password | | 6.35% | |

3 of the 21 takeovers marked in that part were questioned at the login.

Not tested: a live AI attacker that adapts, or a real bank's traffic.
