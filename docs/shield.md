# Shield: a firewall against AI agent attacks

`laya.shield` protects your own site and API against attacks by AI agents. It is meant for banks,
financial startups and other companies whose customers log in, look at records and move money.

An AI agent does not get tired. It signs in with a stolen password, changes the phone number, waits
three days and then sends the money. Each of those steps looks ordinary. Shield remembers all of them,
and answers with everything that came before in mind.

```python
from laya.shield import Event, Shield

shield = Shield(state_path="shield.json")

answer = shield.check(Event("payment", account="4471", session="s-81", device="d-19",
                            ip="203.0.113.7", to="5501928831", amount=480, balance=4960))
```

| `verdict` | `allow` | What to do |
|---|---|---|
| `allow_now` | `True` | Carry on. |
| `require_approval` | `False` | Ask for a second step: a code, a call, a colleague. If it works, call `shield.confirm(answer.check_id)` and carry on. |
| `block` | `False` | Stop. |

It is fixed rules and memory, not a model. It loads no checkpoint and no torch, and needs no GPU. A check
takes a small fraction of a millisecond, and memory grows by about 12 KB per customer.

!!! note "It does not detect AI"
    Nothing tells an AI agent from a person reliably, and Shield does not try. It looks at what an attack
    has to do, whoever runs it: guess passwords, walk through records, take over an account, move the money.

## What it watches for

| Attack | What it notices |
|---|---|
| Password guessing | Many wrong passwords for one account, one source that tries many accounts, or one try each from hundreds of addresses |
| Account takeover | An unknown device, a phone number, password or limit that was just changed, a copied session |
| Theft | A new payee, far more than usual, most of the balance at once, several accounts paying one collector |
| Data theft | Walking through account numbers, opening other people's records, far more look-ups than usual |
| Searching for holes | Injected code, and decoys that no customer ever opens |

## Use it over HTTP, from any language

It is part of [`laya-serve`](http-api.md), and off until you ask for it. Shield is newer than laya 0.6.0.
Until the next release is on PyPI, install it from GitHub:

```bash
pip install "laya[serve] @ git+https://github.com/NandhaKishorM/laya"

export LAYA_API_KEY=$(openssl rand -hex 32)            # your app sends this with every check
export LAYA_SHIELD_REPORT_KEY=$(openssl rand -hex 32)  # only your fraud team has this one
LAYA_SHIELD=1 LAYA_SHIELD_STATE=shield.json LAYA_PRELOAD=0 LAYA_HOST=127.0.0.1 laya-serve
```

Both keys are passwords you make up. There is no account to open. `LAYA_PRELOAD=0` leaves the models out
until something asks for a decision. A server that only runs the shield then uses about 60 MB plus its
customers, and answers in about 0.4 ms on the same machine (measured on an Apple M5).

Try an attack. Somebody guesses a password, and from the tenth try on the answer is `block`:

```bash
for i in $(seq 1 12); do
  curl -s http://127.0.0.1:8000/v1/shield/check \
    -H "Authorization: Bearer $LAYA_API_KEY" -H "Content-Type: application/json" \
    -d '{"action": "login", "account": "maya", "device": "x", "ip": "198.51.100.4", "ok": false}'; echo
done
```

| Endpoint | Key | Body |
|---|---|---|
| `POST /v1/shield/check` | `LAYA_API_KEY` | An event, see below |
| `POST /v1/shield/confirm` | `LAYA_API_KEY` | `{"check_id": "chk_..."}` after the second step worked |
| `POST /v1/shield/report` | `LAYA_SHIELD_REPORT_KEY` | `{"check_id": "chk_...", "label": "attack"}`, or `"safe"` |

In the two examples below, `SHIELD_URL` is a setting of your own app: the address of the server you just
started, such as `http://127.0.0.1:8000`.

From Node, before the money moves:

```js
const shield = (path, body) => fetch(`${process.env.SHIELD_URL}/v1/shield/${path}`, {
  method: "POST",
  headers: { Authorization: `Bearer ${process.env.LAYA_API_KEY}`, "Content-Type": "application/json" },
  body: JSON.stringify(body),
  signal: AbortSignal.timeout(2000),
}).then((r) => { if (!r.ok) throw new Error(`shield answered ${r.status}`); return r.json(); });

const answer = await shield("check", {
  action: "payment", account: user.id, session: session.id, device: deviceCookie, ip,
  to: payee, amount, balance,
});
if (answer.verdict === "block") return stop();
if (answer.verdict === "require_approval") {
  // use_old_contact: the phone number was changed lately, and may be the thief's
  if (!(await askForACode(user, { onOldNumber: answer.use_old_contact }))) return stop();
  await shield("confirm", { check_id: answer.check_id });   // it learns that this is normal
}
await pay();
```

From PHP:

```php
function shield(string $path, array $body): array {
    $c = curl_init(getenv('SHIELD_URL') . "/v1/shield/$path");
    curl_setopt_array($c, [
        CURLOPT_POST => true, CURLOPT_RETURNTRANSFER => true, CURLOPT_TIMEOUT => 2, CURLOPT_FAILONERROR => true,
        CURLOPT_HTTPHEADER => ['Authorization: Bearer ' . getenv('LAYA_API_KEY'), 'Content-Type: application/json'],
        CURLOPT_POSTFIELDS => json_encode($body),
    ]);
    $answer = curl_exec($c);
    if ($answer === false) throw new RuntimeException('shield did not answer');
    return json_decode($answer, true);
}

$answer = shield('check', ['action' => 'login', 'account' => $account, 'device' => $device, 'ip' => $ip, 'ok' => $passwordWasRight]);
```

If the shield can not be reached, treat payments and changes as `require_approval`, and let logins and
look-ups go on.

## What to send

One event is one thing a caller wants to do. Leave out what you do not know.

| `action` | When to ask |
|---|---|
| `login` | After you checked the password, before you open the session. Send `ok`. |
| `read` | When somebody opens an account, a statement or a customer's record. Send `resource`, and `owner` if you know it. |
| `payment` | Before the money moves. Send `to`, `amount` and `balance`. |
| `add_payee` | Before a new payee is saved. Send `to`. |
| `change_contact` | Before a phone number, email or address changes. |
| `change_password` | Before a new password is set. For a wrong reset code, send `ok: false`. |
| `change_limit` | Before a limit changes. Send the new limit as `amount`. |
| `other` | Any other request to check for injected code and decoys. Send `text`. |

| Field | Meaning |
|---|---|
| `account` | The login that acts |
| `role` | `customer` (default), `business` or `staff`. Staff may open many more records. |
| `session` | Your own session id, after the login |
| `device` | A long-lived cookie or app id that you set yourself |
| `ip` | The caller's address, as your own proxy saw it |
| `ok` | Was the password right? Was the record found and allowed? |
| `resource`, `owner` | What is opened, and whose it is. For customers, another owner is blocked at once. |
| `to`, `amount`, `balance` | Who is paid, how much, and what was in the account before |
| `text` | Path, query and body as they arrived, up to 20,000 characters |

!!! warning "Send only what your server knows"
    Take `account` and `session` from your login and `ip` from your own proxy. A caller can write any
    `X-Forwarded-For` header, unless your proxy replaces it.

**Decoys.** An AI agent reads hidden links and old paths; people do not. Plant something no customer
would open, and name it in `Shield(traps=[...])` or `LAYA_SHIELD_TRAPS="/old-admin,4400999001"`. Whoever
touches one is stopped: the session at once, the device and address for a day.

## The second step

Thieves change the phone number first, so that the code comes to them. If `use_old_contact` is true, the
phone number or email was changed in the last 30 days: ask on the one from before, or call the customer.
Do not show `reasons` to the caller, because they tell an attacker what to change.

Call `confirm` only from your own code, after the second step worked. If a caller can reach it, so can an
attacker.

## How it learns

Every step that goes through becomes part of what is normal for that account. There is no training run. A
customer needs about three days of history before something can count as new for them.

When a customer calls about a stolen payment, report it: `shield.report(check_id, "attack")`. That blocks
the payee for every customer, asks for a second step from that device and address for 30 days, ends the
session and watches the account for a week. `"safe"` takes a report back. For an older step, or a list of
bad addresses from your national cyber agency, report an event:

```python
shield.report(Event("other", ip="198.51.100.8"), "attack")
```

`save()` writes what it learned to `state_path`; `laya-serve` does it once a minute and when it stops.
Names, account numbers, devices and addresses are kept only as keyed fingerprints. The key lies next to
the file, readable only by its owner. On Windows, access follows the folder, so choose one that only the
server can open.

## Before you rely on it

1. **Watch first.** Ask everywhere, log the answers and carry on for a week or two. Then look at how many
   customers it would have asked.
2. **Ask at the last gate**, in the system that sends the money out, on a machine of its own. If only your
   portal asks, whoever takes over the portal stops asking.
3. **Keep the second step outside that portal.** If codes and approvals live in one system, one break-in
   beats them all.
4. **Tell a person at the first held payment.** A theft of hundreds of payments starts with one.
5. **Run one process**, or always send an account to the same one. The memory is not shared.

## Does it work?

50 recorded attacks and 50 stories of honest customers, all invented, written by an AI and never used
while the rules were made. The first run is the one that counts:

| | Attacks stopped in time | Honest steps asked about |
|---|---|---|
| Shield | 43 of 50 (2 blocked, 41 held for a second step) | 435 of 4,273 (10%), none blocked |
| A code for every new device | 32 of 50 | 3% |
| 10 wrong passwords per address | 4 of 50 | |

The honest stories were written to be hard: new phones, moving house, large first payments. 39 of the 50
met at least one question.

On 2.5 million logins from a [public data set](https://zenodo.org/records/6782156), 89% of ordinary logins
with the right password went straight through, 11% were asked for a second step and 0.02% were blocked. It
questioned only 3 of the 21 takeovers marked there: a single login with a stolen password looks like the
customer, and the change or payment that follows is where it is meant to be caught.

The stories, the script and the comparison are in
[`benchmarks/shield`](https://github.com/NandhaKishorM/laya/tree/main/benchmarks/shield).

## What it can not do

- **It only sees what your code asks about.** A break-in to the core system goes around it.
- **It leans on your second step.** A code that customers can be talked into reading out is a weak one.
- Someone who holds the customer's own device and passes the second step gets through. So does a customer
  who is talked into paying.
- It has not been tested against a live AI attacker that adapts, or on a real bank's traffic, and no
  outside team has audited it.

It is one layer. Keep your patches, your fraud team and your payment limits, and start with a pilot.

::: laya.shield.Shield
    options:
      heading_level: 2

::: laya.shield.Event
    options:
      heading_level: 2

::: laya.shield.Answer
    options:
      heading_level: 2
