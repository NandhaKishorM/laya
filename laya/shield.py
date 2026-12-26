"""Shield: a firewall against attacks by AI agents on your own site and API.

It stands in front of logins, look-ups, changes and payments, and remembers what every account, device,
address and payee did before. It does not try to guess whether a caller is a person, a script or an AI
agent. It looks at what an attack has to do, whoever runs it: guess passwords, walk through records,
take over an account, move the money. An AI agent does these patiently, from many addresses and with
days between the steps, so each request looks ordinary on its own.

    from laya.shield import Event, Shield

    shield = Shield(state_path="shield.json")
    answer = shield.check(Event("payment", account="4471", device="d-19", to="5501928831", amount=480))

Three answers:
  allow_now         go on
  require_approval  ask for a second step (a code, a call, a colleague), then call `confirm`
  block             stop

It learns what is normal for each account as it runs: its devices, payees, amounts and daily work. It is
fixed rules and memory, not a model: no checkpoint and no torch are loaded, and it needs no GPU.
Over HTTP it is part of `laya-serve` (`LAYA_SHIELD=1`, see docs/shield.md).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import re
import secrets
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, Iterable, List, Optional, Tuple, Union

__all__ = ["Shield", "Event", "Answer", "ACTIONS", "event_from_json"]

MINUTE, HOUR, DAY = 60.0, 3600.0, 86400.0
ACTIONS = ("login", "read", "payment", "add_payee", "change_contact", "change_password", "change_limit", "other")
_CHANGES = ("payment", "add_payee", "change_contact", "change_password", "change_limit")
# Signs that it may not be the customer who is acting. Amounts alone say nothing about that.
_WHO = frozenset(
    "new_device session_used_from_another_device session_in_two_places source_was_reported right_after_many_wrong_passwords "
    "account_was_reported contact_changed_lately password_changed_lately faster_than_a_person many_strange_logins_right_now".split()
)
ASK, HOLD = 3.0, 7.0  # points at which a second step is asked for, and at which even that is not enough
REMEMBER = 3 * DAY  # how long a changed phone number, password or limit keeps mattering
OLD_CONTACT = 30 * DAY  # how long a code must not go to a changed phone number alone
# Code where a value should be. Every repeat is bounded, so a long text can not make this slow.
_CODE = re.compile(
    r"\b(?:eval|exec|shell_exec|passthru|proc_open|popen|system)\s*\(|\bchild_process\b|"
    r"\bUNION\s+(?:ALL\s+)?SELECT\b|\bDROP\s+TABLE\b|\bWAITFOR\s+DELAY\b|\bxp_cmdshell\b|'\s*OR\s+'?1'?\s*=\s*'?1|"
    r"/etc/(?:passwd|shadow)\b|\brm\s+-rf\b|\b(?:curl|wget)\s[^|\n]{1,300}\|\s*(?:ba|z)?sh\b|"
    r"\{\{[^{}\n]{0,300}(?:__class__|__mro__|__globals__|__import__)[^{}\n]{0,300}\}\}",
    re.IGNORECASE,
)
_TRAVERSAL = re.compile(r"(?:\.\.[/\\]|%2e%2e(?:%2f|%5c|/)|%252e){1}", re.IGNORECASE)
_SQL = re.compile(
    r"'\s*(?:or|and)\s+[\w'\"]+\s*(?:=|like)\s*[\w'\"]+|;\s*(?:drop|insert|update|delete)\s|/\*!?\d*\s*union",
    re.IGNORECASE,
)
_DIGITS = re.compile(r"\d+")


@dataclass
class Event:
    """One thing a caller wants to do. Leave out what you do not know."""

    action: str = "other"
    account: str = ""  # the login that acts
    role: str = "customer"  # customer, business or staff
    session: str = ""  # your own session id, set after login
    ip: str = ""
    device: str = ""  # a long-lived cookie or app id that you set yourself
    ok: Optional[bool] = None  # login: was the password right? read: was the record found and allowed?
    resource: str = ""  # what is opened: an account number, a statement id, a path
    owner: str = ""  # whose record that is, if you know
    amount: float = 0.0  # of a payment, or the new limit
    to: str = ""  # account that is paid or added
    balance: Optional[float] = None
    text: str = ""  # path, query and body as they arrived


@dataclass
class Answer:
    check_id: str
    verdict: str
    allow: bool
    reasons: List[str]
    score: float
    use_old_contact: bool = False  # the phone number or email is new: ask on the one from before, or call


@dataclass(slots=True)
class _Source:
    """An address or a device."""

    fails: List[Tuple[float, str]] = field(default_factory=list)
    good: List[Tuple[float, str]] = field(default_factory=list)
    probes: List[float] = field(default_factory=list)
    blocked_until: float = 0.0
    reported: float = 0.0


@dataclass(slots=True)
class _Account:
    since: float = 0.0
    devices: Dict[str, List[float]] = field(default_factory=dict)  # id -> [first, last, confirmed]
    payees: Dict[str, List[float]] = field(
        default_factory=dict
    )  # id -> [first paid or added, last paid, largest, confirmed]
    amounts: List[Tuple[float, float]] = field(default_factory=list)
    fresh: List[Tuple[float, float, str]] = field(default_factory=list)  # payments to new payees
    fails: List[float] = field(default_factory=list)
    marks: Dict[str, float] = field(default_factory=dict)  # contact, password, limit, reported, guessed
    records: Dict[str, float] = field(default_factory=dict)  # whose records this account opens -> first time
    reads: Dict[str, float] = field(default_factory=dict)  # records opened in the last day
    denied: Dict[str, float] = field(default_factory=dict)  # record numbers that were refused in the last day
    busiest: float = 0.0  # most records opened in one day so far
    day: float = 0.0  # start of the current day
    login: float = 0.0  # last time somebody signed in


@dataclass(slots=True)
class _Session:
    account: str = ""
    device: str = ""
    net: str = ""
    start: float = 0.0
    confirmed: float = 0.0
    passes: int = 0  # second steps passed in this session
    moved: bool = False
    hops: List[float] = field(default_factory=list)  # jumps between two places
    blocked: bool = False


@dataclass(slots=True)
class _Payee:
    payers: Dict[str, Tuple[float, bool]] = field(
        default_factory=dict
    )  # account -> (first time, was it a risky payment)
    reported: float = 0.0


class _Box(OrderedDict):
    """A dictionary that forgets what was unused for longest once it is full."""

    def __init__(self, make: Any, limit: int):
        super().__init__()
        self.make, self.limit = make, limit

    def of(self, key: str) -> Any:
        found = self.get(key)
        if found is None:
            found = self[key] = self.make()
            if len(self) > self.limit:
                self.popitem(last=False)
        else:
            self.move_to_end(key)
        return found


def _add(items: List[Any], item: Any, most: int) -> None:
    items.append(item)
    if len(items) > most:
        del items[0]


def _recent(times: Iterable[float], now: float, window: float) -> int:
    return sum(1 for t in times if now - t <= window)


def _record(resource: str) -> str:
    """Statement 22116541-2026-10 and account 22116541 belong to the same person: keep the longest number."""
    return max(_DIGITS.findall(resource), key=len, default="")


def _net(ip: str) -> str:
    """The neighbourhood of an address. Phones change addresses all day, but rarely the first half."""
    return ":".join(ip.split(":")[:3]) if ":" in ip else ".".join(ip.split(".")[:2])


class Shield:
    """Remembers what callers did and says whether the next step may go on. Safe to share between threads.

    `traps` are decoys that no customer ever opens: whoever touches one is stopped. `state_path` is the file
    that `save` writes and that is read again at the start. `ask_new_device=False` stops the second step at a
    first login from an unknown device; changes and payments from there are still looked at.
    Memory is about 12 KB per customer. Keep one instance per process and send an account always to the same one."""

    def __init__(
        self,
        traps: Iterable[str] = (),
        state_path: Optional[str] = None,
        max_accounts: int = 200_000,
        ask_new_device: bool = True,
    ):
        self.ask_new_device = ask_new_device
        self.traps = {t for t in traps if t}
        self.accounts, self.sources = _Box(_Account, max_accounts), _Box(_Source, max_accounts)
        self.sessions, self.payees = _Box(_Session, max_accounts), _Box(_Payee, max_accounts)
        self.owners: Dict[str, Tuple[str, float]] = _Box(
            tuple, 2 * max_accounts
        )  # record -> account that opened it first
        self.checks: "OrderedDict[str, Tuple[Event, float, bool, str]]" = OrderedDict()  # the last 50,000
        self.strange: Deque[float] = deque(maxlen=2000)  # wrong passwords from devices nobody knows
        self.usual = 0.0  # how many of those a quiet ten minutes has
        self.usual_at = 0.0
        self._lock, self._key, self._path = threading.RLock(), secrets.token_bytes(32), state_path
        self._save_lock = threading.Lock()  # one save at a time: they share the same ".part" files
        if state_path and os.path.exists(state_path):
            self._load(state_path)

    def _id(self, kind: str, value: str) -> str:
        """Names, numbers and addresses are only kept as keyed fingerprints."""
        value = re.sub(r"[\s-]", "", str(value)).lower() if kind == "payee" else str(value)
        return hmac.new(self._key, f"{kind}:{value}".encode(), hashlib.sha256).hexdigest()[:24] if value else ""

    # ------------------------------------------------------------------ the check

    def check(self, event: Event, now: Optional[float] = None) -> Answer:
        """Ask before you carry a step out. Send only what your own server knows, never what the caller claims."""
        if event.action not in ACTIONS:
            raise ValueError(f"action must be one of {', '.join(ACTIONS)}")
        now = time.time() if now is None else now
        with self._lock:
            verdict, reasons, score = self._judge(event, now)
            check_id = "chk_" + secrets.token_hex(12)
            self.checks[check_id] = (event, now, bool(set(reasons) & _WHO), verdict)
            if len(self.checks) > 50_000:
                self.checks.popitem(last=False)
            acc = self.accounts.get(self._id("account", event.account)) if event.account else None
            changed = bool(acc) and now - acc.marks.get("contact", -1e18) <= OLD_CONTACT
            return Answer(
                check_id,
                verdict,
                verdict == "allow_now",
                reasons,
                round(score, 2),
                verdict == "require_approval" and changed,
            )

    def _judge(self, e: Event, now: float) -> Tuple[str, List[str], float]:
        ip, dev = (
            self.sources.of(self._id("ip", e.ip)) if e.ip else None,
            self.sources.of(self._id("device", e.device)) if e.device else None,
        )
        acc = self.accounts.of(self._id("account", e.account)) if e.account else None
        ses = self.sessions.of(self._id("session", e.session)) if e.session else None
        known = self._known_device(acc, e.device, now)

        # What is plainly wrong, whoever does it.
        if self._trapped(e):
            for s in (ip, dev):
                if s:
                    s.blocked_until = max(s.blocked_until, now + DAY)
            if ses:
                ses.blocked = True
            return "block", ["touched_a_trap"], 10.0
        if e.text and (_CODE.search(e.text) or _TRAVERSAL.search(e.text) or _SQL.search(e.text)):
            for s in (ip, dev):
                if s:
                    _add(s.probes, now, 20)
                    if _recent(s.probes, now, HOUR) >= 3:
                        s.blocked_until = max(s.blocked_until, now + HOUR)
            return "block", ["looks_for_holes"], 10.0
        if ses and ses.blocked:
            return "block", ["session_was_stopped"], 10.0
        # A shared address must not lock out the customers whose devices are known.
        if (dev and dev.blocked_until > now) or (ip and ip.blocked_until > now and not known):
            return "block", ["source_was_stopped"], 10.0

        if e.action == "login":
            return self._login(e, acc, ip, dev, known, now)
        if ses:
            self._follow(ses, e, now)
        if e.action == "read":
            return self._read(e, acc, ses, now)
        if e.action == "change_password" and e.ok is False:
            return self._login(e, acc, ip, dev, known, now)
        if e.action in _CHANGES:
            return self._change(e, acc, ses, ip, dev, known, now)
        return "allow_now", [], 0.0

    def _trapped(self, e: Event) -> bool:
        return bool(self.traps) and any(
            t in (e.resource, e.to, e.account) or (len(t) >= 6 and t in e.text) for t in self.traps
        )

    def _known_device(self, acc: Optional[_Account], device: str, now: float) -> bool:
        seen = acc.devices.get(self._id("device", device)) if acc and device else None
        return bool(seen) and (seen[2] > 0 or now - seen[0] >= DAY or seen[0] == acc.since)

    def _has_history(self, acc: Optional[_Account], now: float) -> bool:
        return acc is not None and acc.since > 0 and now - acc.since >= 3 * DAY

    # ------------------------------------------------------------------ logging in

    def _login(
        self, e: Event, acc: Optional[_Account], ip: Any, dev: Any, known: bool, now: float
    ) -> Tuple[str, List[str], float]:
        who = self._id("account", e.account)
        storm = self._storm(now)
        if e.ok is False:
            if acc:
                _add(acc.fails, now, 60)
            if not known:
                self.strange.append(now)
            for s in (ip, dev):
                if s:
                    _add(s.fails, (now, who), 200)
            reasons = []
            if dev and self._sprays(dev, now, 10, 4):
                dev.blocked_until = now + HOUR
                reasons.append("tries_many_accounts")
            if ip and self._sprays(ip, now, 20, 8):
                ip.blocked_until = now + HOUR
                reasons.append("tries_many_accounts")
            if acc and not known and _recent(acc.fails, now, 15 * MINUTE) >= 10:
                reasons.append("too_many_wrong_passwords")
            return ("block", sorted(set(reasons)), 8.0) if reasons else ("allow_now", [], 0.0)

        # The password was right. Is it the right person?
        points: Dict[str, float] = {}
        if acc:
            acc.login = now
        if acc and not known:
            if self.ask_new_device and self._has_history(acc, now):
                points["new_device"] = 3
            if _recent(acc.fails, now, HOUR) >= 5 or _recent(acc.fails, now, DAY) >= 12:
                points["right_after_many_wrong_passwords"] = 3
                acc.marks["guessed"] = now
            if storm:
                points["many_strange_logins_right_now"] = 3
            for s, many in ((dev, 3), (ip, 6)):
                if s and len({a for t, a in s.fails if now - t <= DAY and a != who}) >= many:
                    points["tried_other_accounts_before"] = 3
                if s and s.reported and now - s.reported <= 30 * DAY:
                    points["source_was_reported"] = 3
            if dev and len({a for t, a in dev.good if now - t <= DAY and a != who}) >= 3:
                points["one_device_many_accounts"] = 3
        score = sum(points.values())
        if score >= ASK:
            return "require_approval", sorted(points), score
        self._let_in(acc, e, now)
        for s in (ip, dev):
            if s:
                _add(s.good, (now, who), 200)
        return "allow_now", [], score

    def _sprays(self, s: _Source, now: float, tries: int, accounts: int) -> bool:
        fails = [(t, a) for t, a in s.fails if now - t <= HOUR]
        return (
            len(fails) >= tries
            and len({a for _, a in fails}) >= accounts
            and len(fails) > 1.5 * _recent((t for t, _ in s.good), now, HOUR)
        )

    def _storm(self, now: float) -> bool:
        """Far more wrong passwords from strangers than usual, however many addresses they come from."""
        burst = _recent(self.strange, now, 10 * MINUTE)
        slow = _recent(self.strange, now, HOUR)
        if now - self.usual_at >= 10 * MINUTE:
            self.usual = burst if not self.usual_at else 0.9 * self.usual + 0.1 * min(burst, 3 * self.usual + 5)
            self.usual_at = now
        return burst >= 25 + 5 * self.usual or slow >= 40 + 20 * self.usual

    def _let_in(self, acc: Optional[_Account], e: Event, now: float) -> None:
        if not acc:
            return
        acc.since = acc.since or now
        if e.device:
            seen = acc.devices.setdefault(self._id("device", e.device), [now, now, 0.0])
            seen[1] = now
            if len(acc.devices) > 20:
                acc.devices.pop(min(acc.devices, key=lambda d: acc.devices[d][1]))

    # ------------------------------------------------------------------ a session

    def _follow(self, ses: _Session, e: Event, now: float) -> None:
        dev, net = self._id("device", e.device), _net(e.ip)
        if not ses.start:
            ses.start, ses.device, ses.net, ses.account = now, dev, net, self._id("account", e.account)
        elif (dev and ses.device and dev != ses.device) or (
            e.account and ses.account and self._id("account", e.account) != ses.account
        ):
            ses.moved = True
        if net and ses.net and net != ses.net:
            # Walking out of the door changes the network once. Two people in one session change it again and again.
            _add(ses.hops, now, 12)
        ses.net = net or ses.net

    def _read(
        self, e: Event, acc: Optional[_Account], ses: Optional[_Session], now: float
    ) -> Tuple[str, List[str], float]:
        if not acc:
            return "allow_now", [], 0.0
        staff, me = e.role == "staff", self._id("account", e.account)
        if e.owner and e.owner != e.account and not staff:
            return "block", ["not_their_record"], 8.0
        number = _record(e.resource)
        if len(number) < 3:
            return "allow_now", [], 0.0
        if now - acc.day >= DAY:
            acc.busiest = max(0.98 * acc.busiest, min(float(len(acc.reads)), 2 * acc.busiest + 20))
            acc.day, acc.reads = now, {}
        whose, new = self._id("record", number), False
        if e.ok is False:
            acc.denied = {k: t for k, t in acc.denied.items() if now - t <= HOUR}
            acc.denied[whose] = now
            wrong = len(acc.denied)
            if wrong >= (30 if staff else 10):
                return "block", ["guesses_record_numbers"], 8.0
            if wrong >= (15 if staff else 5):
                return "require_approval", ["guesses_record_numbers"], 4.0
            return "allow_now", [], 0.0
        if whose not in acc.records:
            new = self._has_history(acc, now) or len(acc.records) >= 4
            if len(acc.records) < 3000:
                acc.records[whose] = now
        if len(acc.reads) < 5000:
            acc.reads[whose] = now if new else acc.reads.get(whose, 0.0)
        many, strangers = len(acc.reads), sum(1 for t in acc.reads.values() if t)
        owner = self.owners.get(whose)
        if owner is None:
            self.owners[whose] = (me, now)
            if len(self.owners) > self.owners.limit:  # type: ignore[attr-defined]
                self.owners.popitem(last=False)  # type: ignore[attr-defined]
        others = sum(1 for k, t in acc.reads.items() if t and self.owners.get(k, (me, 0))[0] != me)
        # Every second step they pass doubles what they may open, so an honest person is asked a few times, not blocked.
        passed = 2.0 ** min(ses.passes, 8) if ses and now - ses.confirmed <= HOUR else 1.0
        limit = passed * max(120.0 if staff else 5.0, 2.0 * acc.busiest)
        if not staff and others >= 3 * passed:
            return "require_approval", ["opens_records_of_others"], 4.0
        if passed == 1.0 and (many if staff else strangers) > 3 * limit:
            return "block", ["opens_far_too_many_records"], 8.0
        if (many if staff else strangers) > limit:
            return "require_approval", ["opens_too_many_records"], 4.0
        return "allow_now", [], 0.0

    # ------------------------------------------------------------------ changes and payments

    def _change(
        self, e: Event, acc: Optional[_Account], ses: Optional[_Session], ip: Any, dev: Any, known: bool, now: float
    ) -> Tuple[str, List[str], float]:
        points: Dict[str, float] = {}
        acc = acc or _Account()
        old = self._has_history(acc, now)
        fresh_ok = bool(ses and ses.confirmed and now - ses.confirmed <= 30 * MINUTE)

        # Who is doing this?
        if not known and old and not fresh_ok:
            points["new_device"] = 2
        if ses and ses.moved and not fresh_ok:
            points["session_used_from_another_device"] = 3
        for s in (dev, ip if not known else None):
            if s and s.reported and now - s.reported <= 30 * DAY:
                points["source_was_reported"] = 3
        since = lambda mark: now - acc.marks.get(mark, -1e18)  # noqa: E731
        if since("guessed") <= DAY:
            points["right_after_many_wrong_passwords"] = 2
        if since("reported") <= 7 * DAY:
            points["account_was_reported"] = 2
        if e.action != "change_contact" and since("contact") <= REMEMBER:
            points["contact_changed_lately"] = 2
        if e.action != "change_password" and since("password") <= REMEMBER:
            points["password_changed_lately"] = 1
        if ses:
            if _recent(ses.hops, now, 10 * MINUTE) >= 3:
                points["session_in_two_places"] = 3
            if (
                now - max(acc.login, 0.0) < 3
                and e.action in ("payment", "add_payee", "change_limit")
                and e.role == "customer"
            ):
                points["faster_than_a_person"] = 1

        if e.action == "payment":
            stop = self._payment(e, acc, points, old, now)
            if stop:
                return "block", [stop], 10.0
        elif e.action == "add_payee":
            payee = self.payees.get(self._id("payee", e.to))
            if payee and payee.reported:
                return "block", ["payee_was_reported"], 10.0
            points["new_payee"] = 1
        elif e.action in ("change_contact", "change_password"):
            points["changes_how_to_get_in"] = 1
            if not known and self._storm(now):
                points["many_strange_logins_right_now"] = 3
        elif e.action == "change_limit":
            biggest = max((a for _, a in acc.amounts), default=0.0)
            if old and biggest and e.amount > 10 * biggest:
                points["much_higher_limit"] = 1

        score = sum(points.values())
        if fresh_ok and not points.keys() & {
            "session_in_two_places",
            "session_used_from_another_device",
            "collects_from_many_accounts",
        }:
            score = max(0.0, score - 2)  # they passed a second step minutes ago
        # A code sent to a phone number that was changed yesterday proves nothing.
        if score >= HOLD and ("contact_changed_lately" in points or "account_was_reported" in points):
            return "block", sorted(points), score
        if score >= ASK:
            return "require_approval", sorted(points), score
        self._accept(e, acc, now, risky=bool(points.keys() & _WHO))
        return "allow_now", [], score

    def _payment(self, e: Event, acc: _Account, points: Dict[str, float], old: bool, now: float) -> str:
        to = self._id("payee", e.to)
        payee = self.payees.of(to) if to else _Payee()
        if payee.reported:
            return "payee_was_reported"
        mine = acc.payees.get(to)
        trusted = (
            bool(mine)
            and (mine[3] > 0 or (mine[2] > 0 and now - mine[0] >= 2 * DAY))
            and e.amount <= max(3 * mine[2], 50.0)
        )
        if trusted:
            # An old friend. Only a clearly stolen session is worth a question.
            for small in ("new_device", "password_changed_lately", "faster_than_a_person"):
                if small in points:
                    points[small] = min(points[small], 1)
            return ""
        points["new_payee"] = 1
        others = [
            (t, r) for a, (t, r) in payee.payers.items() if a != self._id("account", e.account) and now - t <= 14 * DAY
        ]
        if sum(r for _, r in others) >= 2:
            points["collects_from_many_accounts"] = 3
        usual = max((a for t, a in acc.amounts if now - t >= HOUR), default=0.0)
        today = e.amount + sum(a for t, a, _ in acc.fresh if now - t <= DAY)
        if old and usual:
            if today > 8 * usual:
                points["far_more_than_usual"] = 2
            elif today > 3 * usual:
                points["more_than_usual"] = 1
        if old and e.role != "customer" and usual and e.amount >= 0.25 * usual:
            points["large_first_payment"] = 2
        if e.balance and today >= 0.7 * (e.balance + today - e.amount):
            points["empties_the_account"] = 1
        if len({p for t, _, p in acc.fresh if now - t <= DAY} | {to}) >= 4:
            points["many_new_payees"] = 1
        if now - acc.marks.get("limit", -1e18) <= REMEMBER:
            points["limit_raised_then_used"] = 3 if e.role == "staff" else 1
        return ""

    def _accept(self, e: Event, acc: _Account, now: float, risky: bool = False, confirmed: bool = False) -> None:
        """The step goes through, so it becomes part of what is normal here."""
        acc.since = acc.since or now
        to = self._id("payee", e.to)
        if e.action in ("payment", "add_payee") and to:
            mine = acc.payees.setdefault(to, [now, 0.0, 0.0, 0.0])
            if confirmed:
                mine[3] = now
            if e.action == "payment":
                if not mine[1] or now - mine[0] < 2 * DAY:
                    _add(acc.fresh, (now, e.amount, to), 60)
                mine[1], mine[2] = now, max(mine[2], e.amount)
                _add(acc.amounts, (now, e.amount), 60)
                payers = self.payees.of(to).payers
                if len(payers) < 500:
                    payers.setdefault(self._id("account", e.account), (now, risky))
            if len(acc.payees) > 500:
                acc.payees.pop(min(acc.payees, key=lambda p: max(acc.payees[p][:2])))
        mark = {"change_contact": "contact", "change_password": "password", "change_limit": "limit"}.get(e.action)
        if mark and not (confirmed and mark != "contact"):
            acc.marks[mark] = now

    # ------------------------------------------------------------------ people

    def confirm(self, check_id: str, now: Optional[float] = None) -> bool:
        """The second step worked, so carry it out. Never call this for the caller's own word."""
        now = time.time() if now is None else now
        with self._lock:
            found = self.checks.get(check_id)
            if not found or now - found[1] > HOUR or found[3] == "block":
                return False
            del self.checks[check_id]
            e = found[0]
            acc = self.accounts.of(self._id("account", e.account))
            if e.action == "login":
                acc.fails.clear()
            self._let_in(acc, e, now)
            if e.device:
                acc.devices[self._id("device", e.device)][2] = now
            acc.marks.pop("guessed", None)
            if e.session:
                ses = self.sessions.of(self._id("session", e.session))
                ses.confirmed, ses.moved, ses.passes = now, False, ses.passes + 1
                ses.device = self._id("device", e.device) or ses.device
            if e.action in _CHANGES:
                self._accept(e, acc, now, confirmed=True, risky=found[2])
            return True

    def report(self, check: Union[str, Event], label: str, now: Optional[float] = None) -> bool:
        """Your team says what it was. One `attack` protects every account from that payee, device and session.

        Takes a check id, or an Event for something older: Event("payment", account=..., to=...).
        `safe` takes an `attack` back, and makes the step normal for that account."""
        if label not in ("attack", "safe"):
            raise ValueError("label must be attack or safe")
        now = time.time() if now is None else now
        with self._lock:
            found = (check, now, False, "") if isinstance(check, Event) else self.checks.get(check)
            if not found:
                return False
            e = found[0]
            acc = self.accounts.of(self._id("account", e.account)) if e.account else _Account()
            to, dev = self._id("payee", e.to), self._id("device", e.device)
            if label == "safe":
                if to:
                    self.payees.of(to).reported = 0.0
                for s in [self.sources.of(self._id(k, v)) for k, v in (("device", e.device), ("ip", e.ip)) if v]:
                    s.reported = s.blocked_until = 0.0
                acc.marks.pop("reported", None)
                if e.session:
                    self.sessions.of(self._id("session", e.session)).blocked = False
                if e.account:
                    check_id = check if isinstance(check, str) else "chk_" + secrets.token_hex(12)
                    self.checks[check_id] = (e, now, False, "")
                    self.confirm(check_id, now)
                return True
            if to and e.action in ("payment", "add_payee"):
                self.payees.of(to).reported = now
                acc.payees.pop(to, None)
            known = self._known_device(acc, e.device, now)
            for s in ([self.sources.of(dev)] if dev and not known else []) + (
                [self.sources.of(self._id("ip", e.ip))] if e.ip and not known else []
            ):
                s.reported = now
            if not known:
                acc.devices.pop(dev, None)
            acc.marks["reported"] = now
            if e.session:
                self.sessions.of(self._id("session", e.session)).blocked = True
            return True

    # ------------------------------------------------------------------ keeping it

    def save(self, path: Optional[str] = None) -> None:
        """Accounts, devices and payees as fingerprints, with amounts and times. The key is kept in a file of its own.

        Saves are serialised: two of them at once (the periodic save in `laya-serve` and the
        one at shutdown, say) write the same ``.part`` files, so one replaced the other's
        half-written file away and the other raised ``FileNotFoundError`` -- and the save
        that was meant to keep what was learned was the one that was lost. Checks are not
        held up by this lock; they only wait for the small steps below.
        """
        path = path or self._path
        if not path:
            return
        with self._save_lock:
            self._save(path)

    def _save(self, path: str) -> None:

        # In small steps, so that a check never waits for the whole file. Each entry is whole in itself.
        def rows(box: Any, row: Any) -> str:
            out: List[str] = []
            with self._lock:
                names = list(box)
            for start in range(0, len(names), 200):
                with self._lock:
                    part = {k: row(box[k]) for k in names[start : start + 200] if k in box}
                    text = json.dumps({k: v for k, v in part.items() if v}, separators=(",", ":"))[1:-1]
                if text:
                    out.append(text)
            return "{" + ",".join(out) + "}"

        accounts = rows(
            self.accounts,
            lambda a: (
                a.since and [a.since, a.devices, a.payees, a.amounts, a.fresh, a.fails, a.marks, a.busiest, a.records]
            ),
        )
        payees = rows(self.payees, lambda p: [p.payers, p.reported])
        sources = rows(self.sources, lambda s: (s.blocked_until or s.reported) and [s.blocked_until, s.reported])
        text = '{"v":1,"accounts":%s,"payees":%s,"sources":%s,"usual":%s}' % (
            accounts,
            payees,
            sources,
            json.dumps([self.usual, self.usual_at]),
        )
        for name, body in ((path + ".key", self._key.hex()), (path, text)):
            fd = os.open(name + ".part", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w") as f:
                f.write(body)
            os.replace(name + ".part", name)

    def _load(self, path: str) -> None:
        with open(path + ".key") as f:
            self._key = bytes.fromhex(f.read().strip())
        with open(path) as f:
            data = json.load(f)
        for k, (since, devices, payees, amounts, fresh, fails, marks, busiest, records) in data["accounts"].items():
            a = self.accounts.of(k)
            a.since, a.devices, a.payees, a.marks, a.busiest, a.records = (
                since,
                devices,
                payees,
                marks,
                busiest,
                records,
            )
            a.amounts.extend(map(tuple, amounts)), a.fresh.extend(map(tuple, fresh)), a.fails.extend(fails)
        for k, (payers, reported) in data["payees"].items():
            p = self.payees.of(k)
            p.payers, p.reported = {a: tuple(v) for a, v in payers.items()}, reported
        for k, (blocked, reported) in data["sources"].items():
            s = self.sources.of(k)
            s.blocked_until, s.reported = blocked, reported
        self.usual, self.usual_at = data["usual"]


_TEXT = {
    "account": 256,
    "session": 256,
    "ip": 64,
    "device": 256,
    "resource": 2048,
    "owner": 256,
    "to": 256,
    "text": 20_000,
}


def event_from_json(data: Any) -> Event:
    """An `Event` from a decoded JSON object. Raises ValueError with a sentence a caller can act on.

    A field it does not know is refused, because a misspelt `payee` would otherwise be a payment to nobody."""
    if not isinstance(data, dict):
        raise ValueError("an event must be a JSON object")
    unknown = sorted(str(k) for k in data if k not in Event.__dataclass_fields__)
    if unknown:
        raise ValueError(f"unknown field {unknown[0][:40]!r}; use {', '.join(Event.__dataclass_fields__)}")
    if data.get("action") not in ACTIONS:
        raise ValueError(f"action must be one of {', '.join(ACTIONS)}")
    if data.get("role", "customer") not in ("customer", "business", "staff"):
        raise ValueError("role must be customer, business or staff")
    for name, most in _TEXT.items():
        value = data.get(name, "")
        if not isinstance(value, str) or len(value) > most:
            raise ValueError(f"{name} must be a text of at most {most} characters")
    if not isinstance(data.get("ok"), (bool, type(None))):
        raise ValueError("ok must be true, false or left out")
    for name in ("amount", "balance"):
        value = data.get(name)
        if value is None and (name == "balance" or name not in data):
            continue
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or (name == "amount" and value < 0)
        ):
            raise ValueError(f"{name} must be a number" + (", 0 or more" if name == "amount" else ""))
    return Event(**data)
