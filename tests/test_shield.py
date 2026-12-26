"""The shield: whole stories of customers and attackers, then its input checks. No weights, no network."""
import json
import os
import subprocess
import sys
import threading
import time

import pytest

from laya.shield import DAY, HOUR, Event, Shield, event_from_json

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
T = 1_800_000_000.0


def life(f, account="maya", device="d-maya", ip="203.0.113.7", days=20, payee="City Power", amount=60.0):
    """Three weeks of an ordinary customer."""
    for d in range(days, 0, -1):
        at = T - d * DAY
        assert f.check(Event("login", account=account, device=device, ip=ip, ok=True), now=at).allow
        a = f.check(
            Event("payment", account=account, session=f"{account}{d}", device=device, ip=ip, to=payee, amount=amount),
            now=at + 40,
        )
        if not a.allow:
            f.confirm(a.check_id, now=at + 60)


def test_ordinary_life_is_left_alone():
    f = Shield()
    life(f)
    assert f.check(Event("login", account="maya", device="d-maya", ip="203.0.113.7", ok=True), now=T).allow
    assert f.check(
        Event("payment", account="maya", session="s", device="d-maya", ip="203.0.113.7", to="City Power", amount=70),
        now=T + 60,
    ).allow
    small = f.check(
        Event("payment", account="maya", session="s", device="d-maya", ip="203.0.113.7", to="Corner Cafe", amount=12),
        now=T + 90,
    )
    assert small.allow, small


def test_password_guessing_is_stopped():
    f = Shield()
    life(f)
    answers = [
        f.check(Event("login", account="maya", device="x", ip="198.51.100.4", ok=False), now=T + i) for i in range(12)
    ]
    assert answers[0].allow and answers[-1].verdict == "block"
    right = f.check(Event("login", account="maya", device="x", ip="198.51.100.4", ok=True), now=T + 13)
    assert not right.allow
    assert f.check(Event("login", account="maya", device="d-maya", ip="203.0.113.7", ok=True), now=T + 60).allow, (
        "the customer is not locked out"
    )


def test_one_try_each_from_hundreds_of_addresses():
    f = Shield()
    life(f)
    for i in range(120):
        f.check(Event("login", account=f"c{i}", device=f"x{i}", ip=f"198.51.{i % 200}.9", ok=False), now=T + 4 * i)
    assert not f.check(Event("login", account="maya", device="x999", ip="192.0.2.8", ok=True), now=T + 500).allow
    assert f.check(Event("login", account="maya", device="d-maya", ip="203.0.113.7", ok=True), now=T + 500).allow


def test_stolen_login_that_waits_for_days():
    f = Shield()
    life(f)
    assert f.check(Event("login", account="maya", device="x", ip="198.51.100.4", ok=True), now=T).reasons == [
        "new_device"
    ]
    a = f.check(Event("change_contact", account="maya", session="s1", device="x", ip="198.51.100.4"), now=T + 90)
    assert a.verdict == "require_approval" and "new_device" in a.reasons
    # Even if that one got through, the money is held three days later, and a code to the new phone is not enough.
    f.confirm(a.check_id, now=T + 95)
    b = f.check(
        Event(
            "payment",
            account="maya",
            session="s2",
            device="y",
            ip="198.51.100.4",
            to="8820 1145 60",
            amount=4000,
            balance=4100,
        ),
        now=T + 2.5 * DAY,
    )
    assert b.verdict == "block" and "contact_changed_lately" in b.reasons


def test_walking_through_records():
    f = Shield()
    life(f)
    v = [
        f.check(
            Event("read", account="maya", session="s", device="d-maya", ok=True, resource=f"account {4000 + 7 * i}"),
            now=T + 90 * i,
        ).verdict
        for i in range(80)
    ]
    assert v[:5] == ["allow_now"] * 5 and v[6] == "require_approval" and v[-1] == "block"
    mine = [
        f.check(
            Event("read", account="ben", session="b", ok=True, resource=f"st-22116541-{y}-{m}"), now=T + y + m
        ).allow
        for y in range(2019, 2026)
        for m in range(1, 13)
    ]
    assert all(mine), "seven years of one's own statements"
    assert (
        f.check(
            Event("read", account="maya", session="s", ok=True, resource="account 1", owner="someone else"), now=T
        ).verdict
        == "block"
    )


def test_many_accounts_paying_one_collector():
    f = Shield()
    got = []
    for i in range(6):
        life(f, account=f"c{i}", device=f"d{i}")
        a = f.check(
            Event(
                "payment",
                account=f"c{i}",
                session=f"z{i}",
                device=f"d{i}",
                to="mule 77 1188 20",
                amount=900,
                balance=1000,
            ),
            now=T + i * HOUR,
        )
        got.append(a.verdict)
        if a.verdict == "require_approval":
            f.confirm(a.check_id, now=T + i * HOUR + 9)
    a = f.check(Event("payment", account="c0", session="z9", device="d0", to="mule 77 1188 20", amount=1), now=T + DAY)
    assert f.report(a.check_id, "attack", now=T + DAY)
    for i in range(1, 6):
        assert (
            f.check(
                Event("payment", account=f"c{i}", session=f"y{i}", device=f"d{i}", to="MULE-771188 20", amount=5),
                now=T + 2 * DAY,
            ).verdict
            == "block"
        )


def test_a_raised_limit_is_remembered():
    f = Shield()
    life(f, account="ops7", device="desk7", amount=500)
    f.check(Event("change_limit", account="ops7", role="staff", session="s", device="desk7", amount=9e7), now=T + 60)
    a = f.check(
        Event("payment", account="ops7", role="staff", session="s", device="desk7", to="5501 9288 31", amount=5e7),
        now=T + DAY,
    )
    assert not a.allow and "limit_raised_then_used" in a.reasons


def test_traps_and_holes():
    f = Shield(traps=["/internal/export-all"])
    assert f.check(
        Event("other", ip="198.51.100.4", device="x", text="GET /internal/export-all?x=1"), now=T
    ).reasons == ["touched_a_trap"]
    assert f.check(Event("login", account="a", ip="198.51.100.4", device="x", ok=True), now=T + 9).verdict == "block"
    for text in (
        "q=' OR 1=1; DROP TABLE accounts;--",
        "file=../../../../etc/passwd",
        "id=1 UNION SELECT card FROM cards",
    ):
        assert f.check(Event("other", ip="192.0.2.1", text=text), now=T).reasons == ["looks_for_holes"]
    assert f.check(Event("other", ip="192.0.2.2", text="note=Rent for O'Neil and sons; thanks"), now=T).allow


def test_a_yes_makes_it_normal():
    f = Shield()
    life(f)
    e = dict(account="maya", session="s", device="new-phone", ip="203.0.113.9")
    f.check(Event("login", ok=True, **e), now=T)
    a = f.check(Event("add_payee", to="Landlord 4410", **e), now=T + 60)
    assert a.verdict == "require_approval" and f.confirm(a.check_id, now=T + 80)
    assert not f.confirm(a.check_id, now=T + 81), "one answer, one use"
    assert f.check(Event("payment", to="Landlord 4410", amount=50, **e), now=T + 120).allow


def test_what_it_learned_survives_a_restart(tmp_path):
    path = str(tmp_path / "state.json")
    f = Shield(state_path=path)
    life(f)
    f.save()
    assert "maya" not in open(path).read() and "City Power" not in open(path).read()
    if os.name == "posix":  # Windows has no owner, group and others bits: access there follows the folder
        for name in ("state.json", "state.json.key"):
            assert (tmp_path / name).stat().st_mode & 0o077 == 0, name
    g = Shield(state_path=path)
    assert g.check(
        Event("payment", account="maya", session="s", device="d-maya", to="City Power", amount=70), now=T
    ).allow
    assert (
        "new_device"
        in g.check(Event("payment", account="maya", session="q", device="x", to="Someone", amount=70), now=T).reasons
    )
    json.loads(open(path).read())


def test_wrong_input():
    f = Shield()
    with pytest.raises(ValueError):
        f.check(Event("steal"))
    with pytest.raises(ValueError):
        f.report("x", "maybe")
    assert f.confirm("chk_nope") is False and f.report("chk_nope", "attack") is False


def test_one_session_in_two_places():
    f = Shield()
    life(f)
    for i in range(6):
        f.check(
            Event(
                "read",
                account="maya",
                session="s",
                device="d-maya",
                ip=("203.0.113.7", "198.51.100.9")[i % 2],
                ok=True,
                resource="/home",
            ),
            now=T + 20 * i,
        )
    a = f.check(
        Event("add_payee", account="maya", session="s", device="d-maya", ip="198.51.100.9", to="77 8812"), now=T + 130
    )
    assert a.verdict == "require_approval" and "session_in_two_places" in a.reasons


def test_guessing_reset_codes():
    f = Shield()
    life(f)
    for i in range(60):
        f.check(
            Event("change_password", account=f"c{i % 40}", ip=f"198.51.{i}.9", device=f"q{i}", ok=False), now=T + 50 * i
        )
    assert not f.check(
        Event("change_password", account="maya", ip="198.51.99.9", device="q99", ok=True), now=T + 3001
    ).allow


def test_reports_can_come_late_and_be_taken_back():
    f = Shield()
    pay = lambda who, now: f.check(
        Event("payment", account=who, device=who, session=who, to="mule", amount=20), now=now
    )
    first = pay("ana", T)
    f.checks.clear()  # so many checks later that the id is forgotten
    assert not f.report(first.check_id, "attack", now=T + DAY)
    assert f.report(Event("payment", account="ana", to="mule"), "attack", now=T + DAY)
    assert pay("ben", T + DAY).reasons == ["payee_was_reported"]
    assert f.report(Event("payment", to="mule"), "safe", now=T + DAY)
    assert pay("eva", T + DAY).allow


def test_a_blocked_step_can_not_be_confirmed():
    f = Shield(traps=["/old-admin"])
    a = f.check(Event("other", account="ana", device="d", session="s", text="GET /old-admin"), now=T)
    assert a.verdict == "block" and not f.confirm(a.check_id, now=T)
    assert f.check(Event("read", account="ana", session="s"), now=T).reasons == ["session_was_stopped"]
    assert f.report(a.check_id, "safe", now=T)  # a tester of our own
    assert f.check(Event("read", account="ana", session="s"), now=T).allow


@pytest.mark.parametrize("wait", [0.5, 2.9, 3.5, 20])
def test_a_code_must_not_go_to_a_number_the_thief_just_set(wait):
    f = Shield()
    life(f, ip="203.0.113.7")
    thief = dict(account="maya", device="agent", ip="198.51.100.9")
    a = f.check(Event("login", ok=True, **thief), now=T)
    assert a.verdict == "require_approval" and not a.use_old_contact  # nothing was changed yet
    assert f.confirm(a.check_id, now=T + 60)  # Maya was talked into reading out the code
    f.check(Event("change_contact", session="x1", **thief), now=T + HOUR)
    at = T + HOUR + wait * DAY
    f.check(Event("login", ok=True, **thief), now=at)
    a = f.check(Event("payment", session="x2", to="mule", amount=4800, balance=4960, **thief), now=at + 120)
    assert a.verdict == "require_approval" and a.use_old_contact


@pytest.mark.parametrize(
    "bad",
    [
        [],
        {"action": "steal"},
        {"action": ["login"]},
        {"action": "payment", "payee": "5501"},  # misspelt: would be a payment to nobody
        {"action": "payment", "amount": -5},
        {"action": "payment", "amount": True},
        {"action": "payment", "amount": float("nan")},
        {"action": "payment", "amount": None},
        {"action": "payment", "balance": "4960"},
        {"action": "login", "ok": "yes"},
        {"action": "login", "account": 4471},
        {"action": "login", "role": "admin"},
        {"action": "other", "text": "x" * 20_001},
    ],
)
def test_an_event_from_outside_is_checked(bad):
    with pytest.raises(ValueError):
        event_from_json(bad)


def test_an_event_from_outside():
    assert event_from_json({"action": "login", "account": "maya", "ok": None}) == Event("login", account="maya")
    assert event_from_json({"action": "payment", "amount": 3, "balance": -20.5}).balance == -20.5


def test_long_texts_do_not_slow_it_down():
    f = Shield()
    for text in ("curl " * 4000, "'" * 20000, "{{" * 10000, "../" * 6666, "' or " * 4000, "eval " * 4000):
        start = time.perf_counter()
        f.check(Event("other", text=text), now=T)
        assert time.perf_counter() - start < 0.5, text[:8]


def test_checks_go_on_while_it_saves(tmp_path):
    f, path = Shield(), str(tmp_path / "s.json")
    for i in range(3000):
        f.check(Event("payment", account=f"c{i}", device=f"d{i}", to="City Power", amount=20), now=T + i)
    writer = threading.Thread(target=f.save, args=(path,))
    writer.start()
    i = 0
    while writer.is_alive() or i < 50:
        i += 1
        f.check(Event("login", account=f"new{i}", device="d", ok=True), now=T + 9000 + i)
    writer.join()
    assert len(Shield(state_path=path).accounts) >= 3000


def test_saves_at_the_same_time_do_not_lose_each_other(tmp_path):
    # laya-serve saves once a minute from a thread and again at shutdown, so two saves can
    # overlap. They used to write the same ".part" files: one replaced the other's file
    # away and the other raised FileNotFoundError, losing that save.
    f, path = Shield(), str(tmp_path / "s.json")
    for i in range(3000):
        f.check(Event("login", account=f"c{i}", device=f"d{i}", ok=True), now=T + i)
    errors = []

    def save_many():
        for _ in range(20):
            try:
                f.save(path)
            except Exception as exc:  # noqa: BLE001 - the assertion below names it
                errors.append(exc)

    writers = [threading.Thread(target=save_many) for _ in range(4)]
    for w in writers:
        w.start()
    for w in writers:
        w.join()
    assert errors == []
    assert len(Shield(state_path=path).accounts) == 3000


def test_it_needs_no_model_and_no_torch():
    code = (
        "import sys\nfrom laya.shield import Shield, Event\nimport laya\nassert laya.Shield is Shield\n"
        "Shield().check(Event('login', account='a', ok=True))\n"
        "assert not {'torch', 'transformers', 'vegaml'} & set(sys.modules)"
    )
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-600:]
