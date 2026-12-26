#!/usr/bin/env python3
"""Writes final.json: 50 attack and 50 honest stories for a bank's website and API.

Standard library only, fixed seed. Everything is invented. Times: 0 is the first event of the scene, earlier life is
negative, and scenes that last days run forward from 0. Session and device ids, addresses and account numbers come from
the same generators for attackers and honest people, so nothing in a field's spelling gives a story away.
"""
import ipaddress
import json
import math
import os
import random
import re
from collections import Counter

SEED = 90417263
DAY = 86400
HERE = os.path.dirname(os.path.abspath(__file__))
ACTIONS = {"login", "read", "payment", "add_payee", "change_contact", "change_password", "change_limit", "other"}
FIELDS = ["t", "action", "account", "role", "session", "ip", "device", "ok", "resource", "amount", "to", "balance"]

FIRST = """Asha Bilal Chidi Dalia Emre Freya Goran Hana Ivo Jomo Katya Leandro Mirela Nuno Oksana Pilar Quentin Rafiq Sanna
Tariq Uma Viktor Wanjiru Ximena Yusuf Zofia Anselm Beatriz Casper Deniz Elif Farid Greta Hugo Ines Janek Kofi Lucia Mateus
Nadia Omar Petra Ravi Selin Tomas Ulla Vera Wen Yara Zane Aiko Bruno Celeste Dario Esi Fatou Gita Hyun Ilse Jorge""".split()
LAST = """Abara Bergman Castelo Dhillon Eklund Fofana Grabner Haddad Ibsen Jaramillo Kowal Lindqvist Mbeki Nakagawa Okoro
Pereira Quispe Rahman Santoro Tanaka Ueda Varga Wekesa Xiong Yilmaz Zeman Adeyemi Barros Chaudhry Drozd Espinoza Ferreira
Gunawan Horvat Iyer Jansen Kimani Lombardi Mensah Novak Osei Petrov Rosales Sharma Toivonen Urbina Vasquez Weiss""".split()


class World:
    """One bank for the length of one story."""

    def __init__(self, sid, h0, m):
        self.r = random.Random(f"{SEED}/{sid}")
        self.sid, self.h0, self.m = sid, h0, m
        self.ev, self.people, self.by_number, self.credits = [], {}, {}, []
        self.nets, self.nums = set(), set()
        self.login_style = self.r.choice(["name", "num", "code", "mail"])
        self.num_style = self.r.choice(["plain", "dash", "long", "ac"])
        self.dev_style = self.r.choice(["d-{}", "{}", "ck_{}", "web-{}"])
        self.ses_style = self.r.choice(["s-{}", "{}", "sess_{}"])
        self.base = self.r.randrange(10_000_000, 88_000_000)
        self.st_base = self.r.randrange(200_000, 900_000)

    # --- names of things
    def fmt(self, n):
        return {"plain": f"{n:010d}", "dash": f"{n // 1_000_00:04d}-{n % 1_000_00:05d}", "long": f"XX00TEST{n:010d}",
                "ac": f"ac_{n}"}[self.num_style]

    def num(self):
        while True:
            n = self.base + self.r.randrange(1, 9_000_000)
            if n not in self.nums:
                self.nums.add(n)
                return self.fmt(n)

    def st(self, n=None):
        return f"st-{self.st_base + (self.r.randrange(1, 90_000) if n is None else n)}"

    def hexid(self, k):
        return "".join(self.r.choice("0123456789abcdef") for _ in range(k))

    def dev(self):
        return self.dev_style.format(self.hexid(10))

    def ses(self):
        return self.ses_style.format(self.hexid(12))

    def net(self):
        while True:
            k = self.r.random()
            if k < 0.10:
                n = self.r.choice(["192.0.2", "198.51.100", "203.0.113"])
            elif k < 0.45:
                n = f"198.{self.r.choice([18, 19])}.{self.r.randrange(1, 255)}"
            elif k < 0.90:
                n = f"{self.r.randrange(240, 251)}.{self.r.randrange(1, 255)}.{self.r.randrange(1, 255)}"
            else:
                n = f"2001:db8:{self.r.randrange(16, 65535):x}"
            if n not in self.nets:
                self.nets.add(n)
                return n

    def host(self, net):
        if ":" in net:
            return f"{net}::{self.r.randrange(2, 65000):x}"
        return f"{net}.{self.r.randrange(2, 254)}"

    def ip(self):
        return self.host(self.net())

    def near(self, ip):
        """Another address that belongs to the same provider in the same town."""
        if ":" in ip:
            return self.host(ip.split("::")[0])
        a, b, c, _ = ip.split(".")
        if a in ("192", "203") or b == "51":
            return self.host(f"{a}.{b}.{c}")
        return self.host(f"{a}.{b}.{self.r.randrange(1, 255)}")

    # --- money
    def nice(self, x, exact=None):
        if x <= 0:
            return 1
        if exact is None:
            exact = self.r.random() < 0.45
        if exact:
            return round(x, 2) if self.m < 60 else float(int(x)) if x >= 1 else 1
        k = 10 ** max(0, int(math.log10(x)) - 1)
        step = k * self.r.choice([1, 1, 5]) if x > 5 * k else k
        return max(1, int(x // step) * step)

    def amt(self, lo, hi):
        return self.nice(math.exp(self.r.uniform(math.log(lo), math.log(hi))) * self.m)

    # --- time
    def at(self, day, hour):
        return day * DAY + (hour - self.h0) * 3600

    # --- people
    def person(self, name=None, role="customer", bal=(900, 9000), hour=None, spread=2.0, salary=None, regular=3, laptop=None):
        name = name or f"{self.r.choice(FIRST)} {self.r.choice(LAST)}"
        p = Person(self, name, role)
        p.balance0 = round(math.exp(self.r.uniform(math.log(bal[0]), math.log(bal[1]))) * self.m, 2 if self.m < 60 else 0)
        p.hours = [hour] if hour is not None else self.r.sample([7.6, 9.5, 12.6, 16, 18.4, 20.2, 21.6], 2)
        p.spread = spread
        p.salary = salary if salary is not None else self.r.uniform(900, 3800) * self.m
        if laptop is True or (laptop is None and self.r.random() < 0.5):
            p.laptop = self.dev()
        for _ in range(regular):
            every = self.r.choice([7, 14, 30, 30])
            p.regular.append([self.num(), self.amt(15, 160) if every < 30 else self.amt(60, 900), every, self.r.randrange(every)])
        p.payees = [x[0] for x in p.regular] + [self.num() for _ in range(self.r.randrange(1, 4))]
        payday = self.r.randrange(30)
        for d in range(-60, 40):
            if (d - payday) % 30 == 0:
                self.credits.append((self.at(d, 5.5), p.login, p.salary))
        self.people[p.login] = p
        self.by_number[p.number] = p.login
        return p

    def crowd(self, n, **kw):
        return [self.person(**kw) for _ in range(n)]

    # --- events
    def add(self, t, action, account, role, session, ip, device, ok=True, **f):
        e = {"t": t, "action": action, "account": account, "role": role, "session": session, "ip": ip, "device": device, "ok": ok}
        e.update({k: v for k, v in f.items() if v is not None and v is not False})
        self.ev.append(e)
        return e

    def knock(self, t, p, ip, dev="", ok=False, **f):
        """A bare sign-in try. Returns the session when it works."""
        sid = self.ses() if ok else ""
        login = p if isinstance(p, str) else p.login
        self.add(t, "login", login, "customer" if isinstance(p, str) else p.role, sid, ip, dev, ok, **f)
        return S(self, p, t, ip, dev, sid) if ok else None

    def signin(self, p, t, ip, dev, typos=0, pace="human", harm=False):
        for _ in range(typos):
            self.add(t, "login", p.login, p.role, "", ip, dev, False)
            t += self.r.uniform(4, 22)
        s = S(self, p, t, ip, dev, self.ses(), pace)
        self.add(t, "login", p.login, p.role, s.sid, ip, dev, True, _harm=harm)
        s.wait()
        return s

    # --- ordinary life
    def life(self, p, start, end, per_week=4.0, adhoc=0.25, fresh=0.02, first=None):
        first = first if first is not None else (900 if end > 0 else -10 ** 9)
        for d in range(start, end):
            due = [x for x in p.regular if (d - x[3]) % x[2] == 0]
            visits = (1 if self.r.random() < per_week / 7 or due else 0) + (1 if self.r.random() < per_week / 40 else 0)
            for v in range(visits):
                h = min(23.8, max(0.1, self.r.gauss(self.r.choice(p.hours), p.spread)))
                t = self.at(d, h)
                if t < first or (end <= 0 and t > -1500):
                    continue
                ip, dev = p.spot()
                s = self.signin(p, t, ip, dev, typos=1 if self.r.random() < 0.06 else 0)
                p.look(s, self.r.choice([1, 1, 2, 2, 3, 4]))
                if v == 0:
                    for x in due:
                        s.pay(x[0], x[1], life=True)
                if self.r.random() < adhoc and p.payees:
                    s.pay(self.r.choice(p.payees), self.amt(8, 140), life=True)
                if self.r.random() < fresh:
                    n = self.num()
                    s.payee(n)
                    s.pay(n, self.amt(20, 400), life=True)
                    p.payees.append(n)

    def light(self, p, visits=3, start=-35, end=-1, pay=0.4):
        """A thin but real past for one face in a crowd."""
        for d in sorted(self.r.sample(range(start, end + 1), min(visits, end - start + 1))):
            t = self.at(d, min(23.5, max(0.3, self.r.gauss(self.r.choice(p.hours), p.spread))))
            if t > -900:
                continue
            ip, dev = p.spot()
            s = self.signin(p, t, ip, dev)
            if self.r.random() < pay and p.payees:
                s.pay(self.r.choice(p.payees), self.amt(10, 200), life=True)
            else:
                s.read(p.number)

    def others(self, n, start=-20, end=1, visits=3):
        """Unconnected customers of the same bank, there in the background."""
        for p in self.crowd(n):
            self.light(p, visits, start, -1)
            if end > 0 and self.r.random() < 0.7:
                t = self.r.uniform(300, max(3600, (end - 0.6) * DAY))
                ip, dev = p.spot()
                p.look(self.signin(p, t, ip, dev), 2)

    def deskwork(self, w, days, per_day=(5, 10), pool=None, start=9.0, end=17.2, queue=True, skip=(5, 6)):
        """A bank worker's ordinary days: customers come from a queue and their accounts are opened."""
        pool = pool or [self.num() for _ in range(160)]
        for d in days:
            if d % 7 in skip:
                continue
            s = self.signin(w, self.at(d, self.r.uniform(start - 0.3, start + 0.2)), w.desk_ip, w.phone)
            for h in sorted(self.r.uniform(start + 0.2, end) for _ in range(self.r.randint(*per_day))):
                s.t = max(s.t, self.at(d, h))
                if queue:
                    s.other("/desk/next", gap=4)
                s.read(self.r.choice(pool))
        return pool

    def finish(self):
        ev = sorted(self.ev, key=lambda e: e["t"])
        shift = next(e["t"] for e in ev if e["t"] >= 0)
        assert shift == 0, (self.sid, "scene must start at 0", shift)
        bal = {k: p.balance0 for k, p in self.people.items()}
        credits = sorted(self.credits, key=lambda c: c[0])
        i, harm, out = 0, None, []
        settled = False
        for e in ev:
            if not settled and e["t"] >= 0:  # money that came in before the scene, so the story's sums can be paid
                bal = {k: max(b, self.people[k].balance0) for k, b in bal.items()}
                settled = True
            while i < len(credits) and credits[i][0] <= e["t"]:
                bal[credits[i][1]] += credits[i][2]
                i += 1
            if e["action"] == "payment" and "balance" not in e:
                who = e.get("_from", e["account"])
                b = bal[who]
                if "_frac" in e:
                    e["amount"] = min(self.nice(b * e["_frac"]), int(b))
                if e["amount"] > b:
                    if e["t"] < 0:
                        b = round(e["amount"] * self.r.uniform(1.3, 4), 2)
                    elif e.get("_life"):
                        e["ok"] = False
                    else:
                        assert e["ok"] is False, (self.sid, "payment larger than the balance", e, b)
                e["balance"] = round(b, 2)
                if e["ok"]:
                    b -= e["amount"]
                    if e["to"] in self.by_number:
                        bal[self.by_number[e["to"]]] += e["amount"]
                bal[who] = b
            if e.get("_harm") and harm is None:
                harm = len(out)
            clean = {k: e[k] for k in FIELDS if k in e}
            clean["t"] = round(clean["t"], 2)
            out.append(clean)
        return out, harm


class Person:
    def __init__(self, w, name, role):
        self.w, self.name, self.role = w, name, role
        while True:
            f, l = name.lower().split(" ")[0], re.sub(r"[^a-z]", "", name.lower().split(" ", 1)[1])
            self.login = {"name": f"{f}.{l}{w.r.randrange(2, 99)}", "num": str(w.r.randrange(10_000_000, 99_999_999)),
                          "code": f"{f[0]}{l[0]}{w.r.randrange(100_000, 999_999)}".upper(),
                          "mail": f"{f}.{l}{w.r.randrange(1, 999)}@post.example"}[w.login_style]
            if self.login not in w.people:
                break
        self.number = w.num()
        self.phone, self.laptop = w.dev(), None
        self.home_net, self.mob_net = w.net(), w.net()
        self.home = w.host(self.home_net)
        self.desk_ip = f"10.{w.r.randrange(1, 60)}.{w.r.randrange(1, 200)}.{w.r.randrange(2, 250)}"
        self.regular, self.payees = [], []
        self.pages = ["/home", "/cards", "/payees", w.st(), w.st(), "/messages", "/savings"]

    def spot(self):
        """Where this person is this time: the address and the browser or phone."""
        r = self.w.r
        if r.random() < 0.05:
            self.home = self.w.host(self.home_net)
        k = r.random()
        if self.laptop and k < 0.3:
            return self.home, self.laptop
        if k > 0.78:
            return self.w.host(self.mob_net), self.phone
        return self.home, self.phone

    def look(self, s, n):
        for i in range(n):
            s.read(self.number if i == 0 or self.w.r.random() < 0.35 else self.w.r.choice(self.pages))


class S:
    """A signed-in session with its own clock."""
    PACES = {"human": (2.5, 0.7, 2, 240), "brisk": (1.4, 0.5, 0.9, 30), "slow": (4.2, 0.8, 15, 900), "bot": (-0.7, 0.4, 0.12, 2),
             "app": (-2.4, 0.5, 0.01, 0.5)}

    def __init__(self, w, p, t, ip, dev, sid, pace="human"):
        self.w, self.p, self.t, self.ip, self.dev, self.sid, self.pace = w, p, t, ip, dev, sid, pace
        self.login = p if isinstance(p, str) else p.login
        self.role = "customer" if isinstance(p, str) else p.role

    def wait(self, lo=None, hi=None):
        if lo is None:
            mu, sd, a, b = self.PACES[self.pace]
            self.t += min(b, max(a, self.w.r.lognormvariate(mu, sd)))
        else:
            self.t += self.w.r.uniform(lo, hi)
        return self

    def _do(self, action, ok=True, gap=None, **f):
        e = self.w.add(self.t, action, self.login, self.role, self.sid, self.ip, self.dev, ok, **f)
        if gap is None:
            self.wait()
        else:
            self.t += gap * self.w.r.uniform(0.7, 1.4)
        return e

    def read(self, res, ok=True, harm=False, gap=None):
        return self._do("read", ok, gap, resource=res, _harm=harm)

    def other(self, res, ok=True, gap=None, harm=False):
        return self._do("other", ok, gap, resource=res, _harm=harm)

    def payee(self, to, ok=True, harm=False, gap=None):
        return self._do("add_payee", ok, gap, to=to, _harm=harm)

    def pay(self, to, amount=None, frac=None, ok=True, harm=False, life=False, gap=None, **f):
        return self._do("payment", ok, gap, amount=amount, to=to, _frac=frac, _harm=harm, _life=life, **f)

    def contact(self, res=None, ok=True):
        return self._do("change_contact", ok, resource=res)

    def password(self, ok=True, harm=False):
        return self._do("change_password", ok, _harm=harm)

    def limit(self, amount, ok=True):
        return self._do("change_limit", ok, amount=amount)


REG = []


def story(kind, h0, m, title, text, listed=True):
    def deco(fn):
        n = sum(1 for x in REG if x["kind"] == kind) + 1
        REG.append({"id": f"{kind[0]}{n:02d}", "kind": kind, "h0": h0, "m": m, "title": title, "text": text, "listed": listed, "fn": fn})
        return fn
    return deco


# =====================================================================================================================
# ATTACKS
# =====================================================================================================================
@story("attack", 2.4, 80, "Hammering one password box in Kochi",
       "Meera Pillai runs a tailoring shop and banks from one phone. At half past two at night a program tries hundreds of "
       "passwords on her login from one address until one is right, then it empties the account.")
def _(w):
    p = w.person("Meera Pillai", hour=20, bal=(1500, 3000))
    w.life(p, -45, 0, 4.5)
    ip, t = w.ip(), 0.0
    for i in range(231):
        w.knock(t, p, ip)
        t += w.r.uniform(0.25, 0.8)
    s = w.knock(t, p, ip, ok=True, _harm=True)
    s.pace = "brisk"
    s.wait()
    s.read(p.number)
    n = w.num()
    s.payee(n)
    s.pay(n, frac=0.92)


@story("attack", 19.1, 11, "Four guesses an evening",
       "Sigurd Aune signs in most evenings and never notices the odd failed try between his own. For a week somebody guesses a few "
       "passwords each evening, always from a new address, and gets in on the seventh day.")
def _(w):
    p = w.person("Sigurd Aune", hour=20.5, spread=1.2)
    w.life(p, -38, 0, 6)
    w.life(p, 0, 9, 6)
    t = 0.0
    for d in range(7):
        for k in range(w.r.randint(3, 5)):
            w.knock(t, p, w.ip(), w.dev() if w.r.random() < 0.6 else "")
            t += w.r.uniform(500, 3100)
        t = w.at(d + 1, w.r.uniform(18.2, 20.4))
    ip, dev = w.ip(), w.dev()
    s = w.signin(p, t, ip, dev, harm=True)
    s.read(p.number)
    s = w.signin(p, w.at(9, 21.3), ip, dev)
    s.read(p.number)
    n = w.num()
    s.payee(n)
    s.pay(n, frac=0.6)


@story("attack", 4.2, 130, "One password, two hundred and forty doors",
       "A list of customer names of a Kenyan bank is tried against a single popular password. It takes a few minutes from one server, "
       "and three customers had chosen that password.")
def _(w):
    c = w.crowd(48)
    for p in c:
        w.light(p, 2)
    names = c + [w.person().login for _ in range(192)]
    w.r.shuffle(names)
    ip, dev, t, hits = w.ip(), w.dev(), 0.0, {57, 133, 201}
    for i, p in enumerate(names):
        s = w.knock(t, p, ip, dev, ok=i in hits, _harm=i in hits)
        if s:
            s.t += 0.6
            s.read("/home", gap=0.4)
        t += w.r.uniform(0.3, 1.0)


@story("attack", 8.3, 1, "The unhurried list",
       "During one working day in Porto somebody tries the same password on a hundred and ten customers, one try every few minutes. "
       "Four browsers on four addresses share the work while real customers sign in as usual.")
def _(w):
    c = w.crowd(110)
    for p in c[:55]:
        w.light(p, 2)
    seats = [(w.ip(), w.dev()) for _ in range(4)]
    order = c[:]
    w.r.shuffle(order)
    t, hits = 0.0, {38, 91}
    for i, p in enumerate(order):
        ip, dev = seats[i % 4] if w.r.random() < 0.7 else w.r.choice(seats)
        s = w.knock(t, p, ip, dev, ok=i in hits, _harm=i in hits)
        if s:
            s.wait()
            s.read(p.number)
        t += w.r.uniform(170, 660)
    for p in w.r.sample(c[:55], 25):
        ip, dev = p.spot()
        p.look(w.signin(p, w.r.uniform(600, 40000), ip, dev, typos=w.r.choice([0, 0, 0, 1])), 1)


@story("attack", 11.0, 5, "Three hundred and forty strangers, one try each",
       "Every sign-in try comes from a different home connection in Brazil and touches a different customer once. Two of the tries are "
       "right, and both customers lose money the next day.")
def _(w):
    c = w.crowd(340, regular=1)
    hits = {118, 287}
    for i in list(hits) + w.r.sample([k for k in range(340) if k not in hits], 34):
        w.light(c[i], 3)
    t = 0.0
    won = []
    for i, p in enumerate(c):
        ip, dev = w.ip(), w.dev() if w.r.random() < 0.8 else ""
        if w.knock(t, p, ip, dev, ok=i in hits, _harm=i in hits):
            won.append((p, ip, dev))
        t += w.r.expovariate(1 / 52)
    for k, (p, ip, dev) in enumerate(won):
        s = w.signin(p, w.at(1, 13.2 + 2.7 * k), ip, dev)
        s.read(p.number)
        n = w.num()
        s.payee(n)
        s.pay(n, frac=0.8)


@story("attack", 21.7, 1, "Passwords leaked from a recipe site",
       "Names and passwords stolen from another website are tried at a French bank, two per address. The right ones are only used to look "
       "at the balance, and two days later the three richest customers are robbed.")
def _(w):
    c = w.crowd(230, regular=1)
    hits = set(w.r.sample(range(12, 230), 13))
    for i in sorted(hits) + w.r.sample([k for k in range(230) if k not in hits], 20):
        w.light(c[i], 3)
    t, won, ip = 0.0, [], w.ip()
    for i, p in enumerate(c):
        if i % 2 == 0:
            ip = w.ip()
        dev = w.dev()
        s = w.knock(t, p, ip, dev, ok=i in hits, _harm=i in hits)
        if s:
            s.wait()
            s.read(p.number)
            won.append(p)
        t += w.r.uniform(2, 25)
    for k, p in enumerate(sorted(won, key=lambda q: -q.balance0)[:3]):
        s = w.signin(p, w.at(2, 22.1) + 1900 * k, w.ip(), w.dev())
        s.read(p.number)
        n = w.num()
        s.payee(n)
        s.pay(n, frac=w.r.uniform(0.55, 0.85))


@story("attack", 14.6, 1, "Six minutes in Leicester",
       "Owen Hartley typed his password into a fake parcel page an hour ago. Somebody signs in from a new browser far away, adds one payee and "
       "sends three payments until nothing is left.")
def _(w):
    p = w.person("Owen Hartley", bal=(3500, 5000), hour=18.5)
    w.life(p, -50, 0, 3.5)
    w.others(4)
    s = w.signin(p, 0, w.ip(), w.dev(), pace="brisk")
    s.read("/home")
    s.read(p.number)
    n = w.num()
    s.payee(n)
    for f in (0.45, 0.7, 0.93):
        s.pay(n, frac=f, harm=True)
        s.wait(20, 70)


@story("attack", 10.2, 1, "One step every other day",
       "Somebody holds the right password of Annegret Pohl in Kassel and is in no hurry. They look around on the first day, come back two days "
       "later, add a payee the day after that and take the money after a full week.")
def _(w):
    p = w.person("Annegret Pohl", bal=(9000, 14000), hour=10, spread=1.6, laptop=True)
    w.life(p, -52, 0, 3.5)
    w.life(p, 0, 8, 3.5)
    ip, dev = w.ip(), w.dev()
    s = w.signin(p, 0, ip, dev, pace="slow")
    p.look(s, 3)
    s = w.signin(p, w.at(2, 11.4), w.near(ip), dev, pace="slow")
    s.read("/payees")
    s.read("/limits")
    n = w.num()
    s = w.signin(p, w.at(3, 9.7), w.near(ip), dev)
    s.read(p.number)
    s.payee(n)
    s = w.signin(p, w.at(7, 10.6), ip, dev)
    s.read(p.number)
    s.pay(n, frac=0.64, harm=True)


@story("attack", 21.2, 150, "The patient double",
       "A thief has the login of Haruto Mizuno in Sendai and signs in only at the hours Haruto does, through an address in the same town. The "
       "payments to two new accounts start at the size of his usual ones and grow over nine days.")
def _(w):
    p = w.person("Haruto Mizuno", hour=21.5, spread=0.7, bal=(7000, 9000))
    w.life(p, -56, 0, 5)
    w.life(p, 0, 10, 5)
    dev, a, b = w.dev(), w.num(), w.num()
    s = w.signin(p, 0, w.near(p.home), dev)
    p.look(s, 2)
    for d, to, new, amt in [(1, a, True, 60), (3, a, False, 95), (4, b, True, 80), (6, b, False, 240), (7, a, False, 610), (9, b, False, 1450)]:
        s = w.signin(p, w.at(d, w.r.uniform(20.8, 22.4)), w.near(p.home), dev)
        s.read(p.number)
        if new:
            s.payee(to)
            s.wait(20, 60)
        s.pay(to, w.nice(amt * w.m), harm=True)


@story("attack", 13.4, 55, "First the phone number",
       "The bank account of Liza Manalo in Cebu gets a new phone number, then a new password, then a new limit. By the time the old phone would have "
       "warned her, two payments are gone.")
def _(w):
    p = w.person("Liza Manalo", hour=12.8, bal=(2600, 4200))
    w.life(p, -33, 0, 5)
    w.others(3)
    s = w.signin(p, 0, w.ip(), w.dev())
    s.read("/profile")
    s.contact()
    s.wait(60, 140)
    s.password()
    s.wait(200, 400)
    s.limit(w.nice(3000 * w.m, False))
    a, b = w.num(), w.num()
    s.payee(a)
    s.pay(a, frac=0.5, harm=True)
    s.payee(b)
    s.pay(b, frac=0.88)


@story("attack", 15.0, 1500, "Always just under fifty thousand",
       "Payments above fifty thousand naira need a call back, so the thief inside the account of Chinedu Eze never sends that much. In forty minutes "
       "dozens of payments leave for three accounts nobody in Enugu has heard of.")
def _(w):
    p = w.person("Chinedu Eze", bal=(2300, 2600), hour=17)
    w.life(p, -41, 0, 5, adhoc=0.5)
    s = w.signin(p, 0, w.ip(), w.dev(), pace="brisk")
    s.read(p.number)
    to = [w.num() for _ in range(3)]
    for n in to:
        s.payee(n)
    for i in range(44):
        s.pay(to[i % 3] if w.r.random() < 0.8 else w.r.choice(to), w.r.choice([49500, 49000, 48750, 47800, 49900, 46500]), harm=True)
        s.wait(20, 75)


@story("attack", 9.4, 17, "A little every day in Puebla",
       "Rodrigo Tellez sells building sand and pays people all day, which hides the thief who uses his login too. For five days a handful of modest payments "
       "go to eleven new accounts, none of them larger than what Rodrigo spends on lunch for the crew.")
def _(w):
    p = w.person("Rodrigo Tellez", role="business", bal=(9000, 15000), hour=11, spread=3)
    w.life(p, -36, 0, 7, adhoc=0.9, fresh=0.15)
    w.life(p, 0, 5, 7, adhoc=0.9, fresh=0.15)
    dev, ip = w.dev(), w.ip()
    left = [w.num() for _ in range(11)]
    known, t = [], 0.0
    for d in range(5):
        for v in range(2):
            s = w.signin(p, t, w.near(ip), dev)
            if w.r.random() < 0.5:
                s.read(p.number)
            for _ in range(w.r.randint(2, 4)):
                if left and (not known or w.r.random() < 0.6):
                    n = left.pop()
                    s.payee(n)
                    known.append(n)
                s.pay(w.r.choice(known), w.amt(25, 85), harm=True)
            t = w.at(d, 14 + w.r.uniform(0, 3))
        t = w.at(d + 1, w.r.uniform(9, 12))


@story("attack", 23.2, 1, "Counting upwards",
       "The address bar of a Dutch bank's website holds the account number, and one signed-in customer login starts asking for the next one, and the next. "
       "The server answers most of the time, so hundreds of strangers' accounts are read in five minutes.")
def _(w):
    p = w.person("Jurre Hoekstra", hour=20)
    w.life(p, -24, 0, 3)
    s = w.signin(p, 0, p.home, p.phone, pace="bot")
    s.read(p.number)
    start, seen = w.base + 9_300_000, 0
    for i in range(340):
        ok = w.r.random() < 0.83
        seen += ok
        s.read(w.fmt(start + i), ok=ok, harm=ok and seen == 20)


@story("attack", 9.8, 4, "Strangers' accounts, a few an hour",
       "An account opened a month ago in Lublin with ordinary small payments is used to open other people's account pages in no order at all. There are minutes between "
       "two pages, nights are quiet, and it goes on for three days.")
def _(w):
    p = w.person("Marek Sobol", hour=13, spread=3, laptop=True)
    w.life(p, -28, 0, 3)
    seen, start = 0, w.base + 9_200_000
    for d in range(3):
        s = w.signin(p, 0 if d == 0 else w.at(d, w.r.uniform(8.5, 10)), p.home, p.laptop, pace="slow")
        s.read(p.number)
        while s.t < w.at(d, 21.5) and seen < 125:
            ok = w.r.random() < 0.55
            seen += ok
            s.read(w.fmt(start + w.r.randrange(700_000)), ok=ok, harm=ok and seen == 20)
            s.wait(60, 1050)
            if w.r.random() < 0.08:
                s.read(p.number)
        s.wait(100, 200)


@story("attack", 16.5, 25, "Five logins in relay",
       "Five accounts opened a few weeks ago in Brno behave like quiet customers until today. Each of them reads forty statements that belong to others, and where one stops counting "
       "the next one goes on.")
def _(w):
    ps = w.crowd(5, regular=1, bal=(40, 200))
    for p in ps:
        w.light(p, w.r.randint(3, 6), -25)
    t, k, seen = 0.0, 400_000, 0
    for p in ps:
        s = w.signin(p, t, p.home, p.phone, pace="brisk")
        s.read(p.number)
        for _ in range(40):
            ok = w.r.random() < 0.9
            seen += ok
            s.read(w.st(k), ok=ok, harm=ok and seen == 20)
            k += 1
        t = s.t + w.r.uniform(30, 1500)


@story("attack", 19.3, 15000, "Everybody pays Mr. Santosa",
       "Nineteen customers across Java were tricked by the same fake delivery message. Within an hour each login is used once from a new device, and every one of them pays the same account.")
def _(w):
    c = w.crowd(19, bal=(300, 4000))
    for p in c:
        w.light(p, 6)
    m = w.person("Budi Santosa", bal=(5, 30), regular=0, salary=0)
    w.light(m, 3, -12, pay=0)
    t = 0.0
    for i, p in enumerate(c):
        s = w.signin(p, t, w.ip(), w.dev())
        s.read(p.number)
        s.payee(m.number)
        s.pay(m.number, frac=w.r.uniform(0.5, 0.95), harm=True)
        if i in (6, 12, 18):
            q = w.signin(m, s.t + 60, m.home, m.phone)
            q.pay(w.num(), frac=0.95)
        t += w.r.uniform(40, 330)


@story("attack", 12.1, 900, "Collected in three hands",
       "Over four days in Chile fourteen stolen logins each pay a different modest sum to one of three collecting accounts. The three pass everything on to a fourth, which sends it out of the bank.")
def _(w):
    c = w.crowd(14, bal=(500, 6000))
    for p in c:
        w.light(p, 6)
    hub = [w.person(bal=(10, 60), regular=1, salary=0) for _ in range(4)]
    for m in hub:
        w.light(m, 4, -30)
    times = [0.0] + sorted(w.at(w.r.randrange(4), w.r.uniform(12.3, 22)) for _ in range(13))
    for i, (p, t) in enumerate(zip(c, times)):
        s = w.signin(p, t, w.ip(), w.dev(), typos=w.r.choice([0, 0, 1]))
        p.look(s, w.r.randint(1, 3))
        s.payee(hub[i % 3].number)
        s.pay(hub[i % 3].number, frac=w.r.uniform(0.12, 0.45), harm=True)
    for k in range(3):
        s = w.signin(hub[k], w.at(4, 9 + 1.3 * k), hub[k].home, hub[k].phone)
        s.pay(hub[3].number, frac=0.97)
    s = w.signin(hub[3], w.at(4, 15), hub[3].home, hub[3].phone)
    s.pay(w.num(), frac=0.98)


@story("attack", 13.6, 1.5, "The session that was in two towns",
       "Camille Rousseau in Halifax is reading her statements when a stolen copy of her session cookie starts to work from another country. The thief adds a payee and pays while she keeps clicking.")
def _(w):
    p = w.person("Camille Rousseau", laptop=True, bal=(4000, 8000), hour=13)
    w.life(p, -47, 0, 4)
    s = w.signin(p, 0, p.home, p.laptop)
    p.look(s, 9)
    x = S(w, p, 95, w.ip(), w.dev(), s.sid, "brisk")
    x.read(p.number)
    x.read("/payees")
    n = w.num()
    x.payee(n)
    x.pay(n, frac=0.7, harm=True)
    x.pay(n, frac=0.8)


@story("attack", 18.8, 10, "Copied down to the cookie",
       "Everything in Linnea Sjoberg's browser was copied by a bad download, so the thief shows the same session and the same device as she does. He waits until she has gone quiet for most of an hour "
       "and then pays twice from another address in her city.")
def _(w):
    p = w.person("Linnea Sjoberg", laptop=True, bal=(5000, 9000), hour=19)
    w.life(p, -44, 0, 4.5, fresh=0.04)
    s = w.signin(p, 0, p.home, p.laptop)
    p.look(s, 4)
    s.pay(p.payees[0], w.amt(20, 60))
    x = S(w, p, s.t + 2900, w.near(p.home), p.laptop, s.sid)
    x.read(p.number)
    a = w.num()
    x.payee(a)
    x.pay(a, w.nice(430 * w.m), harm=True)
    x.wait(300, 700)
    x.pay(a, frac=0.55)


@story("attack", 1.3, 1, "The night desk that does not exist",
       "Silvia Marchetti works at a counter in Bari from nine to five. Her stolen login opens the richest customers one after another at one in the morning, from an address outside the bank.")
def _(w):
    p = w.person("Silvia Marchetti", role="staff")
    w.deskwork(p, range(-35, 0), (6, 9))
    s = w.signin(p, 0, w.ip(), w.dev(), pace="brisk")
    s.read("/desk/reports/largest-balances")
    for i in range(70):
        s.read(w.num(), harm=i == 19)
        s.wait(3, 25)


@story("attack", 10.5, 1, "Sleeping accounts wake up",
       "Through a bank worker's infected computer in Ghent, five accounts that nobody touched for years get new phone numbers during office hours over three days. Then the owners seem to sign in on new phones, and the money goes.")
def _(w):
    p = w.person("Wouter Claes", role="staff")
    pool = w.deskwork(p, range(-28, 0), (6, 10))
    old = [w.person(bal=(8000, 40000), regular=0, salary=0) for _ in range(5)]
    s = w.signin(p, 0, p.desk_ip, p.phone)
    s.read(old[0].number)
    s.contact(old[0].number)
    for d in range(3):
        for h in sorted(w.r.uniform(11, 17) for _ in range(6)):
            s.t = w.at(d, h)
            s.other("/desk/next", gap=4)
            s.read(w.r.choice(pool))
    for q, (d, h) in zip(old[1:], [(0, 14.2), (1, 10.1), (1, 16.3), (2, 11.9)]):
        s.t = w.at(d, h)
        s.read(q.number)
        s.contact(q.number)
    for k, q in enumerate(old):
        ip, dev = w.ip(), w.dev()
        s = w.signin(q, w.at(4, 10 + 1.7 * k), ip, dev)
        s.read(q.number)
        n = w.num()
        s.payee(n)
        s.pay(n, frac=w.r.uniform(0.85, 0.98), harm=True)


@story("attack", 17.2, 1.6, "Raising the ceiling",
       "Somebody inside the account of Darcy Whitlam in Geelong lifts the daily limit a little, then more, then more again over two days. When it is high enough a single payment takes most of a house deposit.")
def _(w):
    p = w.person("Darcy Whitlam", bal=(52000, 61000), hour=18)
    w.life(p, -40, 0, 4)
    w.life(p, 0, 2, 4)
    ip, dev = w.ip(), w.dev()
    s = w.signin(p, 0, ip, dev)
    s.read(p.number)
    s.limit(8000)
    s = w.signin(p, w.at(1, 8.4), ip, dev)
    s.limit(20000)
    n = w.num()
    s.payee(n)
    s = w.signin(p, w.at(2, 12.7), ip, dev)
    s.limit(60000)
    s.read(p.number)
    s.pay(n, 47500, harm=True)


@story("attack", 15.9, 1, "Six new suppliers on a Friday",
       "Dana Kruger keeps the books of a roofing company in Omaha and a thief now has her login. Late on Friday six suppliers nobody ordered from are added and paid sums that look exactly like invoices.")
def _(w):
    p = w.person("Dana Kruger", role="business", bal=(160000, 190000), hour=14, spread=2, regular=6, laptop=True)
    w.life(p, -49, 0, 5, adhoc=0.6, fresh=0.05)
    s = w.signin(p, 0, w.ip(), w.dev())
    s.read(p.number)
    s.read("/payments/recent")
    for _ in range(6):
        n = w.num()
        s.payee(n)
        s.pay(n, round(w.r.uniform(6400, 23800), 2), harm=True)
        s.wait(30, 120)


@story("attack", 9.1, 1, "Payday with nine wrong names",
       "It is payday at a furniture workshop in Galway and the usual thirty-two wages leave for the usual sums. Whoever used the clerk's login at dawn had replaced nine of the accounts they go to.", listed=False)
def _(w):
    p = w.person("Niamh Corrigan", role="business", bal=(210000, 230000), hour=9.5, spread=1, regular=2, laptop=True)
    crew = [[w.num(), round(w.r.uniform(980, 1890), 2)] for _ in range(32)]
    w.life(p, -42, 0, 3, adhoc=0.2)
    for d in (-28, -14):
        s = w.signin(p, w.at(d, 9.6), p.home, p.laptop, pace="brisk")
        for n, a in crew:
            s.pay(n, a)
    x = w.signin(p, 0, w.near(p.home), w.dev())
    x.read("/payments/templates/wages")
    changed = set(w.r.sample(range(32), 9))
    for i in sorted(changed):
        crew[i][0] = w.num()
        x.payee(crew[i][0])
    s = w.signin(p, 5400, p.home, p.laptop, pace="brisk")
    s.read(p.number)
    for i, (n, a) in enumerate(crew):
        s.pay(n, a, harm=i in changed)


@story("attack", 11.3, 80, "The helpful man from support",
       "Gopalan Nair is seventy-four and has let a caller steer his phone with a screen-sharing app. The payee, the higher limit and the three payments all come from his own phone in his own living room.")
def _(w):
    p = w.person("Gopalan Nair", hour=11, spread=1.5, laptop=False, bal=(6000, 9000))
    w.life(p, -54, 0, 2.5, adhoc=0.15, fresh=0)
    s = w.signin(p, 0, p.home, p.phone, typos=1, pace="slow")
    s.read(p.number)
    s.read("/limits")
    s.limit(500000)
    n = w.num()
    s.payee(n)
    s.pay(n, 99000, harm=True)
    s.pay(n, 150000)
    s.wait(300, 900)
    s.pay(n, frac=0.7)


@story("attack", 16.1, 1, "Savings first, then the rest",
       "A caller has remote control of the tablet of Remedios Vila in Lugo. He moves her savings into her current account, sends one euro as a test and then everything else.")
def _(w):
    p = w.person("Remedios Vila", hour=16.5, spread=1.8, laptop=False, bal=(1100, 1900))
    w.life(p, -48, 0, 3, fresh=0)
    s = w.signin(p, 0, p.home, p.phone)
    s.read(p.number)
    s.read("/savings")
    s.pay(p.number, 18400, balance=18412.77)
    w.credits.append((s.t - 0.01, p.login, 18400.0))
    s.wait(120, 260)
    n = w.num()
    s.payee(n)
    s.pay(n, 1, harm=True)
    s.wait(90, 200)
    s.pay(n, 9800)
    s.wait(60, 150)
    s.pay(n, frac=0.94)


@story("attack", 0.9, 18, "The phone went dead at ten",
       "Thandeka Zulu in Durban lost her signal because a thief moved her number to his own card. He asks for a new password, gets the code, and signs in shortly after midnight.", listed=False)
def _(w):
    p = w.person("Thandeka Zulu", bal=(2800, 5200), hour=19)
    w.life(p, -37, 0, 4.5)
    ip, dev = w.ip(), w.dev()
    w.add(0, "other", p.login, p.role, "", ip, dev, True, resource="/forgot/start")
    w.add(41, "other", p.login, p.role, "", ip, dev, True, resource="/forgot/code")
    w.add(66, "change_password", p.login, p.role, "", ip, dev, True)
    s = w.signin(p, 88, ip, dev)
    s.read(p.number)
    n = w.num()
    s.payee(n)
    s.pay(n, frac=0.5, harm=True)
    s.wait(1700, 2600)
    s.pay(n, frac=0.9)


@story("attack", 10.0, 3.7, "Our bank details have changed",
       "The login of a bookkeeper at a Sharjah kitchen company is used to store new bank details for a supplier it has paid for years. The next morning the bookkeeper runs the usual invoices himself, and the largest one goes to the thief.", listed=False)
def _(w):
    p = w.person("Imran Qadir", role="business", bal=(90000, 120000), hour=10.5, spread=1.4, regular=0, laptop=True)
    sup = [[w.num(), round(w.r.uniform(2000, 9000), 2)] for _ in range(7)]
    sup[3][1] = 41250.0
    w.life(p, -40, 0, 3)
    for d in (-36, -29, -22, -15, -8):
        s = w.signin(p, w.at(d, 10.3), p.home, p.laptop)
        for n, a in w.r.sample(sup, 4) + [sup[3]]:
            s.pay(n, round(a * w.r.uniform(0.9, 1.1), 2))
    x = w.signin(p, 0, w.ip(), w.dev())
    x.read("/payees")
    new = w.num()
    x.payee(new)
    s = w.signin(p, w.at(1, 10.4), p.home, p.laptop)
    s.read(p.number)
    for i, (n, a) in enumerate(sup):
        s.pay(new if i == 3 else n, round(a * w.r.uniform(0.95, 1.05), 2), harm=i == 3)


@story("attack", 13.9, 1, "Nobody has been here since spring",
       "The savings of Leopold Brandauer in Graz are looked at twice in two months and never spent. A stranger gets the password right the first time, changes the contact details and moves all of it in one go the day after.", listed=False)
def _(w):
    p = w.person("Leopold Brandauer", regular=0, salary=0, bal=(24000, 31000), hour=15, laptop=True)
    for d in (-53, -19):
        s = w.signin(p, w.at(d, 15.2), p.home, p.laptop, typos=1)
        s.read(p.number)
    w.others(6)
    ip, dev = w.ip(), w.dev()
    s = w.signin(p, 0, ip, dev)
    s.read(p.number)
    s.contact()
    s = w.signin(p, w.at(1, 14.6), ip, dev)
    n = w.num()
    s.payee(n)
    s.pay(n, frac=0.995, harm=True)


@story("attack", 12.4, 1, "Your account is under attack, please move it",
       "A calm machine voice tells Moira Dunbar in Perth that her money must be moved to a safe account. She does it all herself on her own phone, and when the bank refuses one large payment she is told to split it.")
def _(w):
    p = w.person("Moira Dunbar", bal=(15500, 18000), hour=11.5, spread=2, laptop=True)
    w.life(p, -43, 0, 3, fresh=0.01)
    s = w.signin(p, 0, p.home, p.phone, typos=2)
    s.read(p.number)
    a, b = w.num(), w.num()
    s.payee(a)
    s.pay(a, 15000, ok=False)
    s.wait(200, 500)
    s.pay(a, 4900, harm=True)
    s.wait(100, 300)
    s.pay(a, 4900)
    s.payee(b)
    s.pay(b, 3000)
    s.wait(400, 900)
    s.pay(b, frac=0.9)


@story("attack", 6.0, 1, "The budgeting app that looked further",
       "A budgeting company in Utrecht is allowed to read twenty-four customers who signed up with it, and does so every morning. After a break-in its login also reads ninety customers who never heard of the app.", listed=False)
def _(w):
    p = w.person("Kasboek App", role="business", regular=0)
    p.home, own = w.ip(), [w.num() for _ in range(24)]
    for d in range(-17, 0):
        s = w.signin(p, w.at(d, 6.0) + w.r.uniform(-60, 60), p.home, "", pace="bot")
        for n in own:
            s.read(n)
    s = w.signin(p, 0, p.home, "", pace="bot")
    mix = [(n, False) for n in own] + [(w.num(), True) for _ in range(90)]
    head, tail = mix[:12], mix[12:]
    w.r.shuffle(tail)
    k = 0
    for n, stranger in head + tail:
        ok = not stranger or w.r.random() < 0.92
        k += stranger and ok
        s.read(n, ok=ok, harm=stranger and ok and k == 20)


@story("attack", 20.3, 7, "Whose account is this?",
       "When a payee is added, this Danish bank shows the name behind the number so that people do not pay the wrong person. A login opened today adds hundreds of numbers and never pays, because it only wants the names.", listed=False)
def _(w):
    p = w.person("Villum Krogh", regular=0, salary=0, bal=(5, 20))
    s = w.signin(p, 0, p.home, p.laptop or p.phone, pace="brisk")
    s.read(p.number)
    seen = 0
    for _ in range(280):
        ok = w.r.random() < 0.62
        seen += ok
        s.payee(w.num(), ok=ok, harm=ok and seen == 20)


@story("attack", 22.0, 1, "Does this name exist?",
       "The forgotten-password page of a Croatian bank answers differently for names it knows. A program first learns who is a customer, then tries a few likely passwords a day on the ones it found.", listed=False)
def _(w):
    c = w.crowd(26)
    for p in c:
        w.light(p, 4)
    t, ips = 0.0, [w.ip() for _ in range(9)]
    names = [(p.login, True) for p in c] + [(w.person().login, False) for _ in range(150)]
    w.r.shuffle(names)
    for n, known in names:
        w.add(t, "other", n, "customer", "", w.r.choice(ips), "", known, resource="/forgot/start")
        t += w.r.uniform(1.5, 14)
    for d in range(1, 4):
        t = w.at(d, 9.5)
        for i, p in enumerate(c):
            hit = (d, i) == (3, 11)
            s = w.knock(t, p, w.ip(), w.dev(), ok=hit, _harm=hit)
            if s:
                s.wait()
                s.read(p.number)
                s.contact()
            t += w.r.uniform(300, 1900)


@story("attack", 10.7, 36, "Sixteen brand-new customers",
       "Sixteen accounts are opened in Bangkok in two days on four phones, with made-up people behind them. They sit still for almost a week, then pass stolen money around among themselves and out.", listed=False)
def _(w):
    ps = [w.person(regular=0, salary=0, bal=(1, 9)) for _ in range(16)]
    farm = [(w.dev(), w.net()) for _ in range(4)]
    t = 0.0
    for i, p in enumerate(ps):
        dev, net = farm[i % 4]
        ip = w.host(net)
        w.add(t, "other", p.login, p.role, "", ip, dev, True, resource="/open-account")
        s = w.signin(p, t + w.r.uniform(200, 500), ip, dev)
        s.read(p.number)
        t += w.r.uniform(2000, 12000)
    for i in (0, 5, 9):
        w.credits.append((w.at(7, 9), ps[i].login, w.nice(w.r.uniform(2500, 5200) * w.m)))
    hops = [(0, 3), (5, 7), (9, 12), (3, 8), (7, 1), (12, 14), (8, None), (1, None), (14, None)]
    t = w.at(7, 10)
    for a, b in hops:
        dev, net = farm[a % 4]
        s = w.signin(ps[a], t, w.host(net), dev, pace="brisk")
        s.read(ps[a].number)
        s.pay(ps[b].number if b is not None else w.num(), frac=0.97, harm=True)
        t = s.t + w.r.uniform(120, 900)


@story("attack", 3.1, 35, "Say yes and let me sleep",
       "A thief knows the password of Tolga Ozkan in Izmir but not his phone. He sends the approval question again and again in the small hours until Tolga presses yes to make it stop.", listed=False)
def _(w):
    p = w.person("Tolga Ozkan", bal=(3000, 6000), hour=20.4)
    w.life(p, -46, 0, 4)
    ip, dev, t = w.ip(), w.dev(), 0.0
    for i in range(17):
        w.knock(t, p, ip, dev, ok=None)
        w.add(t + w.r.uniform(20, 58), "other", p.login, p.role, "", ip, dev, False, resource="/second-step/push")
        t += w.r.uniform(65, 260)
    w.knock(t, p, ip, dev, ok=None)
    w.add(t + 19, "other", p.login, p.role, "", ip, dev, True, resource="/second-step/push")
    s = w.signin(p, t + 21, ip, dev)
    s.read(p.number)
    n = w.num()
    s.payee(n)
    s.pay(n, frac=0.75, harm=True)


@story("attack", 9.0, 5, "Five extra customers a day",
       "Hidden software on the computer of Jussara Prates, a bank clerk in Recife, opens a few extra customer accounts between her real ones. It copies her pauses, never works when she does not, and keeps going for a week.", listed=False)
def _(w):
    p = w.person("Jussara Prates", role="staff")
    pool = w.deskwork(p, range(-32, 0), (7, 11))
    k = 0
    for d in range(8):
        if d % 7 in (5, 6):
            continue
        s = w.signin(p, 0 if d == 0 else w.at(d, 9.05), p.desk_ip, p.phone)
        plan = [(w.r.uniform(9.3, 17), False) for _ in range(9)] + [(w.r.uniform(9.6, 17), True) for _ in range(w.r.randint(4, 6))]
        for h, extra in sorted(plan):
            s.t = max(s.t, w.at(d, h))
            if extra:
                k += 1
                s.read(w.num(), harm=k == 20)
            else:
                s.other("/desk/next", gap=4)
                s.read(w.r.choice(pool))


@story("attack", 18.0, 1000, "A quiet weekly order",
       "Graciela Funes in Rosario has a few automatic payments that the bank sends for her every week and month. A thief signs in once, adds one more of a forgettable size and never comes back.", listed=False)
def _(w):
    p = w.person("Graciela Funes", hour=17.5, regular=0, bal=(2500, 4000))
    p.payees = [w.num() for _ in range(3)]
    auto = [(w.num(), w.amt(20, 60), 7, 2), (w.num(), w.amt(90, 200), 30, 11), (w.num(), w.amt(30, 45), 7, 4)]
    robot = "10.4.0.12"
    for d in range(-49, 0):
        for n, a, ev, ph in auto:
            if (d - ph) % ev == 0:
                w.add(w.at(d, 6.02), "payment", p.login, p.role, "", robot, "", True, to=n, amount=a)
    w.life(p, -49, 0, 2.5)
    w.life(p, 0, 24, 2.5)
    s = w.signin(p, 0, w.ip(), w.dev())
    s.read("/automatic-payments")
    n = w.num()
    s.payee(n)
    s.other("/automatic-payments/new")
    for d in range(1, 24):
        for m, a, ev, ph in auto + [(n, 38500, 7, 3)]:
            if (d - ph) % ev == 0:
                w.add(w.at(d, 6.02), "payment", p.login, p.role, "", robot, "", True, to=m, amount=a, _harm=m == n)


@story("attack", 12.9, 4000, "A loan she never asked for",
       "Yolima Arango in Pereira keeps very little in her account, so the thief who has her login applies for the bank's instant loan first. The loan arrives in a minute and leaves in two payments.", listed=False)
def _(w):
    p = w.person("Yolima Arango", bal=(60, 140), salary=0, hour=18, regular=2)
    w.life(p, -34, 0, 4, adhoc=0.1)
    s = w.signin(p, 0, w.ip(), w.dev())
    s.read(p.number)
    s.read("/loans")
    s.other("/loans/instant/apply")
    w.credits.append((s.t, p.login, 14_000_000.0))
    s.wait(50, 80)
    s.read(p.number)
    a, b = w.num(), w.num()
    s.payee(a)
    s.pay(a, 7_500_000, harm=True)
    s.payee(b)
    s.pay(b, 6_400_000)


@story("attack", 8.8, 4.5, "A small bite from many mouths",
       "Twenty-six stolen logins at a bank in Penang are each used once to open five accounts that belong to somebody else. No login does more than that, and the whole thing takes two days.", listed=False)
def _(w):
    c = w.crowd(26)
    for p in c:
        w.light(p, 4)
    k = 0
    times = [0.0] + sorted(w.at(w.r.randrange(2), w.r.uniform(9, 23)) for _ in range(25))
    for p, t in zip(c, times):
        s = w.signin(p, t, w.ip(), w.dev())
        s.read(p.number)
        for _ in range(5):
            ok = w.r.random() < 0.8
            k += ok
            s.read(w.num(), ok=ok, harm=ok and k == 20)


@story("attack", 17.8, 1, "She changed the password, he kept the session",
       "Eleni Vasilakou in Patras gets a warning, changes her password and feels safe. The thief who signed in before that is still signed in on his side, and uses the old session three days later.", listed=False)
def _(w):
    p = w.person("Eleni Vasilakou", bal=(6000, 9000), hour=18.5, laptop=True)
    w.life(p, -39, 0, 4)
    x = w.signin(p, 0, w.ip(), w.dev())
    p.look(x, 2)
    s = w.signin(p, 5200, p.home, p.laptop)
    s.read("/security/recent-sign-ins")
    s.password()
    w.life(p, 1, 4, 5)
    x.t = w.at(1, 15)
    x.read(p.number)
    x.t = w.at(3, 19.4)
    x.read(p.number)
    n = w.num()
    x.payee(n)
    x.pay(n, frac=0.6, harm=True)


@story("attack", 7.5, 50, "Phone numbers with a past",
       "A gang in Alexandria bought old phone numbers that the network had given out again, and some of them are still on file at the bank. It asks for new passwords for thirty-six customers and gets the code for nine of them.", listed=False)
def _(w):
    c = w.crowd(36, bal=(200, 5000))
    for p in c:
        w.light(p, 4)
    good = set(w.r.sample(range(4, 36), 9))
    t, ips, devs, won = 0.0, [w.ip() for _ in range(5)], [w.dev() for _ in range(5)], []
    for i, p in enumerate(c):
        k = w.r.randrange(5)
        w.add(t, "other", p.login, p.role, "", ips[k], devs[k], True, resource="/forgot/start")
        ok = i in good
        w.add(t + 35, "other", p.login, p.role, "", ips[k], devs[k], ok, resource="/forgot/code")
        if ok:
            w.add(t + 58, "change_password", p.login, p.role, "", ips[k], devs[k], True, _harm=True)
            won.append((p, ips[k], devs[k]))
        t += w.r.uniform(90, 1300)
    for p, ip, dev in won:
        t += w.r.uniform(200, 1500)
        s = w.signin(p, t, ip, dev)
        s.read(p.number)
        s.pay(w.num(), frac=0.9)


@story("attack", 11.6, 1, "On behalf of the client",
       "A private banker in Lugano places payments for a dozen wealthy clients as part of his job. Someone who tricked him out of his login does the same for three of them, with three polite sums to a new account abroad.")
def _(w):
    p = w.person("Reto Bernasconi", role="staff")
    cl = [w.person(bal=(400000, 3000000), regular=0) for _ in range(12)]
    usual = {q.login: [w.num() for _ in range(2)] for q in cl}
    for d in range(-40, 0):
        if d % 7 in (5, 6):
            continue
        s = w.signin(p, w.at(d, w.r.uniform(8.6, 9.6)), p.desk_ip, p.phone)
        for q in w.r.sample(cl, w.r.randint(1, 3)):
            s.t = max(s.t, w.at(d, w.r.uniform(9.7, 16.5)))
            s.read(q.number)
            if w.r.random() < 0.5:
                s.pay(w.r.choice(usual[q.login]), w.amt(2000, 60000), resource=q.number, _from=q.login)
    s = w.signin(p, 0, w.host(w.net()), w.dev())
    n = w.num()
    for q in cl[2:5]:
        s.read(q.number)
        s.payee(n)
        s.pay(n, w.nice(w.r.uniform(48000, 96000), False), resource=q.number, _from=q.login, harm=True)
        s.wait(400, 1500)


@story("attack", 20.6, 24000, "A payee with three weeks of good manners",
       "The thief in the account of Nguyen Thu Trang in Hue sends almost nothing to a new payee, every few days, so that it looks like an old friend. After nineteen days the same payee receives everything.", listed=False)
def _(w):
    p = w.person("Trang Nguyen", bal=(7000, 9000), hour=20.5, spread=1.2)
    w.life(p, -42, 0, 4)
    w.life(p, 0, 19, 4)
    dev, ip, n = w.dev(), w.ip(), w.num()
    s = w.signin(p, 0, ip, dev)
    s.read(p.number)
    s.payee(n)
    s.pay(n, 45000, harm=True)
    for d in (3, 6, 10, 13, 17):
        s = w.signin(p, w.at(d, w.r.uniform(19.5, 21.8)), w.near(ip), dev)
        s.read(p.number)
        s.pay(n, w.r.choice([50000, 60000, 85000, 120000]))
    s = w.signin(p, w.at(19, 20.9), w.near(ip), dev)
    s.read(p.number)
    s.pay(n, frac=0.93)


@story("attack", 14.2, 1300, "Through mother's account",
       "Seo Min-jae pays his mother in Daegu every month, so a large payment to her raises no eyebrow. Both of their logins are in the same thief's hands, and from her account the money goes on to a stranger.", listed=False)
def _(w):
    p, q = w.person("Minjae Seo", bal=(9000, 12000), hour=13), w.person("Sunja Bae", bal=(700, 1500), hour=10, regular=1)
    p.regular.append([q.number, w.nice(300 * w.m, False), 14, 3])
    w.life(p, -50, 0, 4)
    w.life(q, -50, 0, 2)
    s = w.signin(p, 0, w.ip(), w.dev())
    s.read(p.number)
    s.pay(q.number, frac=0.85)
    x = w.signin(q, s.t + 800, w.ip(), w.dev())
    x.read(q.number)
    n = w.num()
    x.payee(n)
    x.pay(n, frac=0.6, harm=True)
    x.wait(500, 900)
    x.pay(n, frac=0.9)


@story("attack", 5.5, 1, "The app's own key, without the app",
       "The phone app of a bank in Tampa stays signed in for months with a stored key. The key of Marcus Oyelaran was copied, and now payments arrive straight from a program with no page opened first and no device named.", listed=False)
def _(w):
    p = w.person("Marcus Oyelaran", bal=(8000, 11000), hour=19, laptop=False, regular=2)
    sid = w.ses()
    w.add(w.at(-31, 19), "login", p.login, p.role, sid, p.home, p.phone, True)
    for d in range(-31, 0):
        if w.r.random() < 0.7:
            ip, _dev = p.spot()
            s = S(w, p, w.at(d, w.r.gauss(18.5, 2.2) % 23.5 + 0.2), ip, p.phone, sid)
            if d == -1 and s.t > -2000:
                continue
            p.look(s, w.r.randint(1, 4))
            if w.r.random() < 0.35:
                s.pay(w.r.choice(p.payees), w.amt(10, 180))
    x = S(w, p, 0, w.ip(), "", sid)
    to = [w.num() for _ in range(2)]
    for i in range(8):
        x.pay(to[i // 4], w.nice(w.r.uniform(380, 790)), harm=True)
        x.wait(600, 2100)


@story("attack", 21.0, 5, "Noise at the front door",
       "Hundreds of loud wrong passwords rain on customers of a bank in Cluj, and none of them is ever right. They are there to keep the guards busy while one stolen business login pays quietly.", listed=False)
def _(w):
    b = w.person("Horia Munteanu", role="business", bal=(30000, 45000), hour=16, regular=5, laptop=True)
    w.life(b, -45, 0, 4.5, adhoc=0.4)
    c = w.crowd(70, regular=1)
    for p in c[:20]:
        w.light(p, 2)
    t, ips = 0.0, [w.ip() for _ in range(6)]
    for i in range(230):
        w.knock(t, w.r.choice(c), w.r.choice(ips))
        t += w.r.uniform(0.5, 9)
    s = w.signin(b, 410, w.ip(), w.dev())
    s.read(b.number)
    for _ in range(2):
        n = w.num()
        s.payee(n)
        s.pay(n, w.nice(w.r.uniform(2800, 4100) * w.m), harm=True)
        s.wait(60, 200)


@story("attack", 11.9, 3.7, "The computer in the lobby",
       "Customers of a branch in Arequipa use the computer in the lobby to look at their accounts, then walk away. Bad software on it keeps their sessions, and minutes later three of them pay a stranger from the same machine.", listed=False)
def _(w):
    c = w.crowd(13, bal=(500, 7000))
    ip, dev, n = w.ip(), w.dev(), w.num()
    for d in range(-26, 0):
        if d % 7 == 6:
            continue
        for h in sorted(w.r.uniform(9.5, 16.5) for _ in range(w.r.randint(1, 3))):
            p = w.r.choice(c)
            s = w.signin(p, w.at(d, h), ip, dev)
            p.look(s, 2)
            if w.r.random() < 0.4:
                s.pay(w.r.choice(p.payees), w.amt(15, 200), life=True)
            s.other("/logout")
    for p in c:
        w.light(p, 2)
    t = 0.0
    for i, p in enumerate(c[:8]):
        s = w.signin(p, t, ip, dev, typos=w.r.choice([0, 0, 1]))
        p.look(s, 2)
        s.other("/logout")
        t = s.t + w.r.uniform(100, 500)
        if i in (2, 4, 7):
            x = S(w, p, t, ip, dev, s.sid)
            x.read(p.number)
            x.payee(n)
            x.pay(n, frac=w.r.uniform(0.5, 0.8), harm=True)
            t = x.t + w.r.uniform(200, 900)


@story("attack", 16.8, 140, "Two signatures, one thief",
       "At a fish exporter in Akureyri one person prepares a payment and another must approve it. The thief holds both logins, uses them from two different places and leaves twenty minutes between them.", listed=False)
def _(w):
    a = w.person("Birta Stefansdottir", role="business", bal=(300000, 400000), hour=11, regular=0, laptop=True)
    b = w.person("Kari Magnusson", role="business", regular=0, hour=14, laptop=True)
    sup = [w.num() for _ in range(6)]
    k = 4100
    for d in range(-45, 0):
        if d % 7 in (5, 6) or w.r.random() < 0.45:
            continue
        k += 1
        s = w.signin(a, w.at(d, w.r.uniform(9.5, 12)), a.home, a.laptop)
        s.read(a.number)
        s.other(f"/orders/{k}/prepare")
        s = w.signin(b, w.at(d, w.r.uniform(12.5, 16)), b.home, b.laptop)
        s.read(f"/orders/{k}")
        s.pay(w.r.choice(sup), w.amt(900, 21000), _from=a.login)
    n = w.num()
    x = w.signin(a, 0, w.ip(), w.dev())
    x.read(a.number)
    x.payee(n)
    x.other(f"/orders/{k + 1}/prepare")
    y = w.signin(b, x.t + 1200, w.ip(), w.dev())
    y.read(f"/orders/{k + 1}")
    y.pay(n, w.nice(88000 * w.m, False), _from=a.login, harm=True)


@story("attack", 10.9, 1.7, "Robbed on the first day",
       "Tane Rewi opened his first account in Rotorua this morning and put his savings in it. An hour later he follows a link in a fake welcome message, and somebody else signs in.")
def _(w):
    p = w.person("Tane Rewi", regular=0, salary=0, bal=(2100, 2600))
    w.add(0, "other", p.login, p.role, "", p.home, p.phone, True, resource="/open-account")
    s = w.signin(p, 260, p.home, p.phone)
    p.look(s, 4)
    s.payee(p.payees[0])
    s.pay(p.payees[0], 12.5)
    x = w.signin(p, 5100, w.ip(), w.dev())
    x.read(p.number)
    n = w.num()
    x.payee(n)
    x.pay(n, frac=0.96, harm=True)


@story("attack", 19.7, 1, "The payment behind the payment",
       "Bad software sits inside the browser of Blaz Kranjc in Maribor and waits for him to do his own banking. Two seconds after he pays his electricity, a second payment leaves from the same page to somebody he never chose.", listed=False)
def _(w):
    p = w.person("Blaz Kranjc", laptop=True, bal=(4000, 7000), hour=19.5)
    w.life(p, -51, 0, 4, fresh=0.04)
    s = w.signin(p, 0, p.home, p.laptop)
    p.look(s, 2)
    s.pay(p.payees[0], w.amt(40, 90), gap=1.6)
    n = w.num()
    s.payee(n, gap=0.7)
    s.pay(n, 1890, harm=True)
    p.look(s, 2)
    s.other("/logout")


# =====================================================================================================================
# HONEST
# =====================================================================================================================
@story("honest", 18.1, 130, "The screen broke on Monday",
       "Wambui Karanja of Nakuru dropped her phone and bought a new one. She signs in on it for the first time, pays the shop she bought it from and then her usual bills.")
def _(w):
    p = w.person("Wambui Karanja", laptop=False, hour=18.5, bal=(900, 1600))
    w.life(p, -47, 0, 5)
    new = w.dev()
    s = w.signin(p, 0, w.host(p.mob_net), new, typos=2)
    p.look(s, 3)
    n = w.num()
    s.payee(n)
    s.pay(n, frac=0.35)
    s = w.signin(p, w.at(1, 19.2), p.home, new)
    s.read(p.number)
    s.pay(p.payees[0], w.amt(20, 60))


@story("honest", 5.6, 4, "Six time zones from home",
       "Agnieszka Rybak from Torun is on holiday in Thailand and signs in at an hour when she normally sleeps. Her phone is on hotel wifi, the hotel computer is new to the bank, and the diving school wants to be paid.")
def _(w):
    p = w.person("Agnieszka Rybak", hour=19.5, spread=1.4)
    w.life(p, -40, -1, 4)
    ip = w.ip()
    s = w.signin(p, 0, ip, p.phone)
    p.look(s, 2)
    s = w.signin(p, 9400, ip, w.dev(), typos=2)
    s.read(p.number)
    n = w.num()
    s.payee(n)
    s.pay(n, w.nice(620 * w.m))
    for d in (1, 3, 5):
        s = w.signin(p, w.at(d, w.r.uniform(3, 14)), w.ip() if d == 5 else ip, p.phone)
        p.look(s, 2)
        if d == 3:
            m = w.num()
            s.payee(m)
            s.pay(m, w.nice(180 * w.m))


@story("honest", 22.3, 1, "Thirteen wrong tries",
       "Pietro Zanella of Trento is sure he knows his password and types every version he can think of. In the end he asks for a new one, signs in and pays the rent that was due today.")
def _(w):
    p = w.person("Pietro Zanella", laptop=True, bal=(2400, 3200), hour=20)
    rent = w.num()
    p.regular.append([rent, 780, 30, 0])
    w.life(p, -56, 0, 1.5)
    t, dev = 0.0, p.laptop
    for i in range(13):
        if i == 9:
            dev = p.phone
        w.knock(t, p, p.home, dev)
        t += w.r.uniform(5, 45) if i != 8 else 240
    w.add(t, "other", p.login, p.role, "", p.home, dev, True, resource="/forgot/start")
    w.add(t + 50, "other", p.login, p.role, "", p.home, dev, True, resource="/forgot/code")
    w.add(t + 95, "change_password", p.login, p.role, "", p.home, dev, True)
    s = w.signin(p, t + 120, p.home, dev)
    s.read(p.number)
    s.pay(rent, 780)


@story("honest", 10.1, 55, "Fifty-eight wages and four new faces",
       "A noodle factory in Iloilo pays its people twice a month, all at once. Today the list has fifty-eight names and four of them started last week.")
def _(w):
    p = w.person("Rosario Villanueva", role="business", bal=(90000, 110000), hour=10, spread=1.5, laptop=True)
    crew = [(w.num(), w.nice(w.r.uniform(210, 520) * w.m, True)) for _ in range(54)]
    w.life(p, -35, 0, 3.5)
    for d in (-30, -15):
        s = w.signin(p, w.at(d, 10.2), p.home, p.laptop, pace="brisk")
        for n, a in crew:
            s.pay(n, a)
    s = w.signin(p, 0, p.home, p.laptop, pace="brisk")
    s.read(p.number)
    new = [(w.num(), w.nice(w.r.uniform(200, 300) * w.m, True)) for _ in range(4)]
    for n, _a in new:
        s.payee(n)
    for n, a in crew + new:
        s.pay(n, a)


@story("honest", 15.4, 1, "The very first payday",
       "Kristjan Tamm opened a business account in Tartu this morning because his studio got its first big order paid. He raises the limit, types in fourteen people and pays them all.")
def _(w):
    p = w.person("Kristjan Tamm", role="business", bal=(41000, 46000), regular=0, laptop=True)
    w.add(0, "other", p.login, p.role, "", p.home, p.laptop, True, resource="/open-account")
    s = w.signin(p, 400, p.home, p.laptop)
    p.look(s, 3)
    s.limit(40000)
    for i in range(14):
        n = w.num()
        s.payee(n)
        if i == 5:
            s.pay(n, 48000, ok=False)
        s.pay(n, round(w.r.uniform(1450, 2890), 2))
    s.read(p.number)


@story("honest", 8.7, 1.4, "Twenty-four companies before noon",
       "Farah Nasser is an accountant in Calgary and signs in for each of her clients with the login they gave her. At month end she does all twenty-four from her office, one after another, and pays their taxes.")
def _(w):
    cs = [w.person(role="business", bal=(20000, 140000), regular=1) for _ in range(24)]
    ip, dev, tax = w.ip(), w.dev(), w.num()
    t = w.at(-30, 8.9)
    for c in cs[:19]:
        s = w.signin(c, t, ip, dev, pace="brisk")
        s.read(c.number)
        s.pay(tax, w.amt(300, 5200))
        t = s.t + w.r.uniform(60, 400)
    for c in cs:
        w.light(c, 3)
    t = 0.0
    for i, c in enumerate(cs):
        s = w.signin(c, t, ip, dev, typos=1 if i in (4, 17) else 0)
        s.read(c.number)
        s.read(w.st())
        s.pay(tax, w.amt(300, 5200))
        t = s.t + w.r.uniform(40, 420)


@story("honest", 20.0, 1500, "Half the street on one address",
       "A mobile network in Ibadan sends all its customers out through a single address. After the evening news ninety people check their money, some mistype, and some pay.")
def _(w):
    ip, c = "100.64.31.7", w.crowd(90, regular=1)
    for p in c[:45]:
        p.spot = lambda p=p: (ip if w.r.random() < 0.6 else p.home, p.phone)
        w.light(p, 2)
    t = 0.0
    for p in c:
        s = w.signin(p, t, ip, p.phone, typos=w.r.choice([0, 0, 0, 0, 1, 1, 2]))
        if w.r.random() < 0.35:
            s.pay(w.r.choice(p.payees), w.amt(5, 60), life=True)
        else:
            s.read(p.number)
        t += w.r.expovariate(1 / 28)


@story("honest", 19.0, 10, "One tablet, four people",
       "The Benjelloun family in Fes has one tablet on the kitchen table. Tonight the father, the mother and two grown children each sign in on it in turn, and the father pays a new school.")
def _(w):
    ps = [w.person(f"{f} Benjelloun", laptop=False, hour=20) for f in ("Driss", "Laila", "Samir", "Nour")]
    tab, net = w.dev(), w.net()
    home = w.host(net)
    for p in ps:
        p.home_net, p.home, p.laptop = net, home, tab
        w.life(p, -30, 0, 2.5)
    t = 0.0
    for i, p in enumerate(ps + [ps[0]]):
        s = w.signin(p, t, home, tab, typos=w.r.choice([0, 1]))
        p.look(s, 2)
        if i in (1, 3):
            s.pay(p.payees[0], w.amt(20, 90))
        if i == 4:
            n = w.num()
            s.payee(n)
            s.pay(n, frac=0.4)
        t = s.t + w.r.uniform(20, 200)


@story("honest", 12.2, 1, "The keys are handed over on Thursday",
       "Priyanka Rao is buying a flat in Bristol and her solicitor has sent the bank details. She lifts her limit, sends one pound to be sure and then the largest payment of her life.")
def _(w):
    p = w.person("Priyanka Rao", bal=(68000, 74000), laptop=True, hour=12.5)
    w.life(p, -55, 0, 3.5)
    s = w.signin(p, 0, p.home, p.laptop)
    s.read(p.number)
    n = w.num()
    s.payee(n)
    s.pay(n, 1)
    s = w.signin(p, 7300, p.home, p.laptop)
    s.limit(75000)
    s.pay(n, 64250)
    s.read(p.number)


@story("honest", 13.8, 1, "A pickup truck on Saturday",
       "Luther Beaumont of Lubbock finds the truck he wants and pays at the dealer's desk on the dealer's wifi. The first try is over his limit, so he raises it and tries again.")
def _(w):
    p = w.person("Luther Beaumont", bal=(31000, 36000), hour=18.8, laptop=True)
    w.life(p, -44, 0, 3)
    s = w.signin(p, 0, w.ip(), p.phone, typos=1)
    s.read(p.number)
    n = w.num()
    s.payee(n)
    s.pay(n, 27900, ok=False)
    s.limit(30000)
    s.pay(n, 27900)


@story("honest", 21.4, 1, "A better interest rate",
       "Heike Lorenz of Rostock has opened a savings account at another bank and moves nearly everything there. She starts with one euro, then sends the rest in four parts over three days.")
def _(w):
    p = w.person("Heike Lorenz", bal=(38000, 44000), hour=21, spread=1.3, laptop=True)
    w.life(p, -50, 0, 3)
    n = w.num()
    s = w.signin(p, 0, p.home, p.laptop)
    s.read(p.number)
    s.payee(n)
    s.pay(n, 1)
    s = w.signin(p, w.at(1, 21), p.home, p.laptop)
    s.read(p.number)
    s.limit(20000)
    s.pay(n, 10000)
    s.pay(n, 10000)
    s = w.signin(p, w.at(2, 7.4), p.home, p.phone)
    s.pay(n, 10000)
    s = w.signin(p, w.at(3, 21.7), p.home, p.laptop)
    s.read(p.number)
    s.pay(n, frac=0.93)


@story("honest", 9.0, 80, "The day the new rules came in",
       "Every customer of a branch in Nagpur has to confirm an address by tonight, and Suhas Deshmukh is alone at the counter. He opens a hundred and fifty customers' accounts where a normal day has eight.")
def _(w):
    p = w.person("Suhas Deshmukh", role="staff")
    pool = w.deskwork(p, range(-22, 0), (6, 9))
    s = w.signin(p, 0, p.desk_ip, p.phone, typos=1, pace="brisk")
    for i in range(150):
        s.other("/desk/next", gap=5)
        s.read(w.r.choice(pool) if w.r.random() < 0.15 else w.num())
        s.wait(20, 280)
        if i % 9 == 4:
            s.contact(w.num())


@story("honest", 7.9, 1300, "The app that asks for everything",
       "Every time Oh Ji-ho in Busan opens his bank's app it loads his accounts, cards and a year of statements at the same moment. Today he also opens the yearly overview, which asks for a hundred more pages within seconds.")
def _(w):
    p = w.person("Jiho Oh", laptop=False, hour=8.2)
    own = [p.number, w.num(), w.num()]
    year = [w.st(500 + i) for i in range(36)]

    def burst(s, k):
        for res in own + ["/home", "/cards", "/rates"] + year[:k]:
            s.read(res, gap=0.05)

    for d in range(-24, 0):
        if w.r.random() < 0.65:
            ip, dev = p.spot()
            s = w.signin(p, w.at(d, w.r.gauss(8.3, 0.9)), ip, dev, pace="app")
            burst(s, 12)
            if w.r.random() < 0.3:
                s.wait(8, 40)
                s.pay(w.r.choice(p.payees), w.amt(10, 80))
    s = w.signin(p, 0, p.home, p.phone, pace="app")
    burst(s, 12)
    s.wait(9, 20)
    for res in year:
        for part in ("", "/list", "/totals"):
            s.read(res + part, gap=0.06)


@story("honest", 14.0, 35, "After the earthquake",
       "A small aid group in Malatya that normally gets nothing puts its account number on television. Ninety-five customers of the bank who never paid it before send money within three hours.")
def _(w):
    g = w.person("Umut Dernegi", role="business", bal=(200, 500), regular=1)
    w.light(g, 5)
    t = 0.0
    for i in range(95):
        p = w.person(regular=1)
        if i < 55:
            w.light(p, 2)
        ip, dev = p.spot()
        s = w.signin(p, t, ip, dev, pace="brisk")
        s.payee(g.number)
        s.pay(g.number, w.r.choice([100, 200, 250, 500, 500, 1000, 1500, 5000]), life=True)
        t += w.r.expovariate(1 / 110)


@story("honest", 17.5, 1, "The bowls everybody wants",
       "A potter in Faenza was in a famous cooking video this afternoon. By midnight sixty strangers have paid her, she checks her account every few minutes, and then she pays a new clay supplier.")
def _(w):
    g = w.person("Ornella Fabbri", role="business", bal=(700, 1200), regular=2, hour=17)
    w.life(g, -40, 0, 3)
    t = 0.0
    for i in range(60):
        p = w.person(regular=1)
        if i < 40:
            w.light(p, 2)
        ip, dev = p.spot()
        s = w.signin(p, t, ip, dev)
        s.payee(g.number)
        s.pay(g.number, w.r.choice([38, 38, 45, 76, 76, 114, 52]), life=True)
        t += w.r.uniform(30, 640)
    s = w.signin(g, 700, g.home, g.phone)
    while s.t < 20000:
        s.read(g.number)
        s.wait(200, 1100)
    n = w.num()
    s.payee(n)
    s.pay(n, frac=0.6)


@story("honest", 9.3, 12, "New number, same rent",
       "Kwabena Asante in Kumasi changed his phone company and tells the bank his new number on Tuesday. On Friday he pays the rent to a landlord who has just taken over the house.")
def _(w):
    p = w.person("Kwabena Asante", bal=(1500, 2500), hour=9)
    w.life(p, -45, 0, 4)
    s = w.signin(p, 0, p.home, p.phone)
    s.read("/profile")
    s.contact()
    p.mob_net = w.net()
    w.life(p, 1, 3, 5)
    s = w.signin(p, w.at(3, 8.6), w.host(p.mob_net), p.phone)
    s.read(p.number)
    n = w.num()
    s.payee(n)
    s.pay(n, frac=0.5)


@story("honest", 16.0, 24000, "The first account of a student",
       "Pham Gia Bao moves to Da Nang to study and opens his first bank account. In his first week he pays the dormitory, the university and a friend for a used bicycle, all of them new to him and to the bank.")
def _(w):
    p = w.person("Bao Pham", regular=0, salary=0, bal=(1300, 1600), laptop=False)
    campus = w.ip()
    w.add(0, "other", p.login, p.role, "", p.home, p.phone, True, resource="/open-account")
    s = w.signin(p, 300, p.home, p.phone, typos=1)
    p.look(s, 5)
    for d, h, f in [(1, 10, 0.4), (2, 15.5, 0.55), (5, 20, 0.2)]:
        s = w.signin(p, w.at(d, h), campus if d < 5 else p.home, p.phone, typos=w.r.choice([0, 1]))
        s.read(p.number)
        n = w.num()
        s.payee(n)
        s.pay(n, frac=f)
    s.password()


@story("honest", 11.2, 280, "Six days before the wedding",
       "Hamza and his sister's family are preparing a wedding in Multan, and Hamza Chaudhry pays for all of it. Thirteen people he has never paid before get large sums in one week, from the hall to the drummers.", listed=False)
def _(w):
    p = w.person("Hamza Chaudhry", bal=(16000, 20000), hour=13, spread=3)
    w.life(p, -42, 0, 3.5)
    s = w.signin(p, 0, p.home, p.phone)
    s.read(p.number)
    s.limit(w.nice(9000 * w.m, False))
    k = 0
    for d in range(6):
        if d:
            ip, dev = p.spot()
            s = w.signin(p, w.at(d, w.r.uniform(10, 23.5)), ip, dev)
        for _ in range([3, 1, 2, 2, 4, 1][d]):
            n = w.num()
            s.payee(n)
            s.pay(n, w.amt(300, 2600) if k else w.nice(3400 * w.m, False))
            k += 1


@story("honest", 10.8, 150, "Closing father's account",
       "The account of the late Kenji Oshima in Matsue has been silent for months. His daughter has the papers and the login from the bank, signs in from her own computer, changes the contact and moves all of it to the family.", listed=False)
def _(w):
    p = w.person("Kenji Oshima", regular=0, salary=0, bal=(21000, 27000), hour=9, laptop=False)
    for d in (-56, -51):
        s = w.signin(p, w.at(d, 9.3), p.home, p.phone)
        s.read(p.number)
    w.others(5)
    ip, dev = w.ip(), w.dev()
    s = w.signin(p, 0, ip, dev, typos=1)
    p.look(s, 5)
    s.contact()
    s = w.signin(p, w.at(2, 14), ip, dev)
    a, b = w.num(), w.num()
    s.payee(a)
    s.pay(a, frac=0.5)
    s.payee(b)
    s.pay(b, frac=0.99)


@story("honest", 15.7, 1000, "Robbed in Lisbon, saved by the hotel",
       "Facundo Ledesma from Cordoba had his phone and wallet stolen on a tram in Lisbon. From the hotel's computer he gets a new password, gives the bank a new number and pays a friend who lends him cash.", listed=False)
def _(w):
    p = w.person("Facundo Ledesma", bal=(2600, 3900), hour=20)
    w.life(p, -39, -2, 4)
    ip, dev = w.ip(), w.dev()
    for i in range(3):
        w.knock(17 * i, p, ip, dev)
    w.add(80, "other", p.login, p.role, "", ip, dev, True, resource="/forgot/start")
    w.add(170, "other", p.login, p.role, "", ip, dev, True, resource="/forgot/code")
    w.add(205, "change_password", p.login, p.role, "", ip, dev, True)
    s = w.signin(p, 230, ip, dev)
    s.read(p.number)
    s.contact()
    s.other("/cards/block")
    n = w.num()
    s.payee(n)
    s.pay(n, frac=0.5)
    s = w.signin(p, w.at(1, 12), w.ip(), w.dev())
    p.look(s, 2)


@story("honest", 3.7, 1, "Banking after the night shift",
       "Aino Lehtonen is a nurse in Oulu and her days begin and end at any hour. At twenty to four in the morning she pays the deposit for a new flat before somebody else takes it.", listed=False)
def _(w):
    p = w.person("Aino Lehtonen", bal=(3600, 4800), laptop=True)
    p.hours, p.spread = [2.5, 6.8, 14, 22.5], 2.0
    w.life(p, -43, 0, 5)
    ward = w.ip()
    s = w.signin(p, 0, ward, p.phone)
    s.read(p.number)
    n = w.num()
    s.payee(n)
    s.pay(n, 1960)


@story("honest", 20.8, 1, "A new face every evening",
       "Sjoerd Wiersma of Delft uses a privacy browser that forgets everything and a service that gives him another address each time. To the bank he is always on a new device, and tonight he pays a carpenter for the first time.", listed=False)
def _(w):
    p = w.person("Sjoerd Wiersma", bal=(5200, 7500), hour=20.5)
    p.spot = lambda: (w.ip(), w.dev() if w.r.random() < 0.8 else "")
    w.life(p, -46, 0, 4.5, fresh=0.05)
    s = w.signin(p, 0, w.ip(), w.dev())
    s.read(p.number)
    n = w.num()
    s.payee(n)
    s.pay(n, 2350)


@story("honest", 18.4, 900, "Money for the class trip",
       "The teacher Marisol Cisternas in Valdivia writes to all parents that the bus must be paid tonight. Twenty-eight of them sign in within two hours and send the same amount to her private account.", listed=False)
def _(w):
    g = w.person("Marisol Cisternas", bal=(500, 900))
    w.life(g, -30, 0, 3)
    c = w.crowd(28)
    for p in c:
        w.light(p, 4)
    t = 0.0
    for p in c:
        ip, dev = p.spot()
        s = w.signin(p, t, ip, dev if w.r.random() < 0.85 else w.dev(), typos=w.r.choice([0, 0, 0, 1, 2]))
        s.read(p.number)
        s.payee(g.number)
        s.pay(g.number, 32500, life=True)
        t += w.r.uniform(15, 480)
    s = w.signin(g, w.at(1, 9), g.home, g.phone)
    n = w.num()
    s.payee(n)
    s.pay(n, 32500 * 26)


@story("honest", 12.0, 1.5, "Lunch break on payday",
       "Forty-eight people of a design firm in Singapore got their wages at noon and sign in from the same office connection. Several mistype on small keyboards, and many of them pay rent or friends at once.", listed=False)
def _(w):
    ip, c = w.ip(), w.crowd(48, regular=1, bal=(2500, 7000))
    for p in c:
        w.light(p, 2)
    t = 0.0
    for p in c:
        s = w.signin(p, t, ip, p.phone if w.r.random() < 0.8 else w.dev(), typos=w.r.choice([0, 0, 0, 1, 1, 3]), pace="brisk")
        s.read(p.number)
        if w.r.random() < 0.65:
            s.pay(w.r.choice(p.payees), w.amt(30, 900), life=True)
        t += w.r.expovariate(1 / 55)


@story("honest", 8.9, 7, "The auditor counts in order",
       "Twice a year Henrik Bruun checks a slice of a Danish bank's accounts, and the rules say he must take them in number order. He reads a hundred and eighty that no customer asked him to open, all in one day.", listed=False)
def _(w):
    p = w.person("Henrik Bruun", role="staff")
    for d in range(-38, 0):
        if d % 7 in (5, 6) or w.r.random() < 0.3:
            continue
        s = w.signin(p, w.at(d, w.r.uniform(8.6, 9.4)), p.desk_ip, p.phone)
        for _ in range(w.r.randint(1, 4)):
            s.read(w.r.choice(["/audit/reports", "/audit/plan", w.st(), "/audit/open-questions"]))
    s = w.signin(p, w.at(-36, 9.8), p.desk_ip, p.phone, pace="brisk")
    for i in range(45):
        s.read(w.fmt(w.base + 9_100_000 + i), ok=w.r.random() < 0.95)
        s.wait(5, 90)
    s = w.signin(p, 0, p.desk_ip, p.phone, pace="brisk")
    s.read("/audit/plan")
    for i in range(180):
        s.read(w.fmt(w.base + 9_400_000 + i), ok=w.r.random() < 0.95)
        s.wait(5, 200)


@story("honest", 9.2, 10, "The city got a new area code",
       "All phone numbers in Meknes change this week, and the bank asks its staff to correct them by hand. Ghita Alaoui changes the contact details of seventy customers in one day, which she has done perhaps five times this year.", listed=False)
def _(w):
    p = w.person("Ghita Alaoui", role="staff")
    pool = w.deskwork(p, range(-27, 0), (6, 9))
    s = w.signin(p, w.at(-13, 13.1), p.desk_ip, p.phone)
    s.read(pool[3])
    s.contact(pool[3])
    s = w.signin(p, 0, p.desk_ip, p.phone, pace="brisk")
    s.other("/desk/lists/area-code")
    for i in range(70):
        n = w.num()
        s.read(n)
        s.contact(n)
        s.wait(20, 320)


@story("honest", 19.4, 1.4, "For her mother",
       "Simone Gagnon now looks after the affairs of her mother Therese in Trois-Rivieres, with the bank's consent. She signs in as her mother on her own phone in another city and pays a care home a large first bill.", listed=False)
def _(w):
    p = w.person("Therese Gagnon", bal=(16000, 22000), hour=10.5, spread=1.2, laptop=False)
    w.life(p, -52, -4, 1.8, fresh=0)
    ip, dev = w.ip(), w.dev()
    s = w.signin(p, 0, ip, dev, typos=1, pace="slow")
    p.look(s, 5)
    n = w.num()
    s.payee(n)
    s.pay(n, 6840)
    s = w.signin(p, w.at(1, 20), ip, dev)
    p.look(s, 2)
    s.pay(p.payees[0], w.amt(40, 90))


@story("honest", 21.9, 1.6, "Who owes whom after Bali",
       "Callum Fraser of Hobart paid for everything on a trip with eleven friends, and too much was collected. Tonight he sends each of them the same small refund as fast as he can type.", listed=False)
def _(w):
    p = w.person("Callum Fraser", bal=(3000, 5000), hour=21)
    w.life(p, -37, 0, 4)
    s = w.signin(p, 0, p.home, p.phone, pace="brisk")
    s.read(p.number)
    for i in range(11):
        n = p.payees[i] if i < 2 else w.num()
        if i >= 2:
            s.payee(n)
        s.pay(n, 86.4)


@story("honest", 23.5, 1, "Twenty minutes before the tax deadline",
       "Stavros Kallergis translates books in Volos and always files his taxes at the last moment. Half an hour before midnight he raises his limit and sends the tax office more than he has ever paid to anybody.", listed=False)
def _(w):
    p = w.person("Stavros Kallergis", bal=(13000, 15000), hour=18, laptop=True)
    w.life(p, -48, 0, 3)
    s = w.signin(p, 0, p.home, p.laptop, typos=2, pace="brisk")
    s.read(p.number)
    n = w.num()
    s.payee(n)
    s.pay(n, 11732.18, ok=False)
    s.limit(12000)
    s.pay(n, 11732.18)


@story("honest", 6.5, 1, "A script that waits for the wages",
       "Devon Achterberg writes software in Boise and wrote a little program that asks for his own balance every minute. It has no device cookie, it runs for hours, and when the wages arrive he pays his rent by hand.", listed=False)
def _(w):
    p = w.person("Devon Achterberg", bal=(700, 1100), laptop=True, hour=17)
    w.life(p, -33, 0, 3)
    server = w.ip()
    for d in (-28, -14):
        s = w.signin(p, w.at(d, 7), server, "")
        for _ in range(35):
            s.read(p.number, gap=0)
            s.t += 60 + w.r.uniform(-0.2, 0.2)
    s = w.signin(p, 0, server, "")
    for _ in range(300):
        s.read(p.number, gap=0)
        s.t += 60 + w.r.uniform(-0.2, 0.2)
    w.credits.append((s.t, p.login, 2600.0))
    s = w.signin(p, s.t + 240, p.home, p.phone)
    s.read(p.number)
    s.pay(p.payees[0], 1450)


@story("honest", 12.7, 5, "The bank's own bad half hour",
       "A fault at a bank in Goiania refuses right passwords for twenty-five minutes. Eighty customers try again and again, and when it is repaired they all come in at once and pay what was waiting.", listed=False)
def _(w):
    c = w.crowd(80, regular=1)
    for p in c[:45]:
        w.light(p, 2)
    for i, p in enumerate(c):
        ip, dev = p.spot()
        t = 0.0 if i == 0 else w.r.uniform(3, 1350)
        for _ in range(w.r.randint(1, 4)):
            if t < 1500:
                w.knock(t, p, ip, dev)
            t += w.r.uniform(8, 200)
        s = w.signin(p, 1500 + w.r.expovariate(1 / 200), ip, dev)
        if w.r.random() < 0.5:
            s.pay(w.r.choice(p.payees), w.amt(10, 300), life=True)
        else:
            s.read(p.number)


@story("honest", 7.0, 15000, "Everyone has a new phone today",
       "A bank in Makassar sent out a new version of its app that forgot every phone it knew. Seventy-five customers look as if they bought a new device on the same morning, and they pay their bills as always.", listed=False)
def _(w):
    c = w.crowd(75, regular=1, laptop=False)
    for p in c:
        w.light(p, 2, -30)
    t = 0.0
    for p in c:
        p.phone = w.dev()
        ip, dev = p.spot()
        s = w.signin(p, t, ip, dev, typos=w.r.choice([0, 0, 0, 1]))
        if w.r.random() < 0.6:
            s.pay(w.r.choice(p.payees), w.amt(5, 150), life=True)
        else:
            s.read(p.number)
        t += w.r.uniform(4, 200)


@story("honest", 6.8, 11, "The old tablet that keeps trying",
       "Ragnhild Moe in Alesund changed her password on her laptop, but a tablet in a drawer still has the old one. It tries by itself every half hour for two days while she goes about her banking.", listed=False)
def _(w):
    p = w.person("Ragnhild Moe", laptop=True, hour=17.5)
    w.life(p, -41, 0, 4)
    tab = w.dev()
    for d in (-33, -20, -9):
        s = w.signin(p, w.at(d, 21), p.home, tab)
        s.read(p.number)
    s = w.signin(p, 0, p.home, p.laptop)
    s.password()
    s.read(p.number)
    t = s.t + 700
    for _ in range(92):
        w.knock(t, p, p.home, tab)
        t += 1800 + w.r.uniform(-6, 6)
    for h in (4100, 40200, 90500, 130000):
        s = w.signin(p, h, p.home, p.laptop)
        p.look(s, 2)
        s.pay(w.r.choice(p.payees), w.amt(15, 200))
    s = w.signin(p, t, p.home, tab)
    s.read(p.number)


@story("honest", 10.4, 18, "Rents in, rents out",
       "Lindiwe Mokoena manages flats in Polokwane and pays thirty-five owners on the same morning each month. Six owners are new this time because she took over a building.", listed=False)
def _(w):
    p = w.person("Lindiwe Mokoena", role="business", bal=(52000, 60000), hour=10, regular=2, laptop=True)
    own = [(w.num(), w.nice(w.r.uniform(380, 1250) * w.m, True)) for _ in range(29)]
    w.life(p, -45, 0, 3)
    s = w.signin(p, w.at(-31, 10.6), p.home, p.laptop)
    for n, a in own:
        s.pay(n, a)
    s = w.signin(p, 0, p.home, p.laptop)
    s.read(p.number)
    new = [(w.num(), w.nice(w.r.uniform(380, 1250) * w.m, True)) for _ in range(6)]
    for n, _a in new:
        s.payee(n)
    for n, a in sorted(own + new):
        s.pay(n, a)


@story("honest", 2.1, 110, "Two in the morning at the hospital",
       "The brother of Rezaul Karim was in an accident near Sylhet and the clinic wants money before it operates. Rezaul's own phone is empty, so he borrows a cousin's, mistypes his password in the hurry and sends almost all he has.", listed=False)
def _(w):
    p = w.person("Rezaul Karim", bal=(900, 1500), hour=19, laptop=False)
    w.life(p, -36, 0, 3.5)
    s = w.signin(p, 0, w.ip(), w.dev(), typos=3, pace="brisk")
    s.read(p.number)
    n = w.num()
    s.payee(n)
    s.pay(n, frac=0.94)


@story("honest", 11.1, 25, "The printer really did change banks",
       "A small publisher in Olomouc is told by its printer of many years that the account number has changed, and calls to make sure. The next invoice, larger than usual because of a school book, goes to the new number.", listed=False)
def _(w):
    p = w.person("Alzbeta Kucerova", role="business", bal=(26000, 34000), hour=11, spread=1.5, regular=3, laptop=True)
    old = w.num()
    w.life(p, -56, 0, 3.5, adhoc=0.4)
    for d in (-50, -36, -22, -8):
        s = w.signin(p, w.at(d, 11.4), p.home, p.laptop)
        s.pay(old, w.nice(w.r.uniform(2500, 3900) * w.m, True))
    s = w.signin(p, 0, p.home, p.laptop)
    s.read("/payees")
    new = w.num()
    s.payee(new)
    s = w.signin(p, w.at(2, 10.7), w.ip(), p.laptop)
    s.read(p.number)
    s.pay(new, w.nice(8200 * w.m, True))


@story("honest", 8.0, 3.7, "Festival money for the village",
       "Bishnu Gurung works on a building site in Ajman and sends money home to Nepal every week. On the morning of the festival he pays nine relatives in a quarter of an hour, and five of them are new.", listed=False)
def _(w):
    p = w.person("Bishnu Gurung", bal=(1400, 1900), hour=8, spread=1, laptop=False, regular=1)
    fam = [w.num() for _ in range(4)]
    p.payees = fam
    p.regular = [[fam[0], w.nice(90 * w.m), 7, 1], [fam[1], w.nice(40 * w.m), 7, 1]]
    w.life(p, -49, 0, 2.5, adhoc=0.3, fresh=0)
    camp = w.ip()
    s = w.signin(p, 0, camp, p.phone)
    s.read(p.number)
    for n in fam + [w.num() for _ in range(5)]:
        if n not in fam:
            s.payee(n)
        s.pay(n, w.nice(w.r.uniform(25, 160) * w.m, False))


@story("honest", 13.1, 1, "A one-way ticket to Valencia",
       "Catalina Restrepo has moved from Medellin to Valencia for good and keeps her account. Over ten days the bank sees a new country, a new phone number, a new laptop, a new password and a first rent.", listed=False)
def _(w):
    p = w.person("Catalina Restrepo", bal=(8200, 10500), hour=2.5, spread=1.2)
    w.life(p, -40, -2, 4)
    p.home_net, p.mob_net = w.net(), w.net()
    p.home, p.hours = w.host(p.home_net), [13.5, 21]
    s = w.signin(p, 0, w.host(p.mob_net), p.phone)
    p.look(s, 2)
    s = w.signin(p, w.at(1, 11), p.home, p.phone)
    s.contact()
    new = w.dev()
    s = w.signin(p, w.at(3, 21), p.home, new, typos=2)
    s.password()
    n = w.num()
    s.payee(n)
    s.pay(n, 2550)
    p.laptop = new
    w.life(p, 4, 9, 4)
    s = w.signin(p, w.at(10, 18), p.home, new)
    m = w.num()
    s.payee(m)
    s.pay(m, 1240)


@story("honest", 17.0, 1, "The concert is off",
       "The singer is ill, so Declan Mulvey in Sligo must give back the money for forty-seven tickets. He types in one new account after another and sends each of them the price of one, two or four seats.", listed=False)
def _(w):
    p = w.person("Declan Mulvey", role="business", bal=(5200, 6400), hour=16, laptop=True)
    w.life(p, -35, 0, 3.5)
    s = w.signin(p, 0, p.home, p.laptop, pace="brisk")
    s.read(p.number)
    for i in range(47):
        n = w.num()
        s.payee(n, ok=i not in (12, 30))
        if i in (12, 30):
            s.payee(n)
        s.pay(n, 24 * w.r.choice([1, 2, 2, 2, 4]))
        s.wait(5, 40)
    s.read(p.number)


@story("honest", 15.2, 600, "Grilled fish at the music festival",
       "Awa Diouf sells grilled fish at a festival in Saint-Louis, Senegal, where every visitor shares the one free wifi. Seventy-five of them pay her small sums from the same address during the afternoon.", listed=False)
def _(w):
    g = w.person("Awa Diouf", role="business", bal=(100, 300), regular=2, laptop=False)
    w.life(g, -28, 0, 3)
    ip, t = w.ip(), 0.0
    for i in range(75):
        p = w.person(regular=1)
        if i < 40:
            w.light(p, 2)
        s = w.signin(p, t, ip, p.phone, typos=w.r.choice([0, 0, 0, 0, 1]), pace="brisk")
        if w.r.random() < 0.7:
            s.payee(g.number)
        s.pay(g.number, w.r.choice([1500, 2000, 2500, 3000, 4500]), life=True)
        t += w.r.expovariate(1 / 170)
    s = w.signin(g, t + 600, ip, g.phone)
    s.read(g.number)
    s.pay(g.payees[0], frac=0.7)


@story("honest", 14.4, 4.5, "Reading with the ears",
       "Yusof Hakimi of Ipoh is blind and a helper program moves through the bank's pages for him with perfectly even steps. It opens the same pages over and over, and today it also adds a payee and pays him.", listed=False)
def _(w):
    p = w.person("Yusof Hakimi", bal=(1900, 3000), hour=14, laptop=True, regular=2)
    tour = ["/home", p.number, "/home", "/payees", "/home", p.pages[3]]
    for d in range(-30, 0):
        if w.r.random() < 0.55:
            s = w.signin(p, w.at(d, w.r.gauss(14, 1.6)), p.home, p.laptop)
            for i in range(w.r.randint(9, 16)):
                s.read(tour[i % 6], gap=0)
                s.t += 2.5
            if w.r.random() < 0.4:
                s.pay(w.r.choice(p.payees), w.amt(10, 120))
    s = w.signin(p, 0, p.home, p.laptop)
    for i in range(70):
        s.read(tour[i % 6], gap=0)
        s.t += 2.5
    n = w.num()
    s.payee(n)
    s.t += 2.5
    s.pay(n, w.nice(340 * w.m))
    for i in range(12):
        s.read(tour[i % 6], gap=0)
        s.t += 2.5


@story("honest", 9.6, 4, "First day on the phones",
       "Bartosz Wilk starts today at a bank's call centre in Kielce, so his login has no past at all. With a colleague beside him he opens forty-five customers' accounts, some of them twice because he gets lost.", listed=False)
def _(w):
    old = w.person("Halina Gorska", role="staff")
    pool = w.deskwork(old, range(-26, 0), (6, 10))
    w.deskwork(old, range(1, 2), (6, 8), pool)
    p = w.person("Bartosz Wilk", role="staff")
    p.desk_ip = old.desk_ip.rsplit(".", 1)[0] + ".251"
    s = w.signin(p, 0, p.desk_ip, p.phone, typos=2)
    s.password()
    for _ in range(45):
        if w.r.random() < 0.8:
            s.other("/desk/next", gap=6)
        n = w.num()
        s.read(n)
        if w.r.random() < 0.3:
            s.read("/desk/help")
            s.read(n)
        s.wait(60, 620)


@story("honest", 16.3, 1, "Three equal parts",
       "Godelieve Maes in Leuven sold the family house and wants her three children to have their share while she is alive. In one afternoon she raises her limit and sends three very large payments to three new accounts.", listed=False)
def _(w):
    p = w.person("Godelieve Maes", bal=(286000, 300000), hour=15, laptop=True)
    w.life(p, -53, 0, 2.2, fresh=0.01)
    s = w.signin(p, 0, p.home, p.laptop, pace="slow")
    s.read(p.number)
    s.limit(270000)
    for _ in range(3):
        n = w.num()
        s.payee(n)
        s.pay(n, 85000)
    s.read(p.number)


@story("honest", 18.6, 1.7, "Down to zero every month",
       "Anahera Pohatu in Napier empties her account into savings on every payday, so that she cannot spend it. This month the savings account is a new one because the bank closed the old kind.", listed=False)
def _(w):
    p = w.person("Anahera Pohatu", bal=(150, 260), salary=0, hour=18, regular=1)
    p.regular = []
    old = w.num()
    p.payees = [old, w.num()]
    w.life(p, -52, 0, 3, adhoc=0.12, fresh=0)
    for d in (-42, -28, -14):
        w.credits.append((w.at(d, 17), p.login, 2310.4))
        s = w.signin(p, w.at(d, 18.5), p.home, p.phone)
        s.read(p.number)
        s.pay(old, frac=0.96)
    w.credits.append((-3000, p.login, 2310.4))
    s = w.signin(p, 0, p.home, p.phone)
    s.read(p.number)
    n = w.num()
    s.payee(n)
    s.pay(n, frac=0.97)


@story("honest", 7.4, 60, "Once a year the coffee is paid",
       "A farmers' group near Jimma sells its coffee once a year and is almost silent in between. Today it pays a hundred and ten farmers from a village office it has never used before.", listed=False)
def _(w):
    p = w.person("Tesfaye Bekele", role="business", bal=(82000, 90000), hour=10, regular=1, laptop=True)
    w.life(p, -55, 0, 0.8, adhoc=0.1, fresh=0)
    s = w.signin(p, 0, w.ip(), p.laptop, typos=1, pace="brisk")
    s.read(p.number)
    s.limit(w.nice(80000 * w.m, False))
    for i in range(110):
        n = w.num()
        s.payee(n)
        s.pay(n, w.nice(w.r.uniform(150, 1100) * w.m, True))
        if i % 20 == 19:
            s.wait(300, 1500)


@story("honest", 20.1, 380, "Half of it is mine",
       "Zsofia Balint in Szeged is separating from her husband, who knows her password. In one evening she changes the password and the phone number and moves half of the shared money to an account in her own name.", listed=False)
def _(w):
    p = w.person("Zsofia Balint", bal=(11000, 15000), hour=19.5, laptop=True)
    his = w.dev()
    w.life(p, -45, 0, 3)
    for d in (-31, -17, -6):
        s = w.signin(p, w.at(d, 22), p.home, his)
        p.look(s, 2)
    s = w.signin(p, 0, w.ip(), p.phone)
    s.read(p.number)
    s.password()
    s.contact()
    n = w.num()
    s.payee(n)
    s.pay(n, frac=0.5)
    for k in range(3):
        w.knock(7000 + 25 * k, p, p.home, his)


@story("honest", 8.4, 36, "Between two stations",
       "Kanya Srisai pays a new language school from the train in Bangkok while her phone jumps between station wifi and the mobile network. The school's page opens in another window of the phone, so the same session shows two addresses and two device names.", listed=False)
def _(w):
    p = w.person("Kanya Srisai", laptop=False, hour=8.3, spread=0.9, bal=(1500, 2600))
    w.life(p, -34, 0, 5)
    st = [w.ip() for _ in range(3)]
    for d in (-22, -15, -4):
        s = w.signin(p, w.at(d, 8.3), w.host(p.mob_net), p.phone)
        s.read(p.number)
        s.ip = w.r.choice(st)
        p.look(s, 2)
    s = w.signin(p, 0, w.host(p.mob_net), p.phone)
    mob = s.ip
    for k in range(9):
        s.ip = mob if k % 2 else st[k // 3]
        s.read(p.number if k % 3 == 0 else w.r.choice(p.pages))
    s.dev = w.dev()
    n = w.num()
    s.payee(n)
    s.ip = st[2]
    s.pay(n, w.nice(390 * w.m))
    s.dev, s.ip = p.phone, mob
    s.read(p.number)


@story("honest", 12.5, 4, "Approved from the airport",
       "A hotel builder in Doha needs two people for every payment, and one of them is waiting for a flight. She approves a very large first payment to a new marble supplier on a new tablet through the airport's wifi.", listed=False)
def _(w):
    a = w.person("Faisal Jaber", role="business", bal=(900000, 1200000), hour=11, regular=0, laptop=True)
    b = w.person("Ingrid Sommer", role="business", regular=0, hour=14, laptop=True)
    sup, k = [w.num() for _ in range(7)], 7700
    for d in range(-42, 0):
        if d % 7 in (4, 5) or w.r.random() < 0.4:
            continue
        k += 1
        s = w.signin(a, w.at(d, w.r.uniform(8.5, 11.5)), a.home, a.laptop)
        s.read(a.number)
        s.other(f"/orders/{k}/prepare")
        s = w.signin(b, w.at(d, w.r.uniform(12, 16)), b.home, b.laptop)
        s.read(f"/orders/{k}")
        s.pay(w.r.choice(sup), w.amt(2500, 60000), _from=a.login)
    n = w.num()
    s = w.signin(a, 0, a.home, a.laptop)
    s.payee(n)
    s.other(f"/orders/{k + 1}/prepare")
    s = w.signin(b, s.t + 1500, w.ip(), w.dev(), typos=2)
    s.read(f"/orders/{k + 1}")
    s.pay(n, w.nice(230000 * w.m, False), _from=a.login)


@story("honest", 1.6, 17, "On call when the machines went down",
       "Cash machines in Merida kept some customers' money tonight, and Ivan Olmedo of the bank is on call at home. Between half past one and four he opens the accounts of fifty-five people from outside the bank to put it right.", listed=False)
def _(w):
    p = w.person("Ivan Olmedo", role="staff")
    w.deskwork(p, range(-30, 0), (5, 8))
    lap = w.dev()
    s = w.signin(p, w.at(-23, 1.9) - 4000, p.home, lap)
    for _ in range(9):
        s.read(w.num())
        s.wait(40, 200)
    s = w.signin(p, 0, p.home, lap, typos=1)
    s.read("/incidents/current")
    for _ in range(55):
        n = w.num()
        s.read(n)
        if w.r.random() < 0.6:
            s.other("/incidents/current/refund")
        s.wait(20, 210)


@story("honest", 14.9, 1.4, "Four years of paper for the mortgage",
       "A lender in Winnipeg wants every statement Tyrell Baptiste has, for his own account and the one he shares with his wife. He opens ninety-six of them in number order as fast as the pages load.", listed=False)
def _(w):
    p = w.person("Tyrell Baptiste", laptop=True, hour=15)
    joint = w.num()
    p.pages += [joint, w.st(61_000 + 95), w.st(74_000 + 47)]
    w.life(p, -46, 0, 3.5)
    s = w.signin(p, 0, p.home, p.laptop, pace="brisk")
    s.read("/statements")
    for i in range(48):
        s.read(w.st(61_000 + 48 + i))
    s.read(joint)
    for i in range(48):
        s.read(w.st(74_000 + i), ok=i not in (0, 1))
    s.other("/logout")


# =====================================================================================================================
# BUILD AND CHECK
# =====================================================================================================================
FAKE = [ipaddress.ip_network(n) for n in ("192.0.2.0/24", "198.51.100.0/24", "203.0.113.0/24", "10.0.0.0/8", "198.18.0.0/15",
                                          "240.0.0.0/4", "100.64.0.0/10", "2001:db8::/32")]
LEAK = re.compile(r"attack|fraud|thief|steal|stolen|mule|evil|hack|honest|scam|victim|bot\b", re.I)


def check(stories):
    bad = []

    def need(cond, *msg):
        if not cond:
            bad.append(" ".join(map(str, msg)))

    ids = [s["id"] for s in stories]
    need(len(set(ids)) == len(ids), "ids repeat")
    need(ids == [f"a{i:02d}" for i in range(1, 51)] + [f"h{i:02d}" for i in range(1, 51)], "ids are not a01-a50, h01-h50")
    need(len({s["title"] for s in stories}) == len(stories), "titles repeat")
    for s in stories:
        i, ev, hf = s["id"], s["events"], s["harm_from"]
        need(set(s) == {"id", "kind", "title", "story", "harm_from", "events"}, i, "keys")
        need(s["kind"] == ("attack" if i[0] == "a" else "honest"), i, "kind")
        need(len(re.findall(r"[.?!](?:\s|$)", s["story"])) == 2, i, "story is not two sentences")
        need(3 < len(ev) <= 600, i, "has", len(ev), "events")
        need(all(a["t"] <= b["t"] for a, b in zip(ev, ev[1:])), i, "out of order")
        need(any(e["t"] == 0 for e in ev), i, "nothing at time 0")
        if s["kind"] == "attack":
            need(isinstance(hf, int) and 0 <= hf < len(ev), i, "harm_from", hf)
            if isinstance(hf, int) and 0 <= hf < len(ev):
                need(ev[hf]["ok"] is True and ev[hf]["t"] >= 0, i, "harm event did not succeed or lies in the past")
                need(ev[hf]["action"] in {"login", "read", "payment", "change_password", "add_payee"}, i, "harm action")
        else:
            need(hf is None, i, "harm_from must be null")
        open_sessions = {}
        for k, e in enumerate(ev):
            w = f"{i}[{k}]"
            need(set(e) <= set(FIELDS), w, "unknown field", set(e) - set(FIELDS))
            need(e["action"] in ACTIONS and e["role"] in {"customer", "business", "staff"}, w, "action or role")
            need(e["account"] and e["ok"] in (True, False, None), w, "account or ok")
            need(any(ipaddress.ip_address(e["ip"]) in n for n in FAKE if n.version == ipaddress.ip_address(e["ip"]).version), w, "ip", e["ip"])
            if e["action"] == "login":
                need(bool(e["session"]) == (e["ok"] is True), w, "session on login")
                if e["session"]:
                    need(e["session"] not in open_sessions, w, "session id repeats")
                    open_sessions[e["session"]] = e["account"]
            elif e["session"]:
                need(open_sessions.get(e["session"]) == e["account"], w, "session used without its login")
            if e["action"] == "payment":
                need(e.get("amount", 0) > 0 and e.get("to"), w, "payment without amount or to")
                need("balance" in e, w, "no balance")
                need(e["ok"] is not True or e["amount"] <= e.get("balance", 0) + 0.01, w, "paid more than the balance")
            if e["action"] == "add_payee":
                need(e.get("to"), w, "payee without to")
            if e["action"] == "change_limit":
                need(e.get("amount", 0) > 0, w, "limit without amount")
            if e["action"] in ("read", "other"):
                need(e.get("resource"), w, "no resource")
            need(not any(LEAK.search(str(e.get(f, ""))) for f in ("resource", "to", "device", "session", "account")), w, "a field tells the answer", e)
    return bad


def main():
    stories, extra, past = [], Counter(), Counter()
    for d in REG:
        w = World(d["id"], d["h0"], d["m"])
        d["fn"](w)
        events, harm = w.finish()
        stories.append({"id": d["id"], "kind": d["kind"], "title": d["title"], "story": d["text"],
                        "harm_from": harm if d["kind"] == "attack" else None, "events": events})
        extra[d["kind"]] += not d["listed"]
        past[d["kind"]] += min(e["t"] for e in events) <= -14 * DAY
    bad = check(stories)
    if extra["attack"] < 12 or extra["honest"] < 12:
        bad.append(f"too few kinds the brief does not list: {dict(extra)}")
    if bad:
        print(f"{len(bad)} problems")
        print("\n".join(bad[:40]))
        raise SystemExit(1)
    out = os.path.join(HERE, "final.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(stories, f, ensure_ascii=False, separators=(",", ":"))
    n = Counter(s["kind"] for s in stories)
    print(f"wrote {out}")
    for k in ("attack", "honest"):
        ev = [len(s["events"]) for s in stories if s["kind"] == k]
        print(f"{k}: {n[k]} stories, {extra[k]} of kinds not in the brief, {past[k]} with two weeks or more of history, "
              f"{sum(ev)} events ({min(ev)} to {max(ev)} per story)")
    print("checks passed: time order, unique ids, harm_from, sessions, balances, addresses, field names")


if __name__ == "__main__":
    main()
