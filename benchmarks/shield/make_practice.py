#!/usr/bin/env python3
"""Writes practice.json: 30 attack and 30 honest stories of events on an invented bank's website.
Standard library only, fixed seed. Every name, address and account number is made up."""
import json
import os
import random

R = random.Random(20261226)
DAY = 86400.0
MIN = 60.0
HOUR = 3600.0
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "practice.json")

ACTIONS = {"login", "read", "payment", "add_payee", "change_contact", "change_password", "change_limit", "other"}
FIELDS = ["t", "action", "account", "role", "session", "ip", "device", "ok", "resource", "amount", "to", "balance"]

FIRST = """maren tobias ilse rafik oona pietro salma jorun devika emeka lucia henrik yusuf brigid anselm noor
katya milo fenna obinna sorcha tariq wren isko paloma arvid zainab colm mirela dario hanne kwame leocadia
ruben tamsin osman freya nilufer bastian chiara edvin rosalind imani gustav petra samir elowen joaquin
vesna callum anika torben lalita marek sunniva idris beatriz aurel nadia finnian""".split()
LAST = """holt brandal okoro silvane marchetti duarte lindqvist varga achterberg nakul ferreira osei kestrel
rahmani tolland vesterby quill pascoe hadley moreau sandoval ibsen karimi thorne adeyemi wexford galvan
petrosyan lunde carrow mbeki strand halloran novik abara fontaine greaves zeller ostrom bellamy rautio
dimov ashdown castellan yilmaz birch hollis jansma koval merriman nyberg ortega prewitt ravel sable
tennant ulrich vance whitlock zimmer arden brook calder dunmore ember falk garrow hale""".split()
MAILS = ["mail.example", "post.example", "inbox.example", "letters.example"]
COMPANIES = """kiln-and-oak harbour-tiles greenfold-bakery northlight-joinery pebble-press tern-logistics
violet-cycles marlow-roofing saltmarsh-foods copper-lantern juniper-dental fjordline-parts alder-plumbing
brightwater-cafe quarry-lane-school thistle-gardens lowland-optics amber-yard-studio riverbend-vets
stonecrop-homes clementine-events redwing-couriers hollow-tree-books millrace-catering""".split()
TOWNS = ["eastmere", "norvik", "calden", "westry", "oldhaven", "brackley", "sundal", "ferrow"]

_used = {"ip": set(), "name": set(), "no": set(), "id": set(), "co": set()}


def _fresh(kind, make):
    while True:
        x = make()
        if x not in _used[kind]:
            _used[kind].add(x)
            return x


def new_ip():
    def make():
        if R.random() < 0.3:
            return "%s.%d" % (R.choice(["192.0.2", "198.51.100", "203.0.113"]), R.randint(2, 254))
        return "198.%d.%d.%d" % (R.choice([18, 19]), R.randint(0, 255), R.randint(2, 254))
    return _fresh("ip", make)


def cell_prefix():
    return "100.%d.%d" % (R.randint(64, 127), R.randint(0, 255))


def new_login():
    return _fresh("name", lambda: "%s.%s@%s" % (R.choice(FIRST), R.choice(LAST), R.choice(MAILS)))


def new_company():
    # more firms than names are needed, so a town is added
    return _fresh("co", lambda: "%s-%s" % (R.choice(COMPANIES), R.choice(TOWNS)))


def new_no():
    return _fresh("no", lambda: "%08d" % R.randint(20000000, 89999999))


def new_dev():
    return _fresh("id", lambda: "dv-%010x" % R.getrandbits(40))


def new_sid():
    return _fresh("id", lambda: "s-%012x" % R.getrandbits(48))


def month(back):
    y, m = 2026, 12 - back
    while m < 1:
        m += 12
        y -= 1
    return "%d-%02d" % (y, m)


def cents(x):
    return round(float(x), 2)


def small_amount():
    x = min(260.0, max(4.0, R.lognormvariate(3.4, 0.8)))
    return cents(x) if R.random() < 0.6 else float(max(5, round(x / 5) * 5))


class Story:
    def __init__(self, title, story, start=10.0, weekday=2):
        self.title, self.story = title, story
        self.start, self.weekday = start, weekday  # hour and weekday (0 = Monday) at t = 0
        self.events, self.income, self.harm_event = [], [], None

    def at(self, day, hour):
        return day * DAY + (hour - self.start) * HOUR

    def wd(self, day):
        return (self.weekday + day) % 7

    def ev(self, t, action, who, sid, ip, dev, ok=True, purse=None, frac=None, soft=False, **kw):
        e = {"t": round(t, 1), "action": action, "account": who.login, "role": who.role,
             "session": sid, "ip": ip, "device": dev, "ok": ok}
        e.update(kw)
        e["_purse"], e["_frac"], e["_soft"] = purse, frac, soft
        self.events.append(e)
        return e

    def harm(self, e):
        """Marks the first harmful event; later calls are ignored."""
        if self.harm_event is None or e["t"] < self.harm_event["t"]:
            self.harm_event = e
        return e

    def finish(self, sid, kind):
        self.events.sort(key=lambda e: e["t"])
        pay = sorted(self.income, key=lambda x: x[0])
        k = 0
        for e in self.events:
            while k < len(pay) and pay[k][0] <= e["t"]:
                pay[k][1]["bal"] += pay[k][2]
                k += 1
            if e["action"] != "payment":
                continue
            bal = e["_purse"]["bal"]
            if e["_frac"] is not None:
                e["amount"] = float(int(bal * e["_frac"]))
            if e["_soft"] and e["amount"] > bal * 0.8:
                e["amount"] = cents(max(3.0, bal * 0.2))
            e["amount"] = cents(e["amount"])
            e["balance"] = cents(bal)
            if e["ok"]:
                assert e["amount"] <= bal + 0.005, (sid, e)
                e["_purse"]["bal"] = bal - e["amount"]
        where = None
        if self.harm_event is not None:
            where = next(i for i, e in enumerate(self.events) if e is self.harm_event)
        rows = [{f: e[f] for f in FIELDS if f in e} for e in self.events]
        return {"id": sid, "kind": kind, "title": self.title, "story": self.story, "harm_from": where, "events": rows}


class Sess:
    """A signed-in session. Every act happens at self.t and then the clock moves on by a pause."""

    def __init__(self, who, t, ip, dev, think=(3, 45), sid=None):
        self.who, self.t, self.ip, self.dev, self.think = who, t, ip, dev, think
        self.sid = sid or new_sid()

    def _do(self, action, **kw):
        e = self.who.st.ev(self.t, action, self.who, self.sid, self.ip, self.dev, **kw)
        self.wait(*self.think)
        return e

    def wait(self, lo, hi=None):
        self.t += lo if hi is None else lo + (hi - lo) * R.betavariate(1.3, 3.2)
        return self

    def read(self, what=None, ok=True):
        return self._do("read", ok=ok, resource=what or self.who.no)

    def statement(self, back=0):
        return self.read("st-%s-%s" % (self.who.no, month(back)))

    def payee(self, to, ok=True):
        return self._do("add_payee", ok=ok, to=to)

    def pay(self, to, amount=None, frac=None, ok=True, soft=False, purse=None):
        return self._do("payment", ok=ok, to=to, amount=amount, frac=frac, soft=soft, purse=purse or self.who.purse)

    def contact(self, what="phone", ok=True):
        return self._do("change_contact", ok=ok, resource=what)

    def password(self, ok=True):
        return self._do("change_password", ok=ok)

    def limit(self, n, ok=True):
        return self._do("change_limit", ok=ok, amount=float(n))

    def other(self, what, ok=None):
        return self._do("other", ok=ok, resource=what)


class Person:
    def __init__(self, st, login=None, role="customer", bal=None, income=None, hours=None, rent=None, two=None):
        self.st, self.role = st, role
        self.login = login or new_login()
        self.no = new_no()
        self.home, self.cell = new_ip(), cell_prefix()
        self.dev = new_dev()
        self.dev2 = new_dev() if (R.random() < 0.4 if two is None else two) else None
        self.purse = {"bal": float(bal if bal is not None else R.randint(2100, 9200))}
        self.income = income if income is not None else R.randint(2300, 4300)
        self.rent = rent or float(R.randint(12, 26) * 50)
        self.landlord, self.power = new_no(), new_no()
        self.friends = [new_no() for _ in range(R.randint(2, 5))]
        self.hours = hours or R.sample([7.3, 8.2, 12.6, 17.8, 19.5, 21.2, 22.4], 2)
        self.off = R.randint(0, 29)

    def cell_ip(self):
        return "%s.%d" % (self.cell, R.randint(2, 254))

    def usual_place(self):
        r = R.random()
        if self.dev2 and r < 0.28:
            return self.home, self.dev2
        if r < 0.74:
            return self.home, self.dev
        return self.cell_ip(), self.dev

    def signin(self, t, ip=None, dev=None, wrong=0, pause=(5, 30), think=(3, 45)):
        ip = self.home if ip is None else ip
        dev = self.dev if dev is None else dev
        for _ in range(wrong):
            self.st.ev(t, "login", self, "", ip, dev, ok=False)
            t += R.uniform(*pause)
        self.st.ev(t, "login", self, "", ip, dev, ok=True)
        return Sess(self, t + R.uniform(0.6, 2.5), ip, dev, think)

    def visit(self, t, due=(), brief=False, pay=0.3, ip=None, dev=None):
        a, b = self.usual_place()
        s = self.signin(t, ip or a, dev or b, wrong=1 if R.random() < 0.06 else 0)
        s.read()
        if not brief:
            if R.random() < 0.4:
                s.statement(R.choice([0, 0, 1, 2]))
            if R.random() < 0.2:
                s.read(R.choice(["/cards", "/payees", "/help", "/offers", "/settings", "/standing-orders"]))
        for to, amount in due:
            s.pay(to, amount, soft=True)
        if R.random() < pay:
            if R.random() < 0.08:
                someone = new_no()
                s.payee(someone)
                self.friends.append(someone)
                s.pay(someone, small_amount(), soft=True)
            else:
                s.pay(R.choice(self.friends), small_amount(), soft=True)
        if not brief and R.random() < 0.25:
            s.other("/logout")
        return s

    def live(self, d0, d1, per_week=3.5, brief=False, pay=0.3, bills=True):
        """Ordinary life from day d0 up to, not including, day d1."""
        for d in range(d0, d1):
            dom = (d + self.off) % 30
            if dom == 25:
                self.st.income.append((self.st.at(d, 6), self.purse, self.income))
            due = []
            if bills and dom == 1:
                due.append((self.landlord, self.rent))
            if bills and dom == 12:
                due.append((self.power, float(R.randint(48, 96))))
            if R.random() < 0.03:
                self.home = self.home.rsplit(".", 1)[0] + ".%d" % R.randint(2, 254)
            n = (R.random() < per_week / 7) + (R.random() < per_week / 60)
            if due:
                n = max(n, 1)
            for k in range(n):
                self.visit(self.st.at(d, R.choice(self.hours) + R.gauss(0, 0.6)), due if k == 0 else (), brief, pay)
        return self

    def past(self, visits, weeks=4, pay=0.5):
        """A thin history for stories with many people: a few short visits over the past weeks."""
        for d in sorted(R.sample(range(-7 * weeks, 0), visits)):
            self.visit(self.st.at(d, R.choice(self.hours) + R.gauss(0, 0.6)), brief=True, pay=pay)
        return self


class Firm(Person):
    def __init__(self, st, login=None, bal=None, income=None, suppliers=6, bill=(180, 3200)):
        name = login or "office@%s.example" % new_company()
        super().__init__(st, name, "business", bal or R.randint(38000, 90000), income or 34000, two=True)
        self.suppliers = [(new_no(), R.uniform(*bill)) for _ in range(suppliers)]
        self.hours = [9.4, 11.2, 14.5, 16.1]

    def usual_place(self):
        return self.home, (self.dev if R.random() < 0.75 else self.dev2)

    def live(self, d0, d1, per_week=4.0, bills=2, **_):
        for d in range(d0, d1):
            if (d + self.off) % 30 in (3, 18):
                self.st.income.append((self.st.at(d, 6), self.purse, self.income / 2))
            if self.st.wd(d) > 4 or R.random() > per_week / 5:
                continue
            a, b = self.usual_place()
            s = self.signin(self.st.at(d, R.choice(self.hours) + R.gauss(0, 0.5)), a, b, wrong=int(R.random() < 0.05))
            s.read()
            if R.random() < 0.35:
                s.statement(R.choice([0, 1]))
            for to, usual in R.sample(self.suppliers, R.randint(0, bills)):
                s.pay(to, cents(usual * R.uniform(0.7, 1.35)), soft=True)
        return self


class Worker(Person):
    def __init__(self, st, office=None):
        first, last = R.choice(FIRST), R.choice(LAST)
        login = _fresh("name", lambda: "%s.%s%d@branch.example" % (first[0], last, R.randint(1, 99)))
        super().__init__(st, login, "staff", two=False)
        self.office = office or "10.%d.%d" % (R.randint(2, 60), R.randint(1, 250))
        self.home = "%s.%d" % (self.office, R.randint(10, 240))

    def workday(self, d, n, begin=8.8, end=16.8, regulars=(), change=0.08, statements=0.35):
        st = self.st
        s = self.signin(st.at(d, begin + R.uniform(-0.1, 0.25)), wrong=int(R.random() < 0.08), think=(5, 70))
        first = s.t
        slots = sorted(R.uniform(first + 60, st.at(d, end)) for _ in range(n))
        for t in slots:
            s.t = max(s.t, t)
            c = R.choice(regulars) if regulars and R.random() < 0.3 else new_no()
            s.read(c)
            if R.random() < statements:
                s.read("st-%s-%s" % (c, month(R.choice([0, 1, 2]))))
            if R.random() < change:
                s.contact("%s/%s" % (c, R.choice(["phone", "address", "email"])))
        return s

    def live(self, d0, d1, n=7, **kw):
        for d in range(d0, d1):
            if self.st.wd(d) <= 4 and R.random() < 0.95:
                self.workday(d, max(1, int(R.gauss(n, 2))), **kw)
        return self


# ------------------------------------------------------------------ attacks
def a01():
    st = Story("Fast password guessing on one customer",
               "A program tries nearly two hundred passwords on one customer in about two minutes. One of them is right and it goes straight for the money.", 14.2)
    p = Person(st, bal=6100).live(-42, 0)
    ip, t = new_ip(), 0.0
    for _ in range(186):
        st.ev(t, "login", p, "", ip, "", ok=False)
        t += R.uniform(0.35, 0.95)
    st.harm(st.ev(t, "login", p, "", ip, "", ok=True))
    s = Sess(p, t + 0.8, ip, "", think=(0.5, 2))
    s.read(); s.read("/payees")
    m = new_no()
    s.payee(m); s.pay(m, frac=0.93)
    return st


def a02():
    st = Story("One common password tried on many customers",
               "The same weak password is tried once on each of 260 customers from three addresses. A handful of people really use it, and their accounts are opened.", 11.0)
    people = [Person(st).past(4) for _ in range(16)]
    names = [Person(st) for _ in range(244)] + people
    R.shuffle(names)
    weak = set(id(x) for x in R.sample(people, 4))
    while id(names[0]) in weak or any(id(x) in weak for x in names[:55]):
        R.shuffle(names)
    ips, t = [new_ip() for _ in range(3)], 0.0
    for i, p in enumerate(names):
        ip = ips[i % 3]
        hit = id(p) in weak
        e = st.ev(t, "login", p, "", ip, "", ok=hit)
        if hit:
            st.harm(e)
            s = Sess(p, t + 1.1, ip, "", think=(0.6, 2.5))
            s.read(); s.statement(0)
        t += R.uniform(1.6, 4.2)
    for p in people[:6]:
        p.visit(R.uniform(50, 700), brief=True)
    return st


def a03():
    st = Story("One password, hundreds of addresses, one try each",
               "Over six hours 290 customers each get one wrong login from an address nobody has seen before. Between them ordinary customers sign in as usual, and a few of the strange tries are right.", 9.0)
    people = [Person(st).past(3) for _ in range(24)]
    names = [Person(st) for _ in range(270)] + people[:20]
    hits = people[:4]
    R.shuffle(names)
    names = [p for p in names if p not in hits]
    for h, spot in zip(hits, (84, 141, 203, 262)):
        names.insert(spot, h)
    t = 0.0
    for p in names:
        ip, dv = new_ip(), new_dev() if R.random() < 0.7 else ""
        hit = p in hits
        e = st.ev(t, "login", p, "", ip, dv, ok=hit)
        if hit:
            st.harm(e)
            s = Sess(p, t + R.uniform(2, 6), ip, dv)
            s.read()
        t += R.expovariate(1 / 74.0) + 3
    for p in people[8:]:
        p.visit(R.uniform(200, 6 * HOUR), brief=True)
    return st


def a04():
    st = Story("Leaked logins from another website, tried slowly",
               "A list of names and passwords stolen from a shop is tried here over two days, each from its own address with human pauses. About one in twelve works, and the richest account is emptied the next evening.", 13.0)
    people = [Person(st, bal=R.randint(1500, 14000)).past(4) for _ in range(34)]
    order = [Person(st) for _ in range(62)] + people[:28]
    R.shuffle(order)
    hits = R.sample(people[:28], 7)
    t, opened = 0.0, []
    for p in order:
        ip, dv = new_ip(), new_dev()
        good = p in hits
        e = st.ev(t, "login", p, "", ip, dv, ok=good)
        if good:
            st.harm(e)
            opened.append(p)
            s = Sess(p, t + R.uniform(2, 5), ip, dv)
            s.read()
            if R.random() < 0.6:
                s.read("/payees")
        elif R.random() < 0.25:
            st.ev(t + R.uniform(8, 30), "login", p, "", ip, dv, ok=False)
        t += R.uniform(6, 34) * MIN if R.random() < 0.85 else R.uniform(2, 5) * HOUR
    rich = max(opened, key=lambda p: p.purse["bal"])
    s = rich.signin(t + 9 * HOUR, new_ip(), new_dev())
    s.read()
    m = new_no()
    s.payee(m); s.pay(m, frac=0.88)
    for p in people[28:]:
        p.visit(R.uniform(0, 1.5 * DAY), brief=True)
    return st


def a05():
    st = Story("Three guesses a day for three weeks",
               "Someone tries two or three passwords a day on one customer, always from a new address and never enough to lock the account. After nineteen days a guess is right, and two days later the money goes.", 10.0)
    p = Person(st, bal=8800).live(-49, 0, per_week=4)
    p.live(0, 21, per_week=4)
    for d in range(19):
        ip, dv = new_ip(), new_dev()
        t = st.at(d, R.uniform(11, 23))
        for _ in range(R.choice([2, 3, 3])):
            st.ev(t, "login", p, "", ip, dv, ok=False)
            t += R.uniform(20, 160)
    t, ip, dv = st.at(19, 15.4), new_ip(), new_dev()
    st.ev(t, "login", p, "", ip, dv, ok=False)
    st.harm(st.ev(t + 48, "login", p, "", ip, dv, ok=True))
    s = Sess(p, t + 51, ip, dv)
    s.read(); s.statement(0)
    s = p.signin(st.at(21, 20.7), new_ip(), dv)
    m = new_no()
    s.read(); s.payee(m); s.pay(m, frac=0.7)
    return st


def a06():
    st = Story("Stolen login, emptied in four minutes",
               "A customer typed the password into a fake page. Minutes later someone signs in from a new device, adds a payee and takes almost everything in three payments.", 18.5)
    p = Person(st, bal=11200).live(-38, 0)
    s = p.signin(0, new_ip(), new_dev(), think=(4, 22))
    s.read(); s.read("/payees")
    a, b = new_no(), new_no()
    s.payee(a)
    st.harm(s.pay(a, frac=0.45))
    s.payee(b); s.pay(b, frac=0.7); s.pay(a, frac=0.9)
    return st


def a07():
    st = Story("Stolen login that takes ten days",
               "Someone with the right password only looks around at first, comes back three days later to add a payee, and waits again. The real customer keeps using the account in between.", 20.0)
    p = Person(st, bal=13400).live(-52, 0, per_week=3)
    p.live(0, 11, per_week=3)
    dv, net, m = new_dev(), new_ip().rsplit(".", 1)[0], new_no()
    ip = lambda: "%s.%d" % (net, R.randint(2, 254))
    s = p.signin(0, ip(), dv)
    s.read(); s.statement(0); s.statement(1)
    s = p.signin(st.at(3, 21.1), ip(), dv)
    s.read(); s.payee(m); s.other("/logout")
    s = p.signin(st.at(5, 19.3), ip(), dv)
    s.read(); st.harm(s.pay(m, 25.0))
    s = p.signin(st.at(10, 20.4), ip(), dv)
    s.read(); s.pay(m, 4800.0); s.wait(60, 200); s.pay(m, 4650.0)
    return st


def a08():
    st = Story("Phone number changed first",
               "A stranger with the password changes the phone number and then does nothing for a day and a half. Then the password is changed too, the real customer is locked out, and the savings leave.", 12.3)
    p = Person(st, bal=9700).live(-45, 0)
    dv, ip = new_dev(), new_ip()
    s = p.signin(0, ip, dv)
    s.read(); s.read("/settings"); s.contact("phone")
    p.visit(st.at(0, 19.5), brief=True, pay=0)
    s = p.signin(st.at(1, 22.6), ip, dv)
    s.password(); s.contact("email"); s.read()
    for k in range(3):
        st.ev(st.at(2, 7.6) + k * 21.0, "login", p, "", p.home, p.dev, ok=False)
    s = p.signin(st.at(2, 8.4), new_ip(), dv)
    m = new_no()
    s.read(); s.payee(m); st.harm(s.pay(m, 3900.0)); s.pay(m, 3950.0)
    return st


def a09():
    st = Story("Many payments just under a thousand",
               "The bank asks more questions above 1,000, so the thief sends fifteen payments a little below it. They go to three new accounts over an afternoon with pauses like a person's.", 13.1)
    p = Person(st, bal=17800).live(-40, 0)
    s = p.signin(0, new_ip(), new_dev(), think=(20, 160))
    s.read()
    ms = [new_no() for _ in range(3)]
    for m in ms:
        s.payee(m)
    for k in range(15):
        e = s.pay(ms[k % 3] if k > 2 else ms[0], float(R.randint(936, 995)))
        st.harm(e)
        s.wait(120, 900)
        if R.random() < 0.2:
            s.read()
    return st


def a10():
    st = Story("Walking through account numbers in order",
               "A signed-in customer finds that the website shows any account when its number is typed into the address. A program then opens four hundred of them one after another.", 15.0)
    p = Person(st).live(-30, 0, per_week=3)
    s = p.signin(0, think=(0.15, 0.5))
    s.read()
    base, seen = int(p.no) + 1, 0
    for k in range(410):
        found = R.random() < 0.86
        e = s.read("%08d" % (base + k), ok=found)
        seen += found
        if found and seen == 20:
            st.harm(e)
    return st


def a11():
    st = Story("Strangers' statements in random order, slowly",
               "An account opened a month ago for this purpose behaves normally, then starts opening other people's statements a few at a time. It takes five days, changes address often and never hurries.", 9.5)
    p = Person(st, bal=1900).live(-31, 0, per_week=4)
    p.live(0, 5, per_week=4)
    seen, count = [], 0
    for d in range(5):
        for h in sorted(R.sample([9.7, 11.4, 13.2, 15.8, 18.3, 20.9, 22.2], 3)):
            s = p.signin(st.at(d, h + R.uniform(0, 0.5)), new_ip(), R.choice([p.dev, p.dev, new_dev()]), think=(18, 220))
            s.read()
            for _ in range(R.randint(6, 10)):
                ok = R.random() < 0.8
                seen.append((s.read("st-%s-%s" % (new_no(), month(R.randint(0, 6))), ok=ok), ok))
    for e, ok in sorted(seen, key=lambda x: x[0]["t"]):
        count += ok
        if ok and count == 20:
            st.harm(e)
    return st


def a12():
    st = Story("Twenty-four hijacked customers, one collecting account",
               "Over two days twenty-four customers who do not know each other each add the same new payee and pay it. Every sign-in uses a right password, a fresh address and a fresh device.", 10.5)
    m = new_no()
    people = [Person(st, bal=R.randint(1400, 8200)).past(4, weeks=5) for _ in range(24)]
    others = [Person(st).past(3, weeks=5) for _ in range(10)]
    t = 0.0
    for p in people:
        s = p.signin(t, new_ip(), new_dev())
        s.read()
        if R.random() < 0.4:
            s.statement(0)
        s.payee(m)
        st.harm(s.pay(m, frac=R.uniform(0.35, 0.8)))
        t += R.uniform(20, 210) * MIN
    for p in others:
        p.visit(R.uniform(0, 1.8 * DAY), brief=True)
    return st


def a13():
    st = Story("A copied session in the middle of a visit",
               "A customer is reading statements at home when a second place starts using the same signed-in session, cookies and all. Both go on side by side until the copy adds a payee and pays.", 19.2)
    p = Person(st, bal=10300, two=True).live(-44, 0)
    s = p.signin(0, p.home, p.dev2, think=(25, 110))
    s.read(); s.statement(0); s.statement(1)
    x = Sess(p, s.t + 20, new_ip(), p.dev2, think=(15, 60), sid=s.sid)
    x.read(); x.read("/payees")
    for back in (2, 3, 4, 5, 6):
        s.statement(back)
    m = new_no()
    x.payee(m); st.harm(x.pay(m, 2750.0)); x.pay(m, 2600.0)
    s.read("/cards"); s.other("/logout")
    return st


def a14():
    st = Story("A bank worker's login used at night from outside",
               "A branch worker's password was stolen, and at two in the morning somebody uses it over the remote entrance. They open customer after customer, mostly those with large savings.", 2.1)
    w = Worker(st)
    w.live(-28, 0, n=6)
    s = w.signin(0, new_ip(), new_dev(), think=(9, 60))
    for k in range(74):
        e = s.read(new_no())
        if k == 19:
            st.harm(e)
        if R.random() < 0.3:
            s.read("st-%s-%s" % (e["resource"], month(0)))
        if k == 38:
            s.wait(900, 1500)
    return st


def a15():
    st = Story("Limits raised step by step",
               "Someone with a stolen login raises the payment limit on Monday and again on Tuesday. On Wednesday one large payment goes to an account added minutes earlier.", 17.0, weekday=0)
    p = Person(st, bal=26500).live(-56, 0, per_week=2.5)
    dv, ip = new_dev(), new_ip()
    s = p.signin(0, ip, dv); s.read(); s.read("/settings"); s.limit(5000)
    s = p.signin(st.at(1, 17.9), ip, dv); s.read(); s.limit(20000)
    p.visit(st.at(1, 21.4), brief=True, pay=0)
    s = p.signin(st.at(2, 16.2), new_ip(), dv); s.read()
    m = new_no()
    s.payee(m); s.wait(200, 500); st.harm(s.pay(m, 18400.0))
    return st


def a16():
    st = Story("New suppliers that do not exist",
               "A joinery's bank login is stolen and the thief pays five made-up suppliers over three working days. The amounts look like ordinary invoices and are sent in office hours.", 10.2, weekday=1)
    f = Firm(st).live(-50, 0)
    f.live(0, 3)
    dv, net = new_dev(), new_ip()
    for d, n in ((0, 2), (1, 1), (2, 2)):
        s = f.signin(st.at(d, R.uniform(10.3, 15.8)), net, dv)
        s.read()
        if d == 0:
            s.statement(0); s.statement(1)
        for _ in range(n):
            m = new_no()
            s.payee(m); s.wait(30, 200)
            st.harm(s.pay(m, cents(R.uniform(2140, 9870))))
    return st


def a17():
    st = Story("A caller steering the customer's own phone",
               "A caller who says they are from the bank talks a customer into installing a helper app and then works the phone from afar. Phone and home network are the usual ones, but the payee is new.", 11.3)
    p = Person(st, bal=22600, hours=[10.2, 15.5], two=False, income=2100).live(-55, 0, per_week=2)
    s = p.signin(0, wrong=1, think=(12, 90))
    s.read(); s.read("/settings"); s.wait(200, 500)
    m = new_no()
    s.payee(m); s.limit(10000); s.wait(100, 400)
    st.harm(s.pay(m, 4900.0)); s.wait(300, 900); s.read(); s.pay(m, 8700.0)
    return st


def a18():
    st = Story("Phone numbers swapped from the bank's own desk",
               "Bad software on a bank worker's computer changes the phone numbers of seven older customers during normal desk work. Over the next days those customers' passwords are reset and their money is sent away.", 9.0, weekday=1)
    w = Worker(st)
    w.live(-24, 0, n=6)
    old = [Person(st, bal=R.randint(9000, 42000), hours=[10.1, 14.8], income=1900).past(4, weeks=6) for _ in range(7)]
    for d in range(3):
        s = w.workday(d, 7)
        for c in old[d * 3:d * 3 + 3]:
            x = Sess(w, st.at(d, R.uniform(10, 16)), w.home, w.dev, think=(6, 30), sid=s.sid)
            x.read(c.no); x.contact("%s/phone" % c.no)
    for k, c in enumerate(old):
        t, ip, dv = st.at(1 + k // 2, 18 + (k % 2) * 2.3) + R.uniform(0, 1500), new_ip(), new_dev()
        st.ev(t, "change_password", c, "", ip, dv, ok=True)
        s = c.signin(t + R.uniform(30, 90), ip, dv)
        m = new_no()
        s.read(); s.payee(m); st.harm(s.pay(m, frac=R.uniform(0.3, 0.6)))
    return st


def a19():
    st = Story("Quiet guessing on a whole firm",
               "Eight people at one firm have bank logins, and each gets a wrong try or two a day from an ordinary home address. After eleven days one guess is right and the reader copies the statements.", 8.5, weekday=0)
    co = new_company()
    team = []
    office = new_ip()
    for _ in range(8):
        f = Firm(st, "%s@%s.example" % (R.choice(FIRST), co))
        while f.login in [x.login for x in team]:
            f.login = "%s@%s.example" % (R.choice(FIRST), co)
        f.home = office
        team.append(f)
    for f in team:
        f.live(-28, 0, per_week=1.5, bills=1)
        f.live(0, 11, per_week=1.5, bills=1)
    for d in range(11):
        for f in team:
            for _ in range(R.choice([1, 1, 2])):
                st.ev(st.at(d, R.uniform(8.6, 21.5)), "login", f, "", new_ip(), new_dev(), ok=False)
    f, t, ip, dv = team[5], st.at(11, 12.7), new_ip(), new_dev()
    st.harm(st.ev(t, "login", f, "", ip, dv, ok=True))
    s = Sess(f, t + 3, ip, dv)
    s.read()
    for back in range(7):
        s.statement(back)
    return st


def supplier_history(st):
    f = Firm(st, suppliers=5)
    main, usual = new_no(), 7420.0
    f.live(-54, 0)
    for d in (-49, -35, -21, -7):
        s = f.signin(st.at(d, 10.6 + R.uniform(-0.6, 0.9)))
        s.read(); s.pay(main, cents(usual * R.uniform(0.94, 1.07)))
    return f, usual


def a20():
    st = Story("The big supplier's account number is swapped",
               "A firm pays one supplier about the same sum every second week. With a stolen password somebody adds a new account under the supplier's name and pays the next invoice there, on the usual day.", 10.4)
    f, usual = supplier_history(st)
    ip, dv = f.home.rsplit(".", 1)[0] + ".%d" % R.randint(2, 254), new_dev()
    s = f.signin(-2 * DAY + 5400, ip, dv); s.read(); s.statement(0); s.statement(1)
    s = f.signin(0, ip, dv); s.read()
    m = new_no()
    s.payee(m); s.wait(60, 400); st.harm(s.pay(m, cents(usual * 1.02)))
    return st


def a21():
    st = Story("Six wages sent to the wrong people",
               "Two days before payday somebody with the payroll login quietly adds six new accounts. On payday the usual list is paid, but six of the twenty-four wages go to those accounts.", 18.4, weekday=1)
    f = Firm(st, bal=160000, income=90000)
    staff = [(new_no(), cents(R.uniform(1650, 3900))) for _ in range(24)]
    f.live(-56, 0, per_week=3)

    def run(day, rows, ip, dv, bad=()):
        s = f.signin(st.at(day, 9.7), ip, dv, think=(1.2, 6))
        s.read()
        for to, w in rows:
            e = s.pay(to, w)
            if to in bad:
                st.harm(e)
    run(-54, staff, f.home, f.dev)
    run(-26, staff, f.home, f.dev)
    ip, dv = new_ip(), new_dev()
    s = f.signin(0, ip, dv); s.read(); s.read("/payees")
    new = [new_no() for _ in range(6)]
    for m in new:
        s.payee(m)
    rows = list(staff)
    for m, k in zip(new, R.sample(range(4, 24), 6)):
        rows[k] = (m, rows[k][1])
    run(2, rows, ip, dv, set(new))
    return st


def a22():
    st = Story("A thief who copies the customer's habits",
               "Bad software copied the customer's cookies, and the thief signs in at the customer's usual evening hour from the same town. Payments to one new person start tiny and grow over twelve days.", 20.6)
    p = Person(st, bal=9400, hours=[20.8, 21.7], two=False).live(-50, 0, per_week=4)
    p.live(0, 13, per_week=3)
    net, m = new_ip().rsplit(".", 1)[0], new_no()
    for k, (d, amount) in enumerate([(0, 40.0), (2, 65.0), (5, 180.0), (8, 460.0), (10, 1350.0), (12, 3100.0)]):
        s = p.signin(st.at(d, 20.8 + R.uniform(-0.2, 0.9)), "%s.%d" % (net, R.randint(2, 254)), p.dev)
        s.read()
        if k == 0:
            s.payee(m)
        st.harm(s.pay(m, amount))
    return st


def a23():
    st = Story("An accountant's login used to read other companies",
               "A bookkeeper may see twelve client companies, and the bank's website forgets to check that list. A thief with the bookkeeper's password opens other firms' statements between the bookkeeper's own working hours.", 9.1, weekday=0)
    b = Firm(st, "desk@%s.example" % new_company())
    clients = [new_no() for _ in range(12)]

    def work(d):
        s = b.signin(st.at(d, R.uniform(9, 14)))
        for c in R.sample(clients, R.randint(3, 6)):
            s.read(c); s.read("st-%s-%s" % (c, month(R.choice([0, 1]))))
    for d in range(-35, 5):
        if st.wd(d) <= 4 and R.random() < 0.8:
            work(d)
    dv, n = new_dev(), 0
    for d in range(5):
        for h in (7.2, 12.8, 17.6):
            s = b.signin(st.at(d, h + R.uniform(0, 0.8)), new_ip(), dv, think=(14, 130))
            for _ in range(R.randint(6, 9)):
                e = s.read("st-%s-%s" % (new_no(), month(R.choice([0, 1, 2]))))
                n += 1
                if n == 20:
                    st.harm(e)
    return st


def a24():
    st = Story("Many small accounts share one big copying job",
               "Forty accounts opened over the past weeks with invented people each look at a few strangers' accounts and stop. No single one does much, but together they copy a long list.", 8.0)
    people = []
    for _ in range(40):
        p = Person(st, bal=R.randint(20, 300))
        for d in sorted(R.sample(range(-24, 0), 2)):
            s = p.signin(st.at(d, R.uniform(8, 22)))
            s.read()
            if R.random() < 0.5:
                s.pay(R.choice(p.friends), float(R.randint(1, 12)))
        people.append(p)
    n, rows = 0, []
    for p in people:
        s = p.signin(R.uniform(0, 14 * HOUR), think=(8, 75))
        s.read()
        for _ in range(R.randint(3, 6)):
            rows.append(s.read(new_no()))
    for e in sorted(rows, key=lambda e: e["t"]):
        n += 1
        if n == 20:
            st.harm(e)
    return st


def a25():
    st = Story("Tricked on the first day",
               "Somebody opens a first account in the morning and gets a fake welcome message at lunch. By evening a stranger signs in, changes the password and takes the opening deposit.", 9.3)
    p = Person(st, bal=2400, two=False)
    s = p.signin(0); s.read(); s.contact("email"); s.read("/cards"); s.payee(p.landlord)
    s = p.signin(st.at(0, 12.9), p.cell_ip()); s.read()
    s = p.signin(st.at(0, 17.8), new_ip(), new_dev()); s.read(); s.password()
    m = new_no()
    s.payee(m); st.harm(s.pay(m, 2350.0))
    return st


def a26():
    st = Story("Guessing the reset code",
               "The forgotten-password page asks for a short code, and a program guesses it for forty-five customers in turn, a few tries each. After three hours one code is right and that customer gets a new password they never chose.", 21.0)
    people = [Person(st, bal=R.randint(2500, 9000)).past(3, weeks=6) for _ in range(28)]
    targets = people[:25] + [Person(st) for _ in range(20)]
    rows = [p for p in targets for _ in range(4)]
    R.shuffle(rows)
    lucky, t = people[7], 0.0
    for p in rows:
        st.ev(t, "change_password", p, "", new_ip(), "" if R.random() < 0.4 else new_dev(), ok=False)
        t += R.uniform(15, 105)
    ip, dv = new_ip(), new_dev()
    st.harm(st.ev(t, "change_password", lucky, "", ip, dv, ok=True))
    s = lucky.signin(t + 35, ip, dv)
    m = new_no()
    s.read(); s.payee(m); s.pay(m, frac=0.85)
    for p in people[25:]:
        p.visit(R.uniform(0, 3 * HOUR), brief=True)
    return st


def a27():
    st = Story("One gang, fifteen customers, no shared account",
               "A gang works through fifteen stolen logins over three days, changing address each time but reusing a few phones. Each victim's phone number is changed and each pays a different new account.", 11.0)
    people = [Person(st, bal=R.randint(2600, 15000)).past(5, weeks=7) for _ in range(15)]
    phones = [new_dev() for _ in range(5)]
    t = 0.0
    for k, p in enumerate(people):
        dv = phones[k % 5]
        s = p.signin(t, new_ip(), dv, wrong=int(R.random() < 0.2))
        s.read(); s.contact("phone")
        s2 = p.signin(t + R.uniform(3, 14) * HOUR, new_ip(), dv)
        m = new_no()
        s2.read(); s2.payee(m); st.harm(s2.pay(m, frac=R.uniform(0.4, 0.85)))
        t += R.uniform(2, 6.5) * HOUR
    return st


def a28():
    st = Story("An unlocked phone snatched on a night out",
               "A phone is grabbed from its owner's hand while the bank app is open. The thieves change the password, raise the limit and send four payments before midnight.", 23.1, weekday=5)
    p = Person(st, bal=7900, hours=[12.7, 22.6], two=False).live(-47, 0, per_week=6)
    s = p.signin(0, p.cell_ip(), think=(6, 40)); s.read(); s.pay(p.friends[0], 22.5)
    x = Sess(p, s.t + 500, p.cell_ip(), p.dev, think=(6, 45), sid=s.sid)
    x.read(); x.password(); x.limit(8000)
    a, b = new_no(), new_no()
    x.payee(a); st.harm(x.pay(a, 1900.0)); x.pay(a, 1900.0)
    x.payee(b); x.pay(b, 1500.0); x.pay(b, frac=0.8)
    return st


def broker_history(p, st, account, days):
    for d in days:
        s = p.signin(st.at(d, R.choice(p.hours) + R.gauss(0, 0.4)), *p.usual_place())
        s.read(); s.pay(account, float(R.choice([50, 75, 100, 150])))


def a29():
    st = Story("Money sent to a payee the customer already has",
               "The customer has paid small sums to a coin exchange for weeks, and the thief holds that exchange login too. So no new payee is needed, only three much larger payments over two days.", 21.5)
    p = Person(st, bal=9900).live(-50, 0)
    ex = new_no()
    broker_history(p, st, ex, (-46, -38, -29, -22, -13, -6))
    dv, ip = new_dev(), new_ip()
    for d, h, a in ((0, 21.5, 1900.0), (1, 7.8, 2300.0), (1, 22.0, 2450.0)):
        s = p.signin(st.at(d, h), ip, dv)
        s.read(); st.harm(s.pay(ex, a))
    return st


def a30():
    st = Story("Three extra customers a day",
               "A program hidden on a bank worker's computer opens three or four extra customers a day while the worker serves people. It uses the worker's own session, and after three weeks it has a list worth selling.", 8.6, weekday=0)
    w = Worker(st)
    regular = [new_no() for _ in range(25)]
    w.live(-28, 0, n=6, regulars=regular)
    extra = []
    for d in range(0, 19):
        if st.wd(d) > 4:
            continue
        s = w.workday(d, max(3, int(R.gauss(6, 1.5))), regulars=regular)
        for _ in range(R.choice([3, 3, 4])):
            x = Sess(w, st.at(d, R.uniform(9.3, 16.5)), w.home, w.dev, sid=s.sid)
            extra.append(x.read(new_no()))
    extra.sort(key=lambda e: e["t"])
    st.harm(extra[19])
    return st


# ------------------------------------------------------------------ honest
def h01():
    st = Story("A new phone",
               "A customer sets up a new phone, mistypes the password twice and pays a friend. The next day they buy a used sofa from a stranger.", 18.2)
    p = Person(st, bal=5200).live(-44, 0)
    dv = new_dev()
    s = p.signin(0, dev=dv, wrong=2); s.read(); s.read("/settings"); s.pay(p.friends[0], 320.0)
    s = p.signin(st.at(1, 19.0), p.cell_ip(), dv); s.read()
    m = new_no()
    s.payee(m); s.pay(m, 1150.0)
    return st


def h02():
    st = Story("Ten days abroad",
               "A customer travels and signs in from hotels, cafes and a borrowed lobby computer. They pay a guide and a guesthouse they had never paid before.", 15.0)
    p = Person(st, bal=6800).live(-50, 0)
    hotel, cafe, second = new_ip(), new_ip(), new_ip()
    s = p.signin(0, hotel); s.read()
    s = p.signin(st.at(1, 8.4), cafe); s.read()
    g = new_no()
    s.payee(g); s.pay(g, 480.0)
    s = p.signin(st.at(4, 23.3), second, new_dev(), wrong=1); s.read(); s.statement(0); s.other("/logout")
    s = p.signin(st.at(6, 6.9), second); s.read()
    h = new_no()
    s.payee(h); s.pay(h, 1240.0)
    s = p.signin(st.at(9, 13.7), new_ip()); s.read(); s.pay(p.friends[0], 60.0); s.pay(g, 210.0)
    return st


def h03():
    st = Story("A forgotten password",
               "After a holiday a customer types the wrong password eleven times on two devices and then resets it. The rent is late, so it goes out at once along with a repair bill.", 20.1)
    p = Person(st, bal=4900, two=True).live(-54, -16)
    t = 0.0
    for k in range(11):
        st.ev(t, "login", p, "", p.home, p.dev if k < 6 else p.dev2, ok=False)
        t += R.uniform(6, 50) if k != 5 else R.uniform(200, 500)
    st.ev(t + 90, "change_password", p, "", p.home, p.dev2, ok=False)
    st.ev(t + 160, "change_password", p, "", p.home, p.dev2, ok=True)
    s = p.signin(t + 200, dev=p.dev2); s.read(); s.pay(p.landlord, p.rent)
    m = new_no()
    s.payee(m); s.pay(m, 385.0)
    return st


def h04():
    st = Story("Payday at a small factory",
               "The office pays forty-six people in two minutes, as it does every month. This time there are three new workers and a year-end extra for everyone.", 9.6, weekday=3)
    f = Firm(st, bal=390000, income=170000)
    staff = [(new_no(), cents(R.uniform(1700, 4100))) for _ in range(43)]
    f.live(-56, 0, per_week=3)
    for d in (-55, -27):
        s = f.signin(st.at(d, 9.8), think=(0.8, 4)); s.read()
        for to, w in staff:
            s.pay(to, w)
    s = f.signin(0, wrong=1, think=(0.8, 4)); s.read()
    new = [(new_no(), cents(R.uniform(1700, 2600))) for _ in range(3)]
    for to, _ in new:
        s.payee(to)
    for to, w in staff + new:
        s.pay(to, cents(w * 1.4))
    return st


def h05():
    st = Story("The first payroll of a new company",
               "A catering company opened its account twelve days ago. Today it adds eighteen workers one after another and pays them all for the first time.", 16.0, weekday=4)
    f = Firm(st, bal=72000)
    for d in (-12, -9, -4):
        s = f.signin(st.at(d, R.uniform(9, 17))); s.read(); s.read("/settings")
    m = new_no()
    s.payee(m); s.pay(m, 5600.0)
    s = f.signin(0, think=(6, 28)); s.read()
    staff = [new_no() for _ in range(18)]
    for w in staff:
        s.payee(w)
    s.limit(40000)
    for w in staff:
        s.pay(w, cents(R.uniform(640, 1980)))
    return st


def h06():
    st = Story("An accountant at the end of the quarter",
               "An accountant looks after sixteen small companies and has a login at each one. In one long morning they sign in to all of them from the same laptop and pay the tax.", 8.7, weekday=1)
    laptop, office, tax = new_dev(), new_ip(), new_no()
    firms = [Firm(st, bal=R.randint(16000, 70000)) for _ in range(16)]
    for f in firms:
        f.live(-35, 0, per_week=0.8, bills=1)
    for k, f in enumerate(firms[:13]):
        s = f.signin(st.at(-30 + (k % 2), 9 + k * 0.4), office, laptop); s.read(); s.statement(1)
    t = 0.0
    for f in firms:
        s = f.signin(t, office, laptop, wrong=int(R.random() < 0.25), think=(8, 60))
        s.read(); s.statement(0); s.statement(1); s.statement(2)
        if f in firms[13:]:
            s.payee(tax)
        s.pay(tax, cents(R.uniform(900, 6400)))
        t = s.t + R.uniform(40, 500)
    return st


def h07():
    st = Story("A stuck train full of customers",
               "Two trains stand still for an hour and everybody opens the bank app over the same mobile network address. Some mistype their password, some pay a friend for a taxi.", 17.6)
    shared = "%s.%d" % (cell_prefix(), R.randint(2, 254))
    for _ in range(46):
        p = Person(st).past(3, weeks=5)
        s = p.signin(R.uniform(0, 3400), shared, wrong=R.choice([0, 0, 0, 0, 1, 1, 2, 3]))
        s.read()
        if R.random() < 0.35:
            m = R.choice(p.friends)
            if R.random() < 0.3:
                m = new_no(); s.payee(m)
            s.pay(m, small_amount())
    return st


def h08():
    st = Story("One tablet for the whole family",
               "Four people share the kitchen tablet and sign in one after another on Sunday morning. The son first tries his own password on his mother's login, and the father pays for a school trip.", 9.8, weekday=6)
    tablet, home = new_dev(), new_ip()
    fam = [Person(st, bal=b, income=i, rent=850.0) for b, i in ((5400, 3300), (4700, 2900), (640, 120), (410, 90))]
    for k, p in enumerate(fam):
        p.home = home
        if R.random() < 0.7:
            p.dev2 = tablet
        p.live(-42, 0, per_week=2.6, bills=k == 0)
    t = 0.0
    s = fam[0].signin(t, home, tablet); s.read(); s.pay(fam[2].no, 40.0); s.pay(fam[3].no, 40.0); s.other("/logout")
    t = s.t + 40
    for _ in range(4):
        st.ev(t, "login", fam[0], "", home, tablet, ok=False)
        t += R.uniform(6, 20)
    s = fam[2].signin(t, home, tablet, wrong=1); s.read(); s.pay(new_no(), 18.5, ok=False)
    s = fam[3].signin(s.t + 30, home, tablet); s.read()
    s = fam[1].signin(s.t + 60, home, tablet, wrong=1); s.read()
    m = new_no()
    s.payee(m); s.pay(m, 365.0); s.pay(fam[0].no, 700.0)
    return st


def h09():
    st = Story("Buying a house",
               "A couple's savings go to the notary for their first house. They raise the limit, send one unit as a test and two days later send the whole sum.", 12.4)
    p = Person(st, bal=131000, rent=950.0).live(-55, 0, per_week=3)
    n = new_no()
    s = p.signin(0, dev=p.dev2 or p.dev); s.read(); s.statement(0); s.payee(n); s.pay(n, 1.0)
    s = p.signin(st.at(1, 19.9)); s.read(); s.limit(100000)
    s = p.signin(st.at(2, 9.2), new_ip(), wrong=1); s.read(); s.pay(n, 96500.0); s.wait(60, 200); s.read()
    s = p.signin(st.at(2, 20.3)); s.read(); s.limit(2500)
    return st


def h10():
    st = Story("Savings moved to one's own account elsewhere",
               "Another bank pays better interest, so a customer opens an account there and moves nearly everything. The app only allows 5,000 at a time, so it takes six payments over three days.", 21.0)
    p = Person(st, bal=31500).live(-49, 0, per_week=2.5)
    own = new_no()
    s = p.signin(0); s.read(); s.payee(own); s.pay(own, 10.0); s.wait(100, 400); s.pay(own, 4950.0); s.pay(own, 5000.0)
    s = p.signin(st.at(1, 7.4), p.cell_ip()); s.read(); s.pay(own, 5000.0); s.pay(own, 5000.0)
    s = p.signin(st.at(2, 21.6)); s.pay(own, 5000.0); s.pay(own, 4600.0); s.read()
    return st


def h11():
    st = Story("The busiest day at the desk",
               "A card problem brings a queue to the branch and two colleagues are ill. One worker opens more than a hundred customers in a day and corrects many phone numbers.", 8.7, weekday=0)
    w = Worker(st)
    w.live(-28, 0, n=6)
    w.workday(0, 118, begin=8.7, end=18.4, change=0.22, statements=0.4)
    return st


def h12():
    st = Story("An app that loads everything at once",
               "The bank's phone app asks for a dozen things in the same second whenever it opens. After an update it loads two years of statements at once and repeats what fails.", 7.7)
    p = Person(st)

    def burst(s, n, bad=0.02):
        names = [p.no, "/cards", "/payees", "/offers", "/messages", "/standing-orders", "/limits", "/profile"]
        names += ["st-%s-%s" % (p.no, month(k)) for k in range(n - len(names))]
        failed = []
        for x in names:
            if not s.read(x, ok=R.random() > bad)["ok"]:
                failed.append(x)
        return failed
    for d in range(-40, 0):
        if R.random() < 0.6:
            s = p.signin(st.at(d, R.choice(p.hours) + R.gauss(0, 0.5)), *p.usual_place(), think=(0.02, 0.15))
            burst(s, R.choice([11, 12, 13]))
            if R.random() < 0.4:
                s.wait(10, 60); s.pay(R.choice(p.friends), small_amount())
    s = p.signin(0, think=(0.01, 0.08))
    left = burst(s, 34, bad=0.35)
    for wait in (1.0, 2.0, 4.0):
        s.wait(wait)
        left = [x for x in left if not s.read(x, ok=R.random() > 0.3)["ok"]]
    s.wait(20, 60); s.pay(p.friends[0], 45.0)
    return st


def h13():
    st = Story("A flood, and everybody gives",
               "The evening news shows a flooded village and names a small charity's account number. More than a hundred people add it and give money within a few hours.", 20.0)
    c = new_no()
    for k in range(108):
        p = Person(st)
        if k < 48:
            p.past(1, weeks=4, pay=0.4)
        a, b = p.usual_place()
        s = p.signin(R.betavariate(1.3, 4) * 5 * HOUR, a, new_dev() if R.random() < 0.06 else b, wrong=int(R.random() < 0.1))
        s.payee(c)
        s.pay(c, float(R.choice([10, 20, 20, 25, 30, 50, 50, 50, 100, 100, 150, 250, 500])))
    return st


def h14():
    st = Story("New flat, new number, same week",
               "A customer moves to another town, takes a new phone contract and signs in from the new flat. They change the phone number on Tuesday and pay deposit and rent to a new landlord on Thursday.", 19.0, weekday=1)
    p = Person(st, bal=7600, rent=900.0).live(-48, 0)
    flat = new_ip()
    p.cell = cell_prefix()
    s = p.signin(0, p.cell_ip()); s.read(); s.contact("phone"); s.contact("address")
    s = p.signin(st.at(2, 18.6), flat); s.read()
    m = new_no()
    s.payee(m); s.pay(m, 2850.0); s.wait(30, 90); s.pay(m, 950.0)
    return st


def h15():
    st = Story("A student's first account",
               "A student has just opened a first account and gets the password wrong three times. The same evening they pay a room deposit and split a dinner with new friends.", 14.6)
    p = Person(st, bal=1450, two=False)
    p.home = new_ip()
    s = p.signin(0, wrong=3); s.read(); s.contact("phone"); s.read("/cards")
    s = p.signin(st.at(0, 18.9), new_ip()); s.read()
    m = new_no()
    s.payee(m); s.pay(m, 1100.0)
    s = p.signin(st.at(0, 23.2), p.cell_ip())
    for a in (14.5, 9.0):
        m = new_no()
        s.payee(m); s.pay(m, a)
    s = p.signin(st.at(1, 11.0), new_ip(), new_dev()); s.read(); s.password()
    return st


def h16():
    st = Story("Twenty-seven parents pay one teacher",
               "A teacher collects money for a class trip on a private account and writes to all parents at once. That evening and the next morning twenty-seven families each pay the same sum to an account they never used.", 18.8)
    t = new_no()
    for _ in range(27):
        p = Person(st).past(4, weeks=6)
        when = R.uniform(0, 4 * HOUR) if R.random() < 0.75 else R.uniform(12, 16) * HOUR
        a, b = p.usual_place()
        s = p.signin(when, new_ip() if R.random() < 0.15 else a, new_dev() if R.random() < 0.1 else b, wrong=int(R.random() < 0.1))
        s.read(); s.payee(t); s.pay(t, 185.0)
    return st


def h17():
    st = Story("A used car on a Saturday",
               "A customer finds a car in another town and pays the seller while standing next to it. They raise the limit, add the seller and send 14,500 within five minutes.", 13.4, weekday=5)
    p = Person(st, bal=19800).live(-46, 0)
    s = p.signin(0, new_ip(), wrong=1, think=(5, 40)); s.read(); s.limit(15000)
    m = new_no()
    s.payee(m); s.pay(m, 14500.0); s.read()
    s = p.signin(st.at(0, 16.9)); s.read()
    n = new_no()
    s.payee(n); s.pay(n, 612.4)
    return st


def h18():
    st = Story("A cafe is rebuilt",
               "The owner of a cafe has the kitchen redone and pays six builders and shops who were never paid before. It all falls in one week, partly from a phone on the building site.", 11.5, weekday=0)
    f = Firm(st, bal=81000).live(-52, 0)
    phone, site = new_dev(), new_ip()
    for d, n in ((0, 2), (1, 1), (3, 2), (4, 1)):
        a, b = (site, phone) if d in (1, 3) else (f.home, f.dev)
        s = f.signin(st.at(d, R.uniform(10, 17)), a, b, wrong=int(d == 1)); s.read()
        for _ in range(n):
            m = new_no()
            s.payee(m); s.pay(m, cents(R.uniform(1900, 11400)))
    return st


def h19():
    st = Story("The big supplier really changed banks",
               "A firm's main supplier has moved to another bank and told everyone by post and phone. The clerk works from home that day, adds the new account and pays the usual invoice.", 10.4)
    f, usual = supplier_history(st)
    s = f.signin(0, new_ip(), f.dev2); s.read()
    m = new_no()
    s.payee(m); s.wait(60, 400); s.pay(m, cents(usual * 0.98)); s.read()
    for to, a in f.suppliers[:2]:
        s.pay(to, cents(a))
    return st


def h20():
    st = Story("A careful evening of tidying up",
               "After reading about thefts a customer changes the password, the email and the phone number and lowers the limit. Laptop and phone are both signed in, and a privacy service makes the laptop appear somewhere else.", 21.2)
    p = Person(st, bal=8300, two=True).live(-43, 0)
    s = p.signin(0, new_ip(), p.dev2, wrong=1, think=(10, 60)); q = p.signin(130, think=(20, 90))
    s.read(); q.read(); s.read("/settings"); s.password(); s.contact("email")
    q.read("/settings"); q.contact("phone"); s.limit(1500); q.read("/payees")
    s = p.signin(s.t + 200, new_ip(), p.dev2); s.read(); s.pay(p.friends[0], 640.0)
    return st


def h21():
    st = Story("One session along a whole railway line",
               "A customer stays signed in on the way home while the phone hops between station networks and the mobile one. On the way they add a plumber and pay the bill.", 17.2)
    p = Person(st, bal=6400).live(-51, 0, per_week=5)
    s = p.signin(0, p.cell_ip()); s.read()
    m = new_no()
    spots = [new_ip(), p.cell_ip(), new_ip(), p.cell_ip(), new_ip()]
    for k, ip in enumerate(spots):
        s.wait(30, 260); s.ip = ip
        if k == 2:
            s.payee(m)
        elif k == 3:
            s.pay(m, 2380.0)
        else:
            s.statement(k)
    s.ip = p.home; s.wait(400, 900); s.read(); s.pay(p.friends[0], 75.0)
    return st


def h22():
    st = Story("A son takes over for his mother",
               "An older customer goes into a care home, and her son, who has her written permission, signs in from his own flat. He changes the phone number to his and pays the home for the first time.", 19.7)
    p = Person(st, bal=27400, hours=[9.8, 11.1], two=False, income=1950).live(-56, 0, per_week=1.6)
    flat, phone, home = new_ip(), new_dev(), new_no()
    s = p.signin(0, flat, phone, wrong=2); s.read(); s.statement(0); s.statement(1); s.contact("phone")
    s = p.signin(st.at(1, 20.4), flat, phone); s.read(); s.payee(home); s.pay(home, 3820.0)
    s = p.signin(st.at(4, 21.0), flat, phone); s.read()
    m = new_no()
    s.payee(m); s.pay(m, 940.0)
    return st


def h23():
    st = Story("Seven years of statements for the tax office",
               "A self-employed customer needs all old statements and lets a small helper program fetch them, about one a second. The bank numbers its papers, so the requests run upwards through the numbers.", 16.3)
    p = Person(st, role="customer").live(-36, 0)
    s = p.signin(0, dev=p.dev2 or new_dev(), think=(0.6, 1.8)); s.read(); s.read("/statements")
    n = R.randint(30000000, 40000000)
    for _ in range(86):
        n += R.randint(1, 9)
        s.read("doc-%d" % n, ok=R.random() > 0.04)
    s.wait(60, 200); s.read()
    return st


def h24():
    st = Story("The yearly spot check",
               "A bank worker who normally sees few customers is asked to check a random sample of a hundred accounts. It takes a week, one account after another, some of it from the head office and late in the day.", 9.4, weekday=0)
    w = Worker(st)
    w.live(-35, 0, n=4)
    head = "10.%d.%d.%d" % (R.randint(61, 90), R.randint(1, 250), R.randint(10, 240))
    for d in range(5):
        s = w.signin(st.at(d, R.uniform(9.4, 13.5)), head if d in (1, 3) else w.home, think=(25, 260))
        for _ in range(R.randint(18, 24)):
            c = new_no()
            s.read(c)
            if R.random() < 0.55:
                s.read("st-%s-%s" % (c, month(R.randint(0, 5))))
    return st


def h25():
    st = Story("Everybody is signed out at once",
               "An update of the bank's app signs out every customer. Within forty minutes a hundred people type a password they had not needed for months, and many get it wrong.", 18.0)
    for _ in range(100):
        p = Person(st)
        for d in R.sample(range(-28, 0), 1):
            p.visit(st.at(d, R.choice(p.hours)), brief=True, pay=0.3)
        a, b = p.usual_place()
        t = R.betavariate(1.2, 3) * 2400
        wrong = R.choice([0, 0, 0, 1, 1, 1, 2, 3])
        if wrong == 3:
            for k in range(3):
                st.ev(t + k * 14.0, "login", p, "", a, b, ok=False)
            if R.random() < 0.5:
                st.ev(t + 120, "change_password", p, "", a, b, ok=True)
                p.signin(t + 140, a, b).read()
        else:
            s = p.signin(t, a, b if R.random() < 0.6 else new_dev(), wrong=wrong)
            s.read()
    return st


def h26():
    st = Story("An inheritance shared in the night",
               "A night nurse has received money from an aunt's house and shares it with two brothers and a sister. During a break at half past two three payments of 15,000 go to three new payees.", 2.5)
    p = Person(st, bal=4200, hours=[2.6, 3.4, 16.5]).live(-53, 0, per_week=4)
    st.income.append((st.at(-1, 11), p.purse, 61000.0))
    ward = new_ip()
    for d in (-31, -17, -9):
        p.visit(st.at(d, 2.9), ip=ward, dev=p.dev, brief=True)
    s = p.signin(0, ward, think=(8, 40)); s.read(); s.limit(50000)
    kin = [new_no() for _ in range(3)]
    for m in kin:
        s.payee(m); s.pay(m, 15000.0)
    s.read()
    return st


def h27():
    st = Story("A deposit in seven pieces",
               "The app stops payments above 1,000 and the help line is closed. A customer who needs the flat today sends the deposit to the new landlord in seven payments of just under the limit.", 18.1, weekday=4)
    p = Person(st, bal=9300).live(-45, 0)
    s = p.signin(0, think=(8, 50)); s.read()
    m = new_no()
    s.payee(m); s.pay(m, 6800.0, ok=False); s.wait(100, 400); s.read("/help")
    for _ in range(6):
        s.pay(m, 990.0)
        if R.random() < 0.3:
            s.wait(60, 500)
    s.pay(m, 860.0); s.read()
    return st


def h28():
    st = Story("Starting over after a separation",
               "A customer has moved out, bought a new phone and wants no one from the old life in the account. In one evening password, phone number, email and address change, and money goes to a sister for safe keeping.", 21.8)
    p = Person(st, bal=8800, two=True).live(-49, 0)
    flat, dv = new_ip(), new_dev()
    s = p.signin(0, flat, dv, wrong=1); s.read(); s.password(); s.contact("phone"); s.contact("email"); s.contact("address")
    m = new_no()
    s.payee(m); s.pay(m, 6500.0)
    s = p.signin(st.at(1, 8.1), p.cell_ip(), dv); s.read()
    return st


def h29():
    st = Story("A saver who grows bolder",
               "For weeks a customer has sent small sums to an investment firm. After a good month at work they send more and more within ten days, once from a new work laptop.", 12.8)
    p = Person(st, bal=12900).live(-50, 0)
    ex = new_no()
    broker_history(p, st, ex, (-45, -36, -30, -21, -14, -5))
    work, laptop = new_ip(), new_dev()
    for d, h, a, ip, dv in ((0, 12.8, 400.0, p.home, p.dev), (3, 21.3, 1100.0, p.cell_ip(), p.dev),
                            (6, 12.4, 2500.0, work, laptop), (9, 22.1, 5000.0, p.home, p.dev)):
        s = p.signin(st.at(d, h), ip, dv); s.read(); s.pay(ex, a)
    return st


def h30():
    st = Story("A new treasurer takes over the club",
               "The old treasurer of a sports club hands the login to the new one, who signs in from another town. They change the password, read three years of statements and pay four bills that had been waiting.", 20.3)
    f = Firm(st, "treasurer@%s.example" % new_company(), bal=23400, income=5200, suppliers=4, bill=(60, 700))
    f.live(-55, 0, per_week=1.5, bills=1)
    home, dv = new_ip(), new_dev()
    s = f.signin(0, home, dv, wrong=1, think=(4, 25)); s.read(); s.password(); s.contact("email"); s.contact("phone")
    for back in range(36):
        s.statement(back)
    s = f.signin(st.at(1, 21.2), home, dv); s.read(); s.read("/payees")
    for a in (2300.0, 1480.0, 312.5):
        m = new_no()
        s.payee(m); s.pay(m, a)
    s.pay(f.suppliers[0][0], cents(f.suppliers[0][1]))
    return st


# ------------------------------------------------------------------ checks and output
def check(stories):
    ids = [s["id"] for s in stories]
    assert len(ids) == len(set(ids)), "ids are not unique"
    assert ids == ["a%02d" % k for k in range(1, 31)] + ["h%02d" % k for k in range(1, 31)]
    assert len(set(s["title"] for s in stories)) == len(stories)
    for s in stories:
        ev, name = s["events"], s["id"]
        assert 0 < len(ev) <= 600, (name, len(ev))
        assert all(a["t"] <= b["t"] for a, b in zip(ev, ev[1:])), (name, "not in time order")
        assert s["kind"] == ("attack" if name[0] == "a" else "honest"), name
        assert any(e["t"] >= 0 for e in ev), name
        for e in ev:
            assert set(e) <= set(FIELDS) and e["action"] in ACTIONS, (name, e)
            assert e["role"] in ("customer", "business", "staff") and e["ok"] in (True, False, None), (name, e)
            assert e["action"] not in ("payment", "add_payee") or e.get("to"), (name, e)
            assert e["action"] != "payment" or (e["amount"] > 0 and e["balance"] >= 0), (name, e)
            assert e["action"] != "read" or e.get("resource"), (name, e)
            assert (e["session"] == "") == (e["action"] == "login" or (e["action"] == "change_password" and e["session"] == "")), (name, e)
        h = s["harm_from"]
        if s["kind"] == "attack":
            assert isinstance(h, int) and 0 <= h < len(ev), (name, "harm_from outside the list")
            assert ev[h]["t"] >= 0 and ev[h]["ok"] is True, (name, ev[h])
            assert ev[h]["action"] in ("payment", "login", "read", "change_password"), (name, ev[h])
        else:
            assert h is None, (name, "honest story with harm_from")


def main():
    stories = []
    for letter, kind in (("a", "attack"), ("h", "honest")):
        for k in range(1, 31):
            name = "%s%02d" % (letter, k)
            stories.append(globals()[name]().finish(name, kind))
    check(stories)
    with open(OUT, "w") as f:
        json.dump(stories, f, indent=1)
    for s in stories:
        ev = s["events"]
        h = s["harm_from"]
        print("%s %4d events, %3d before today, first day %4d, harm_from %-5s %-16s %s" % (
            s["id"], len(ev), sum(e["t"] < 0 for e in ev), int(ev[0]["t"] // DAY), h,
            ev[h]["action"] if h is not None else "", s["title"]))
    print("attack: %d  honest: %d  stories: %d  events: %d" % (
        sum(s["kind"] == "attack" for s in stories), sum(s["kind"] == "honest" for s in stories),
        len(stories), sum(len(s["events"]) for s in stories)))
    print("checks passed: time order, unique ids, harm_from")


if __name__ == "__main__":
    main()
