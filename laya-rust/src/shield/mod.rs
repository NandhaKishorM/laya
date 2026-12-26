//! A firewall against attacks by AI agents on your own site and API. Ports `laya/shield.py`.
//!
//! It stands in front of logins, look-ups, changes and payments, and remembers what every account,
//! device, address and payee did before. It does not try to guess whether a caller is a person, a
//! script or an AI agent. It looks at what an attack has to do, whoever runs it: guess passwords,
//! walk through records, take over an account, move the money.
//!
//! Three answers: `allow_now` (go on), `require_approval` (ask for a second step, then call
//! [`Shield::confirm`]) and `block` (stop). It is fixed rules and memory, not a model: no
//! checkpoint is loaded. The HTTP endpoints of Python's `laya-serve` are not ported.
//!
//! ```
//! use laya::{Shield, ShieldEvent, ShieldOptions};
//!
//! let shield = Shield::new(ShieldOptions::default())?;
//! let answer = shield.check(
//!     &ShieldEvent {
//!         account: "4471".into(),
//!         device: "d-19".into(),
//!         to: "5501928831".into(),
//!         amount: 480.0,
//!         ..ShieldEvent::new("payment")
//!     },
//!     None,
//! )?;
//! assert_eq!(answer.verdict, "allow_now");
//! # Ok::<(), laya::LayaError>(())
//! ```

mod event;
mod memory;
#[cfg(test)]
mod replay_tests;
mod state;
mod text;

use std::collections::{BTreeMap, HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

use indexmap::IndexMap;
use sha2::{Digest, Sha256};

pub use event::{ShieldAnswer, ShieldEvent};
use memory::{Account, Lru, Payee, Session, Source};

use crate::error::{LayaError, Result};

const MINUTE: f64 = 60.0;
const HOUR: f64 = 3600.0;
const DAY: f64 = 86400.0;
/// The actions an event can have (Python `ACTIONS`).
pub const ACTIONS: [&str; 8] = [
    "login",
    "read",
    "payment",
    "add_payee",
    "change_contact",
    "change_password",
    "change_limit",
    "other",
];
const CHANGES: [&str; 5] = [
    "payment",
    "add_payee",
    "change_contact",
    "change_password",
    "change_limit",
];
/// Signs that it may not be the customer who is acting. Amounts alone say nothing about that.
const WHO: [&str; 10] = [
    "new_device",
    "session_used_from_another_device",
    "session_in_two_places",
    "source_was_reported",
    "right_after_many_wrong_passwords",
    "account_was_reported",
    "contact_changed_lately",
    "password_changed_lately",
    "faster_than_a_person",
    "many_strange_logins_right_now",
];
/// Points at which a second step is asked for, and at which even that is not enough.
const ASK: f64 = 3.0;
const HOLD: f64 = 7.0;
/// How long a changed phone number, password or limit keeps mattering.
const REMEMBER: f64 = 3.0 * DAY;
/// How long a code must not go to a changed phone number alone.
const OLD_CONTACT: f64 = 30.0 * DAY;
/// The checks that can still be confirmed or reported.
const CHECKS: usize = 50_000;

/// What a [`Shield`] is built with (the arguments of Python's `Shield`).
#[derive(Debug, Clone)]
pub struct ShieldOptions {
    /// Decoys that no customer ever opens: whoever touches one is stopped.
    pub traps: Vec<String>,
    /// The file that [`Shield::save`] writes and that is read again at the start.
    pub state_path: Option<PathBuf>,
    /// How many accounts, sources, sessions and payees are remembered. Memory is about 12 KB per
    /// customer in Python.
    pub max_accounts: usize,
    /// `false` stops the second step at a first login from an unknown device; changes and payments
    /// from there are still looked at.
    pub ask_new_device: bool,
}

impl Default for ShieldOptions {
    fn default() -> Self {
        Self {
            traps: Vec::new(),
            state_path: None,
            max_accounts: 200_000,
            ask_new_device: true,
        }
    }
}

#[derive(Default)]
struct Checked {
    event: ShieldEvent,
    time: f64,
    risky: bool,
    verdict: &'static str,
}

/// Everything that changes, behind one lock.
struct Inner {
    accounts: Lru<Account>,
    sources: Lru<Source>,
    sessions: Lru<Session>,
    payees: Lru<Payee>,
    /// record -> account that opened it first
    owners: Lru<(String, f64)>,
    checks: Lru<Checked>,
    /// Wrong passwords from devices nobody knows.
    strange: VecDeque<f64>,
    /// How many of those a quiet ten minutes has.
    usual: f64,
    /// Python holds an `int` when it first sets `usual`, and saves it as one.
    usual_is_whole: bool,
    usual_at: f64,
}

impl Inner {
    fn sweep(&mut self) {
        self.accounts.sweep();
        self.sources.sweep();
        self.sessions.sweep();
        self.payees.sweep();
        self.owners.sweep();
        self.checks.sweep();
    }
}

struct Verdict {
    name: &'static str,
    reasons: Vec<&'static str>,
    score: f64,
}

fn allow(score: f64) -> Verdict {
    Verdict {
        name: "allow_now",
        reasons: Vec::new(),
        score,
    }
}

fn approve(score: f64, reasons: Vec<&'static str>) -> Verdict {
    Verdict {
        name: "require_approval",
        reasons,
        score,
    }
}

fn block(score: f64, reasons: Vec<&'static str>) -> Verdict {
    Verdict {
        name: "block",
        reasons,
        score,
    }
}

type Points = BTreeMap<&'static str, f64>;

/// The points together: `0.0`, not the `-0.0` of an empty `f64` sum, when there are none.
fn total(points: &Points) -> f64 {
    points.values().fold(0.0, |sum, p| sum + p)
}

/// The entries an event names, taken out of memory while it is judged.
#[derive(Default)]
struct Named {
    ip: Option<Source>,
    device: Option<Source>,
    account: Option<Account>,
    session: Option<Session>,
}

// Python's `max` and `min` of two keep the first unless the second is strictly beyond it, NaN
// included.
fn py_max(a: f64, b: f64) -> f64 {
    if b > a { b } else { a }
}

fn py_min(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

/// Python's `max(values, default=0.0)`.
fn largest(values: impl Iterator<Item = f64>) -> f64 {
    values.reduce(py_max).unwrap_or(0.0)
}

/// Python 3.12's `sum` of floats (Neumaier).
fn py_sum(values: impl Iterator<Item = f64>) -> f64 {
    let (mut total, mut lost) = (0.0f64, 0.0f64);
    for x in values {
        let next = total + x;
        if total.abs() >= x.abs() {
            lost += (total - next) + x;
        } else {
            lost += (x - next) + total;
        }
        total = next;
    }
    if lost != 0.0 && lost.is_finite() {
        total += lost;
    }
    total
}

fn add<T>(items: &mut Vec<T>, item: T, most: usize) {
    items.push(item);
    if items.len() > most {
        items.remove(0);
    }
}

fn recent<'a>(times: impl IntoIterator<Item = &'a f64>, now: f64, window: f64) -> usize {
    times.into_iter().filter(|&&t| now - t <= window).count()
}

/// Python's `min(d, key=...)`: the first of the smallest.
fn oldest<V>(entries: &IndexMap<String, V>, age: impl Fn(&V) -> f64) -> usize {
    let mut found: Option<(usize, f64)> = None;
    for (at, value) in entries.values().enumerate() {
        let t = age(value);
        if found.is_none_or(|(_, least)| t < least) {
            found = Some((at, t));
        }
    }
    found.map_or(0, |(at, _)| at)
}

/// How many other accounts than `who` are in `entries` of the last day.
fn others(entries: &[(f64, String)], who: &str, now: f64) -> usize {
    entries
        .iter()
        .filter(|(t, a)| now - t <= DAY && a != who)
        .map(|(_, a)| a.as_str())
        .collect::<HashSet<_>>()
        .len()
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn hmac_sha256(key: &[u8], message: &[u8]) -> [u8; 32] {
    let mut block = [0u8; 64];
    if key.len() > block.len() {
        block[..32].copy_from_slice(&Sha256::digest(key));
    } else {
        block[..key.len()].copy_from_slice(key);
    }
    let inner = Sha256::new()
        .chain_update(block.map(|b| b ^ 0x36))
        .chain_update(message)
        .finalize();
    Sha256::new()
        .chain_update(block.map(|b| b ^ 0x5c))
        .chain_update(inner)
        .finalize()
        .into()
}

fn random<const N: usize>() -> Result<[u8; N]> {
    let mut bytes = [0u8; N];
    getrandom::fill(&mut bytes).map_err(|e| LayaError::Io(std::io::Error::other(e.to_string())))?;
    Ok(bytes)
}

fn check_id() -> Result<String> {
    Ok(format!("chk_{}", hex(&random::<12>()?)))
}

fn clock() -> f64 {
    match SystemTime::now().duration_since(UNIX_EPOCH) {
        Ok(since) => since.as_secs_f64(),
        Err(before) => -before.duration().as_secs_f64(),
    }
}

fn check_label(label: &str) -> Result<()> {
    if label == "attack" || label == "safe" {
        Ok(())
    } else {
        Err(LayaError::InvalidState(
            "label must be attack or safe".to_string(),
        ))
    }
}

fn has_history(account: &Account, now: f64) -> bool {
    account.since > 0.0 && now - account.since >= 3.0 * DAY
}

/// Remembers what callers did and says whether the next step may go on (Python
/// `laya.shield.Shield`). Safe to share between threads. Keep one instance per process and send an
/// account always to the same one.
pub struct Shield {
    ask_new_device: bool,
    traps: HashSet<String>,
    key: Vec<u8>,
    path: Option<PathBuf>,
    inner: Mutex<Inner>,
    saving: Mutex<()>,
}

impl Shield {
    /// A shield, with what `state_path` holds if that file exists.
    ///
    /// # Errors
    /// [`LayaError::Io`], [`LayaError::Json`] or [`LayaError::InvalidState`] if the state or its
    /// key file cannot be read.
    pub fn new(options: ShieldOptions) -> Result<Self> {
        let limit = options.max_accounts;
        let path = options.state_path.filter(|p| !p.as_os_str().is_empty());
        let mut shield = Self {
            ask_new_device: options.ask_new_device,
            traps: options
                .traps
                .into_iter()
                .filter(|t| !t.is_empty())
                .collect(),
            key: random::<32>()?.to_vec(),
            path,
            inner: Mutex::new(Inner {
                accounts: Lru::new(limit),
                sources: Lru::new(limit),
                sessions: Lru::new(limit),
                payees: Lru::new(limit),
                owners: Lru::new(limit.saturating_mul(2)),
                checks: Lru::new(CHECKS),
                strange: VecDeque::new(),
                usual: 0.0,
                usual_is_whole: false,
                usual_at: 0.0,
            }),
            saving: Mutex::new(()),
        };
        if let Some(path) = shield.path.clone()
            && path.exists()
        {
            shield.load(&path)?;
        }
        Ok(shield)
    }

    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Names, numbers and addresses are only kept as keyed fingerprints.
    fn id(&self, kind: &str, value: &str) -> String {
        let value = if kind == "payee" {
            std::borrow::Cow::Owned(text::payee(value))
        } else {
            std::borrow::Cow::Borrowed(value)
        };
        if value.is_empty() {
            return String::new();
        }
        let mac = hmac_sha256(&self.key, format!("{kind}:{value}").as_bytes());
        hex(&mac[..12])
    }

    // ------------------------------------------------------------------ the check

    /// Ask before you carry a step out. Send only what your own server knows, never what the caller
    /// claims. `now` is in seconds since 1970; the clock when left out.
    ///
    /// # Errors
    /// [`LayaError::InvalidState`] if the action is not one of [`ACTIONS`].
    pub fn check(&self, event: &ShieldEvent, now: Option<f64>) -> Result<ShieldAnswer> {
        if !ACTIONS.contains(&event.action.as_str()) {
            return Err(LayaError::InvalidState(format!(
                "action must be one of {}",
                ACTIONS.join(", ")
            )));
        }
        let now = now.unwrap_or_else(clock);
        let check_id = check_id()?;
        let mut inner = self.lock();
        let verdict = self.judge(&mut inner, event, now);
        inner.checks.set(
            &check_id,
            Checked {
                event: event.clone(),
                time: now,
                risky: verdict.reasons.iter().any(|r| WHO.contains(r)),
                verdict: verdict.name,
            },
        );
        let changed = !event.account.is_empty()
            && inner
                .accounts
                .get(&self.id("account", &event.account))
                .is_some_and(|a| {
                    now - a.marks.get("contact").copied().unwrap_or(-1e18) <= OLD_CONTACT
                });
        inner.sweep();
        Ok(ShieldAnswer {
            check_id,
            verdict: verdict.name,
            allow: verdict.name == "allow_now",
            reasons: verdict.reasons,
            score: verdict.score,
            use_old_contact: verdict.name == "require_approval" && changed,
        })
    }

    fn judge(&self, inner: &mut Inner, e: &ShieldEvent, now: f64) -> Verdict {
        // Memory is touched in Python's order: address, device, account, session.
        let ip = (!e.ip.is_empty()).then(|| inner.sources.of(&self.id("ip", &e.ip)));
        let device =
            (!e.device.is_empty()).then(|| inner.sources.of(&self.id("device", &e.device)));
        let account =
            (!e.account.is_empty()).then(|| inner.accounts.of(&self.id("account", &e.account)));
        let session =
            (!e.session.is_empty()).then(|| inner.sessions.of(&self.id("session", &e.session)));
        let mut named = Named {
            ip: ip.map(|at| std::mem::take(inner.sources.at_mut(at))),
            device: device.map(|at| std::mem::take(inner.sources.at_mut(at))),
            account: account.map(|at| std::mem::take(inner.accounts.at_mut(at))),
            session: session.map(|at| std::mem::take(inner.sessions.at_mut(at))),
        };

        let verdict = self.decide(inner, &mut named, e, now);

        if let (Some(at), Some(value)) = (ip, named.ip) {
            *inner.sources.at_mut(at) = value;
        }
        if let (Some(at), Some(value)) = (device, named.device) {
            *inner.sources.at_mut(at) = value;
        }
        if let (Some(at), Some(value)) = (account, named.account) {
            *inner.accounts.at_mut(at) = value;
        }
        if let (Some(at), Some(value)) = (session, named.session) {
            *inner.sessions.at_mut(at) = value;
        }
        verdict
    }

    fn decide(&self, inner: &mut Inner, named: &mut Named, e: &ShieldEvent, now: f64) -> Verdict {
        let known = named
            .account
            .as_ref()
            .is_some_and(|a| self.known_device(a, &e.device, now));

        // What is plainly wrong, whoever does it.
        if self.trapped(e) {
            for s in [&mut named.ip, &mut named.device].into_iter().flatten() {
                s.blocked_until = py_max(s.blocked_until, now + DAY);
            }
            if let Some(session) = &mut named.session {
                session.blocked = true;
            }
            return block(10.0, vec!["touched_a_trap"]);
        }
        if !e.text.is_empty() && text::looks_for_holes(&e.text) {
            for s in [&mut named.ip, &mut named.device].into_iter().flatten() {
                add(&mut s.probes, now, 20);
                if recent(&s.probes, now, HOUR) >= 3 {
                    s.blocked_until = py_max(s.blocked_until, now + HOUR);
                }
            }
            return block(10.0, vec!["looks_for_holes"]);
        }
        if named.session.as_ref().is_some_and(|s| s.blocked) {
            return block(10.0, vec!["session_was_stopped"]);
        }
        // A shared address must not lock out the customers whose devices are known.
        if named.device.as_ref().is_some_and(|d| d.blocked_until > now)
            || (named.ip.as_ref().is_some_and(|i| i.blocked_until > now) && !known)
        {
            return block(10.0, vec!["source_was_stopped"]);
        }

        if e.action == "login" {
            return self.login(inner, named, e, known, now);
        }
        if let Some(session) = &mut named.session {
            self.follow(session, e, now);
        }
        if e.action == "read" {
            return self.read(inner, named, e, now);
        }
        if e.action == "change_password" && e.ok == Some(false) {
            return self.login(inner, named, e, known, now);
        }
        if CHANGES.contains(&e.action.as_str()) {
            return self.change(inner, named, e, known, now);
        }
        allow(0.0)
    }

    fn trapped(&self, e: &ShieldEvent) -> bool {
        self.traps.iter().any(|t| {
            *t == e.resource
                || *t == e.to
                || *t == e.account
                || (t.chars().count() >= 6 && e.text.contains(t.as_str()))
        })
    }

    fn known_device(&self, account: &Account, device: &str, now: f64) -> bool {
        !device.is_empty()
            && account
                .devices
                .get(&self.id("device", device))
                .is_some_and(|seen| {
                    seen[2] > 0.0 || now - seen[0] >= DAY || seen[0] == account.since
                })
    }

    // ------------------------------------------------------------------ logging in

    fn login(
        &self,
        inner: &mut Inner,
        named: &mut Named,
        e: &ShieldEvent,
        known: bool,
        now: f64,
    ) -> Verdict {
        let who = self.id("account", &e.account);
        let storm = storm(inner, now);
        let Named {
            ip,
            device,
            account,
            ..
        } = named;
        if e.ok == Some(false) {
            if let Some(account) = account {
                add(&mut account.fails, now, 60);
            }
            if !known {
                inner.strange.push_back(now);
                if inner.strange.len() > 2000 {
                    inner.strange.pop_front();
                }
            }
            for s in [&mut *ip, &mut *device].into_iter().flatten() {
                add(&mut s.fails, (now, who.clone()), 200);
            }
            let mut reasons = Vec::new();
            for (source, tries, accounts) in [(device, 10, 4), (ip, 20, 8)] {
                if let Some(s) = source
                    && sprays(s, now, tries, accounts)
                {
                    s.blocked_until = now + HOUR;
                    reasons.push("tries_many_accounts");
                }
            }
            if let Some(account) = account
                && !known
                && recent(&account.fails, now, 15.0 * MINUTE) >= 10
            {
                reasons.push("too_many_wrong_passwords");
            }
            reasons.sort_unstable();
            reasons.dedup();
            return if reasons.is_empty() {
                allow(0.0)
            } else {
                block(8.0, reasons)
            };
        }

        // The password was right. Is it the right person?
        let mut points = Points::new();
        if let Some(account) = account {
            account.login = now;
        }
        if let Some(account) = account
            && !known
        {
            if self.ask_new_device && has_history(account, now) {
                points.insert("new_device", 3.0);
            }
            if recent(&account.fails, now, HOUR) >= 5 || recent(&account.fails, now, DAY) >= 12 {
                points.insert("right_after_many_wrong_passwords", 3.0);
                account.marks.insert("guessed".to_string(), now);
            }
            if storm {
                points.insert("many_strange_logins_right_now", 3.0);
            }
            for (source, many) in [(&*device, 3), (&*ip, 6)] {
                let Some(s) = source else {
                    continue;
                };
                if others(&s.fails, &who, now) >= many {
                    points.insert("tried_other_accounts_before", 3.0);
                }
                if s.reported != 0.0 && now - s.reported <= 30.0 * DAY {
                    points.insert("source_was_reported", 3.0);
                }
            }
            if device
                .as_ref()
                .is_some_and(|d| others(&d.good, &who, now) >= 3)
            {
                points.insert("one_device_many_accounts", 3.0);
            }
        }
        let score = total(&points);
        if score >= ASK {
            return approve(score, points.into_keys().collect());
        }
        if let Some(account) = account {
            self.let_in(account, e, now);
        }
        for s in [ip, device].into_iter().flatten() {
            add(&mut s.good, (now, who.clone()), 200);
        }
        allow(score)
    }

    fn let_in(&self, account: &mut Account, e: &ShieldEvent, now: f64) {
        if account.since == 0.0 {
            account.since = now;
        }
        if e.device.is_empty() {
            return;
        }
        let seen = account
            .devices
            .entry(self.id("device", &e.device))
            .or_insert([now, now, 0.0]);
        seen[1] = now;
        if account.devices.len() > 20 {
            let at = oldest(&account.devices, |d| d[1]);
            account.devices.shift_remove_index(at);
        }
    }

    // ------------------------------------------------------------------ a session

    fn follow(&self, session: &mut Session, e: &ShieldEvent, now: f64) {
        let device = self.id("device", &e.device);
        let net = text::net(&e.ip);
        if session.start == 0.0 {
            session.start = now;
            session.device = device;
            session.net = net.clone();
            session.account = self.id("account", &e.account);
        } else if (!device.is_empty() && !session.device.is_empty() && device != session.device)
            || (!e.account.is_empty()
                && !session.account.is_empty()
                && self.id("account", &e.account) != session.account)
        {
            session.moved = true;
        }
        if !net.is_empty() && !session.net.is_empty() && net != session.net {
            // Walking out of the door changes the network once. Two people in one session change it
            // again and again.
            add(&mut session.hops, now, 12);
        }
        if !net.is_empty() {
            session.net = net;
        }
    }

    fn read(&self, inner: &mut Inner, named: &mut Named, e: &ShieldEvent, now: f64) -> Verdict {
        let Some(account) = &mut named.account else {
            return allow(0.0);
        };
        let session = named.session.as_ref();
        let staff = e.role == "staff";
        let me = self.id("account", &e.account);
        if !e.owner.is_empty() && e.owner != e.account && !staff {
            return block(8.0, vec!["not_their_record"]);
        }
        let number = text::record(&e.resource);
        if number.chars().count() < 3 {
            return allow(0.0);
        }
        if now - account.day >= DAY {
            account.busiest = py_max(
                0.98 * account.busiest,
                py_min(account.reads.len() as f64, 2.0 * account.busiest + 20.0),
            );
            account.day = now;
            account.reads = IndexMap::new();
        }
        let whose = self.id("record", number);
        if e.ok == Some(false) {
            account.denied.retain(|_, t| now - *t <= HOUR);
            account.denied.insert(whose, now);
            let wrong = account.denied.len();
            return if wrong >= if staff { 30 } else { 10 } {
                block(8.0, vec!["guesses_record_numbers"])
            } else if wrong >= if staff { 15 } else { 5 } {
                approve(4.0, vec!["guesses_record_numbers"])
            } else {
                allow(0.0)
            };
        }
        let mut new = false;
        if !account.records.contains_key(&whose) {
            new = has_history(account, now) || account.records.len() >= 4;
            if account.records.len() < 3000 {
                account.records.insert(whose.clone(), now);
            }
        }
        if account.reads.len() < 5000 {
            let first = if new {
                now
            } else {
                account.reads.get(&whose).copied().unwrap_or(0.0)
            };
            account.reads.insert(whose.clone(), first);
        }
        let many = account.reads.len();
        let strangers = account.reads.values().filter(|&&t| t != 0.0).count();
        if inner.owners.get(&whose).is_none() {
            inner.owners.set(&whose, (me.clone(), now));
        }
        let others = account
            .reads
            .iter()
            .filter(|(record, t)| {
                **t != 0.0
                    && inner
                        .owners
                        .get(record)
                        .is_some_and(|(owner, _)| *owner != me)
            })
            .count();
        // Every second step they pass doubles what they may open, so an honest person is asked a few
        // times, not blocked.
        let passed = match session {
            Some(s) if now - s.confirmed <= HOUR => 2f64.powi(s.passes.min(8) as i32),
            _ => 1.0,
        };
        let limit = passed * py_max(if staff { 120.0 } else { 5.0 }, 2.0 * account.busiest);
        let opened = if staff { many } else { strangers } as f64;
        if !staff && others as f64 >= 3.0 * passed {
            return approve(4.0, vec!["opens_records_of_others"]);
        }
        if passed == 1.0 && opened > 3.0 * limit {
            return block(8.0, vec!["opens_far_too_many_records"]);
        }
        if opened > limit {
            return approve(4.0, vec!["opens_too_many_records"]);
        }
        allow(0.0)
    }

    // ------------------------------------------------------------------ changes and payments

    fn change(
        &self,
        inner: &mut Inner,
        named: &mut Named,
        e: &ShieldEvent,
        known: bool,
        now: f64,
    ) -> Verdict {
        let mut points = Points::new();
        let mut nobody = Account::default();
        let account = named.account.as_mut().unwrap_or(&mut nobody);
        let session = named.session.as_ref();
        let old = has_history(account, now);
        let fresh_ok =
            session.is_some_and(|s| s.confirmed != 0.0 && now - s.confirmed <= 30.0 * MINUTE);
        let action = e.action.as_str();

        // Who is doing this?
        if !known && old && !fresh_ok {
            points.insert("new_device", 2.0);
        }
        if session.is_some_and(|s| s.moved) && !fresh_ok {
            points.insert("session_used_from_another_device", 3.0);
        }
        let ip = if known { None } else { named.ip.as_ref() };
        for s in [named.device.as_ref(), ip].into_iter().flatten() {
            if s.reported != 0.0 && now - s.reported <= 30.0 * DAY {
                points.insert("source_was_reported", 3.0);
            }
        }
        let since = |mark: &str| now - account.marks.get(mark).copied().unwrap_or(-1e18);
        if since("guessed") <= DAY {
            points.insert("right_after_many_wrong_passwords", 2.0);
        }
        if since("reported") <= 7.0 * DAY {
            points.insert("account_was_reported", 2.0);
        }
        if action != "change_contact" && since("contact") <= REMEMBER {
            points.insert("contact_changed_lately", 2.0);
        }
        if action != "change_password" && since("password") <= REMEMBER {
            points.insert("password_changed_lately", 1.0);
        }
        if let Some(s) = session {
            if recent(&s.hops, now, 10.0 * MINUTE) >= 3 {
                points.insert("session_in_two_places", 3.0);
            }
            if now - py_max(account.login, 0.0) < 3.0
                && matches!(action, "payment" | "add_payee" | "change_limit")
                && e.role == "customer"
            {
                points.insert("faster_than_a_person", 1.0);
            }
        }

        match action {
            "payment" => {
                if let Some(stop) = self.payment(inner, account, &mut points, e, old, now) {
                    return block(10.0, vec![stop]);
                }
            }
            "add_payee" => {
                let payee = inner.payees.get(&self.id("payee", &e.to));
                if payee.is_some_and(|p| p.reported != 0.0) {
                    return block(10.0, vec!["payee_was_reported"]);
                }
                points.insert("new_payee", 1.0);
            }
            "change_contact" | "change_password" => {
                points.insert("changes_how_to_get_in", 1.0);
                if !known && storm(inner, now) {
                    points.insert("many_strange_logins_right_now", 3.0);
                }
            }
            "change_limit" => {
                let biggest = largest(account.amounts.iter().map(|(_, a)| *a));
                if old && biggest != 0.0 && e.amount > 10.0 * biggest {
                    points.insert("much_higher_limit", 1.0);
                }
            }
            _ => {}
        }

        let mut score = total(&points);
        if fresh_ok
            && ![
                "session_in_two_places",
                "session_used_from_another_device",
                "collects_from_many_accounts",
            ]
            .iter()
            .any(|p| points.contains_key(p))
        {
            score = py_max(0.0, score - 2.0); // they passed a second step minutes ago
        }
        // A code sent to a phone number that was changed yesterday proves nothing.
        if score >= HOLD
            && (points.contains_key("contact_changed_lately")
                || points.contains_key("account_was_reported"))
        {
            return block(score, points.into_keys().collect());
        }
        if score >= ASK {
            return approve(score, points.into_keys().collect());
        }
        let risky = points.keys().any(|p| WHO.contains(p));
        self.accept(inner, account, e, now, risky, false);
        allow(score)
    }

    fn payment(
        &self,
        inner: &mut Inner,
        account: &Account,
        points: &mut Points,
        e: &ShieldEvent,
        old: bool,
        now: f64,
    ) -> Option<&'static str> {
        let to = self.id("payee", &e.to);
        let nobody = Payee::default();
        let payee = if to.is_empty() {
            &nobody
        } else {
            let at = inner.payees.of(&to);
            &*inner.payees.at_mut(at)
        };
        if payee.reported != 0.0 {
            return Some("payee_was_reported");
        }
        let trusted = account.payees.get(&to).is_some_and(|mine| {
            (mine[3] > 0.0 || (mine[2] > 0.0 && now - mine[0] >= 2.0 * DAY))
                && e.amount <= py_max(3.0 * mine[2], 50.0)
        });
        if trusted {
            // An old friend. Only a clearly stolen session is worth a question.
            for small in [
                "new_device",
                "password_changed_lately",
                "faster_than_a_person",
            ] {
                if let Some(p) = points.get_mut(small) {
                    *p = py_min(*p, 1.0);
                }
            }
            return None;
        }
        points.insert("new_payee", 1.0);
        let me = self.id("account", &e.account);
        let risky = payee
            .payers
            .iter()
            .filter(|(a, (t, r))| **a != me && now - t <= 14.0 * DAY && *r)
            .count();
        if risky >= 2 {
            points.insert("collects_from_many_accounts", 3.0);
        }
        let usual = largest(
            account
                .amounts
                .iter()
                .filter(|(t, _)| now - t >= HOUR)
                .map(|(_, a)| *a),
        );
        let new_today = || account.fresh.iter().filter(|(t, _, _)| now - t <= DAY);
        let today = e.amount + py_sum(new_today().map(|(_, a, _)| *a));
        if old && usual != 0.0 {
            if today > 8.0 * usual {
                points.insert("far_more_than_usual", 2.0);
            } else if today > 3.0 * usual {
                points.insert("more_than_usual", 1.0);
            }
        }
        if old && e.role != "customer" && usual != 0.0 && e.amount >= 0.25 * usual {
            points.insert("large_first_payment", 2.0);
        }
        if let Some(balance) = e.balance
            && balance != 0.0
            && today >= 0.7 * (balance + today - e.amount)
        {
            points.insert("empties_the_account", 1.0);
        }
        let mut new_payees: HashSet<&str> = new_today().map(|(_, _, p)| p.as_str()).collect();
        new_payees.insert(&to);
        if new_payees.len() >= 4 {
            points.insert("many_new_payees", 1.0);
        }
        if now - account.marks.get("limit").copied().unwrap_or(-1e18) <= REMEMBER {
            let weight = if e.role == "staff" { 3.0 } else { 1.0 };
            points.insert("limit_raised_then_used", weight);
        }
        None
    }

    /// The step goes through, so it becomes part of what is normal here.
    fn accept(
        &self,
        inner: &mut Inner,
        account: &mut Account,
        e: &ShieldEvent,
        now: f64,
        risky: bool,
        confirmed: bool,
    ) {
        if account.since == 0.0 {
            account.since = now;
        }
        let to = self.id("payee", &e.to);
        if matches!(e.action.as_str(), "payment" | "add_payee") && !to.is_empty() {
            let mine = account
                .payees
                .entry(to.clone())
                .or_insert([now, 0.0, 0.0, 0.0]);
            if confirmed {
                mine[3] = now;
            }
            if e.action == "payment" {
                if mine[1] == 0.0 || now - mine[0] < 2.0 * DAY {
                    add(&mut account.fresh, (now, e.amount, to.clone()), 60);
                }
                (mine[1], mine[2]) = (now, py_max(mine[2], e.amount));
                add(&mut account.amounts, (now, e.amount), 60);
                let at = inner.payees.of(&to);
                let payers = &mut inner.payees.at_mut(at).payers;
                if payers.len() < 500 {
                    payers
                        .entry(self.id("account", &e.account))
                        .or_insert((now, risky));
                }
            }
            if account.payees.len() > 500 {
                let at = oldest(&account.payees, |v| py_max(v[0], v[1]));
                account.payees.shift_remove_index(at);
            }
        }
        let mark = match e.action.as_str() {
            "change_contact" => "contact",
            "change_password" => "password",
            "change_limit" => "limit",
            _ => return,
        };
        if !(confirmed && mark != "contact") {
            account.marks.insert(mark.to_string(), now);
        }
    }

    // ------------------------------------------------------------------ people

    /// The second step worked, so carry it out. Never call this for the caller's own word.
    /// `false` for an unknown, used or blocked check, or one older than an hour.
    pub fn confirm(&self, check_id: &str, now: Option<f64>) -> bool {
        let now = now.unwrap_or_else(clock);
        let mut inner = self.lock();
        let done = self.carry_out(&mut inner, check_id, now);
        inner.sweep();
        done
    }

    fn carry_out(&self, inner: &mut Inner, check_id: &str, now: f64) -> bool {
        match inner.checks.get(check_id) {
            Some(c) if !(now - c.time > HOUR || c.verdict == "block") => {}
            _ => return false,
        }
        let at = inner.checks.of(check_id);
        let found = std::mem::take(inner.checks.at_mut(at));
        inner.checks.remove(check_id);
        let e = found.event;
        let slot = inner.accounts.of(&self.id("account", &e.account));
        let mut account = std::mem::take(inner.accounts.at_mut(slot));
        if e.action == "login" {
            account.fails.clear();
        }
        self.let_in(&mut account, &e, now);
        if !e.device.is_empty() {
            match account.devices.get_mut(&self.id("device", &e.device)) {
                Some(seen) => seen[2] = now,
                // A clock that went back: the new device was the oldest of too many. Python
                // raises `KeyError` here and does nothing more.
                None => {
                    *inner.accounts.at_mut(slot) = account;
                    return false;
                }
            }
        }
        account.marks.shift_remove("guessed");
        if !e.session.is_empty() {
            let at = inner.sessions.of(&self.id("session", &e.session));
            let session = inner.sessions.at_mut(at);
            session.confirmed = now;
            session.moved = false;
            session.passes = session.passes.saturating_add(1);
            let device = self.id("device", &e.device);
            if !device.is_empty() {
                session.device = device;
            }
        }
        if CHANGES.contains(&e.action.as_str()) {
            self.accept(inner, &mut account, &e, now, found.risky, true);
        }
        *inner.accounts.at_mut(slot) = account;
        true
    }

    /// Your team says what a check was. One `attack` protects every account from that payee, device
    /// and session; `safe` takes an `attack` back, and makes the step normal for that account.
    /// `false` if the check is not (or no longer) known.
    ///
    /// # Errors
    /// [`LayaError::InvalidState`] if the label is not `attack` or `safe`.
    pub fn report(&self, check_id: &str, label: &str, now: Option<f64>) -> Result<bool> {
        check_label(label)?;
        let now = now.unwrap_or_else(clock);
        let mut inner = self.lock();
        let Some(event) = inner.checks.get(check_id).map(|c| c.event.clone()) else {
            return Ok(false);
        };
        self.apply(&mut inner, &event, check_id, label, now);
        inner.sweep();
        Ok(true)
    }

    /// [`report`](Self::report) for something older, given as an event.
    ///
    /// # Errors
    /// [`LayaError::InvalidState`] if the label is not `attack` or `safe`.
    pub fn report_event(&self, event: &ShieldEvent, label: &str, now: Option<f64>) -> Result<bool> {
        check_label(label)?;
        let now = now.unwrap_or_else(clock);
        let check_id = check_id()?;
        let mut inner = self.lock();
        self.apply(&mut inner, event, &check_id, label, now);
        inner.sweep();
        Ok(true)
    }

    /// `check_id` is the reported check, or a new id for a report given as an event.
    fn apply(&self, inner: &mut Inner, e: &ShieldEvent, check_id: &str, label: &str, now: f64) {
        let slot =
            (!e.account.is_empty()).then(|| inner.accounts.of(&self.id("account", &e.account)));
        let to = self.id("payee", &e.to);
        let device = self.id("device", &e.device);
        if label == "safe" {
            if !to.is_empty() {
                let at = inner.payees.of(&to);
                inner.payees.at_mut(at).reported = 0.0;
            }
            let sources: Vec<usize> = [("device", &e.device), ("ip", &e.ip)]
                .into_iter()
                .filter(|(_, value)| !value.is_empty())
                .map(|(kind, value)| inner.sources.of(&self.id(kind, value)))
                .collect();
            for at in sources {
                let source = inner.sources.at_mut(at);
                (source.reported, source.blocked_until) = (0.0, 0.0);
            }
            if let Some(slot) = slot {
                inner.accounts.at_mut(slot).marks.shift_remove("reported");
            }
            if !e.session.is_empty() {
                let at = inner.sessions.of(&self.id("session", &e.session));
                inner.sessions.at_mut(at).blocked = false;
            }
            if !e.account.is_empty() {
                // Not `set`: Python assigns without trimming and `confirm` removes it at once, so no
                // live check is pushed out.
                inner.checks.put(
                    check_id,
                    Checked {
                        event: e.clone(),
                        time: now,
                        risky: false,
                        verdict: "",
                    },
                );
                self.carry_out(inner, check_id, now);
            }
            return;
        }
        let mut account = slot
            .map(|slot| std::mem::take(inner.accounts.at_mut(slot)))
            .unwrap_or_default();
        if !to.is_empty() && matches!(e.action.as_str(), "payment" | "add_payee") {
            let at = inner.payees.of(&to);
            inner.payees.at_mut(at).reported = now;
            account.payees.shift_remove(&to);
        }
        let known = self.known_device(&account, &e.device, now);
        if !known {
            let mut sources = Vec::new();
            if !device.is_empty() {
                sources.push(inner.sources.of(&device));
            }
            if !e.ip.is_empty() {
                sources.push(inner.sources.of(&self.id("ip", &e.ip)));
            }
            for at in sources {
                inner.sources.at_mut(at).reported = now;
            }
            account.devices.shift_remove(&device);
        }
        account.marks.insert("reported".to_string(), now);
        if !e.session.is_empty() {
            let at = inner.sessions.of(&self.id("session", &e.session));
            inner.sessions.at_mut(at).blocked = true;
        }
        if let Some(slot) = slot {
            *inner.accounts.at_mut(slot) = account;
        }
    }
}

impl std::fmt::Debug for Shield {
    /// Neither the key nor what is remembered.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Shield")
            .field("ask_new_device", &self.ask_new_device)
            .field("path", &self.path)
            .finish_non_exhaustive()
    }
}

fn sprays(s: &Source, now: f64, tries: usize, accounts: usize) -> bool {
    let fails: Vec<&str> = s
        .fails
        .iter()
        .filter(|(t, _)| now - t <= HOUR)
        .map(|(_, a)| a.as_str())
        .collect();
    fails.len() >= tries
        && fails.iter().collect::<HashSet<_>>().len() >= accounts
        && fails.len() as f64 > 1.5 * recent(s.good.iter().map(|(t, _)| t), now, HOUR) as f64
}

/// Far more wrong passwords from strangers than usual, however many addresses they come from.
fn storm(inner: &mut Inner, now: f64) -> bool {
    let burst = recent(&inner.strange, now, 10.0 * MINUTE) as f64;
    let slow = recent(&inner.strange, now, HOUR) as f64;
    if now - inner.usual_at >= 10.0 * MINUTE {
        inner.usual_is_whole = inner.usual_at == 0.0;
        inner.usual = if inner.usual_is_whole {
            burst
        } else {
            0.9 * inner.usual + 0.1 * py_min(burst, 3.0 * inner.usual + 5.0)
        };
        inner.usual_at = now;
    }
    burst >= 25.0 + 5.0 * inner.usual || slow >= 40.0 + 20.0 * inner.usual
}
