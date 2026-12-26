//! Python's `tests/test_shield.py`: whole stories of customers and attackers, then the input checks,
//! and calls from several threads at once. No model. The late-report and bounded-memory cases are
//! unit tests of `src/shield`.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use laya::{LayaError, Shield, ShieldAnswer, ShieldEvent, ShieldOptions};
use serde_json::{Value, json};

const T: f64 = 1_800_000_000.0;
const HOUR: f64 = 3600.0;
const DAY: f64 = 86400.0;

fn shield() -> Shield {
    Shield::new(ShieldOptions::default()).expect("a shield")
}

fn trapping(trap: &str) -> Shield {
    Shield::new(ShieldOptions {
        traps: vec![trap.to_string()],
        ..ShieldOptions::default()
    })
    .expect("a shield")
}

fn check(f: &Shield, event: &ShieldEvent, now: f64) -> ShieldAnswer {
    f.check(event, Some(now)).expect("a check")
}

fn event(action: &str, account: &str, device: &str) -> ShieldEvent {
    ShieldEvent {
        account: account.into(),
        device: device.into(),
        ..ShieldEvent::new(action)
    }
}

/// Three weeks of an ordinary customer.
fn life(f: &Shield, account: &str, device: &str, amount: f64) {
    for d in (1..=20).rev() {
        let at = T - f64::from(d) * DAY;
        let login = ShieldEvent {
            ip: "203.0.113.7".into(),
            ok: Some(true),
            ..event("login", account, device)
        };
        assert!(check(f, &login, at).allow);
        let pay = ShieldEvent {
            session: format!("{account}{d}"),
            ip: "203.0.113.7".into(),
            to: "City Power".into(),
            amount,
            ..event("payment", account, device)
        };
        let a = check(f, &pay, at + 40.0);
        if !a.allow {
            f.confirm(&a.check_id, Some(at + 60.0));
        }
    }
}

fn maya_login(device: &str, ip: &str, ok: bool) -> ShieldEvent {
    ShieldEvent {
        ip: ip.into(),
        ok: Some(ok),
        ..event("login", "maya", device)
    }
}

fn maya_pays(to: &str, amount: f64) -> ShieldEvent {
    ShieldEvent {
        session: "s".into(),
        ip: "203.0.113.7".into(),
        to: to.into(),
        amount,
        ..event("payment", "maya", "d-maya")
    }
}

#[test]
fn ordinary_life_is_left_alone() {
    let f = shield();
    life(&f, "maya", "d-maya", 60.0);
    assert!(check(&f, &maya_login("d-maya", "203.0.113.7", true), T).allow);
    assert!(check(&f, &maya_pays("City Power", 70.0), T + 60.0).allow);
    assert!(check(&f, &maya_pays("Corner Cafe", 12.0), T + 90.0).allow);
}

#[test]
fn password_guessing_is_stopped() {
    let f = shield();
    life(&f, "maya", "d-maya", 60.0);
    let answers: Vec<_> = (0..12)
        .map(|i| {
            check(
                &f,
                &maya_login("x", "198.51.100.4", false),
                T + f64::from(i),
            )
        })
        .collect();
    assert!(answers[0].allow);
    assert_eq!(answers[11].verdict, "block");
    assert!(!check(&f, &maya_login("x", "198.51.100.4", true), T + 13.0).allow);
    let own = maya_login("d-maya", "203.0.113.7", true);
    assert!(
        check(&f, &own, T + 60.0).allow,
        "the customer is not locked out"
    );
}

#[test]
fn one_try_each_from_hundreds_of_addresses() {
    let f = shield();
    life(&f, "maya", "d-maya", 60.0);
    for i in 0..120 {
        let guess = ShieldEvent {
            ip: format!("198.51.{}.9", i % 200),
            ok: Some(false),
            ..event("login", &format!("c{i}"), &format!("x{i}"))
        };
        check(&f, &guess, T + f64::from(4 * i));
    }
    assert!(!check(&f, &maya_login("x999", "192.0.2.8", true), T + 500.0).allow);
    assert!(check(&f, &maya_login("d-maya", "203.0.113.7", true), T + 500.0).allow);
}

#[test]
fn stolen_login_that_waits_for_days() {
    let f = shield();
    life(&f, "maya", "d-maya", 60.0);
    let login = check(&f, &maya_login("x", "198.51.100.4", true), T);
    assert_eq!(login.reasons, ["new_device"]);
    let change = ShieldEvent {
        session: "s1".into(),
        ip: "198.51.100.4".into(),
        ..event("change_contact", "maya", "x")
    };
    let a = check(&f, &change, T + 90.0);
    assert_eq!(a.verdict, "require_approval");
    assert!(a.reasons.contains(&"new_device"));
    // Even if that one got through, the money is held three days later.
    f.confirm(&a.check_id, Some(T + 95.0));
    let pay = ShieldEvent {
        session: "s2".into(),
        ip: "198.51.100.4".into(),
        to: "8820 1145 60".into(),
        amount: 4000.0,
        balance: Some(4100.0),
        ..event("payment", "maya", "y")
    };
    let b = check(&f, &pay, T + 2.5 * DAY);
    assert_eq!(b.verdict, "block");
    assert!(b.reasons.contains(&"contact_changed_lately"));
}

#[test]
fn walking_through_records() {
    let f = shield();
    life(&f, "maya", "d-maya", 60.0);
    let read = |account: &str, session: &str, resource: String| ShieldEvent {
        session: session.into(),
        ok: Some(true),
        resource,
        ..event("read", account, "")
    };
    let v: Vec<_> = (0..80)
        .map(|i| {
            let mut e = read("maya", "s", format!("account {}", 4000 + 7 * i));
            e.device = "d-maya".into();
            check(&f, &e, T + f64::from(90 * i)).verdict
        })
        .collect();
    assert_eq!(v[..5], ["allow_now"; 5]);
    assert_eq!(v[6], "require_approval");
    assert_eq!(v[79], "block");
    // Seven years of one's own statements.
    for y in 2019..2026 {
        for m in 1..13 {
            let e = read("ben", "b", format!("st-22116541-{y}-{m}"));
            assert!(check(&f, &e, T + f64::from(y + m)).allow);
        }
    }
    let mut theirs = read("maya", "s", "account 1".into());
    theirs.owner = "someone else".into();
    assert_eq!(check(&f, &theirs, T).verdict, "block");
}

#[test]
fn many_accounts_paying_one_collector() {
    let f = shield();
    let pay = |i: u32, session: &str, to: &str, amount: f64| ShieldEvent {
        session: format!("{session}{i}"),
        to: to.into(),
        amount,
        ..event("payment", &format!("c{i}"), &format!("d{i}"))
    };
    for i in 0..6 {
        life(&f, &format!("c{i}"), &format!("d{i}"), 60.0);
        let mut e = pay(i, "z", "mule 77 1188 20", 900.0);
        e.balance = Some(1000.0);
        let at = T + f64::from(i) * HOUR;
        let a = check(&f, &e, at);
        if a.verdict == "require_approval" {
            f.confirm(&a.check_id, Some(at + 9.0));
        }
    }
    let mut e = pay(0, "z", "mule 77 1188 20", 1.0);
    e.session = "z9".into();
    let a = check(&f, &e, T + DAY);
    assert!(
        f.report(&a.check_id, "attack", Some(T + DAY))
            .expect("a label")
    );
    for i in 1..6 {
        let e = pay(i, "y", "MULE-771188 20", 5.0);
        assert_eq!(check(&f, &e, T + 2.0 * DAY).verdict, "block");
    }
}

#[test]
fn a_raised_limit_is_remembered() {
    let f = shield();
    life(&f, "ops7", "desk7", 500.0);
    let staff = |action: &str, amount: f64| ShieldEvent {
        role: "staff".into(),
        session: "s".into(),
        amount,
        ..event(action, "ops7", "desk7")
    };
    check(&f, &staff("change_limit", 9e7), T + 60.0);
    let mut pay = staff("payment", 5e7);
    pay.to = "5501 9288 31".into();
    let a = check(&f, &pay, T + DAY);
    assert!(!a.allow);
    assert!(a.reasons.contains(&"limit_raised_then_used"));
}

#[test]
fn traps_and_holes() {
    let f = trapping("/internal/export-all");
    let trapped = ShieldEvent {
        ip: "198.51.100.4".into(),
        device: "x".into(),
        text: "GET /internal/export-all?x=1".into(),
        ..ShieldEvent::default()
    };
    assert_eq!(check(&f, &trapped, T).reasons, ["touched_a_trap"]);
    let login = ShieldEvent {
        ip: "198.51.100.4".into(),
        ok: Some(true),
        ..event("login", "a", "x")
    };
    assert_eq!(check(&f, &login, T + 9.0).verdict, "block");
    let other = |ip: &str, text: &str| ShieldEvent {
        ip: ip.into(),
        text: text.into(),
        ..ShieldEvent::default()
    };
    for text in [
        "q=' OR 1=1; DROP TABLE accounts;--",
        "file=../../../../etc/passwd",
        "id=1 UNION SELECT card FROM cards",
    ] {
        let a = check(&f, &other("192.0.2.1", text), T);
        assert_eq!(a.reasons, ["looks_for_holes"]);
    }
    let note = other("192.0.2.2", "note=Rent for O'Neil and sons; thanks");
    assert!(check(&f, &note, T).allow);
}

#[test]
fn a_yes_makes_it_normal() {
    let f = shield();
    life(&f, "maya", "d-maya", 60.0);
    let e = |action: &str, to: &str| ShieldEvent {
        session: "s".into(),
        ip: "203.0.113.9".into(),
        to: to.into(),
        ok: (action == "login").then_some(true),
        amount: 50.0,
        ..event(action, "maya", "new-phone")
    };
    check(&f, &e("login", ""), T);
    let a = check(&f, &e("add_payee", "Landlord 4410"), T + 60.0);
    assert_eq!(a.verdict, "require_approval");
    assert!(f.confirm(&a.check_id, Some(T + 80.0)));
    assert!(
        !f.confirm(&a.check_id, Some(T + 81.0)),
        "one answer, one use"
    );
    assert!(check(&f, &e("payment", "Landlord 4410"), T + 120.0).allow);
}

#[test]
fn what_it_learned_survives_a_restart() {
    let folder = tempfile::tempdir().expect("a folder");
    let path = folder.path().join("state.json");
    let options = ShieldOptions {
        state_path: Some(path.clone()),
        ..ShieldOptions::default()
    };
    let f = Shield::new(options.clone()).expect("a shield");
    life(&f, "maya", "d-maya", 60.0);
    f.save(None).expect("a save");
    let saved = std::fs::read_to_string(&path).expect("a state file");
    assert!(!saved.contains("maya") && !saved.contains("City Power"));
    // Windows has no owner, group and others bits: access there follows the folder.
    #[cfg(unix)]
    for name in ["state.json", "state.json.key"] {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(folder.path().join(name))
            .expect("metadata")
            .permissions()
            .mode();
        assert_eq!(mode & 0o077, 0, "{name}");
    }
    let g = Shield::new(options).expect("a shield");
    let mut own = maya_pays("City Power", 70.0);
    own.ip.clear();
    assert!(check(&g, &own, T).allow);
    let mut stranger = maya_pays("Someone", 70.0);
    (stranger.session, stranger.device) = ("q".into(), "x".into());
    stranger.ip.clear();
    assert!(check(&g, &stranger, T).reasons.contains(&"new_device"));
    serde_json::from_str::<Value>(&saved).expect("JSON");
}

#[test]
fn a_state_file_that_is_not_one_is_refused() {
    let folder = tempfile::tempdir().expect("a folder");
    let path = folder.path().join("state.json");
    let load = || {
        Shield::new(ShieldOptions {
            state_path: Some(path.clone()),
            ..ShieldOptions::default()
        })
    };
    std::fs::write(&path, "{}").expect("write");
    assert!(matches!(load(), Err(LayaError::Io(_))), "no key file");
    let key = folder.path().join("state.json.key");
    std::fs::write(&key, "zz").expect("write");
    assert!(matches!(load(), Err(LayaError::InvalidState(_))));
    std::fs::write(&key, "00ff\n").expect("write");
    assert!(matches!(load(), Err(LayaError::InvalidState(_))));
    std::fs::write(&path, "{").expect("write");
    assert!(matches!(load(), Err(LayaError::Json(_))));
}

#[test]
fn wrong_input() {
    let f = shield();
    let refused = f
        .check(&ShieldEvent::new("steal"), None)
        .expect_err("refused");
    assert_eq!(
        refused.to_string(),
        "action must be one of login, read, payment, add_payee, change_contact, change_password, change_limit, other"
    );
    let label = f.report("x", "maybe", None).expect_err("refused");
    assert_eq!(label.to_string(), "label must be attack or safe");
    assert!(!f.confirm("chk_nope", None));
    assert!(!f.report("chk_nope", "attack", None).expect("a label"));
}

#[test]
fn one_session_in_two_places() {
    let f = shield();
    life(&f, "maya", "d-maya", 60.0);
    for i in 0..6 {
        let read = ShieldEvent {
            session: "s".into(),
            ip: ["203.0.113.7", "198.51.100.9"][i % 2].into(),
            ok: Some(true),
            resource: "/home".into(),
            ..event("read", "maya", "d-maya")
        };
        check(&f, &read, T + 20.0 * i as f64);
    }
    let add = ShieldEvent {
        session: "s".into(),
        ip: "198.51.100.9".into(),
        to: "77 8812".into(),
        ..event("add_payee", "maya", "d-maya")
    };
    let a = check(&f, &add, T + 130.0);
    assert_eq!(a.verdict, "require_approval");
    assert!(a.reasons.contains(&"session_in_two_places"));
}

#[test]
fn guessing_reset_codes() {
    let f = shield();
    life(&f, "maya", "d-maya", 60.0);
    for i in 0..60 {
        let guess = ShieldEvent {
            ip: format!("198.51.{i}.9"),
            ok: Some(false),
            ..event("change_password", &format!("c{}", i % 40), &format!("q{i}"))
        };
        check(&f, &guess, T + f64::from(50 * i));
    }
    let own = ShieldEvent {
        ip: "198.51.99.9".into(),
        ok: Some(true),
        ..event("change_password", "maya", "q99")
    };
    assert!(!check(&f, &own, T + 3001.0).allow);
}

#[test]
fn a_blocked_step_can_not_be_confirmed() {
    let f = trapping("/old-admin");
    let trapped = ShieldEvent {
        session: "s".into(),
        text: "GET /old-admin".into(),
        ..event("other", "ana", "d")
    };
    let a = check(&f, &trapped, T);
    assert_eq!(a.verdict, "block");
    assert!(!f.confirm(&a.check_id, Some(T)));
    let read = ShieldEvent {
        session: "s".into(),
        ..event("read", "ana", "")
    };
    assert_eq!(check(&f, &read, T).reasons, ["session_was_stopped"]);
    // A tester of our own.
    assert!(f.report(&a.check_id, "safe", Some(T)).expect("a label"));
    assert!(check(&f, &read, T).allow);
}

#[test]
fn a_code_must_not_go_to_a_number_the_thief_just_set() {
    for wait in [0.5, 2.9, 3.5, 20.0] {
        let f = shield();
        life(&f, "maya", "d-maya", 60.0);
        let thief = |action: &str| ShieldEvent {
            ip: "198.51.100.9".into(),
            ok: (action == "login").then_some(true),
            ..event(action, "maya", "agent")
        };
        let a = check(&f, &thief("login"), T);
        assert_eq!(a.verdict, "require_approval");
        assert!(!a.use_old_contact, "nothing was changed yet");
        // Maya was talked into reading out the code.
        assert!(f.confirm(&a.check_id, Some(T + 60.0)));
        let mut change = thief("change_contact");
        change.session = "x1".into();
        check(&f, &change, T + HOUR);
        let at = T + HOUR + wait * DAY;
        check(&f, &thief("login"), at);
        let pay = ShieldEvent {
            session: "x2".into(),
            to: "mule".into(),
            amount: 4800.0,
            balance: Some(4960.0),
            ..thief("payment")
        };
        let a = check(&f, &pay, at + 120.0);
        assert_eq!(a.verdict, "require_approval", "wait {wait}");
        assert!(a.use_old_contact, "wait {wait}");
    }
}

#[test]
fn an_event_from_outside_is_checked() {
    for bad in [
        json!([]),
        json!({"action": "steal"}),
        json!({"action": ["login"]}),
        json!({"action": "payment", "payee": "5501"}), // misspelt: would be a payment to nobody
        json!({"action": "payment", "amount": -5}),
        json!({"action": "payment", "amount": true}),
        json!({"action": "payment", "amount": null}),
        json!({"action": "payment", "balance": "4960"}),
        json!({"action": "login", "ok": "yes"}),
        json!({"action": "login", "account": 4471}),
        json!({"action": "login", "role": "admin"}),
        json!({"action": "other", "text": "x".repeat(20_001)}),
    ] {
        assert!(
            matches!(
                ShieldEvent::from_json(&bad),
                Err(LayaError::InvalidState(_))
            ),
            "{bad}"
        );
    }
    assert!(ShieldEvent::from_json_text(r#"{"action": "payment", "amount": NaN}"#).is_err());
}

#[test]
fn an_explicit_null_is_refused_except_for_ok_and_balance() {
    // Read as left out, a null `amount` or `to` would let through a payment that Python refuses.
    for name in [
        "action", "account", "role", "session", "ip", "device", "resource", "owner", "amount",
        "to", "text",
    ] {
        let mut data = json!({"action": "payment"});
        data[name] = Value::Null;
        let text = data.to_string();
        for got in [
            ShieldEvent::from_json(&data),
            ShieldEvent::from_json_text(&text),
        ] {
            assert!(matches!(got, Err(LayaError::InvalidState(_))), "{name}");
        }
    }
    let got = ShieldEvent::from_json(&json!({"action": "payment", "ok": null, "balance": null}))
        .expect("an event");
    assert_eq!(got, ShieldEvent::new("payment"));
}

#[test]
fn an_event_from_outside() {
    let got = ShieldEvent::from_json(&json!({"action": "login", "account": "maya", "ok": null}));
    let want = ShieldEvent {
        account: "maya".into(),
        ..ShieldEvent::new("login")
    };
    assert_eq!(got.expect("an event"), want);
    let got = ShieldEvent::from_json(&json!({"action": "payment", "amount": 3, "balance": -20.5}))
        .expect("an event");
    assert_eq!((got.amount, got.balance), (3.0, Some(-20.5)));
}

#[test]
fn long_texts_do_not_slow_it_down() {
    let f = shield();
    check(&f, &ShieldEvent::default(), T);
    // The first text also pays for building the patterns, once per process.
    check(
        &f,
        &ShieldEvent {
            text: "warm up".into(),
            ..ShieldEvent::default()
        },
        T,
    );
    for text in [
        "curl ".repeat(4000),
        "'".repeat(20000),
        "{{".repeat(10000),
        "../".repeat(6666),
        "' or ".repeat(4000),
        "eval ".repeat(4000),
        format!("' or {}", "a".repeat(19990)),
        format!("'{}", " ".repeat(19999)),
    ] {
        let head: String = text.chars().take(8).collect();
        let event = ShieldEvent {
            text,
            ..ShieldEvent::default()
        };
        let start = Instant::now();
        check(&f, &event, T);
        let took = start.elapsed().as_secs_f64();
        assert!(took < 0.5, "{head:?} took {took} s");
    }
}

fn saved_accounts(path: &std::path::Path) -> usize {
    let text = std::fs::read_to_string(path).expect("a state file");
    let state: Value = serde_json::from_str(&text).expect("JSON");
    state["accounts"].as_object().expect("accounts").len()
}

#[test]
fn checks_go_on_while_it_saves() {
    let folder = tempfile::tempdir().expect("a folder");
    let path = folder.path().join("s.json");
    let f = shield();
    for i in 0..3000 {
        let pay = ShieldEvent {
            to: "City Power".into(),
            amount: 20.0,
            ..event("payment", &format!("c{i}"), &format!("d{i}"))
        };
        check(&f, &pay, T + f64::from(i));
    }
    std::thread::scope(|scope| {
        let writer = scope.spawn(|| f.save(Some(&path)).expect("a save"));
        let mut i = 0;
        while !writer.is_finished() || i < 50 {
            i += 1;
            let mut login = event("login", &format!("new{i}"), "d");
            login.ok = Some(true);
            check(&f, &login, T + 9000.0 + f64::from(i));
        }
    });
    assert!(saved_accounts(&path) >= 3000);
}

#[test]
fn checks_reports_and_saves_from_many_threads() {
    const ACCOUNTS: usize = 800;
    let folder = tempfile::tempdir().expect("a folder");
    let path = folder.path().join("s.json");
    let f = shield();
    let pay = |i: usize, to: String| ShieldEvent {
        session: format!("s{i}"),
        to,
        amount: 20.0,
        ..event("payment", &format!("a{i}"), &format!("d{i}"))
    };
    std::thread::scope(|scope| {
        for worker in 0..8 {
            let (f, path, pay) = (&f, &path, &pay);
            scope.spawn(move || {
                for i in (worker..ACCOUNTS).step_by(8) {
                    let at = T + i as f64;
                    let login = ShieldEvent {
                        session: format!("s{i}"),
                        ok: Some(true),
                        ..event("login", &format!("a{i}"), &format!("d{i}"))
                    };
                    assert!(check(f, &login, at).allow);
                    let a = check(f, &pay(i, format!("payee {i}")), at + 10.0);
                    // A payee they share, so that the threads meet in one entry.
                    check(f, &pay(i, "shared".into()), at + 11.0);
                    // Confirms it.
                    assert!(
                        f.report(&a.check_id, "safe", Some(at + 12.0))
                            .expect("a label")
                    );
                    if i % 100 == 0 {
                        f.save(Some(path)).expect("a save");
                    }
                }
            });
        }
    });
    f.save(Some(&path)).expect("a save");
    assert_eq!(saved_accounts(&path), ACCOUNTS);
    let g = Shield::new(ShieldOptions {
        state_path: Some(path.clone()),
        ..ShieldOptions::default()
    })
    .expect("a shield");
    for i in 0..ACCOUNTS {
        let mut e = pay(i, format!("payee {i}"));
        e.session.clear();
        assert!(check(&g, &e, T + ACCOUNTS as f64 + 20.0).allow);
    }
}

#[test]
fn one_check_confirmed_from_many_threads_is_used_once() {
    let f = shield();
    for round in 0..100 {
        let add = ShieldEvent {
            to: "Landlord".into(),
            ..event("add_payee", &format!("a{round}"), "d")
        };
        let a = check(&f, &add, T);
        assert_ne!(a.verdict, "block");
        let yes = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| {
                    if f.confirm(&a.check_id, Some(T + 1.0)) {
                        yes.fetch_add(1, Ordering::Relaxed);
                    }
                });
            }
        });
        assert_eq!(yes.load(Ordering::Relaxed), 1);
    }
}
