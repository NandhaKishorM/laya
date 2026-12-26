//! Replays `tests/golden/routing/shield_probe.json`, what Python's `laya.shield` answered and
//! saved. The format is in `tools/shield_cases.py`. No model. A unit test, because the recorded
//! runs need a fixed key and forget check ids.

use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::sync::LazyLock;

use serde_json::Value;
use sha2::{Digest, Sha256};

use super::*;

const T: f64 = 1_800_000_000.0;

static DOC: LazyLock<Value> = LazyLock::new(|| {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/golden/routing/shield_probe.json");
    let text = fs::read_to_string(&path).expect("shield_probe.json is committed");
    serde_json::from_str(&text).expect("shield_probe.json is JSON")
});

fn array(value: &Value) -> &[Value] {
    value.as_array().expect("an array")
}

fn string(value: &Value) -> &str {
    value.as_str().expect("a string")
}

fn number(value: &Value) -> f64 {
    match value.as_str() {
        Some("nan") => f64::NAN,
        Some("inf") => f64::INFINITY,
        Some("-inf") => f64::NEG_INFINITY,
        _ => value.as_f64().expect("a number"),
    }
}

fn key() -> Vec<u8> {
    let hex = string(&DOC["key"]);
    (0..hex.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).expect("hex"))
        .collect()
}

fn rows(section: &str) -> &'static [Value] {
    let rows = array(&DOC[section]);
    assert!(!rows.is_empty(), "{section} is empty");
    rows
}

fn event(json: &Value, fill: impl Fn(&str) -> String) -> ShieldEvent {
    let mut event = ShieldEvent::default();
    for (name, value) in json.as_object().expect("an event") {
        let text = || fill(string(value));
        match name.as_str() {
            "action" => event.action = text(),
            "account" => event.account = text(),
            "role" => event.role = text(),
            "session" => event.session = text(),
            "ip" => event.ip = text(),
            "device" => event.device = text(),
            "ok" => event.ok = value.as_bool(),
            "resource" => event.resource = text(),
            "owner" => event.owner = text(),
            "amount" => event.amount = number(value),
            "to" => event.to = text(),
            "balance" => event.balance = (!value.is_null()).then(|| number(value)),
            "text" => event.text = text(),
            other => panic!("unknown field {other}"),
        }
    }
    event
}

fn plain(json: &Value) -> ShieldEvent {
    event(json, str::to_string)
}

fn got(a: &ShieldAnswer) -> String {
    format!(
        "{}|{}|{}|{}|{}",
        a.verdict,
        a.reasons.join(","),
        a.score,
        a.use_old_contact,
        a.allow
    )
}

fn expected(out: &[Value]) -> String {
    let reasons: Vec<&str> = array(&out[1]).iter().map(string).collect();
    format!(
        "{}|{}|{}|{}|{}",
        string(&out[0]),
        reasons.join(","),
        number(&out[2]),
        out[3].as_bool().expect("a bool"),
        string(&out[0]) == "allow_now"
    )
}

/// JSON values with `2` equal to `2.0`.
fn numeric(value: &Value) -> Value {
    match value {
        Value::Number(n) => Value::from(n.as_f64().expect("a number")),
        Value::Array(items) => Value::Array(items.iter().map(numeric).collect()),
        Value::Object(map) => {
            Value::Object(map.iter().map(|(k, v)| (k.clone(), numeric(v))).collect())
        }
        other => other.clone(),
    }
}

fn build(options: &Value, state_path: Option<&Path>) -> Shield {
    let mut shield = Shield::new(ShieldOptions {
        traps: array(&options["traps"])
            .iter()
            .map(|t| string(t).to_string())
            .collect(),
        state_path: state_path.map(Path::to_path_buf),
        max_accounts: options["max_accounts"].as_u64().expect("a count") as usize,
        ask_new_device: options["ask_new_device"].as_bool().expect("a bool"),
    })
    .expect("a shield");
    if state_path.is_none() {
        shield.key = key();
    }
    shield
}

fn replay(scenario: &Value, path: &Path) -> Vec<String> {
    let mut options = scenario;
    let mut shield = build(options, None);
    let mut ids: HashMap<u64, Vec<String>> = HashMap::new();
    let mut failures = Vec::new();
    let steps = array(&scenario["steps"]);
    assert!(!steps.is_empty());

    for (index, step) in steps.iter().enumerate() {
        let index = index as u64;
        let op = string(&step["op"]);
        let mut same = |expected: String, actual: String| {
            if expected != actual {
                failures.push(format!("#{index} {op}: expected {expected}, got {actual}"));
            }
        };
        let target = |ids: &HashMap<u64, Vec<String>>| -> String {
            if let Some(id) = step.get("id") {
                return string(id).to_string();
            }
            let at = step.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
            ids[&step["ref"].as_u64().expect("a ref")][at].clone()
        };

        match op {
            "check" => match shield.check(&plain(&step["event"]), Some(number(&step["now"]))) {
                Ok(answer) => {
                    same(expected(array(&step["out"])), got(&answer));
                    ids.insert(index, vec![answer.check_id]);
                }
                Err(e) => same(
                    step["error"].to_string(),
                    Value::from(e.to_string()).to_string(),
                ),
            },
            "bulk" => {
                let count = step["count"].as_u64().expect("count");
                let offset = step["offset"].as_u64().expect("offset");
                let modulus = step["mod"].as_u64().expect("mod");
                let mut list = Vec::new();
                let mut runs: Vec<(u64, String)> = Vec::new();
                let mut confirmed = 0u64;
                for i in 0..count {
                    let now = number(&step["start"]) + i as f64 * number(&step["step"]);
                    let filled = event(&step["event"], |v| {
                        v.replace("{i}", &i.to_string())
                            .replace("{n}", &(i + offset).to_string())
                            .replace("{m}", &(i % modulus).to_string())
                    });
                    let answer = shield.check(&filled, Some(now)).expect("a check");
                    let out = got(&answer);
                    match runs.last_mut() {
                        Some(last) if last.1 == out => last.0 += 1,
                        _ => runs.push((1, out)),
                    }
                    if step["confirm"].as_bool() == Some(true)
                        && answer.verdict == "require_approval"
                        && shield.confirm(&answer.check_id, Some(now + number(&step["after"])))
                    {
                        confirmed += 1;
                    }
                    list.push(answer.check_id);
                }
                ids.insert(index, list);
                let want: Vec<String> = array(&step["out"])
                    .iter()
                    .map(|r| format!("{}x{}", r[0], expected(&array(r)[1..])))
                    .collect();
                let have: Vec<String> = runs.iter().map(|(n, o)| format!("{n}x{o}")).collect();
                same(want.join(";"), have.join(";"));
                same(step["confirmed"].to_string(), confirmed.to_string());
            }
            "confirm" => {
                let done = shield.confirm(&target(&ids), Some(number(&step["now"])));
                same(step["out"].to_string(), done.to_string());
            }
            "report" => {
                let label = string(&step["label"]);
                let now = Some(number(&step["now"]));
                let reported = match step.get("event") {
                    Some(e) => shield.report_event(&plain(e), label, now),
                    None => shield.report(&target(&ids), label, now),
                };
                match reported {
                    Ok(done) => same(step["out"].to_string(), done.to_string()),
                    Err(e) => same(
                        step["error"].to_string(),
                        Value::from(e.to_string()).to_string(),
                    ),
                }
            }
            "forget" => shield.lock().checks.clear(),
            "save" => {
                shield.save(Some(path)).expect("a save");
                let text = fs::read_to_string(path).expect("a state file");
                if step.get("numeric").is_some() {
                    let want: Value = serde_json::from_str(string(&step["state"])).expect("JSON");
                    let have: Value = serde_json::from_str(&text).expect("JSON");
                    same(numeric(&want).to_string(), numeric(&have).to_string());
                    continue;
                }
                if let Some(state) = step.get("state") {
                    same(string(state).to_string(), text.clone());
                }
                same(step["length"].to_string(), text.len().to_string());
                same(
                    string(&step["sha256"]).to_string(),
                    hex(&Sha256::digest(text.as_bytes())),
                );
            }
            "restart" => {
                options = step;
                shield = build(options, Some(path));
                ids.clear();
            }
            "load" => {
                fs::write(path, string(&step["state"])).expect("write");
                fs::write(path.with_file_name("state.json.key"), string(&DOC["key"]))
                    .expect("write");
                shield = build(options, Some(path));
                ids.clear();
            }
            other => panic!("unknown step {other}"),
        }
    }
    failures
}

#[test]
fn every_recorded_story_is_answered_and_saved_as_python_does() {
    let mut report = Vec::new();
    for scenario in rows("scenarios") {
        let folder = tempfile::tempdir().expect("a folder");
        let failures = replay(scenario, &folder.path().join("state.json"));
        if !failures.is_empty() {
            report.push(format!(
                "{}: {} differences, first: {}",
                string(&scenario["name"]),
                failures.len(),
                failures[..failures.len().min(3)].join(" / ")
            ));
        }
    }
    assert!(report.is_empty(), "{}", report.join("\n"));
}

#[test]
fn fingerprints_are_pythons() {
    let mut shield = Shield::new(ShieldOptions::default()).expect("a shield");
    shield.key = key();
    for row in rows("ids") {
        assert_eq!(
            shield.id(string(&row[0]), string(&row[1])),
            string(&row[2]),
            "{row}"
        );
    }
}

#[test]
fn texts_that_look_for_holes_are_pythons() {
    let wrong: Vec<String> = rows("holes")
        .iter()
        .filter(|row| text::looks_for_holes(string(&row[0])) != row[1].as_bool().expect("a bool"))
        .map(Value::to_string)
        .collect();
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn record_numbers_and_neighbourhoods_are_pythons() {
    for row in rows("records") {
        assert_eq!(text::record(string(&row[0])), string(&row[1]), "{row}");
    }
    for row in rows("nets") {
        assert_eq!(text::net(string(&row[0])), string(&row[1]), "{row}");
    }
}

#[test]
fn events_from_outside_are_read_and_refused_as_python_does() {
    for row in rows("from_json") {
        let got = ShieldEvent::from_json_text(string(&row["json"]));
        match row.get("event") {
            Some(want) => assert_eq!(got.expect("an event"), plain(want), "{row}"),
            None => assert_eq!(
                got.expect_err("a refusal").to_string(),
                string(&row["error"]),
                "{row}"
            ),
        }
    }
}

#[test]
fn hmac_is_rfc_4231s() {
    // Cases 2 and 6: a short key, and one longer than a block.
    assert_eq!(
        hex(&hmac_sha256(b"Jefe", b"what do ya want for nothing?")),
        "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
    );
    assert_eq!(
        hex(&hmac_sha256(
            &[0xaa; 131],
            b"Test Using Larger Than Block-Size Key - Hash Key First"
        )),
        "60e431591ee0b67f0d8a26aacbf5b77f8e0bc6213728c5140546040f0ee37f54"
    );
}

#[test]
fn a_state_of_many_parts_is_saved_and_read_back_byte_for_byte() {
    let folder = tempfile::tempdir().expect("a folder");
    let (first, second) = (folder.path().join("a.json"), folder.path().join("b.json"));
    let shield = Shield::new(ShieldOptions::default()).expect("a shield");
    for i in 0..12000 {
        let event = ShieldEvent {
            account: format!("a{i}"),
            device: format!("d{i}"),
            to: format!("payee {}", i % 7),
            amount: 20.0,
            ..ShieldEvent::new("payment")
        };
        shield
            .check(&event, Some(T + f64::from(i)))
            .expect("a check");
    }
    shield.save(Some(&first)).expect("a save");
    let text = fs::read_to_string(&first).expect("a state file");
    assert!(text.len() > 2 << 20, "{} bytes is one part", text.len());
    let read = Shield::new(ShieldOptions {
        state_path: Some(first),
        ..ShieldOptions::default()
    })
    .expect("a shield");
    read.save(Some(&second)).expect("a save");
    assert!(fs::read_to_string(second).expect("a state file") == text);
}

#[test]
fn a_state_file_is_read_as_json_loads_reads_it() {
    let folder = tempfile::tempdir().expect("a folder");
    let path = folder.path().join("state.json");
    fs::write(folder.path().join("state.json.key"), "00ff").expect("write");
    let load = |text: &str| {
        fs::write(&path, text).expect("write");
        Shield::new(ShieldOptions {
            state_path: Some(path.clone()),
            ..ShieldOptions::default()
        })
    };
    // White space, another order, a repeated name (the last wins) and Python's `NaN`.
    let spaced = "\r\n { \"usual\" : [ NaN , 0 ] , \"sources\" : { \"s\" : [ 1 , -Infinity ] , \"s\" : [ 2 , 0 ] } ,\n \"payees\" : { } , \"accounts\" : {} , \"v\" : 1 } \n";
    let shield = load(spaced).expect("a state");
    assert_eq!(shield.lock().sources.len(), 1);
    assert_eq!(
        shield.lock().sources.get("s").map(|s| s.blocked_until),
        Some(2.0)
    );
    for bad in [
        "",
        "[]",
        "{\"accounts\":{},\"payees\":{},\"sources\":{},\"usual\":[0,0]} x",
        "{\"accounts\":{},\"payees\":{},\"sources\":{},\"usual\":[0,0],}",
        "{\"accounts\":{\"a\":[1,{}",
    ] {
        assert!(matches!(load(bad), Err(LayaError::Json(_))), "{bad}");
    }
    let short = "{\"accounts\":{},\"payees\":{},\"usual\":[0,0]}";
    assert!(matches!(load(short), Err(LayaError::InvalidState(_))));
}

#[test]
fn reports_can_come_late_and_be_taken_back() {
    let shield = Shield::new(ShieldOptions::default()).expect("a shield");
    let pay = |who: &str, now: f64| {
        let event = ShieldEvent {
            account: who.into(),
            device: who.into(),
            session: who.into(),
            to: "mule".into(),
            amount: 20.0,
            ..ShieldEvent::new("payment")
        };
        shield.check(&event, Some(now)).expect("a check")
    };
    let mule = |account: &str| ShieldEvent {
        account: account.into(),
        to: "mule".into(),
        ..ShieldEvent::new("payment")
    };
    let first = pay("ana", T);
    shield.lock().checks.clear(); // so many checks later that the id is forgotten
    let later = Some(T + DAY);
    assert!(
        !shield
            .report(&first.check_id, "attack", later)
            .expect("a label")
    );
    assert!(
        shield
            .report_event(&mule("ana"), "attack", later)
            .expect("a label")
    );
    assert_eq!(pay("ben", T + DAY).reasons, ["payee_was_reported"]);
    assert!(
        shield
            .report_event(&mule(""), "safe", later)
            .expect("a label")
    );
    assert!(pay("eva", T + DAY).allow);
}

#[test]
fn a_safe_report_of_an_event_drops_no_live_check() {
    let shield = Shield::new(ShieldOptions::default()).expect("a shield");
    let login = |account: &str| ShieldEvent {
        account: account.into(),
        ok: Some(true),
        ..ShieldEvent::new("login")
    };
    let first = shield.check(&login("first"), Some(T)).expect("a check");
    for i in 1..CHECKS {
        shield
            .check(&login(&format!("u{i}")), Some(T))
            .expect("a check");
    }
    assert!(
        shield
            .report_event(&login("a"), "safe", Some(T))
            .expect("a label")
    );
    assert!(shield.confirm(&first.check_id, Some(T)));
}

#[test]
fn memory_stays_bounded_under_concurrent_checks() {
    let folder = tempfile::tempdir().expect("a folder");
    let shield = Shield::new(ShieldOptions {
        max_accounts: 50,
        ..ShieldOptions::default()
    })
    .expect("a shield");
    let path = folder.path().join("s.json");
    std::thread::scope(|scope| {
        for worker in 0..6 {
            let (shield, path) = (&shield, &path);
            scope.spawn(move || {
                for i in (worker..3000).step_by(6) {
                    let event = ShieldEvent {
                        account: format!("a{i}"),
                        device: format!("d{i}"),
                        session: format!("s{i}"),
                        ip: format!("198.51.{}.9", i % 250),
                        ok: Some(i % 2 == 0),
                        ..ShieldEvent::new("login")
                    };
                    shield.check(&event, Some(T + i as f64)).expect("a check");
                    if i % 500 == 0 {
                        shield.save(Some(path)).expect("a save");
                    }
                }
            });
        }
    });
    let inner = shield.lock();
    assert_eq!(inner.accounts.len(), 50);
    assert_eq!(inner.sessions.len(), 50);
    assert_eq!(inner.sources.len(), 50);
}
