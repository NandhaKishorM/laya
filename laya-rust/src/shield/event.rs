//! `Event`, `Answer` and `event_from_json` of `laya/shield.py`.

use serde_json::Value;

use super::ACTIONS;
use crate::error::{LayaError, Result};
use crate::laya_router::python_repr_str;
use crate::python_json_reader::PyJson;

/// One thing a caller wants to do (Python `laya.shield.Event`). Leave out what you do not know.
#[derive(Debug, Clone, PartialEq)]
pub struct ShieldEvent {
    /// One of [`SHIELD_ACTIONS`](crate::SHIELD_ACTIONS).
    pub action: String,
    /// The login that acts.
    pub account: String,
    /// `customer`, `business` or `staff`.
    pub role: String,
    /// Your own session id, set after login.
    pub session: String,
    /// The caller's address.
    pub ip: String,
    /// A long-lived cookie or app id that you set yourself.
    pub device: String,
    /// Login: was the password right? Read: was the record found and allowed?
    pub ok: Option<bool>,
    /// What is opened: an account number, a statement id, a path.
    pub resource: String,
    /// Whose record that is, if you know.
    pub owner: String,
    /// Of a payment, or the new limit.
    pub amount: f64,
    /// Account that is paid or added.
    pub to: String,
    /// The balance before the payment.
    pub balance: Option<f64>,
    /// Path, query and body as they arrived.
    pub text: String,
}

impl Default for ShieldEvent {
    fn default() -> Self {
        Self {
            action: "other".to_string(),
            account: String::new(),
            role: "customer".to_string(),
            session: String::new(),
            ip: String::new(),
            device: String::new(),
            ok: None,
            resource: String::new(),
            owner: String::new(),
            amount: 0.0,
            to: String::new(),
            balance: None,
            text: String::new(),
        }
    }
}

/// What the shield says about one event (Python `laya.shield.Answer`).
#[derive(Debug, Clone, PartialEq)]
pub struct ShieldAnswer {
    /// Hand it to [`Shield::confirm`](crate::Shield::confirm) or [`Shield::report`](crate::Shield::report).
    pub check_id: String,
    /// `allow_now`, `require_approval` or `block`.
    pub verdict: &'static str,
    /// Whether the verdict is `allow_now`.
    pub allow: bool,
    /// Why, in Python's order. Do not show them to the caller.
    pub reasons: Vec<&'static str>,
    /// The points.
    pub score: f64,
    /// The phone number or email is new: ask on the one from before, or call.
    pub use_old_contact: bool,
}

const FIELDS: [&str; 13] = [
    "action", "account", "role", "session", "ip", "device", "ok", "resource", "owner", "amount",
    "to", "balance", "text",
];

fn refuse<T>(message: impl Into<String>) -> Result<T> {
    Err(LayaError::InvalidState(message.into()))
}

impl ShieldEvent {
    /// An event of one of [`SHIELD_ACTIONS`](crate::SHIELD_ACTIONS), with everything else left out.
    pub fn new(action: impl Into<String>) -> Self {
        Self {
            action: action.into(),
            ..Self::default()
        }
    }

    /// Python's `event_from_json` over a decoded JSON value. A field it does not know is refused,
    /// because a misspelt `payee` would otherwise be a payment to nobody.
    ///
    /// # Errors
    /// [`LayaError::InvalidState`] with Python's sentence.
    pub fn from_json(data: &Value) -> Result<Self> {
        Self::from_python(&python_of(data))
    }

    /// [`from_json`](Self::from_json) over a JSON text, read as Python's `json.loads` reads it
    /// (`NaN` and `Infinity` included, then refused as numbers).
    ///
    /// # Errors
    /// [`LayaError::Json`] for a text `json.loads` refuses, else as [`from_json`](Self::from_json).
    pub fn from_json_text(text: &str) -> Result<Self> {
        Self::from_python(&PyJson::parse(text)?)
    }

    fn from_python(data: &PyJson) -> Result<Self> {
        let PyJson::Object(entries) = data else {
            return refuse("an event must be a JSON object");
        };
        let unknown = entries
            .iter()
            .map(|(key, _)| key)
            .filter(|key| !FIELDS.contains(&key.as_str()))
            .min(); // byte order of UTF-8 is code point order
        if let Some(unknown) = unknown {
            let shown: String = unknown.chars().take(40).collect();
            return refuse(format!(
                "unknown field {}; use {}",
                python_repr_str(&shown),
                FIELDS.join(", ")
            ));
        }

        let action = data.get("action").and_then(PyJson::as_str);
        let Some(action) = action.filter(|a| ACTIONS.contains(a)) else {
            return refuse(format!("action must be one of {}", ACTIONS.join(", ")));
        };
        let mut event = Self::new(action);
        if let Some(role) = data.get("role") {
            match role.as_str() {
                Some(role @ ("customer" | "business" | "staff")) => event.role = role.to_string(),
                _ => return refuse("role must be customer, business or staff"),
            }
        }
        for (name, most, field) in [
            ("account", 256, &mut event.account),
            ("session", 256, &mut event.session),
            ("ip", 64, &mut event.ip),
            ("device", 256, &mut event.device),
            ("resource", 2048, &mut event.resource),
            ("owner", 256, &mut event.owner),
            ("to", 256, &mut event.to),
            ("text", 20_000, &mut event.text),
        ] {
            let Some(value) = data.get(name) else {
                continue;
            };
            match value.as_str() {
                Some(value) if value.chars().count() <= most => *field = value.to_string(),
                _ => {
                    return refuse(format!(
                        "{name} must be a text of at most {most} characters"
                    ));
                }
            }
        }
        match data.get("ok") {
            None | Some(PyJson::Null) => {}
            Some(PyJson::Bool(ok)) => event.ok = Some(*ok),
            Some(_) => return refuse("ok must be true, false or left out"),
        }
        for name in ["amount", "balance"] {
            let amount = name == "amount";
            let number = match data.get(name) {
                None => continue,
                Some(PyJson::Null) if !amount => continue,
                Some(PyJson::Int(literal)) => PyJson::int_as_f64(literal),
                Some(PyJson::Float(value)) => Some(*value),
                Some(_) => None,
            };
            match number.filter(|n| n.is_finite() && !(amount && *n < 0.0)) {
                Some(number) if amount => event.amount = number,
                Some(number) => event.balance = Some(number),
                None => {
                    let more = if amount { ", 0 or more" } else { "" };
                    return refuse(format!("{name} must be a number{more}"));
                }
            }
        }
        Ok(event)
    }
}

fn python_of(value: &Value) -> PyJson {
    match value {
        Value::Null => PyJson::Null,
        Value::Bool(b) => PyJson::Bool(*b),
        Value::Number(n) => match n.as_f64() {
            Some(f) if n.is_f64() => PyJson::Float(f),
            _ => PyJson::Int(n.to_string()),
        },
        Value::String(s) => PyJson::Str(s.clone()),
        Value::Array(items) => PyJson::Array(items.iter().map(python_of).collect()),
        Value::Object(map) => {
            PyJson::Object(map.iter().map(|(k, v)| (k.clone(), python_of(v))).collect())
        }
    }
}
