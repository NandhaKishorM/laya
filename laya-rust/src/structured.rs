//! Schema-driven decisions: turn a JSON schema into Laya questions, and project the answers back
//! onto the schema's shape. Ports `laya/structured.py` (laya 0.6.0).
//!
//! The mapping is a documented subset: an object of properties, each an enum or `const` choice, a
//! boolean, or a bounded integer scale. Anything that cannot be answered from a fixed option set
//! (free strings, arrays, nested objects) is rejected with a [`LayaError::SchemaError`] that names
//! the path.
//!
//! ```no_run
//! # use laya::{LayaEngine, PredictOptions};
//! # use serde_json::json;
//! # let engine = LayaEngine::from_directory("x")?;
//! let schema = json!({
//!     "type": "object",
//!     "properties": {
//!         "department": {"enum": ["billing", "support", "sales"]},
//!         "urgency": {"type": "integer", "minimum": 0, "maximum": 2},
//!         "needs_human": {"type": "boolean"}
//!     }
//! });
//! let values = engine.decide("My card was charged twice", &schema, &PredictOptions::new())?;
//! println!("{}", serde_json::Value::Object(values));
//! # Ok::<(), laya::LayaError>(())
//! ```
//!
//! Input is a [`serde_json::Value`] schema only. Python's pydantic helpers
//! (`questions_from_pydantic`, `answer_to_pydantic`) are Python-only: there is no typed-model
//! mapping in this crate.
//!
//! Python reads a schema with `json.load`, which keeps an integer of any size. A
//! [`serde_json::Value`] cannot (this crate does not turn on `serde_json`'s `arbitrary_precision`),
//! so the planner works on the crate's own Python-shaped reader value, which keeps an integer as
//! its literal, and a `Value` is converted into it first. A schema read from text with
//! `questions_from_json_schema_text` therefore keeps an enum value or a score bound wider than 64
//! bits exactly, as Python does; the decided values are still `Value`s, where such an integer is
//! the nearest double.

use crate::answers::{Answer, LayaResult, Usage};
use crate::calibration::Calibration;
use crate::confidence::MinConfidence;
use crate::error::{LayaError, Result};
use crate::laya_router::{RouteDecision, python_repr_str};
use crate::python_json::PythonJson;
use crate::python_json_reader::PyJson;
use crate::questions::{Question, QuestionSet};
use indexmap::IndexMap;
use serde_json::{Map, Value};
use std::borrow::Cow;
use std::collections::HashSet;

/// Most properties a schema may have (Python `MAX_PROPERTIES`).
pub const MAX_PROPERTIES: usize = 32;
/// Most options an enum may have (Python `MAX_OPTIONS`).
pub const MAX_OPTIONS: usize = 32;
/// Most levels a bounded integer may span (Python `MAX_SCORE_LEVELS`).
pub const MAX_SCORE_LEVELS: usize = 10;

fn schema_error<T>(message: String) -> Result<T> {
    Err(LayaError::SchemaError(message))
}

// ---------------------------------------------------------------------------------------------
// Python renderings of JSON values: `type(x).__name__`, `repr(x)`, `str(x)` and truthiness.

type Obj = Vec<(String, PyJson)>;

fn type_name(value: &PyJson) -> &'static str {
    match value {
        PyJson::Null => "NoneType",
        PyJson::Bool(_) => "bool",
        PyJson::Int(_) => "int",
        PyJson::Float(_) => "float",
        PyJson::Str(_) => "str",
        PyJson::Array(_) => "list",
        PyJson::Object(_) => "dict",
    }
}

/// Python's `repr()` of a value as `json.load` would have produced it.
fn py_repr(value: &PyJson) -> String {
    match value {
        PyJson::Null => "None".to_string(),
        PyJson::Bool(true) => "True".to_string(),
        PyJson::Bool(false) => "False".to_string(),
        PyJson::Int(literal) => int_text(literal).to_string(),
        PyJson::Float(f) if f.is_nan() => "nan".to_string(),
        PyJson::Float(f) if f.is_infinite() => if *f > 0.0 { "inf" } else { "-inf" }.to_string(),
        PyJson::Float(f) => PythonJson::repr(*f),
        PyJson::Str(s) => python_repr_str(s),
        PyJson::Array(items) => format!(
            "[{}]",
            items.iter().map(py_repr).collect::<Vec<_>>().join(", ")
        ),
        PyJson::Object(map) => format!(
            "{{{}}}",
            map.iter()
                .map(|(k, v)| format!("{}: {}", python_repr_str(k), py_repr(v)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

/// An integer literal as Python's `int` prints it: `-0` is `0`.
fn int_text(literal: &str) -> &str {
    if literal == "-0" { "0" } else { literal }
}

/// Python's `str()` of a value. A string is itself, everything else is its `repr`.
fn py_str(value: &PyJson) -> String {
    match value {
        PyJson::Str(s) => s.clone(),
        other => py_repr(other),
    }
}

/// Python's `_choice_label`: the JSON spelling of a bool (`true`, `false`) and of `None`
/// (`null`), else `str(v)`.
fn choice_label(value: &PyJson) -> String {
    match value {
        PyJson::Null => "null".to_string(),
        PyJson::Bool(b) => b.to_string(),
        other => py_str(other),
    }
}

/// Python's truthiness of a JSON value.
fn truthy(value: &PyJson) -> bool {
    match value {
        PyJson::Null => false,
        PyJson::Bool(b) => *b,
        PyJson::Int(literal) => literal.trim_start_matches('-').bytes().any(|b| b != b'0'),
        PyJson::Float(f) => *f != 0.0,
        PyJson::Str(s) => !s.is_empty(),
        PyJson::Array(a) => !a.is_empty(),
        PyJson::Object(o) => !o.is_empty(),
    }
}

/// The reader value of a `serde_json::Value`: an integer keeps its literal.
fn from_value(value: &Value) -> PyJson {
    match value {
        Value::Null => PyJson::Null,
        Value::Bool(b) => PyJson::Bool(*b),
        Value::Number(n) => match (n.as_i64(), n.as_u64()) {
            (Some(i), _) => PyJson::Int(i.to_string()),
            (None, Some(u)) => PyJson::Int(u.to_string()),
            _ => PyJson::Float(n.as_f64().unwrap_or(f64::NAN)),
        },
        Value::String(s) => PyJson::Str(s.clone()),
        Value::Array(items) => PyJson::Array(items.iter().map(from_value).collect()),
        Value::Object(map) => PyJson::Object(
            map.iter()
                .map(|(k, v)| (k.clone(), from_value(v)))
                .collect(),
        ),
    }
}

/// `dict.get(key)` as a `Some` of the stored value, whatever it is (a JSON `null` included).
fn lookup<'a>(map: &'a [(String, PyJson)], key: &str) -> Option<&'a PyJson> {
    map.iter().find(|(k, _)| k == key).map(|(_, v)| v)
}

/// `dict.get(key)`, where a JSON `null` reads as Python's `None` and so as absent.
fn get<'a>(map: &'a [(String, PyJson)], key: &str) -> Option<&'a PyJson> {
    lookup(map, key).filter(|value| !matches!(value, PyJson::Null))
}

fn has(map: &[(String, PyJson)], key: &str) -> bool {
    lookup(map, key).is_some()
}

/// `dict[key] = value`: an existing key keeps its position.
fn set(map: &mut Obj, key: &str, value: PyJson) {
    match map.iter_mut().find(|(k, _)| k == key) {
        Some(entry) => entry.1 = value,
        None => map.push((key.to_string(), value)),
    }
}

fn is_text(value: Option<&PyJson>, text: &str) -> bool {
    matches!(value, Some(PyJson::Str(s)) if s == text)
}

/// The prompt: the schema's own `description` when it is truthy, else the default wording.
fn instructions(description: Option<&PyJson>, default: String) -> Value {
    match description {
        Some(value) if truthy(value) => value.to_value(),
        _ => Value::String(default),
    }
}

// ---------------------------------------------------------------------------------------------
// Planning

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FieldKind {
    Choice,
    Score,
    Noul,
}

/// One planned field (Python `_Field`).
#[derive(Debug, Clone)]
pub(crate) struct Field {
    name: String,
    kind: FieldKind,
    question: Question,
    /// Choice: `(label, value)`.
    options: Vec<(String, Value)>,
    /// Score: the value of level 0.
    minimum: Option<PyInt>,
    /// Score: how many levels the field has.
    levels: usize,
}

fn enum_field(
    path: &str,
    name: &str,
    values: &PyJson,
    description: Option<&PyJson>,
) -> Result<Field> {
    let PyJson::Array(values) = values else {
        return schema_error(format!(
            "{path}: 'enum' must be an array of values, got {}",
            type_name(values)
        ));
    };
    if values.len() > MAX_OPTIONS {
        return schema_error(format!(
            "{path}: {} options exceeds MAX_OPTIONS={MAX_OPTIONS}",
            values.len()
        ));
    }
    if values.is_empty() {
        return schema_error(format!("{path}: 'enum' must not be empty"));
    }
    // Check duplicate labels before collapsing a two-valued boolean enum to a noul.
    let options: Vec<(String, Value)> = values
        .iter()
        .map(|v| (choice_label(v), v.to_value()))
        .collect();
    let mut labels = HashSet::new();
    if !options
        .iter()
        .all(|(label, _)| labels.insert(label.as_str()))
    {
        return schema_error(format!(
            "{path}: enum values produce duplicate choice labels"
        ));
    }
    if values.iter().all(|v| matches!(v, PyJson::Bool(_)))
        && values.iter().any(|v| matches!(v, PyJson::Bool(true)))
        && values.iter().any(|v| matches!(v, PyJson::Bool(false)))
    {
        return Ok(noul_field(name, description));
    }
    let question = Question::choice_labels(
        instructions(description, format!("What is `{name}`?")),
        options.iter().map(|(label, _)| label.clone()),
    )?;
    Ok(Field {
        name: name.to_string(),
        kind: FieldKind::Choice,
        question,
        options,
        minimum: None,
        levels: 0,
    })
}

fn noul_field(name: &str, description: Option<&PyJson>) -> Field {
    Field {
        name: name.to_string(),
        kind: FieldKind::Noul,
        question: Question::noul(
            instructions(description, format!("Is `{name}` true?")),
            Value::Null,
            Value::Null,
        ),
        options: Vec::new(),
        minimum: None,
        levels: 0,
    }
}

/// A signed integer of any size, as Python's `int`: a score's bounds, span and level values. Only
/// what `_score_field` and `_project` do with them: compare, subtract, add a level, print.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PyInt {
    negative: bool,
    /// Decimal digits, most significant first, no leading zero ("0" for zero).
    digits: String,
}

impl PyInt {
    /// A JSON integer literal (`-?[0-9]+`); `-0` is zero, as Python reads it.
    fn parse(literal: &str) -> Option<Self> {
        let (negative, body) = match literal.strip_prefix('-') {
            Some(rest) => (true, rest),
            None => (false, literal),
        };
        if body.is_empty() || !body.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        Some(Self::new(negative, body))
    }

    fn new(negative: bool, digits: &str) -> Self {
        let digits = digits.trim_start_matches('0');
        let digits = if digits.is_empty() { "0" } else { digits };
        Self {
            negative: negative && digits != "0",
            digits: digits.to_string(),
        }
    }

    fn from_usize(n: usize) -> Self {
        Self::new(false, &n.to_string())
    }

    fn cmp_magnitude(a: &str, b: &str) -> std::cmp::Ordering {
        a.len().cmp(&b.len()).then_with(|| a.cmp(b))
    }

    fn add_magnitude(a: &str, b: &str) -> String {
        let (a, b) = (a.as_bytes(), b.as_bytes());
        let mut out = Vec::with_capacity(a.len().max(b.len()) + 1);
        let (mut i, mut j, mut carry) = (a.len(), b.len(), 0u8);
        while i > 0 || j > 0 || carry > 0 {
            let mut d = carry;
            if i > 0 {
                i -= 1;
                d += a[i] - b'0';
            }
            if j > 0 {
                j -= 1;
                d += b[j] - b'0';
            }
            out.push(b'0' + d % 10);
            carry = d / 10;
        }
        out.reverse();
        String::from_utf8(out).expect("ASCII digits")
    }

    /// `a - b` for magnitudes with `a >= b`.
    fn sub_magnitude(a: &str, b: &str) -> String {
        let (a, b) = (a.as_bytes(), b.as_bytes());
        let mut out = Vec::with_capacity(a.len());
        let (mut i, mut j, mut borrow) = (a.len(), b.len(), 0i8);
        while i > 0 {
            i -= 1;
            let mut d = (a[i] - b'0') as i8 - borrow;
            if j > 0 {
                j -= 1;
                d -= (b[j] - b'0') as i8;
            }
            borrow = i8::from(d < 0);
            out.push(b'0' + (d + 10 * borrow) as u8);
        }
        out.reverse();
        String::from_utf8(out).expect("ASCII digits")
    }

    fn add(&self, other: &Self) -> Self {
        if self.negative == other.negative {
            return Self::new(
                self.negative,
                &Self::add_magnitude(&self.digits, &other.digits),
            );
        }
        match Self::cmp_magnitude(&self.digits, &other.digits) {
            std::cmp::Ordering::Less => Self::new(
                other.negative,
                &Self::sub_magnitude(&other.digits, &self.digits),
            ),
            _ => Self::new(
                self.negative,
                &Self::sub_magnitude(&self.digits, &other.digits),
            ),
        }
    }

    fn neg(&self) -> Self {
        Self::new(!self.negative, &self.digits)
    }

    fn sub(&self, other: &Self) -> Self {
        self.add(&other.neg())
    }

    /// The value as JSON: an integer when it fits `i64` or `u64`, else the nearest double.
    fn to_value(&self) -> Value {
        let text = self.to_string();
        if let Ok(i) = text.parse::<i64>() {
            Value::from(i)
        } else if let Ok(u) = text.parse::<u64>() {
            Value::from(u)
        } else {
            Value::from(text.parse::<f64>().expect("decimal digits"))
        }
    }
}

impl Ord for PyInt {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        match (self.negative, other.negative) {
            (false, true) => std::cmp::Ordering::Greater,
            (true, false) => std::cmp::Ordering::Less,
            (false, false) => Self::cmp_magnitude(&self.digits, &other.digits),
            (true, true) => Self::cmp_magnitude(&other.digits, &self.digits),
        }
    }
}

impl PartialOrd for PyInt {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl std::fmt::Display for PyInt {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.negative {
            f.write_str("-")?;
        }
        f.write_str(&self.digits)
    }
}

/// A JSON integer (not a bool, not a float) as Python's `int`, of any size; `None` otherwise.
fn as_int(value: Option<&PyJson>) -> Option<PyInt> {
    match value {
        Some(PyJson::Int(literal)) => PyInt::parse(literal),
        _ => None,
    }
}

fn score_field(path: &str, name: &str, prop: &Obj, description: Option<&PyJson>) -> Result<Field> {
    let (Some(lo), Some(hi)) = (
        as_int(lookup(prop, "minimum")),
        as_int(lookup(prop, "maximum")),
    ) else {
        return schema_error(format!(
            "{path}: a numeric field needs integer 'minimum' and 'maximum' to become a score"
        ));
    };
    if hi < lo {
        return schema_error(format!("{path}: 'maximum' {hi} is below 'minimum' {lo}"));
    }
    let span = hi.sub(&lo).add(&PyInt::from_usize(1));
    if span > PyInt::from_usize(MAX_SCORE_LEVELS) {
        return schema_error(format!(
            "{path}: {span} levels exceeds MAX_SCORE_LEVELS={MAX_SCORE_LEVELS}; narrow the \
             range or use an enum"
        ));
    }
    // At most MAX_SCORE_LEVELS here, and at least 1 (hi >= lo).
    let levels: usize = span.to_string().parse().expect("a small span");
    let question = Question::score(
        instructions(description, format!("Score `{name}` from {lo} to {hi}")),
        (0..levels).map(|i| Value::String(lo.add(&PyInt::from_usize(i)).to_string())),
    )?;
    Ok(Field {
        name: name.to_string(),
        kind: FieldKind::Score,
        question,
        options: Vec::new(),
        minimum: Some(lo),
        levels,
    })
}

const LOCAL_REFS: [(&str, &str); 2] = [("#/$defs/", "$defs"), ("#/definitions/", "definitions")];

/// RFC 6901 requires this order: decoding `~0` first would turn `~01` into `/`.
fn unescape_pointer_token(token: &str) -> String {
    token.replace("~1", "/").replace("~0", "~")
}

/// Replace a local `$ref` with the definition it names, the property's own keys on top. The
/// definition's own `description` is dropped (it describes the type, not this field).
fn inline_ref(path: &str, prop: &Obj, root: &Obj, seen: &[String]) -> Result<(Obj, Vec<String>)> {
    let reference = lookup(prop, "$ref").unwrap_or(&PyJson::Null);
    if let PyJson::Str(text) = reference
        && seen.contains(text)
    {
        return schema_error(format!(
            "{path}: $ref {} is recursive; flatten the schema",
            py_repr(reference)
        ));
    }
    let mut target = None;
    for (prefix, key) in LOCAL_REFS {
        if let (PyJson::Str(text), Some(PyJson::Object(defs))) = (reference, lookup(root, key))
            && let Some(rest) = text.strip_prefix(prefix)
        {
            target = lookup(defs, &unescape_pointer_token(rest));
        }
    }
    let (Some(PyJson::Object(target)), PyJson::Str(text)) = (target, reference) else {
        return schema_error(format!(
            "{path}: $ref {} does not resolve to an entry of this schema's '$defs' or \
             'definitions'",
            py_repr(reference)
        ));
    };
    // A `$ref` the definition carries is an alias, followed by the caller's loop.
    let mut merged: Obj = target
        .iter()
        .filter(|(k, _)| k != "description")
        .cloned()
        .collect();
    for (k, v) in prop {
        if k != "$ref" {
            set(&mut merged, k, v.clone());
        }
    }
    let mut seen = seen.to_vec();
    seen.push(text.clone());
    Ok((merged, seen))
}

fn field(path: &str, name: &str, prop: &PyJson, root: &Obj, seen: &[String]) -> Result<Field> {
    let PyJson::Object(first) = prop else {
        return schema_error(format!(
            "{path}: property must be an object, got {}",
            type_name(prop)
        ));
    };
    let mut prop = first.clone();
    let mut seen = seen.to_vec();
    while has(&prop, "$ref") {
        (prop, seen) = inline_ref(path, &prop, root, &seen)?;
    }
    let description = get(&prop, "description");

    // `Optional[X]` renders as `anyOf: [X, {"type": "null"}]`; a one-item `allOf` is that schema.
    if !["const", "enum", "type"].iter().any(|key| has(&prop, key)) {
        if let Some(PyJson::Array(wrapped)) = get(&prop, "allOf")
            && wrapped.len() == 1
            && let PyJson::Object(inner) = &wrapped[0]
        {
            let mut branch = inner.clone();
            for (k, v) in &prop {
                if k != "allOf" {
                    set(&mut branch, k, v.clone());
                }
            }
            return field(path, name, &PyJson::Object(branch), root, &seen);
        }
        let union = match get(&prop, "anyOf") {
            Some(value) if truthy(value) => Some(value),
            _ => get(&prop, "oneOf"),
        };
        // Only an array of object schemas can use the `Optional[...]` shortcut; anything else is
        // not a recognised optional wrapper and reaches the "unsupported schema" rejection below.
        if let Some(PyJson::Array(items)) = union
            && items.iter().all(|b| matches!(b, PyJson::Object(_)))
        {
            let branches: Vec<&Obj> = items
                .iter()
                .filter_map(|b| match b {
                    PyJson::Object(m) if !is_text(lookup(m, "type"), "null") => Some(m),
                    _ => None,
                })
                .collect();
            if branches.len() != 1 {
                return schema_error(format!(
                    "{path}: only 'Optional[...]' unions (one non-null branch) are supported, \
                     got {}",
                    branches.len()
                ));
            }
            let mut branch = branches[0].clone();
            if !has(&branch, "description") {
                set(
                    &mut branch,
                    "description",
                    description.cloned().unwrap_or(PyJson::Null),
                );
            }
            return field(path, name, &PyJson::Object(branch), root, &seen);
        }
    }
    if let Some(value) = lookup(&prop, "const") {
        return enum_field(path, name, &PyJson::Array(vec![value.clone()]), description);
    }
    if let Some(value) = lookup(&prop, "enum") {
        return enum_field(path, name, value, description);
    }

    let mut jtype = get(&prop, "type").cloned();
    if let Some(PyJson::Array(types)) = &jtype {
        // nullable: ["string", "null"]
        let non_null: Vec<&PyJson> = types
            .iter()
            .filter(|t| !matches!(t, PyJson::Str(s) if s == "null"))
            .collect();
        if non_null.len() > 1 {
            return schema_error(format!(
                "{path}: 'type' has multiple non-null types; unions are not supported"
            ));
        }
        jtype = non_null.first().map(|t| (*t).clone());
    }
    let named = match &jtype {
        Some(PyJson::Str(text)) => text.as_str(),
        _ => "",
    };
    match named {
        "boolean" => Ok(noul_field(name, description)),
        "string" => schema_error(format!(
            "{path}: a free string cannot be a fixed option set; use 'enum' or a boolean"
        )),
        "integer" | "number" => score_field(path, name, &prop, description),
        "array" => schema_error(format!(
            "{path}: arrays are not supported; ask one field per element"
        )),
        "object" => schema_error(format!(
            "{path}: nested objects are not supported; flatten the schema"
        )),
        _ => schema_error(format!(
            "{path}: unsupported schema {}",
            py_repr(&PyJson::Object(prop))
        )),
    }
}

/// Validate a JSON schema and return one planned field per property (Python
/// `plan_from_json_schema`).
fn plan_pyjson(schema: &PyJson) -> Result<Vec<Field>> {
    let PyJson::Object(schema) = schema else {
        return schema_error(format!(
            "expected a JSON schema object, got {}",
            type_name(schema)
        ));
    };
    let type_ok = match get(schema, "type") {
        None => true,
        Some(value) => is_text(Some(value), "object"),
    };
    if !type_ok || !has(schema, "properties") {
        return schema_error("the top level must be an object with 'properties'".to_string());
    }
    let Some(PyJson::Object(properties)) = lookup(schema, "properties") else {
        return schema_error("'properties' must be a non-empty object".to_string());
    };
    if properties.is_empty() {
        return schema_error("'properties' must be a non-empty object".to_string());
    }
    if properties.len() > MAX_PROPERTIES {
        return schema_error(format!(
            "{} properties exceeds MAX_PROPERTIES={MAX_PROPERTIES}",
            properties.len()
        ));
    }
    properties
        .iter()
        .map(|(name, prop)| field(&format!("properties.{name}"), name, prop, schema, &[]))
        .collect()
}

pub(crate) fn plan_from_json_schema(schema: &Value) -> Result<Vec<Field>> {
    plan_pyjson(&from_value(schema))
}

fn question_set(fields: &[Field]) -> Result<QuestionSet> {
    let mut set = QuestionSet::new();
    for f in fields {
        set.insert(f.name.clone(), f.question.clone())?;
    }
    Ok(set)
}

/// Turn a JSON schema into Laya questions, one per property in property order (Python
/// `questions_from_json_schema`). Errors are [`LayaError::SchemaError`].
pub fn questions_from_json_schema(schema: &Value) -> Result<QuestionSet> {
    question_set(&plan_from_json_schema(schema)?)
}

/// [`questions_from_json_schema`] over a schema given as JSON text, read as Python's `json.loads`
/// reads it: an integer wider than 64 bits stays exact (an enum value's label, a score bound).
/// Use it when a schema may hold such integers: a [`Value`] holds them only as the nearest double.
pub fn questions_from_json_schema_text(text: &str) -> Result<QuestionSet> {
    question_set(&plan_pyjson(&PyJson::parse(text)?)?)
}

// ---------------------------------------------------------------------------------------------
// Projection

/// The finite number a reported value reads as, `None` when it is not usable. Python's
/// `_answer_number` (`float(value)`, or `None` when it raises or is not finite). The `None`,
/// list, mapping and string payloads it also refuses cannot occur here: the answers are typed.
/// Non-finite doubles can, because [`crate::ChoiceAnswer::new`], [`crate::ScoreAnswer::new`] and
/// [`crate::NoulAnswer::new`] are public and check nothing.
fn answer_number(value: f64) -> Option<f64> {
    value.is_finite().then_some(value)
}

/// The level a score field's answer reports (an index into the field's levels), `None` for no
/// usable answer. Python's `_project`, score branch.
fn score_level(f: &Field, answer: &Answer) -> Option<usize> {
    // `probs`: a score answer reports its levels as "0", "1", ...; a choice answer reports its
    // labels, which name a level only when a label is a canonical integer. A noul answer has none.
    let reported: Vec<(String, f64)> = match answer {
        Answer::Score(s) => s
            .probabilities
            .iter()
            .enumerate()
            .map(|(i, p)| (i.to_string(), *p))
            .collect(),
        Answer::Choice(c) => c
            .probabilities
            .iter()
            .map(|(label, p)| (label.clone(), *p))
            .collect(),
        Answer::Noul(_) => Vec::new(),
    };
    let index = if !reported.is_empty() {
        // The keys that read as a level index: `int(key)` succeeds and `key == str(i)`. A
        // truthy non-mapping `probabilities` cannot occur (typed).
        let mut candidates: Vec<(PyInt, f64)> = reported
            .iter()
            .filter_map(|(key, weight)| {
                let level = PyInt::parse(key).filter(|level| level.to_string() == *key)?;
                Some((level, *weight))
            })
            .collect();
        // None: the field is omitted (a choice answer's labels name no level).
        if candidates.is_empty() {
            return None;
        }
        // One unreadable weight among the candidates omits the whole field.
        let mut weights = Vec::with_capacity(candidates.len());
        for (_, weight) in &candidates {
            weights.push(answer_number(*weight)?);
        }
        for (candidate, weight) in candidates.iter_mut().zip(&weights) {
            candidate.1 = *weight;
        }
        // `max(sorted(indices), key=weight)`: the first of the highest, lowest index first.
        candidates.sort_by(|a, b| a.0.cmp(&b.0));
        let mut best = &candidates[0];
        for candidate in &candidates[1..] {
            if candidate.1 > best.1 {
                best = candidate;
            }
        }
        // A negative or oversized index is past the field's own levels: no usable answer.
        best.0.to_string().parse::<usize>().ok()?
    } else if let Answer::Score(s) = answer {
        // `int(round(float(answer["score"])))`: the probability-weighted level index, rounded half
        // to even, with no minimum taken off. A non-finite score is no usable answer.
        let score = answer_number(s.score)?;
        let rounded = score.round_ties_even();
        if rounded < 0.0 || rounded >= f.levels as f64 {
            return None;
        }
        rounded as usize
    } else {
        // Neither `probabilities` nor `score`: no usable answer.
        return None;
    };
    (index < f.levels).then_some(index)
}

fn project_field(f: &Field, answer: &Answer) -> Option<Value> {
    if answer.low_confidence() {
        return Some(Value::Null);
    }
    match f.kind {
        // An answer with no `noul` field, or a non-finite one, is no usable answer: the field is
        // omitted.
        FieldKind::Noul => answer
            .as_noul()
            .and_then(|n| answer_number(n.probability))
            .map(|p| Value::Bool(p >= 0.5)),
        FieldKind::Score => score_level(f, answer).map(|level| {
            let minimum = f.minimum.clone().unwrap_or_else(|| PyInt::from_usize(0));
            minimum.add(&PyInt::from_usize(level)).to_value()
        }),
        // An answer with no `choice`, or naming none of the field's options, is omitted.
        FieldKind::Choice => answer.as_choice().and_then(|c| {
            f.options
                .iter()
                .find(|(label, _)| *label == c.choice)
                .map(|(_, value)| value.clone())
        }),
    }
}

fn project(answers: &LayaResult, fields: &[Field]) -> Map<String, Value> {
    let mut values = Map::new();
    for f in fields {
        if let Some(answer) = answers.get(&f.name)
            && let Some(value) = project_field(f, answer)
        {
            values.insert(f.name.clone(), value);
        }
    }
    values
}

/// Project Laya answers onto the schema values: a choice's value, an integer level (plus the
/// schema's `minimum`), a boolean; `null` for an answer the `min_confidence` gate flagged and no
/// entry for a property that was not answered, or whose answer names none of the field's options
/// or levels, or is of another type (Python `answers_to_json`).
///
/// A `noul`, a `score` or a probability weight that is not a finite number is no usable answer,
/// and omits the field (Python 0.6.0, #1697): a score field with one such weight among its
/// candidate level indices is omitted whole, not just that index. The answer constructors are
/// public and check nothing, so a caller can build such an answer; so can a model.
pub fn answers_to_json(answers: &LayaResult, schema: &Value) -> Result<Map<String, Value>> {
    Ok(project(answers, &plan_from_json_schema(schema)?))
}

/// [`answers_to_json`] over a schema given as JSON text, exact for integers wider than 64 bits;
/// see [`questions_from_json_schema_text`].
pub fn answers_to_json_text(answers: &LayaResult, schema: &str) -> Result<Map<String, Value>> {
    Ok(project(answers, &plan_pyjson(&PyJson::parse(schema)?)?))
}

// ---------------------------------------------------------------------------------------------
// Details

/// The detailed result of `decide`. Python's `DecisionResult`.
///
/// `confidence`, `probabilities`, `answer_confidence` are keyed by field, in the order of the
/// answers. `answer_confidence` is `max(p)` per field, read with no fallback to `confidence`: a
/// field that reported no usable value maps to `None`, which is not a reported `0.0`.
/// `confidence` keeps each type's own formula (normalised entropy for choice and score,
/// `max(p, 1 - p)` for noul). `probabilities` is the choice map by label, the score map by level
/// index (`"0"`, `"1"`, ...), and for noul `{"false": round4(1 - p), "true": round4(p)}`.
///
/// In questions mode (no schema) there is no schema-shaped output: Python's `values` is
/// `dict(answers)`, the raw answers, and so it is here, each rendered as Python's answer dict
/// (`type`, `choice` or `score` or `noul`, `probabilities`, `confidence`, ...); the typed form is
/// `answers`.
#[derive(Debug, Clone)]
pub struct DecisionResult {
    /// The schema-shaped output, in property order. An answer the gate flagged is `null`; a
    /// property with no usable answer is omitted. With questions, the raw answers.
    pub values: Map<String, Value>,
    /// `confidence` per field.
    pub confidence: IndexMap<String, f64>,
    /// Probabilities per field.
    pub probabilities: IndexMap<String, IndexMap<String, f64>>,
    /// Laya's raw answer per field, in the order they were asked.
    pub answers: IndexMap<String, Answer>,
    /// Token accounting for the call.
    pub usage: Usage,
    /// The routing decision, when the call went through a router.
    pub routing: Option<RouteDecision>,
    /// `answer_confidence` per field, `None` for a field with no usable value.
    pub answer_confidence: IndexMap<String, Option<f64>>,
}

/// Ports `answer_confidence_value`: the answer's `answer_confidence` if it is a finite number,
/// else `None`. Deliberately no fallback to `confidence`.
fn answer_confidence_value(answer: &Answer) -> Option<f64> {
    Some(answer.answer_confidence()).filter(|v| v.is_finite())
}

/// The raw answers of a result, by field, in the order they were asked.
pub(crate) fn answer_map(result: &LayaResult) -> IndexMap<String, Answer> {
    result
        .iter()
        .map(|(name, answer)| (name.to_string(), answer.clone()))
        .collect()
}

/// One answer as Python's answer dict.
fn raw_answer(answer: &Answer) -> Value {
    let number = |f: f64| Value::from(f);
    let mut raw = Map::new();
    raw.insert(
        "type".to_string(),
        Value::from(match answer {
            Answer::Choice(_) => "choice",
            Answer::Score(_) => "score",
            Answer::Noul(_) => "noul",
        }),
    );
    match answer {
        Answer::Choice(c) => {
            raw.insert("choice".to_string(), Value::from(c.choice.clone()));
            let by_label: Map<String, Value> = c
                .probabilities
                .iter()
                .map(|(label, p)| (label.clone(), number(*p)))
                .collect();
            raw.insert("probabilities".to_string(), Value::Object(by_label));
        }
        Answer::Score(s) => {
            raw.insert("score".to_string(), number(s.score));
            let legend: Map<String, Value> = s
                .legend
                .iter()
                .enumerate()
                .map(|(i, level)| (i.to_string(), level.clone()))
                .collect();
            raw.insert("legend".to_string(), Value::Object(legend));
            let by_level: Map<String, Value> = s
                .probabilities
                .iter()
                .enumerate()
                .map(|(i, p)| (i.to_string(), number(*p)))
                .collect();
            raw.insert("probabilities".to_string(), Value::Object(by_level));
        }
        Answer::Noul(n) => {
            raw.insert("noul".to_string(), number(n.probability));
        }
    }
    raw.insert("confidence".to_string(), number(answer.confidence()));
    raw.insert(
        "answer_confidence".to_string(),
        number(answer.answer_confidence()),
    );
    let mut action = Map::new();
    action.insert(
        "act_probability".to_string(),
        number(answer.action().act_probability),
    );
    raw.insert("action".to_string(), Value::Object(action));
    if let Some(window) = answer.window() {
        let mut w = Map::new();
        w.insert("index".to_string(), Value::from(window.index));
        w.insert("token_start".to_string(), Value::from(window.token_start));
        w.insert("token_end".to_string(), Value::from(window.token_end));
        w.insert("count".to_string(), Value::from(window.count));
        raw.insert("window".to_string(), Value::Object(w));
    }
    if answer.low_confidence() {
        raw.insert("low_confidence".to_string(), Value::Bool(true));
    }
    if let Some(abstention) = answer.abstention() {
        raw.insert("abstention".to_string(), Value::from(abstention));
        raw.insert(
            "abstention_threshold".to_string(),
            answer.abstention_threshold().map_or(Value::Null, number),
        );
    }
    Value::Object(raw)
}

/// Python's `dict(answers)`: every raw answer, by field.
fn raw_answers(result: &LayaResult) -> Map<String, Value> {
    result
        .iter()
        .map(|(name, answer)| (name.to_string(), raw_answer(answer)))
        .collect()
}

fn details(values: Map<String, Value>, result: LayaResult) -> DecisionResult {
    let mut confidence = IndexMap::new();
    let mut answer_confidence = IndexMap::new();
    let mut probabilities = IndexMap::new();
    for (name, answer) in result.iter() {
        // Python `_details`: an unreadable `confidence` reports 0.0 (`_answer_number` is None).
        confidence.insert(
            name.to_string(),
            answer_number(answer.confidence()).unwrap_or(0.0),
        );
        answer_confidence.insert(name.to_string(), answer_confidence_value(answer));
        let probs: IndexMap<String, f64> = match answer {
            Answer::Noul(n) => {
                // An unreadable `noul` reports 0.0: {"false": 1.0, "true": 0.0}.
                let p = answer_number(n.probability).unwrap_or(0.0);
                IndexMap::from([
                    ("false".to_string(), Calibration::round4(1.0 - p)),
                    ("true".to_string(), Calibration::round4(p)),
                ])
            }
            Answer::Choice(c) => c.probabilities.clone(),
            Answer::Score(s) => s
                .probabilities
                .iter()
                .enumerate()
                .map(|(i, p)| (i.to_string(), *p))
                .collect(),
        };
        probabilities.insert(name.to_string(), probs);
    }
    DecisionResult {
        values,
        confidence,
        probabilities,
        usage: result.usage(),
        routing: result.routing().cloned(),
        answer_confidence,
        answers: answer_map(&result),
    }
}

// ---------------------------------------------------------------------------------------------
// decide / decide_batch plumbing, shared by the engine and the router

/// A validated request: the questions to ask and, in schema mode, the plan to project with.
pub(crate) struct Plan<'a> {
    pub(crate) questions: Cow<'a, QuestionSet>,
    fields: Option<Vec<Field>>,
}

/// Python's order of checks: exactly one of `schema` / `questions`, then `min_confidence`, then
/// the schema. A JSON `null` schema is Python's `None`.
pub(crate) fn plan<'a>(
    schema: Option<&Value>,
    questions: Option<&'a QuestionSet>,
    min_confidence: Option<&MinConfidence>,
) -> Result<Plan<'a>> {
    let schema = schema.filter(|schema| !schema.is_null());
    if schema.is_none() == questions.is_none() {
        return Err(LayaError::InvalidQuestion(
            "pass exactly one of schema= or questions=".to_string(),
        ));
    }
    if let Some(min_confidence) = min_confidence {
        min_confidence.validate()?;
    }
    match (schema, questions) {
        (Some(schema), _) => {
            if !schema.is_object() {
                return schema_error(format!(
                    "expected a JSON schema dict or a pydantic model, got {}",
                    type_name(&from_value(schema))
                ));
            }
            let fields = plan_from_json_schema(schema)?;
            Ok(Plan {
                questions: Cow::Owned(question_set(&fields)?),
                fields: Some(fields),
            })
        }
        (None, Some(questions)) => Ok(Plan {
            questions: Cow::Borrowed(questions),
            fields: None,
        }),
        (None, None) => unreachable!("checked above"),
    }
}

impl Plan<'_> {
    /// The schema-shaped values of one result (schema mode only).
    pub(crate) fn values(&self, result: &LayaResult) -> Result<Map<String, Value>> {
        match &self.fields {
            Some(fields) => Ok(project(result, fields)),
            None => Ok(Map::new()),
        }
    }

    /// Project one result and build its [`DecisionResult`]; with questions the values are the raw
    /// answers.
    pub(crate) fn finish(&self, result: LayaResult) -> Result<DecisionResult> {
        let values = match &self.fields {
            Some(fields) => project(&result, fields),
            None => raw_answers(&result),
        };
        Ok(details(values, result))
    }
}
