//! Keeping it: Python's state file, and its key file beside it.

use std::collections::HashSet;
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::PoisonError;

use indexmap::IndexMap;
use serde::de::Error as _;

use super::memory::{Account, Lru, Payee, Source};
use super::{Inner, Shield};
use crate::error::{LayaError, Result};
use crate::language_detection::py_strip;
use crate::python_json::PythonJson;
use crate::python_json_reader::PyJson;

/// How much of the state is held before it is written out.
const PART: usize = 1 << 20;

impl Shield {
    /// Accounts, devices and payees as fingerprints, with amounts and times. The key is kept in a
    /// file of its own, `path` + `.key`. `path` defaults to the `state_path` of the options; without
    /// either it does nothing. The state is written as it is made, so its size is not limited by
    /// memory.
    ///
    /// # Errors
    /// [`LayaError::Io`] if a file cannot be written; the state file of before is then left as it was.
    pub fn save(&self, path: Option<&Path>) -> Result<()> {
        let path = path
            .filter(|p| !p.as_os_str().is_empty())
            .or(self.path.as_deref());
        let Some(path) = path else {
            return Ok(());
        };
        let _saving = self.saving.lock().unwrap_or_else(PoisonError::into_inner);
        let key: String = self.key.iter().map(|b| format!("{b:02x}")).collect();
        replace(&beside(path, ".key"), |file| {
            Ok(file.write_all(key.as_bytes())?)
        })?;
        replace(path, |file| {
            file.write_all(b"{\"v\":1,\"accounts\":")?;
            self.rows(file, |inner| &inner.accounts, write_account)?;
            file.write_all(b",\"payees\":")?;
            self.rows(file, |inner| &inner.payees, write_payee)?;
            file.write_all(b",\"sources\":")?;
            self.rows(file, |inner| &inner.sources, write_source)?;
            let usual = {
                let inner = self.lock();
                let value = if inner.usual_is_whole {
                    format!("{}", inner.usual as i64)
                } else {
                    PythonJson::repr(inner.usual)
                };
                format!("[{value}, {}]", PythonJson::repr(inner.usual_at))
            };
            Ok(write!(file, ",\"usual\":{usual}}}")?)
        })
    }

    /// In small steps, so that a check never waits for the whole file, nor for the disk. Each entry
    /// is whole in itself.
    fn rows<V: Default>(
        &self,
        file: &mut impl Write,
        table: impl Fn(&Inner) -> &Lru<V>,
        write: fn(&mut String, &V) -> bool,
    ) -> Result<()> {
        let names = table(&self.lock()).keys();
        let mut names = names.iter().peekable();
        let mut out = String::from("{");
        let mut first = true;
        while names.peek().is_some() {
            let inner = self.lock();
            for name in names.by_ref().take(200) {
                let Some(entry) = table(&inner).get(name) else {
                    continue;
                };
                let before = out.len();
                if !first {
                    out.push(',');
                }
                quote(&mut out, name);
                out.push(':');
                if write(&mut out, entry) {
                    first = false;
                } else {
                    out.truncate(before);
                }
                if out.len() >= PART {
                    break;
                }
            }
            drop(inner);
            file.write_all(out.as_bytes())?;
            out.clear();
        }
        out.push('}');
        Ok(file.write_all(out.as_bytes())?)
    }

    /// Read one entry at a time, so that the text of only one of them is held. What `json.load`
    /// would have made of the file is kept: a repeated key has its first place and its last value,
    /// only the value that remains has to be a row, and the limits are applied to what is left.
    pub(super) fn load(&mut self, path: &Path) -> Result<()> {
        let key = fs::read_to_string(beside(path, ".key"))?;
        self.key = from_hex(py_strip(&key))?;
        let mut json = Json::new(BufReader::new(File::open(path)?));
        let inner = self.inner.get_mut().unwrap_or_else(PoisonError::into_inner);
        // `None`: the section is absent; `false`: it does not hold rows.
        let (mut accounts, mut payees, mut sources) = (None, None, None);
        let mut usual = None;

        json.object(|json, name| {
            match name {
                "accounts" => accounts = Some(section(json, &mut inner.accounts, read_account)?),
                "payees" => payees = Some(section(json, &mut inner.payees, read_payee)?),
                "sources" => sources = Some(section(json, &mut inner.sources, read_source)?),
                "usual" => usual = Some(json.value()?),
                _ => {
                    json.value()?;
                }
            }
            Ok(())
        })?;
        json.end()?;
        if [accounts, payees, sources] != [Some(true); 3] {
            return Err(not_a_state());
        }
        let usual = usual.ok_or_else(not_a_state)?;
        let [usual, usual_at] = items(&usual)?;
        inner.usual = number(usual)?;
        inner.usual_is_whole = matches!(usual, PyJson::Int(_));
        inner.usual_at = number(usual_at)?;
        inner.accounts.trim();
        inner.payees.trim();
        inner.sources.trim();
        inner.sweep();
        Ok(())
    }
}

/// Fill `table` from the section that comes next, replacing what an earlier one of its name held.
/// `false` if it is not an object of rows.
fn section<R: BufRead, V: Default>(
    json: &mut Json<R>,
    table: &mut Lru<V>,
    read: fn(&PyJson) -> Result<V>,
) -> Result<bool> {
    table.clear();
    if json.next_token()? != Some(b'{') {
        json.value()?;
        return Ok(false);
    }
    // An error only if no later value of the same name replaces the bad one.
    let mut bad = HashSet::new();
    json.object(|json, name| {
        match read(&json.value()?) {
            Ok(entry) => {
                bad.remove(name);
                table.put(name, entry);
            }
            Err(_) => {
                bad.insert(name.to_string());
                table.put(name, V::default());
            }
        }
        Ok(())
    })?;
    Ok(bad.is_empty())
}

fn read_source(row: &PyJson) -> Result<Source> {
    let [blocked_until, reported] = numbers(row)?;
    Ok(Source {
        blocked_until,
        reported,
        ..Source::default()
    })
}

fn read_account(row: &PyJson) -> Result<Account> {
    let [
        since,
        devices,
        payees,
        amounts,
        fresh,
        fails,
        marks,
        busiest,
        records,
    ] = items(row)?;
    let mut account = Account {
        since: number(since)?,
        devices: table(devices, numbers)?,
        payees: table(payees, numbers)?,
        marks: table(marks, number)?,
        busiest: number(busiest)?,
        records: table(records, number)?,
        ..Account::default()
    };
    for pair in array(amounts)? {
        let [time, amount] = numbers(pair)?;
        account.amounts.push((time, amount));
    }
    for entry in array(fresh)? {
        let [time, amount, payee] = items(entry)?;
        let payee = payee.as_str().ok_or_else(not_a_state)?.to_string();
        account.fresh.push((number(time)?, number(amount)?, payee));
    }
    for time in array(fails)? {
        account.fails.push(number(time)?);
    }
    Ok(account)
}

fn read_payee(row: &PyJson) -> Result<Payee> {
    let [payers, reported] = items(row)?;
    Ok(Payee {
        payers: table(payers, |value| {
            let [time, risky] = items(value)?;
            let risky = match risky {
                PyJson::Bool(b) => *b,
                other => number(other)? != 0.0,
            };
            Ok((number(time)?, risky))
        })?,
        reported: number(reported)?,
    })
}

/// A JSON text read a piece at a time: the objects that grow with the memory are walked entry by
/// entry, and each entry is read whole, as `json.loads` reads it.
struct Json<R> {
    reader: R,
    piece: Vec<u8>,
}

fn bad_json(message: &str) -> LayaError {
    LayaError::Json(serde_json::Error::custom(message))
}

impl<R: BufRead> Json<R> {
    fn new(reader: R) -> Self {
        Self {
            reader,
            piece: Vec::new(),
        }
    }

    fn peek(&mut self) -> Result<Option<u8>> {
        Ok(self.reader.fill_buf()?.first().copied())
    }

    /// The next byte that is not white space, left unread.
    fn next_token(&mut self) -> Result<Option<u8>> {
        loop {
            match self.peek()? {
                Some(b' ' | b'\t' | b'\n' | b'\r') => self.reader.consume(1),
                other => return Ok(other),
            }
        }
    }

    fn take(&mut self, byte: u8) -> Result<bool> {
        let here = self.next_token()? == Some(byte);
        if here {
            self.reader.consume(1);
        }
        Ok(here)
    }

    fn expect(&mut self, byte: u8) -> Result<()> {
        if self.take(byte)? {
            Ok(())
        } else {
            Err(bad_json(&format!("expected '{}'", char::from(byte))))
        }
    }

    fn end(&mut self) -> Result<()> {
        match self.next_token()? {
            None => Ok(()),
            Some(_) => Err(bad_json("extra data")),
        }
    }

    /// The next value, whole.
    fn value(&mut self) -> Result<PyJson> {
        self.piece.clear();
        let container = matches!(self.next_token()?, Some(b'{' | b'[' | b'"'));
        let (mut depth, mut quoted, mut escaped) = (0usize, false, false);
        while let Some(byte) = self.peek()? {
            if !container && matches!(byte, b',' | b'}' | b']' | b' ' | b'\t' | b'\n' | b'\r') {
                break;
            }
            self.reader.consume(1);
            self.piece.push(byte);
            if quoted {
                match byte {
                    _ if escaped => escaped = false,
                    b'\\' => escaped = true,
                    b'"' => quoted = false,
                    _ => {}
                }
            } else {
                match byte {
                    b'"' => quoted = true,
                    b'{' | b'[' => depth += 1,
                    b'}' | b']' => depth = depth.saturating_sub(1),
                    _ => {}
                }
            }
            if container && !quoted && depth == 0 {
                break;
            }
        }
        let text = std::str::from_utf8(&self.piece).map_err(|_| bad_json("not UTF-8"))?;
        PyJson::parse(text)
    }

    /// Hand each key of the object that comes next to `entry`, which reads its value.
    fn object(&mut self, mut entry: impl FnMut(&mut Self, &str) -> Result<()>) -> Result<()> {
        self.expect(b'{')?;
        if self.take(b'}')? {
            return Ok(());
        }
        loop {
            let PyJson::Str(key) = self.value()? else {
                return Err(bad_json("expected a key"));
            };
            self.expect(b':')?;
            entry(self, &key)?;
            if self.take(b'}')? {
                return Ok(());
            }
            self.expect(b',')?;
        }
    }
}

fn beside(path: &Path, suffix: &str) -> PathBuf {
    let mut name = path.as_os_str().to_os_string();
    name.push(suffix);
    PathBuf::from(name)
}

/// Write through `name.part`, readable by the owner only where the system has such bits.
fn replace(name: &Path, body: impl FnOnce(&mut BufWriter<File>) -> Result<()>) -> Result<()> {
    let part = beside(name, ".part");
    let mut options = OpenOptions::new();
    options.write(true).create(true).truncate(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    let mut file = BufWriter::new(options.open(&part)?);
    body(&mut file)?;
    file.flush()?;
    drop(file);
    fs::rename(&part, name)?;
    Ok(())
}

/// `bytes.fromhex`: pairs of digits, with ASCII whitespace allowed between them.
fn from_hex(text: &str) -> Result<Vec<u8>> {
    let bad = || LayaError::InvalidState("the shield's key file is not hexadecimal".to_string());
    let mut chars = text.chars();
    let mut bytes = Vec::with_capacity(text.len() / 2);
    while let Some(c) = chars.next() {
        if matches!(c, ' ' | '\t' | '\n' | '\u{b}' | '\u{c}' | '\r') {
            continue;
        }
        let high = c.to_digit(16).ok_or_else(bad)?;
        let low = chars.next().and_then(|c| c.to_digit(16)).ok_or_else(bad)?;
        bytes.push((high * 16 + low) as u8);
    }
    Ok(bytes)
}

/// `json.dumps` of a string (`ensure_ascii`).
fn quote(out: &mut String, value: &str) {
    out.push('"');
    for c in value.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            ' '..='~' => out.push(c),
            c => {
                let mut units = [0u16; 2];
                for unit in c.encode_utf16(&mut units) {
                    out.push_str(&format!("\\u{unit:04x}"));
                }
            }
        }
    }
    out.push('"');
}

fn list<T>(
    out: &mut String,
    brackets: [char; 2],
    items: impl IntoIterator<Item = T>,
    mut write: impl FnMut(&mut String, T),
) {
    out.push(brackets[0]);
    for (i, item) in items.into_iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        write(out, item);
    }
    out.push(brackets[1]);
}

const ARRAY: [char; 2] = ['[', ']'];
const OBJECT: [char; 2] = ['{', '}'];

fn float(out: &mut String, value: f64) {
    out.push_str(&PythonJson::repr(value));
}

fn floats(out: &mut String, values: &[f64]) {
    list(out, ARRAY, values, |out, v| float(out, *v));
}

fn map<V>(out: &mut String, entries: &IndexMap<String, V>, write: impl Fn(&mut String, &V)) {
    list(out, OBJECT, entries, |out, (key, value)| {
        quote(out, key);
        out.push(':');
        write(out, value);
    });
}

fn write_account(out: &mut String, a: &Account) -> bool {
    if a.since == 0.0 {
        return false;
    }
    out.push('[');
    float(out, a.since);
    out.push(',');
    map(out, &a.devices, |out, v| floats(out, v));
    out.push(',');
    map(out, &a.payees, |out, v| floats(out, v));
    out.push(',');
    list(out, ARRAY, &a.amounts, |out, (t, amount)| {
        floats(out, &[*t, *amount]);
    });
    out.push(',');
    list(out, ARRAY, &a.fresh, |out, (t, amount, payee)| {
        out.push('[');
        float(out, *t);
        out.push(',');
        float(out, *amount);
        out.push(',');
        quote(out, payee);
        out.push(']');
    });
    out.push(',');
    floats(out, &a.fails);
    out.push(',');
    map(out, &a.marks, |out, v| float(out, *v));
    out.push(',');
    float(out, a.busiest);
    out.push(',');
    map(out, &a.records, |out, v| float(out, *v));
    out.push(']');
    true
}

fn write_payee(out: &mut String, p: &Payee) -> bool {
    out.push('[');
    map(out, &p.payers, |out, (time, risky)| {
        out.push('[');
        float(out, *time);
        out.push_str(if *risky { ",true]" } else { ",false]" });
    });
    out.push(',');
    float(out, p.reported);
    out.push(']');
    true
}

fn write_source(out: &mut String, s: &Source) -> bool {
    if s.blocked_until == 0.0 && s.reported == 0.0 {
        return false;
    }
    floats(out, &[s.blocked_until, s.reported]);
    true
}

fn not_a_state() -> LayaError {
    LayaError::InvalidState("this is not a shield state file".to_string())
}

fn object(value: &PyJson) -> Result<&[(String, PyJson)]> {
    match value {
        PyJson::Object(entries) => Ok(entries),
        _ => Err(not_a_state()),
    }
}

fn array(value: &PyJson) -> Result<&[PyJson]> {
    match value {
        PyJson::Array(items) => Ok(items),
        _ => Err(not_a_state()),
    }
}

fn items<const N: usize>(value: &PyJson) -> Result<&[PyJson; N]> {
    array(value)?.try_into().map_err(|_| not_a_state())
}

fn number(value: &PyJson) -> Result<f64> {
    match value {
        PyJson::Int(literal) => PyJson::int_as_f64(literal).ok_or_else(not_a_state),
        PyJson::Float(f) => Ok(*f),
        _ => Err(not_a_state()),
    }
}

fn numbers<const N: usize>(value: &PyJson) -> Result<[f64; N]> {
    let mut out = [0.0; N];
    for (slot, item) in out.iter_mut().zip(items::<N>(value)?) {
        *slot = number(item)?;
    }
    Ok(out)
}

fn table<V>(value: &PyJson, read: impl Fn(&PyJson) -> Result<V>) -> Result<IndexMap<String, V>> {
    object(value)?
        .iter()
        .map(|(key, item)| Ok((key.clone(), read(item)?)))
        .collect()
}
