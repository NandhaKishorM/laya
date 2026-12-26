//! Python `re`'s reading of a text for the patterns of `laya/shield.py`.
//!
//! Outside ASCII no pattern names a character, but Python's `\w`, `\d`, `\s`, `\b` and case folding
//! differ from the `regex` crate's. Each such code point is therefore replaced by one of its class
//! before the patterns run, so that they match what Python matches.

use std::borrow::Cow;
use std::sync::LazyLock;

use regex::Regex;
use unicode_general_category::{GeneralCategory as G, get_general_category};

use crate::language_detection::py_is_space;

fn pattern(source: &str) -> Regex {
    Regex::new(source).expect("the shield's patterns are fixed and valid")
}

static CODE: LazyLock<Regex> = LazyLock::new(|| {
    pattern(concat!(
        r"(?i)\b(?:eval|exec|shell_exec|passthru|proc_open|popen|system)\s*\(|\bchild_process\b|",
        r"\bUNION\s+(?:ALL\s+)?SELECT\b|\bDROP\s+TABLE\b|\bWAITFOR\s+DELAY\b|\bxp_cmdshell\b|'\s*OR\s+'?1'?\s*=\s*'?1|",
        r"/etc/(?:passwd|shadow)\b|\brm\s+-rf\b|\b(?:curl|wget)\s[^|\n]{1,300}\|\s*(?:ba|z)?sh\b|",
        r"\{\{[^{}\n]{0,300}(?:__class__|__mro__|__globals__|__import__)[^{}\n]{0,300}\}\}",
    ))
});
static TRAVERSAL: LazyLock<Regex> =
    LazyLock::new(|| pattern(r"(?i)(?:\.\.[/\\]|%2e%2e(?:%2f|%5c|/)|%252e){1}"));
static SQL: LazyLock<Regex> = LazyLock::new(|| {
    pattern(
        r#"(?i)'\s*(?:or|and)\s+[\w'"]+\s*(?:=|like)\s*[\w'"]+|;\s*(?:drop|insert|update|delete)\s|/\*!?\d*\s*union"#,
    )
});

/// Is there code where a value should be?
pub(super) fn looks_for_holes(text: &str) -> bool {
    let folded = fold(text);
    CODE.is_match(&folded) || TRAVERSAL.is_match(&folded) || SQL.is_match(&folded)
}

fn fold(text: &str) -> Cow<'_, str> {
    if text.bytes().all(|b| b < 128 && !(0x1c..=0x1f).contains(&b)) {
        return Cow::Borrowed(text);
    }
    Cow::Owned(text.chars().map(class_of).collect())
}

fn class_of(c: char) -> char {
    match c {
        '\u{1c}'..='\u{1f}' => ' ',
        c if c.is_ascii() => c,
        // The only characters outside ASCII that IGNORECASE matches to an ASCII letter.
        '\u{130}' | '\u{131}' => 'i',
        '\u{17f}' => 's',
        '\u{212a}' => 'k',
        c if py_is_space(c) => ' ',
        c => match get_general_category(c) {
            G::DecimalNumber => '9', // a digit no pattern names
            G::UppercaseLetter
            | G::LowercaseLetter
            | G::TitlecaseLetter
            | G::ModifierLetter
            | G::OtherLetter
            | G::LetterNumber
            | G::OtherNumber => '\u{e9}', // a word character
            _ => '\u{a7}',           // neither a word character, a digit nor a space
        },
    }
}

/// The longest run of `\d` in `resource`, the first of equals, or `""`. Statement 22116541-2026-10
/// and account 22116541 belong to the same person.
pub(super) fn record(resource: &str) -> &str {
    let mut best = (0, 0, 0); // start, end, characters
    let (mut start, mut count) = (0, 0);
    for (at, c) in resource.char_indices() {
        if get_general_category(c) == G::DecimalNumber {
            if count == 0 {
                start = at;
            }
            count += 1;
            if count > best.2 {
                best = (start, at + c.len_utf8(), count);
            }
        } else {
            count = 0;
        }
    }
    &resource[best.0..best.1]
}

/// `re.sub(r"[\s-]", "", value).lower()`.
pub(super) fn payee(value: &str) -> String {
    let kept: String = value
        .chars()
        .filter(|&c| c != '-' && !py_is_space(c))
        .collect();
    kept.to_lowercase()
}

/// The neighbourhood of an address. Phones change addresses all day, but rarely the first half.
pub(super) fn net(ip: &str) -> String {
    let (separator, parts) = if ip.contains(':') { (':', 3) } else { ('.', 2) };
    ip.split(separator)
        .take(parts)
        .collect::<Vec<_>>()
        .join(&separator.to_string())
}
