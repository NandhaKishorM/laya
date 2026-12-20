//! `OptionStabilityHook`: an opt-in reliability signal from metamorphic option reordering and
//! renaming (#635). Ports `laya/hooks.py` (`make_variants`, `decide_reliability`,
//! `calibrate_reliability`, `OptionStabilityHook`).
//!
//! The hook rewrites each choice question at `on_predict_start` into extra question rows (the
//! options reversed, shuffled, or renamed `A`, `B`, ...), which ride in the same batch as the
//! original, and at `on_predict_end` reads the variants' answers back into a [`Reliability`] on the
//! original answer ([`crate::ChoiceAnswer::reliability`]), then removes the variant rows. No extra
//! forward pass runs.
//!
//! The shuffles are Python's: [`PythonRandom`] is CPython's `random.Random` (MT19937 seeded with
//! `init_by_array`), seeded by the CRC32 of `"{seed}|{question id}"`, so the variants and every
//! reliability number match the Python SDK.
//!
//! ## What differs from Python
//!
//! * The layout is not read from the agent (a [`crate::hooks::PredictContext`] has no agent): the
//!   ONNX runtime loads only sequential checkpoints, so it is sequential unless
//!   [`OptionStabilityOptions::option_layout`] says otherwise.
//! * A [`crate::Question`] choice is always an ordered `(label, description)` list, so Python's
//!   list-form `criteria` (bare labels) is the same as a dict whose descriptions are all `None`.
//!   The two give the same variants and the same dedupe outcome.
//! * `accept` and `escalate` are `f64`, so Python's `TypeError`s for a wrong type have no
//!   counterpart, and an out-of-range integer is reported as a float (`2.0` where Python prints
//!   `2`). A bad argument is [`LayaError::InvalidHookArgument`].
//! * Sums follow CPython 3.12 (`sum()` of floats is compensated), the version the goldens are
//!   recorded with; Python 3.11 and older would differ in the last digit of `soft_stability`.
//! * A non-string state is seeded with Python's `repr()` of its JSON value, so a structured state
//!   seeds as `repr(dict)` does in Python.

use crate::answers::{Answer, LayaResult};
use crate::calibration::Calibration;
use crate::error::{LayaError, Result};
use crate::hooks::{Hook, HookError, HookEvent, PredictContext};
use crate::language_detection::py_strip;
use crate::laya_router::python_repr_str;
use crate::python_json::PythonJson;
use crate::questions::{Question, QuestionSet};
use indexmap::IndexMap;
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::sync::Mutex;

/// Python's `_SEP`: the infix of a variant question's id (`{id}::rel{i}`).
const SEP: &str = "::rel";

/// Python's `ALL_VARIANTS`.
const ALL_VARIANTS: [&str; 7] = [
    "reversed",
    "shuffle1",
    "shuffle2",
    "shuffle3",
    "letters",
    "letters_reversed",
    "letters_shuffle",
];

// ---- CRC32 and the CPython random.Random -------------------------------------------------------

/// `zlib.crc32(data)`.
pub fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for &byte in data {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            crc = (crc >> 1) ^ if crc & 1 == 1 { 0xedb8_8320 } else { 0 };
        }
    }
    !crc
}

const N: usize = 624;
const M: usize = 397;

/// CPython's `random.Random(seed)` for a non-negative integer seed: MT19937 seeded with
/// `init_by_array` over the seed's little-endian 32-bit words (a single word for a CRC32), with
/// `getrandbits`, `_randbelow` (bit-length rejection, one word per draw) and `shuffle` exactly as
/// CPython computes them. `init_genrand(seed)` alone would give different shuffles.
#[derive(Debug, Clone)]
pub struct PythonRandom {
    mt: [u32; N],
    index: usize,
}

impl PythonRandom {
    /// `random.Random(seed)`.
    pub fn new(seed: u64) -> Self {
        let (low, high) = (seed as u32, (seed >> 32) as u32);
        if high == 0 {
            Self::from_key(&[low])
        } else {
            Self::from_key(&[low, high])
        }
    }

    /// `random.Random(n)` for the integer whose little-endian 32-bit words are `key`: CPython's
    /// `init_by_array`.
    pub(crate) fn from_key(key: &[u32]) -> Self {
        // CPython drops the integer's trailing zero words, and zero is the one word [0].
        let mut len = key.len();
        while len > 1 && key[len - 1] == 0 {
            len -= 1;
        }
        let key = if len == 0 { &[0][..] } else { &key[..len] };
        let mut mt = [0u32; N];
        mt[0] = 19_650_218;
        for i in 1..N {
            mt[i] = 1_812_433_253u32
                .wrapping_mul(mt[i - 1] ^ (mt[i - 1] >> 30))
                .wrapping_add(i as u32);
        }
        // init_by_array
        let mut i = 1usize;
        let mut j = 0usize;
        for _ in 0..N.max(key.len()) {
            mt[i] = (mt[i] ^ (mt[i - 1] ^ (mt[i - 1] >> 30)).wrapping_mul(1_664_525))
                .wrapping_add(key[j])
                .wrapping_add(j as u32);
            i += 1;
            j += 1;
            if i >= N {
                mt[0] = mt[N - 1];
                i = 1;
            }
            if j >= key.len() {
                j = 0;
            }
        }
        for _ in 0..N - 1 {
            mt[i] = (mt[i] ^ (mt[i - 1] ^ (mt[i - 1] >> 30)).wrapping_mul(1_566_083_941))
                .wrapping_sub(i as u32);
            i += 1;
            if i >= N {
                mt[0] = mt[N - 1];
                i = 1;
            }
        }
        mt[0] = 0x8000_0000;
        Self { mt, index: N }
    }

    /// The next 32-bit output word (`genrand_uint32`).
    pub fn next_u32(&mut self) -> u32 {
        if self.index >= N {
            for k in 0..N {
                let y = (self.mt[k] & 0x8000_0000) | (self.mt[(k + 1) % N] & 0x7fff_ffff);
                self.mt[k] =
                    self.mt[(k + M) % N] ^ (y >> 1) ^ if y & 1 == 1 { 0x9908_b0df } else { 0 };
            }
            self.index = 0;
        }
        let mut y = self.mt[self.index];
        self.index += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^= y >> 18;
        y
    }

    /// `random._randbelow(n)` for `1 <= n < 2**32`: `getrandbits(n.bit_length())` until it is
    /// below `n` (also for a power of two).
    pub(crate) fn randbelow(&mut self, n: u32) -> u32 {
        debug_assert!(n >= 1, "randbelow needs n >= 1");
        let n = n.max(1);
        let bits = 32 - n.leading_zeros();
        loop {
            let r = self.next_u32() >> (32 - bits);
            if r < n {
                return r;
            }
        }
    }

    /// `random.shuffle(x)`: Fisher-Yates from the end, `j = randbelow(i + 1)`.
    pub fn shuffle<T>(&mut self, items: &mut [T]) {
        for i in (1..items.len()).rev() {
            let j = self.randbelow(i as u32 + 1) as usize;
            items.swap(i, j);
        }
    }
}

// ---- variants and decisions ---------------------------------------------------------------------

/// One rewrite of a choice question: the option order and whether the options are renamed
/// `A`, `B`, ... (`make_variants` returns `(name, order, relabel)` tuples).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Variant {
    /// `original`, `reversed`, `shuffle1`..., `letters`, `letters_reversed` or `letters_shuffle`.
    pub name: String,
    /// The original labels in the order the variant shows them.
    pub order: Vec<String>,
    /// Whether the options are shown as letters.
    pub relabel: bool,
}

/// Python's `make_variants`: meaning-preserving rewrites of the option order and labels. The first
/// is always the original. The shuffles draw from `random.Random(crc32(seed_key))` (all of them,
/// the `letters_shuffle` last), the `include` filter runs after the draws, and a candidate with the
/// same `(order, relabel)` as an earlier one is dropped.
pub fn make_variants(
    labels: &[String],
    seed_key: &str,
    n_shuffles: usize,
    relabel: bool,
    include: Option<&[String]>,
    reorder: bool,
) -> Vec<Variant> {
    let mut rng = PythonRandom::new(u64::from(crc32(seed_key.as_bytes())));
    let cand = |name: &str, order: Vec<String>, rel: bool| Variant {
        name: name.to_string(),
        order,
        relabel: rel,
    };
    let reversed = || labels.iter().rev().cloned().collect::<Vec<_>>();
    let mut cands = vec![cand("original", labels.to_vec(), false)];
    if reorder {
        cands.push(cand("reversed", reversed(), false));
        for i in 0..n_shuffles {
            let mut order = labels.to_vec();
            rng.shuffle(&mut order);
            cands.push(cand(&format!("shuffle{}", i + 1), order, false));
        }
    }
    if relabel && labels.len() <= 26 {
        cands.push(cand("letters", labels.to_vec(), true));
        cands.push(cand("letters_reversed", reversed(), true));
        let mut order = labels.to_vec();
        rng.shuffle(&mut order);
        cands.push(cand("letters_shuffle", order, true));
    }
    if let Some(include) = include {
        cands.retain(|c| c.name == "original" || include.contains(&c.name));
    }
    let mut seen: HashSet<(Vec<String>, bool)> = HashSet::new();
    cands
        .into_iter()
        .filter(|c| seen.insert((c.order.clone(), c.relabel)))
        .collect()
}

/// Python's `decide_reliability`: `ACCEPT` at or above `accept`, else `ESCALATE` below `escalate`,
/// else `VERIFY`; `None` when `accept` is `None` (an uncalibrated, fail-closed signal).
pub fn decide_reliability(
    soft_stability: f64,
    accept: Option<f64>,
    escalate: Option<f64>,
) -> Option<&'static str> {
    let accept = accept?;
    if soft_stability >= accept {
        return Some("ACCEPT");
    }
    if let Some(escalate) = escalate
        && soft_stability < escalate
    {
        return Some("ESCALATE");
    }
    Some("VERIFY")
}

/// Python's `sum()` of floats, which since 3.12 adds with Neumaier's compensation (`0.85 * 7 / 7`
/// stays `0.85` where a plain left-to-right sum gives `0.8499999999999999`).
fn py_sum(values: impl IntoIterator<Item = f64>) -> f64 {
    let mut total = 0.0f64;
    let mut compensation = 0.0f64;
    for x in values {
        let t = total + x;
        if total.abs() >= x.abs() {
            compensation += (total - t) + x;
        } else {
            compensation += (x - t) + total;
        }
        total = t;
    }
    if compensation != 0.0 && compensation.is_finite() {
        total += compensation;
    }
    total
}

fn repr_float(value: f64) -> String {
    if value.is_nan() {
        "nan".to_string()
    } else if value.is_infinite() {
        if value > 0.0 { "inf" } else { "-inf" }.to_string()
    } else {
        PythonJson::repr(value)
    }
}

fn repr_list(items: &[String]) -> String {
    format!(
        "[{}]",
        items
            .iter()
            .map(|s| python_repr_str(s))
            .collect::<Vec<_>>()
            .join(", ")
    )
}

/// Python's `calibrate_reliability`: `(accept, escalate)` thresholds from labelled examples.
/// `accept` is the lowest score cutoff at which the answers at or above it reach
/// `target_accuracy` (`1.01`, accept nothing, if none does); `escalate` is the highest cutoff
/// below `accept` at which the answers below it are at most `max_escalate_accuracy` accurate.
/// Equal scores are evaluated together. Python's defaults are `0.90` and `1/3`.
pub fn calibrate_reliability(
    soft_scores: &[f64],
    correct: &[bool],
    target_accuracy: f64,
    max_escalate_accuracy: f64,
) -> Result<(f64, f64)> {
    let refuse = |message: String| Err(LayaError::InvalidHookArgument(message));
    if soft_scores.len() != correct.len() {
        return refuse("soft_scores and correct must have the same length".to_string());
    }
    if soft_scores.is_empty() {
        return refuse("cannot calibrate reliability on empty scores/correct pairs".to_string());
    }
    for (name, value) in [
        ("target_accuracy", target_accuracy),
        ("max_escalate_accuracy", max_escalate_accuracy),
    ] {
        if !(0.0..=1.0).contains(&value) || !value.is_finite() {
            return refuse(format!(
                "{name} must be a finite number in [0, 1], got {}",
                repr_float(value)
            ));
        }
    }
    for (i, &score) in soft_scores.iter().enumerate() {
        if !(0.0..=1.0).contains(&score) || !score.is_finite() {
            return refuse(format!(
                "soft_scores[{i}] must be a finite number in [0, 1], got {}",
                repr_float(score)
            ));
        }
    }
    let mut pairs: Vec<(f64, bool)> = soft_scores
        .iter()
        .copied()
        .zip(correct.iter().copied())
        .collect();
    // Python sorts the (score, correct) tuples: the score, then False before True.
    pairs.sort_by(|a, b| {
        a.0.partial_cmp(&b.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.1.cmp(&b.1))
    });
    let mut cuts: Vec<f64> = Vec::new();
    for &(score, _) in &pairs {
        if cuts.last() != Some(&score) {
            cuts.push(score);
        }
    }

    let mut accept = 1.01;
    for &t in &cuts {
        let kept: Vec<bool> = pairs.iter().filter(|p| p.0 >= t).map(|p| p.1).collect();
        if !kept.is_empty()
            && kept.iter().filter(|&&c| c).count() as f64 / kept.len() as f64 >= target_accuracy
        {
            accept = t;
            break;
        }
    }
    let mut escalate = 0.0;
    for &t in &cuts {
        if t >= accept {
            break;
        }
        let below: Vec<bool> = pairs.iter().filter(|p| p.0 < t).map(|p| p.1).collect();
        if !below.is_empty()
            && below.iter().filter(|&&c| c).count() as f64 / below.len() as f64
                <= max_escalate_accuracy
        {
            escalate = t;
        }
    }
    Ok((accept, escalate))
}

// ---- the reliability dict ------------------------------------------------------------------------

/// Python's `ans["reliability"]` dict.
#[derive(Debug, Clone, PartialEq)]
pub struct Reliability {
    /// The probes that ran: `reorder`, `rename`, both or none.
    pub probes: Vec<String>,
    /// `sequential` or `parallel`.
    pub option_layout: String,
    /// `ACCEPT`, `VERIFY`, `ESCALATE`, or `None` when no probe ran or `accept` is `None`.
    pub decision: Option<String>,
    /// Mean probability of the original choice across the original and its variants, unrounded.
    pub soft_stability: Option<f64>,
    /// Fraction of the variants whose choice (mapped back) equals the original's, to 4 places.
    pub stability: Option<f64>,
    /// [`Self::stability`] over the rename variants.
    pub rename_stability: Option<f64>,
    /// [`Self::stability`] over the reorder variants.
    pub reorder_stability: Option<f64>,
    /// The original plus the variants that ran.
    pub n_variants: usize,
    /// The sorted distinct choices across all variants.
    pub distinct_choices: Vec<String>,
    /// Each variant's choice mapped back to the original labels, by variant name.
    pub variant_choices: IndexMap<String, Option<String>>,
    /// Each variant's probability of the original's choice, to 4 places, by variant name.
    pub variant_support: IndexMap<String, f64>,
}

impl Reliability {
    /// The dict as Python builds it, with the same keys in the same order.
    pub fn to_value(&self) -> Value {
        let number = |v: Option<f64>| v.map_or(Value::Null, Value::from);
        let mut map = serde_json::Map::new();
        map.insert("probes".into(), Value::from(self.probes.clone()));
        map.insert(
            "option_layout".into(),
            Value::from(self.option_layout.clone()),
        );
        map.insert(
            "decision".into(),
            self.decision.clone().map_or(Value::Null, Value::from),
        );
        map.insert("soft_stability".into(), number(self.soft_stability));
        map.insert("stability".into(), number(self.stability));
        map.insert("rename_stability".into(), number(self.rename_stability));
        map.insert("reorder_stability".into(), number(self.reorder_stability));
        map.insert("n_variants".into(), Value::from(self.n_variants));
        map.insert(
            "distinct_choices".into(),
            Value::from(self.distinct_choices.clone()),
        );
        map.insert(
            "variant_choices".into(),
            Value::Object(
                self.variant_choices
                    .iter()
                    .map(|(k, v)| (k.clone(), v.clone().map_or(Value::Null, Value::from)))
                    .collect(),
            ),
        );
        map.insert(
            "variant_support".into(),
            Value::Object(
                self.variant_support
                    .iter()
                    .map(|(k, v)| (k.clone(), Value::from(*v)))
                    .collect(),
            ),
        );
        Value::Object(map)
    }
}

// ---- construction --------------------------------------------------------------------------------

/// How the options are laid out in the checkpoint. Parallel options cannot attend to each other,
/// so reordering them changes nothing and only rename probes run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OptionLayout {
    /// Options see each other; reorder and rename probes both run.
    Sequential,
    /// Options are scored independently; only rename probes run (unless `probes` says otherwise).
    Parallel,
}

impl OptionLayout {
    fn as_str(self) -> &'static str {
        match self {
            OptionLayout::Sequential => "sequential",
            OptionLayout::Parallel => "parallel",
        }
    }
}

/// Python's `probes=`: a name (`"auto"`, `"reorder"`, `"rename"`, `"all"`) or a list of probe names.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProbesSpec {
    /// A single name.
    Name(String),
    /// A list of `"reorder"` / `"rename"`.
    List(Vec<String>),
}

/// Python's `variants=`: a preset (`"full"`, `"fast"`) or a list of variant names.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VariantsSpec {
    /// A preset name.
    Preset(String),
    /// Names from `reversed`, `shuffle1`..`shuffle3`, `letters`, `letters_reversed`,
    /// `letters_shuffle`.
    Names(Vec<String>),
}

/// The constructor arguments of [`OptionStabilityHook`]; `accept` and `escalate` are required, as in
/// Python (pass `None` for both to compute the stability metrics without a decision).
#[derive(Debug, Clone, PartialEq)]
pub struct OptionStabilityOptions {
    /// Stability at or above this is `ACCEPT`; in `[0, 1.01]`.
    pub accept: Option<f64>,
    /// Stability below this is `ESCALATE`; in `[0, 1]`, not above `accept`.
    pub escalate: Option<f64>,
    /// Which probes to run; `None` is `"auto"`, chosen from the layout.
    pub probes: Option<ProbesSpec>,
    /// Shuffled reorderings to try; Python's default is 3.
    pub n_shuffles: i64,
    /// Whether to try letter renamings; default true.
    pub relabel: bool,
    /// Questions with more options than this are not renamed; default 20, at least 2.
    pub rename_max_options: i64,
    /// Which variants to keep; `None` and `"full"` keep all. Default `"full"`.
    pub variants: Option<VariantsSpec>,
    /// Seed text; `None` seeds from the state (its `repr` if not a string, `"batch"` for a batch).
    pub seed: Option<String>,
    /// The checkpoint's layout; `None` is sequential, the only layout the ONNX runtime loads.
    pub option_layout: Option<OptionLayout>,
}

impl OptionStabilityOptions {
    /// Python's defaults with the two required thresholds.
    pub fn new(accept: Option<f64>, escalate: Option<f64>) -> Self {
        Self {
            accept,
            escalate,
            probes: None,
            n_shuffles: 3,
            relabel: true,
            rename_max_options: 20,
            variants: Some(VariantsSpec::Preset("full".to_string())),
            seed: None,
            option_layout: None,
        }
    }
}

fn invalid(message: String) -> LayaError {
    LayaError::InvalidHookArgument(message)
}

fn resolve_probes(probes: Option<&ProbesSpec>) -> Result<Option<Vec<String>>> {
    match probes {
        None => Ok(None),
        Some(ProbesSpec::Name(name)) => match name.as_str() {
            "auto" => Ok(None),
            "reorder" | "rename" => Ok(Some(vec![name.clone()])),
            "all" => Ok(Some(vec!["reorder".to_string(), "rename".to_string()])),
            _ => Err(invalid(format!(
                "unknown probe type {}; choose from 'auto', 'reorder', 'rename', 'all'",
                python_repr_str(name)
            ))),
        },
        Some(ProbesSpec::List(list)) => {
            if list.is_empty() {
                return Err(invalid(
                    "probes list must not be empty; choose from 'reorder', 'rename'".to_string(),
                ));
            }
            let bad: Vec<String> = list
                .iter()
                .filter(|p| *p != "reorder" && *p != "rename")
                .cloned()
                .collect();
            if !bad.is_empty() {
                return Err(invalid(format!(
                    "unknown probe types {}; choose from 'reorder', 'rename'",
                    repr_list(&bad)
                )));
            }
            let mut unique: Vec<String> = Vec::new();
            for p in list {
                if !unique.contains(p) {
                    unique.push(p.clone());
                }
            }
            Ok(Some(unique))
        }
    }
}

fn resolve_variants(variants: Option<&VariantsSpec>) -> Result<Option<Vec<String>>> {
    let all: Vec<String> = ALL_VARIANTS.iter().map(|s| s.to_string()).collect();
    match variants {
        None => Ok(None),
        Some(VariantsSpec::Preset(name)) => match name.as_str() {
            "full" => Ok(None),
            "fast" => Ok(Some(vec![
                "reversed".to_string(),
                "letters_reversed".to_string(),
            ])),
            _ => Err(invalid(format!(
                "unknown variants preset {}; use one of ['fast', 'full'] or a sequence from {}",
                python_repr_str(name),
                repr_list(&all)
            ))),
        },
        Some(VariantsSpec::Names(names)) => {
            let bad: Vec<String> = names.iter().filter(|n| !all.contains(n)).cloned().collect();
            if !bad.is_empty() {
                return Err(invalid(format!(
                    "unknown variant names {}; choose from {}",
                    repr_list(&bad),
                    repr_list(&all)
                )));
            }
            if names.is_empty() {
                return Err(invalid(
                    "variants list is empty: nothing to compare the original against".to_string(),
                ));
            }
            Ok(Some(names.clone()))
        }
    }
}

// ---- the hook --------------------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct PlanVariant {
    name: String,
    key: String,
    /// shown label -> original label
    back: IndexMap<String, String>,
    relabel: bool,
}

#[derive(Debug, Clone)]
struct QuestionPlan {
    layout: &'static str,
    variants: Vec<PlanVariant>,
    probes_ran: Vec<&'static str>,
}

type Plan = IndexMap<String, QuestionPlan>;

/// Opt-in reliability signal via metamorphic option reordering and renaming (#635). See the
/// [module docs](self). Install it like any [`Hook`]; each choice answer then carries
/// [`crate::ChoiceAnswer::reliability`].
pub struct OptionStabilityHook {
    probes: Option<Vec<String>>,
    n_shuffles: usize,
    relabel: bool,
    rename_max_options: usize,
    variants: Option<VariantsSpec>,
    include: Option<Vec<String>>,
    accept: Option<f64>,
    escalate: Option<f64>,
    seed: Option<String>,
    layout: OptionLayout,
    plans: Mutex<HashMap<String, Plan>>,
}

impl std::fmt::Debug for OptionStabilityHook {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OptionStabilityHook")
            .field("accept", &self.accept)
            .field("escalate", &self.escalate)
            .field("probes", &self.probes)
            .field("n_shuffles", &self.n_shuffles)
            .field("relabel", &self.relabel)
            .field("rename_max_options", &self.rename_max_options)
            .field("include", &self.include)
            .field("seed", &self.seed)
            .field("layout", &self.layout)
            .finish_non_exhaustive()
    }
}

impl OptionStabilityHook {
    /// Validates `options` in Python's order (probes, `n_shuffles`, `rename_max_options`, variants,
    /// `accept`, `escalate`, their order) with Python's texts; a refusal is
    /// [`LayaError::InvalidHookArgument`].
    pub fn new(options: OptionStabilityOptions) -> Result<Self> {
        let probes = resolve_probes(options.probes.as_ref())?;
        if options.n_shuffles < 0 {
            return Err(invalid(format!(
                "n_shuffles must be a non-negative integer, got {}",
                options.n_shuffles
            )));
        }
        if options.rename_max_options < 2 {
            return Err(invalid(format!(
                "rename_max_options must be an integer >= 2, got {}",
                options.rename_max_options
            )));
        }
        let include = resolve_variants(options.variants.as_ref())?;

        if let Some(accept) = options.accept
            && (!(0.0..=1.01).contains(&accept) || !accept.is_finite())
        {
            return Err(invalid(format!(
                "accept must be a float in [0.0, 1.01], got {}",
                repr_float(accept)
            )));
        }
        if let Some(escalate) = options.escalate
            && (!(0.0..=1.0).contains(&escalate) || !escalate.is_finite())
        {
            return Err(invalid(format!(
                "escalate must be a float in [0.0, 1.0], got {}",
                repr_float(escalate)
            )));
        }
        if let (Some(accept), Some(escalate)) = (options.accept, options.escalate)
            && escalate > accept
        {
            return Err(invalid(format!(
                "escalate ({}) must not be greater than accept ({})",
                repr_float(escalate),
                repr_float(accept)
            )));
        }

        Ok(Self {
            probes,
            n_shuffles: options.n_shuffles as usize,
            relabel: options.relabel,
            rename_max_options: usize::try_from(options.rename_max_options).unwrap_or(usize::MAX),
            variants: options.variants,
            include,
            accept: options.accept,
            escalate: options.escalate,
            seed: options.seed,
            layout: options.option_layout.unwrap_or(OptionLayout::Sequential),
            plans: Mutex::new(HashMap::new()),
        })
    }

    /// The accept threshold, as Python's `hook.accept`.
    pub fn accept(&self) -> Option<f64> {
        self.accept
    }

    /// The escalate threshold, as Python's `hook.escalate`.
    pub fn escalate(&self) -> Option<f64> {
        self.escalate
    }

    /// The configured probes (`None` is auto), de-duplicated in order, as Python's `hook.probes`.
    pub fn probes(&self) -> Option<&[String]> {
        self.probes.as_deref()
    }

    /// Shuffled reorderings tried.
    pub fn n_shuffles(&self) -> usize {
        self.n_shuffles
    }

    /// Whether letter renamings are tried.
    pub fn relabel(&self) -> bool {
        self.relabel
    }

    /// The most options a question may have to be renamed.
    pub fn rename_max_options(&self) -> usize {
        self.rename_max_options
    }

    /// The `variants` argument as given.
    pub fn variants(&self) -> Option<&VariantsSpec> {
        self.variants.as_ref()
    }

    /// The variant names kept besides the original (`None` keeps all), as Python's `hook._include`.
    pub fn include(&self) -> Option<&[String]> {
        self.include.as_deref()
    }

    /// The seed text, if one was given.
    pub fn seed(&self) -> Option<&str> {
        self.seed.as_deref()
    }

    /// How many calls have started and not yet ended or failed: Python's `len(hook._plans)`.
    pub fn pending_runs(&self) -> usize {
        self.plans().len()
    }

    fn plans(&self) -> std::sync::MutexGuard<'_, HashMap<String, Plan>> {
        self.plans.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// Python's `repr()` of a state that is not a string, for the seed.
fn repr_value(value: &Value) -> String {
    match value {
        Value::Null => "None".to_string(),
        Value::Bool(true) => "True".to_string(),
        Value::Bool(false) => "False".to_string(),
        Value::Number(n) => match (n.as_i64(), n.as_u64(), n.as_f64()) {
            (Some(i), _, _) => i.to_string(),
            (_, Some(u), _) => u.to_string(),
            (_, _, Some(f)) => repr_float(f),
            _ => n.to_string(),
        },
        Value::String(s) => python_repr_str(s),
        Value::Array(items) => format!(
            "[{}]",
            items.iter().map(repr_value).collect::<Vec<_>>().join(", ")
        ),
        Value::Object(map) => format!(
            "{{{}}}",
            map.iter()
                .map(|(k, v)| format!("{}: {}", python_repr_str(k), repr_value(v)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

/// Python's `_seed_of`.
fn seed_of(state: &Value) -> String {
    match state {
        Value::String(s) => s.clone(),
        other => repr_value(other),
    }
}

/// Python's `==` on two JSON values: `1 == 1.0 == True`, and containers compare element-wise.
fn py_value_eq(a: &Value, b: &Value) -> bool {
    fn number(v: &Value) -> Option<(Option<i128>, f64)> {
        match v {
            Value::Bool(b) => Some((Some(i128::from(*b)), f64::from(u8::from(*b)))),
            Value::Number(n) => Some((
                n.as_i64()
                    .map(i128::from)
                    .or_else(|| n.as_u64().map(i128::from)),
                n.as_f64()?,
            )),
            _ => None,
        }
    }
    if let (Some((ai, af)), Some((bi, bf))) = (number(a), number(b)) {
        return match (ai, bi) {
            (Some(x), Some(y)) => x == y,
            // A float against an integer is equal only when it is exactly that integer.
            (Some(x), None) => bf.fract() == 0.0 && bf.abs() < 1e38 && bf as i128 == x,
            (None, Some(y)) => af.fract() == 0.0 && af.abs() < 1e38 && af as i128 == y,
            (None, None) => af == bf,
        };
    }
    match (a, b) {
        (Value::Array(x), Value::Array(y)) => {
            x.len() == y.len() && x.iter().zip(y).all(|(p, q)| py_value_eq(p, q))
        }
        (Value::Object(x), Value::Object(y)) => {
            x.len() == y.len()
                && x.iter()
                    .all(|(k, v)| y.get(k).is_some_and(|w| py_value_eq(v, w)))
        }
        _ => a == b,
    }
}

/// Python's `==` on two rendered option lists (`_rendered_options`): the same labels in the same
/// order with equal descriptions.
fn rendered_eq(a: &[(String, Value)], b: &[(String, Value)]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|((ka, va), (kb, vb))| ka == kb && py_value_eq(va, vb))
}

/// Python's `_has_semantic_description`: `None`, `""` and whitespace-only strings are not.
fn has_semantic_description(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::String(s) => !py_strip(s).is_empty(),
        _ => true,
    }
}

/// Python's `_variant_question` for a choice question: the options of `order`, shown as letters when
/// `relabel`, and the map from each shown label back to the original.
fn variant_question(
    options: &[(String, Value)],
    order: &[String],
    relabel: bool,
) -> (Vec<(String, Value)>, IndexMap<String, String>) {
    let mut back = IndexMap::new();
    let mut rewritten = Vec::with_capacity(order.len());
    for (i, orig) in order.iter().enumerate() {
        let label = if relabel {
            char::from(b'A' + i as u8).to_string()
        } else {
            orig.clone()
        };
        let description = options
            .iter()
            .find(|(l, _)| l == orig)
            .map_or(Value::Null, |(_, d)| d.clone());
        // An option with no description keeps its original label as the description, so the
        // model still sees the text under letter renaming (#1285).
        let description = if relabel && !has_semantic_description(&description) {
            Value::from(orig.as_str())
        } else {
            description
        };
        back.insert(label.clone(), orig.clone());
        rewritten.push((label, description));
    }
    (rewritten, back)
}

impl Hook for OptionStabilityHook {
    fn handles(&self, event: HookEvent) -> bool {
        matches!(
            event,
            HookEvent::PredictStart | HookEvent::PredictEnd | HookEvent::Error
        )
    }

    fn on_predict_start(&self, ctx: &mut PredictContext) -> std::result::Result<(), HookError> {
        if ctx.questions.is_empty() {
            return Ok(());
        }
        for qid in ctx.questions.ids() {
            if qid.contains(SEP) {
                return Err(HookError::new(format!(
                    "question id {} must not contain {}",
                    python_repr_str(qid),
                    python_repr_str(SEP)
                )));
            }
        }

        let layout = self.layout;
        let configured: HashSet<&str> = match &self.probes {
            Some(probes) => probes.iter().map(String::as_str).collect(),
            None => {
                // Parallel layout makes reordering structurally invariant, so only renames run.
                let mut set = HashSet::new();
                if layout != OptionLayout::Parallel {
                    set.insert("reorder");
                }
                if self.relabel {
                    set.insert("rename");
                }
                set
            }
        };
        let base_seed = match &self.seed {
            Some(seed) => seed.clone(),
            None if ctx.states.len() == 1 => seed_of(&ctx.states[0]),
            None => "batch".to_string(),
        };

        let mut plan = Plan::new();
        let mut new_questions: QuestionSet = ctx.questions.clone();

        for (qid, question) in ctx.questions.iter() {
            let Question::Choice(choice) = question else {
                continue;
            };
            let options = choice.options();
            let labels: Vec<String> = options.iter().map(|(l, _)| l.clone()).collect();
            let original = PlanVariant {
                name: "original".to_string(),
                key: qid.to_string(),
                back: labels.iter().map(|k| (k.clone(), k.clone())).collect(),
                relabel: false,
            };
            let can_reorder = configured.contains("reorder");
            let can_rename =
                configured.contains("rename") && labels.len() <= self.rename_max_options;
            if labels.len() < 2 || (!can_reorder && !can_rename) {
                // Questions with fewer than two options, or no probe left, are not probed.
                plan.insert(
                    qid.to_string(),
                    QuestionPlan {
                        layout: layout.as_str(),
                        variants: vec![original],
                        probes_ran: Vec::new(),
                    },
                );
                continue;
            }

            let seed_key = format!("{base_seed}|{qid}");
            let variants = make_variants(
                &labels,
                &seed_key,
                self.n_shuffles,
                can_rename,
                self.include.as_deref(),
                can_reorder,
            );

            let mut q_variants = vec![original];
            let mut rendered: Vec<Vec<(String, Value)>> = vec![options.to_vec()];
            for (i, variant) in variants.iter().enumerate().skip(1) {
                let (rewritten, back) = variant_question(options, &variant.order, variant.relabel);
                // A rename that maps every label onto itself renders the question the model
                // already saw; scoring it again would re-weight the original (#1493). The key
                // keeps the variant's index, so a dropped one leaves a gap.
                if rendered.iter().any(|seen| rendered_eq(seen, &rewritten)) {
                    continue;
                }
                rendered.push(rewritten.clone());
                let key = format!("{qid}{SEP}{i}");
                let vq = Question::choice(choice.instructions().clone(), rewritten)
                    .map_err(HookError::from_error)?;
                new_questions
                    .insert(key.clone(), vq)
                    .map_err(HookError::from_error)?;
                q_variants.push(PlanVariant {
                    name: variant.name.clone(),
                    key,
                    back,
                    relabel: variant.relabel,
                });
            }

            let mut probes_ran = Vec::new();
            if q_variants[1..].iter().any(|v| !v.relabel) {
                probes_ran.push("reorder");
            }
            if q_variants[1..].iter().any(|v| v.relabel) {
                probes_ran.push("rename");
            }
            plan.insert(
                qid.to_string(),
                QuestionPlan {
                    layout: layout.as_str(),
                    variants: q_variants,
                    probes_ran,
                },
            );
        }

        if !plan.is_empty() {
            ctx.questions = new_questions;
            self.plans().insert(ctx.run_id.clone(), plan);
        }
        Ok(())
    }

    fn on_predict_end(&self, ctx: &mut PredictContext) -> std::result::Result<(), HookError> {
        let Some(plan) = self.plans().remove(&ctx.run_id) else {
            return Ok(());
        };
        let Some(results) = ctx.results.as_mut().filter(|r| !r.is_empty()) else {
            return Ok(());
        };
        for result in results.iter_mut() {
            let mut variant_keys: HashSet<&str> = HashSet::new();
            for (qid, q_plan) in &plan {
                for v in &q_plan.variants[1..] {
                    variant_keys.insert(&v.key);
                }
                let Some(reliability) = self.reliability_of(result, qid, q_plan) else {
                    continue;
                };
                if let Some(Answer::Choice(answer)) = result.answer_mut(qid) {
                    answer.set_reliability(reliability);
                }
            }
            for key in variant_keys {
                result.remove_answer(key);
            }
            result.retain_usage_questions(|q| !q.contains(SEP));
        }
        Ok(())
    }

    fn on_error(&self, ctx: &mut PredictContext) -> std::result::Result<(), HookError> {
        self.plans().remove(&ctx.run_id);
        Ok(())
    }
}

/// One variant's answer read back into the original labels.
struct Seen {
    name: String,
    choice: Option<String>,
    probs: IndexMap<String, f64>,
    relabel: bool,
}

impl OptionStabilityHook {
    /// The reliability of question `qid` in `result`, or `None` when the original is not a choice
    /// answer or a variant's answer is missing.
    fn reliability_of(
        &self,
        result: &LayaResult,
        qid: &str,
        q_plan: &QuestionPlan,
    ) -> Option<Reliability> {
        let Some(Answer::Choice(original)) = result.get(qid) else {
            return None;
        };
        if !q_plan.variants.iter().all(|v| result.get(&v.key).is_some()) {
            return None;
        }
        let choice = original.choice.clone();

        let seen: Vec<Seen> = q_plan
            .variants
            .iter()
            .map(|v| {
                let back = |k: &str| v.back.get(k).cloned().unwrap_or_else(|| k.to_string());
                let mut probs = IndexMap::new();
                let mut variant_choice = None;
                if let Some(Answer::Choice(a)) = result.get(&v.key) {
                    variant_choice = Some(back(&a.choice));
                    for (k, p) in &a.probabilities {
                        probs.insert(back(k), *p);
                    }
                }
                Seen {
                    name: v.name.clone(),
                    choice: variant_choice,
                    probs,
                    relabel: v.relabel,
                }
            })
            .collect();

        let support = |s: &Seen| s.probs.get(&choice).copied().unwrap_or(0.0);
        let variant_choices: IndexMap<String, Option<String>> = seen
            .iter()
            .map(|s| (s.name.clone(), s.choice.clone()))
            .collect();
        let variant_support: IndexMap<String, f64> = seen
            .iter()
            .map(|s| (s.name.clone(), Calibration::round4(support(s))))
            .collect();
        let mut distinct: Vec<String> = seen.iter().filter_map(|s| s.choice.clone()).collect();
        distinct.sort();
        distinct.dedup();

        let others = &seen[1..];
        if others.is_empty() || q_plan.probes_ran.is_empty() {
            // No probe ran: no signal, so a caller does not gate on an unprobed question (#635).
            return Some(Reliability {
                probes: Vec::new(),
                option_layout: q_plan.layout.to_string(),
                decision: None,
                soft_stability: None,
                stability: None,
                rename_stability: None,
                reorder_stability: None,
                n_variants: seen.len(),
                distinct_choices: distinct,
                variant_choices,
                variant_support,
            });
        }

        let agreement = |items: &[&Seen]| {
            (!items.is_empty()).then(|| {
                let same = items
                    .iter()
                    .filter(|s| s.choice.as_deref() == Some(choice.as_str()))
                    .count();
                same as f64 / items.len() as f64
            })
        };
        let all_others: Vec<&Seen> = others.iter().collect();
        let reorder: Vec<&Seen> = others.iter().filter(|s| !s.relabel).collect();
        let rename: Vec<&Seen> = others.iter().filter(|s| s.relabel).collect();
        let soft = py_sum(seen.iter().map(support)) / seen.len() as f64;
        let rounded = |v: Option<f64>| v.map(Calibration::round4);

        Some(Reliability {
            probes: q_plan.probes_ran.iter().map(|p| p.to_string()).collect(),
            option_layout: q_plan.layout.to_string(),
            decision: decide_reliability(soft, self.accept, self.escalate).map(str::to_string),
            soft_stability: Some(soft),
            stability: rounded(agreement(&all_others)),
            rename_stability: rounded(agreement(&rename)),
            reorder_stability: rounded(agreement(&reorder)),
            n_variants: seen.len(),
            distinct_choices: distinct,
            variant_choices,
            variant_support,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn an_unusual_key_seeds_like_the_integer_it_stands_for() {
        let first = |mut r: PythonRandom| (0..4).map(|_| r.next_u32()).collect::<Vec<_>>();
        assert_eq!(
            first(PythonRandom::from_key(&[5, 0])),
            first(PythonRandom::new(5))
        );
        assert_eq!(
            first(PythonRandom::from_key(&[])),
            first(PythonRandom::new(0))
        );
        assert_eq!(
            first(PythonRandom::from_key(&[0, 0])),
            first(PythonRandom::new(0))
        );
        assert_ne!(
            first(PythonRandom::from_key(&[5, 1])),
            first(PythonRandom::new(5))
        );
    }

    #[test]
    fn python_equality_treats_one_float_and_true_alike() {
        assert!(py_value_eq(&json!(1), &json!(1.0)));
        assert!(py_value_eq(&json!(1), &json!(true)));
        assert!(py_value_eq(&json!(0.0), &json!(false)));
        assert!(py_value_eq(
            &json!([1, {"a": 2}]),
            &json!([1.0, {"a": 2.0}])
        ));
        assert!(!py_value_eq(&json!(1), &json!(1.5)));
        assert!(!py_value_eq(&json!(1), &json!("1")));
        assert!(!py_value_eq(&json!(null), &json!(0)));
    }
}
