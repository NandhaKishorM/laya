//! Turns raw marker logits into calibrated probabilities and confidence. Ports `temp_bucket`,
//! `clamp_temperature` and `confidence_from_probs` from `laya/common.py`, plus the readout
//! arithmetic in `Agent.system_one`.
//!
//! Grouped as associated functions on a `Calibration` type rather than free functions, so the
//! call sites read as `Calibration::temp_bucket(...)` etc.

use crate::error::{LayaError, Result};
use crate::laya_config::LayaConfig;
use crate::questions::QuestionType;
use crate::sequence_builder::SequenceBuilder;

/// Namespace for calibration math. See the module docs for the source this ports.
pub struct Calibration;

/// numpy's `add.reduce` over contiguous doubles: unrolled by eight up to 128 values, and split on a
/// multiple of eight above that.
fn pairwise_sum(values: &[f64]) -> f64 {
    let n = values.len();
    if n < 8 {
        return values.iter().fold(0.0, |sum, v| sum + v);
    }
    if n <= 128 {
        let mut r = [0.0; 8];
        r.copy_from_slice(&values[..8]);
        let (blocks, rest) = values[8..].as_chunks::<8>();
        for block in blocks {
            for (sum, v) in r.iter_mut().zip(block) {
                *sum += v;
            }
        }
        let head = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        return rest.iter().fold(head, |sum, v| sum + v);
    }
    let half = n / 2 - (n / 2) % 8;
    pairwise_sum(&values[..half]) + pairwise_sum(&values[half..])
}

impl Calibration {
    /// Lowest temperature that will be applied. A fitted temperature below 1 sharpens logits
    /// instead of softening them; the shipped `choice:11+` bucket of 0.1006 multiplies them
    /// roughly tenfold, publishing a 0.24 top probability as 0.99. A caller gating on confidence
    /// would be told a coin flip is a certainty, so such a value is refused rather than applied.
    pub const TEMP_MIN: f64 = 0.5;

    /// Highest temperature that will be applied.
    pub const TEMP_MAX: f64 = 5.0;

    /// A usable temperature: confined to [`Self::TEMP_MIN`]..[`Self::TEMP_MAX`], with anything
    /// that is not a finite number falling back to 1.0.
    pub fn clamp_temperature(t: f64) -> f64 {
        if !t.is_finite() {
            1.0
        } else {
            t.clamp(Self::TEMP_MIN, Self::TEMP_MAX)
        }
    }

    /// The calibration bucket key for a question type and option count, e.g. `"choice:3-5"`.
    pub fn temp_bucket(qtype: QuestionType, option_count: usize) -> String {
        let size = if option_count <= 2 {
            "2"
        } else if option_count <= 5 {
            "3-5"
        } else if option_count <= 10 {
            "6-10"
        } else {
            "11+"
        };
        format!("{}:{size}", SequenceBuilder::type_name(qtype))
    }

    /// The temperature to divide logits by for one question.
    pub fn resolve_temperature(
        config: &LayaConfig,
        qtype: QuestionType,
        option_count: usize,
    ) -> f64 {
        let bucket = Self::temp_bucket(qtype, option_count);
        config
            .temperature_by_options
            .get(&bucket)
            .copied()
            .unwrap_or_else(|| config.temperature[qtype as usize])
    }

    /// Tempered softmax over the first `option_count` logits of one row.
    ///
    /// Only the real markers are read. Padding columns carry the `-1e4` the model's `masked_fill`
    /// wrote, which would underflow to zero anyway, but slicing first keeps the normalisation
    /// identical to Python's `logits[r, :k]`. Returns an empty vector for `option_count == 0`
    /// rather than panicking — library code never panics on caller-controlled sizes.
    pub fn probabilities(logits: &[f32], option_count: usize, temperature: f64) -> Vec<f64> {
        let k = option_count.min(logits.len());
        if k == 0 {
            return Vec::new();
        }

        let mut p: Vec<f64> = logits[..k]
            .iter()
            .map(|&z| f64::from(z) / temperature)
            .collect();
        let max = p.iter().copied().fold(f64::NEG_INFINITY, f64::max);

        let mut sum = 0.0;
        for v in &mut p {
            *v = (*v - max).exp();
            sum += *v;
        }
        for v in &mut p {
            *v /= sum;
        }
        p
    }

    /// Puts a slot-ordered probability row back into the caller's option order. Ports
    /// `unpermute_probs` (`laya/common.py`): the model scores option `order[s]` in slot `s`, so
    /// `canonical[order[s]] = p[s]`. A missing order, or one whose length differs from `p`,
    /// returns `p` untouched, as does one that is not a permutation (the engine refuses those
    /// before a prediction).
    pub fn unpermute_probs(p: Vec<f64>, option_order: Option<&[i64]>) -> Vec<f64> {
        let Some(order) = option_order.filter(|order| order.len() == p.len()) else {
            return p;
        };
        let mut canonical = vec![f64::NAN; p.len()];
        let mut filled = vec![false; p.len()];
        for (&slot, &value) in order.iter().zip(&p) {
            match usize::try_from(slot) {
                Ok(i) if i < p.len() && !filled[i] => {
                    canonical[i] = value;
                    filled[i] = true;
                }
                _ => return p,
            }
        }
        canonical
    }

    /// Softmax over a whole row, used for the action head. No temperature scaling.
    pub fn softmax(logits: &[f32]) -> Vec<f64> {
        if logits.is_empty() {
            return Vec::new();
        }
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut p: Vec<f64> = logits.iter().map(|&z| f64::from(z - max).exp()).collect();
        let sum: f64 = p.iter().sum();
        for v in &mut p {
            *v /= sum;
        }
        p
    }

    /// Normalized Shannon entropy confidence, `1 - H(p) / log k`, clipped to `[0, 1]`. A
    /// single-option question is fully decided by construction, so it returns 1.0.
    pub fn confidence_from_probs(p: &[f64], option_count: usize) -> f64 {
        if option_count < 2 {
            return 1.0;
        }
        let k = option_count.min(p.len());
        let mut entropy = 0.0;
        for &pi in &p[..k] {
            let clipped = pi.clamp(1e-12, 1.0);
            entropy -= pi * clipped.ln();
        }
        (1.0 - entropy / (k as f64).ln()).clamp(0.0, 1.0)
    }

    /// Probability mass on the answer being reported: `max(p[:option_count])`, clipped to
    /// `[0, 1]`. This is the quantity temperature scaling fits and every ECE figure in the Python
    /// repository is computed on, unlike [`Self::confidence_from_probs`], which reports a
    /// differently-scaled quantity with no such calibration guarantee. Ports `answer_confidence`
    /// from `laya/common.py` (laya 0.3.21). Returns `1.0` when `option_count < 1`, matching
    /// Python's `k < 1` guard, and NaN when any of the first `option_count` values is NaN.
    pub fn answer_confidence(p: &[f64], option_count: usize) -> f64 {
        if option_count < 1 {
            return 1.0;
        }
        let k = option_count.min(p.len());
        // numpy's `max` propagates NaN: one NaN among the first `k` makes the result NaN, so the
        // clamp below only ever sees a number.
        let mut max = f64::NEG_INFINITY;
        for &value in &p[..k] {
            if value.is_nan() {
                return f64::NAN;
            }
            if value > max {
                max = value;
            }
        }
        max.clamp(0.0, 1.0)
    }

    /// Expected Calibration Error across `bins` equal-width confidence bins, Python's `ece_score`
    /// (`common.py`). The first bin is closed at 0 and every other is open below; an empty input is
    /// NaN. `conf` holds the confidence of each answer and `correct` 1 for a right one and 0 for a
    /// wrong one, in the same order. Sums are numpy's pairwise ones, so the result is Python's bit
    /// for bit.
    ///
    /// `bins` below 1 is [`LayaError::InvalidConfig`] with Python's `ValueError` text, checked
    /// first; so are two slices of different lengths when `conf` is not empty.
    pub fn ece_score(conf: &[f64], correct: &[f64], bins: i64) -> Result<f64> {
        if bins < 1 {
            return Err(LayaError::InvalidConfig(format!(
                "bins must be an integer of at least 1, got {bins}"
            )));
        }
        if conf.is_empty() {
            return Ok(f64::NAN);
        }
        if conf.len() != correct.len() {
            return Err(LayaError::InvalidConfig(format!(
                "conf and correct must have the same length, got {} and {}",
                conf.len(),
                correct.len()
            )));
        }
        // `np.linspace(0, 1, bins + 1)`: `i * step`, with the last edge exactly 1.
        let step = 1.0 / bins as f64;
        let mut error = 0.0;
        let mut selected = Vec::with_capacity(conf.len());
        let mut right = Vec::with_capacity(conf.len());
        for i in 0..bins {
            let low = i as f64 * step;
            let high = if i + 1 == bins {
                1.0
            } else {
                (i + 1) as f64 * step
            };
            selected.clear();
            right.clear();
            for (&c, &hit) in conf.iter().zip(correct) {
                if (if i == 0 { c >= low } else { c > low }) && c <= high {
                    selected.push(c);
                    right.push(hit);
                }
            }
            if !selected.is_empty() {
                let count = selected.len() as f64;
                let gap = pairwise_sum(&selected) / count - pairwise_sum(&right) / count;
                error += count / conf.len() as f64 * gap.abs();
            }
        }
        Ok(error)
    }

    /// The expected level of a score answer: the probability-weighted mean of the level indices, a
    /// fractional value rather than the most likely level.
    pub fn expected_score(p: &[f64]) -> f64 {
        p.iter().enumerate().map(|(i, &pi)| i as f64 * pi).sum()
    }

    /// The index of the largest probability, ties going to the lowest index as NumPy's `argmax`
    /// does.
    pub fn arg_max(p: &[f64]) -> usize {
        let mut best = 0;
        for (i, &v) in p.iter().enumerate().skip(1) {
            if v > p[best] {
                best = i;
            }
        }
        best
    }

    /// Python's `round(x, 4)`, exactly: the *exact binary value* of `x` is rounded half to even at
    /// four decimals (so `round(0.00625, 4)` is `0.0063` because the double is a hair above the
    /// tie, while `round(0.03125, 4)` is `0.0312` because that one is an exact tie), and the result
    /// is the double nearest that decimal, as CPython's `float.__round__` returns it. The sign is
    /// kept, so a negative value that rounds to zero gives `-0.0`. NaN and the infinities pass
    /// through unchanged. Integer arithmetic only: no `x * 10_000.0`, whose product is itself rounded.
    pub fn round4(value: f64) -> f64 {
        if !value.is_finite() {
            return value;
        }
        let bits = value.to_bits();
        let negative = bits >> 63 == 1;
        let biased = ((bits >> 52) & 0x7ff) as i32;
        let fraction = bits & ((1u64 << 52) - 1);
        // |value| = mantissa * 2^exponent
        let (mantissa, exponent) = if biased == 0 {
            (fraction, -1074)
        } else {
            (fraction | (1u64 << 52), biased - 1075)
        };
        if exponent >= 0 || mantissa == 0 {
            // An integer (or zero): already exact at four decimals.
            return value;
        }
        let shift = (-exponent) as u32;
        // |value| * 10^4 = scaled / 2^shift, with scaled < 2^53 * 10^4 < 2^67.
        let scaled = u128::from(mantissa) * 10_000;
        let quotient: u128 = if shift >= 128 {
            0 // below 2^-61, far under one half
        } else {
            let whole = scaled >> shift;
            let remainder = scaled & ((1u128 << shift) - 1);
            let half = 1u128 << (shift - 1);
            if remainder > half || (remainder == half && whole & 1 == 1) {
                whole + 1
            } else {
                whole
            }
        };
        let magnitude = Self::decimal_quotient_to_f64(quotient);
        if negative { -magnitude } else { magnitude }
    }

    /// The double nearest `quotient / 10_000`, correctly rounded for any `quotient < 2^67`.
    fn decimal_quotient_to_f64(quotient: u128) -> f64 {
        if quotient < (1u128 << 53) {
            // Exactly representable, so IEEE division is the single correctly rounded step.
            return quotient as f64 / 10_000.0;
        }
        // Beyond 2^53 converting first would round twice. Divide in integers with 40 extra bits
        // and fold the remainder into a sticky bit; the conversion then rounds once.
        const EXTRA: u32 = 40;
        let numerator = quotient << EXTRA;
        let mut q = numerator / 10_000;
        if !numerator.is_multiple_of(10_000) {
            q |= 1;
        }
        q as f64 / (1u64 << EXTRA) as f64
    }
}
