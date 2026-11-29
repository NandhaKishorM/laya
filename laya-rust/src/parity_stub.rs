//! A model-free stand-in for the ONNX session, behind the `parity-stub` feature. Test seam only.
//!
//! The same stub as `laya-go/scripts/gen_go_fixtures.py` (`_plan_session`) and the Go and C++
//! test sessions: its outputs are a function of the integers it is fed and are exact in `f32`, so
//! what the engine feeds it decides every answer.
//!
//! ```text
//! s          = sum of input_ids where attention_mask == 1, per row
//! logits[j]  = ((s + 31*j) % 97 - 48) / 8    for every marker column j
//! act[c]     = ((s + 17*c) % 97 - 48) / 8    for c in 0, 1
//! ```
//!
//! Each call is logged (`rows`, padded `length`, `markers`, and per-row checksums), which is what
//! Python's stub logs too, so a replay can compare how the engine chunked, ordered and collated.

use crate::collator::CollatedBatch;
use crate::laya_engine::LayaOutput;

/// Width of the action head the stub answers with.
const ACT_COLUMNS: usize = 2;

/// What one stub run was fed, the keys Python's `_plan_session` logs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StubCall {
    /// Rows in the batch.
    pub rows: usize,
    /// Padded sequence length.
    pub length: usize,
    /// Padded marker-axis width.
    pub markers: usize,
    /// Per row, the sum of `input_ids` where `attention_mask == 1`.
    pub id_sums: Vec<i64>,
    /// Per row, the count of real tokens (`attention_mask` summed).
    pub tokens: Vec<i64>,
    /// Per row, the sum of `marker_pos` where `marker_mask` is set.
    pub marker_sums: Vec<i64>,
    /// Per row, the question type.
    pub qtypes: Vec<i64>,
}

/// The stub session: computes the formula above and logs every call.
#[derive(Debug, Default)]
pub struct ParityStub {
    calls: Vec<StubCall>,
}

impl ParityStub {
    /// An empty stub with no calls logged.
    pub fn new() -> Self {
        Self::default()
    }

    /// One forward pass over `batch`.
    pub fn run(&mut self, batch: &CollatedBatch) -> LayaOutput {
        let (rows, length, markers) = (batch.count, batch.sequence_length, batch.marker_count);
        let mut call = StubCall {
            rows,
            length,
            markers,
            id_sums: Vec::with_capacity(rows),
            tokens: Vec::with_capacity(rows),
            marker_sums: Vec::with_capacity(rows),
            qtypes: batch.qtype.clone(),
        };
        let mut logits = Vec::with_capacity(rows * markers);
        let mut act_logits = Vec::with_capacity(rows * ACT_COLUMNS);
        for row in 0..rows {
            let ids = &batch.input_ids[row * length..(row + 1) * length];
            let mask = &batch.attention_mask[row * length..(row + 1) * length];
            let sum: i64 = ids
                .iter()
                .zip(mask)
                .filter(|(_, m)| **m == 1)
                .map(|(id, _)| *id)
                .sum();
            call.id_sums.push(sum);
            call.tokens.push(mask.iter().sum());
            let positions = &batch.marker_pos[row * markers..(row + 1) * markers];
            let present = &batch.marker_mask[row * markers..(row + 1) * markers];
            call.marker_sums.push(
                positions
                    .iter()
                    .zip(present)
                    .filter(|(_, p)| **p)
                    .map(|(pos, _)| *pos)
                    .sum(),
            );
            logits.extend((0..markers as i64).map(|j| value(sum, 31 * j)));
            act_logits.extend((0..ACT_COLUMNS as i64).map(|c| value(sum, 17 * c)));
        }
        self.calls.push(call);
        LayaOutput { logits, act_logits }
    }

    /// The calls logged so far, oldest first.
    pub fn calls(&self) -> &[StubCall] {
        &self.calls
    }

    /// Forgets the logged calls.
    pub fn clear(&mut self) {
        self.calls.clear();
    }
}

/// `((sum + step) % 97 - 48) / 8`, exact in `f32`.
fn value(sum: i64, step: i64) -> f32 {
    ((sum + step).rem_euclid(97) - 48) as f32 / 8.0
}
