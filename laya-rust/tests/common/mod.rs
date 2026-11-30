//! Shared test helpers. Not every test binary in `tests/` uses every item here, so dead-code
//! analysis is turned off for the whole module rather than annotating individual functions.
#![allow(dead_code)]

pub mod batch_replay;
pub mod engines;
pub mod explain_golden;
pub mod golden_data;
pub mod hashing_embedder;
pub mod long_replay;
pub mod predict_replay;
pub mod result_compare;
pub mod routing_golden;
pub mod shortlist_replay;
pub mod split_subset;
pub mod structured_replay;
#[cfg(feature = "parity-stub")]
pub mod stub_calls;
pub mod stub_tokenizer;
pub mod test_artifacts;
