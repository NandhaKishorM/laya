//! Loads a [`LayaEngine`] for one checkpoint at a time.
//!
//! Model loads are ~1.3-1.7 GB each, so the Tier 2 test files deliberately do **not** cache all
//! three engines for the lifetime of the test binary. Instead, every test here loads the one
//! engine it needs into a local variable and lets it drop at the end of that loop iteration (or
//! that test function) before moving on to the next checkpoint, so at most one ~1.3-1.7 GB engine is ever
//! resident at a time *within a single test*. Cargo still runs different `#[test]` functions in
//! the same binary concurrently by default, so two tests can each be holding one engine at once;
//! run the heavy suites with `cargo test --release -- --test-threads=1` (noted again on each Tier
//! 2 test file) to guarantee only one engine total is ever loaded.

use laya::LayaEngine;
use laya::laya_options::{LayaCheckpoint, LayaOptions};

use super::golden_data::CheckpointGoldenData;
use super::test_artifacts;

/// The engine options for an artifact directory: the directory, plus the `lang_temperatures`
/// table the checkpoint's goldens were recorded with, so the per-language cases run on an engine
/// built as Python's agent was.
fn options_for(checkpoint: LayaCheckpoint, dir: &std::path::Path) -> LayaOptions {
    LayaOptions {
        model_directory: Some(dir.to_path_buf()),
        lang_temperatures: CheckpointGoldenData::for_checkpoint(checkpoint.subdir()).lang_table(),
        ..Default::default()
    }
}

/// Every checkpoint, in the order golden data and shape-sweep tables list them.
pub const CHECKPOINTS: [LayaCheckpoint; 3] = [
    LayaCheckpoint::Multilingual,
    LayaCheckpoint::English,
    LayaCheckpoint::TypedDecisions,
];

/// The checkpoints this run covers: every one, or those `LAYA_TEST_CHECKPOINTS` selects (see
/// [`test_artifacts::selected_subdirs`]). Loops over checkpoints use this, never [`CHECKPOINTS`]
/// directly, so a parity job only touches the checkpoints it owns.
pub fn checkpoints() -> Vec<LayaCheckpoint> {
    CHECKPOINTS
        .into_iter()
        .filter(|c| test_artifacts::is_selected(*c))
        .collect()
}

/// Like [`load`], for a test pinned to one checkpoint: returns `None` without a skip line when
/// that checkpoint is not selected, because another parity job owns it.
pub fn load_selected(checkpoint: LayaCheckpoint) -> Option<LayaEngine> {
    if !test_artifacts::is_selected(checkpoint) {
        return None;
    }
    load(checkpoint)
}

/// Loads the engine for `checkpoint`, or prints a skip line and returns `None` when its ONNX
/// artifacts are not available locally. Panics (rather than returning `None`) if the artifacts
/// are present but fail to load — that is a real bug, not a missing-fixture skip.
pub fn load(checkpoint: LayaCheckpoint) -> Option<LayaEngine> {
    if !(test_artifacts::has_model(checkpoint) && test_artifacts::has_tokenizer(checkpoint)) {
        eprintln!(
            "skip: no ONNX artifacts for '{}'; set LAYA_ONNX_ROOT to the parent of all \
             checkpoints, or LAYA_ONNX_DIR for multilingual",
            checkpoint.subdir()
        );
        return None;
    }
    let dir = test_artifacts::locate(checkpoint).unwrap_or_else(|| {
        panic!(
            "has_model/has_tokenizer were true but locate() found nothing for '{}'",
            checkpoint.subdir()
        )
    });
    Some(
        LayaEngine::create(options_for(checkpoint, &dir)).unwrap_or_else(|e| {
            panic!(
                "failed to load engine for '{}' at {}: {e}",
                checkpoint.subdir(),
                dir.display()
            )
        }),
    )
}

/// Loads the engine for `checkpoint` from its split-layout export (`<repo>/onnx-split/<ckpt>`,
/// the layout laya-ts's exporter produces: `encoder.onnx` + `head.onnx`, no sibling
/// `tokenizer_config.json`), or prints a skip line and returns `None` when that directory is not
/// present locally — this is expected on most machines, so callers should skip rather than fail.
/// [`LayaEngine::from_directory`] auto-detects the layout (see
/// [`laya::model_artifacts::ModelArtifacts`]), so no separate split-aware constructor is needed
/// here.
pub fn load_split(checkpoint: LayaCheckpoint) -> Option<LayaEngine> {
    if !(test_artifacts::has_split_model(checkpoint)
        && test_artifacts::has_split_tokenizer(checkpoint))
    {
        eprintln!(
            "skip: no split-layout ONNX artifacts for '{}' under <repo>/onnx-split/{}",
            checkpoint.subdir(),
            checkpoint.subdir()
        );
        return None;
    }
    let dir = test_artifacts::locate_split(checkpoint).unwrap_or_else(|| {
        panic!(
            "has_split_model/has_split_tokenizer were true but locate_split() found nothing for \
             '{}'",
            checkpoint.subdir()
        )
    });
    Some(
        LayaEngine::create(options_for(checkpoint, &dir)).unwrap_or_else(|e| {
            panic!(
                "failed to load split-layout engine for '{}' at {}: {e}",
                checkpoint.subdir(),
                dir.display()
            )
        }),
    )
}

/// [`load`] with the hooks and hook policy of `hooks` installed at construction.
pub fn load_with_hooks(
    checkpoint: LayaCheckpoint,
    hooks: laya::hooks::HookSettings,
) -> Option<LayaEngine> {
    load_with_hooks_result(checkpoint, hooks).map(|built| {
        built.unwrap_or_else(|e| panic!("failed to load engine for '{}': {e}", checkpoint.subdir()))
    })
}

/// [`load_with_hooks`], returning the engine's own error instead of panicking on it, for the tests
/// that expect the build to be refused.
pub fn load_with_hooks_result(
    checkpoint: LayaCheckpoint,
    hooks: laya::hooks::HookSettings,
) -> Option<laya::Result<LayaEngine>> {
    if !(test_artifacts::has_model(checkpoint) && test_artifacts::has_tokenizer(checkpoint)) {
        eprintln!(
            "skip: no ONNX artifacts for '{}'; set LAYA_ONNX_ROOT to the parent of all checkpoints, or LAYA_ONNX_DIR for multilingual",
            checkpoint.subdir()
        );
        return None;
    }
    let dir = test_artifacts::locate(checkpoint).unwrap_or_else(|| {
        panic!(
            "has_model/has_tokenizer were true but locate() found nothing for '{}'",
            checkpoint.subdir()
        )
    });
    Some(LayaEngine::create(LayaOptions {
        hooks,
        ..options_for(checkpoint, &dir)
    }))
}
