//! Model-free guard for `common::split_subset`: a misspelt name would otherwise silently shrink the
//! split replay. Needs only the committed goldens, never an ONNX artifact.

mod common;

use common::engines::CHECKPOINTS;
use common::golden_data::CheckpointGoldenData;
use common::split_subset;

/// The list both SDKs must carry. `laya-dotnet/tests/Laya.Tests/SplitLayoutSubsetTests.cs` asserts
/// the same literal set, so the two lists cannot drift apart without a test failing. Each name is
/// paired with the golden family it is recorded in (`--family` of tools/dump_golden.py). The
/// file `real_weights_subset.json` is the source the replays and the regeneration read; this
/// literal is the check that an edit of it is deliberate.
const EXPECTED: [(&str, &str); 10] = [
    ("standard", "quickstart"),
    ("standard", "dict_state"),
    ("standard", "list_state"),
    ("standard", "single_option"),
    ("standard", "many_options"),
    ("batch", "batch_one_state"),
    ("batch", "batch_sort_partial_window"),
    ("batch", "batch_sorted"),
    ("long", "long_punctuation"),
    ("long", "long_list"),
];

#[test]
fn subset_is_the_shared_list() {
    let mut want: Vec<(String, String)> = EXPECTED
        .iter()
        .map(|(family, name)| (family.to_string(), name.to_string()))
        .collect();
    let mut got = split_subset::expected();
    want.sort_unstable();
    got.sort_unstable();
    assert_eq!(want, got);
}

#[test]
fn every_subset_name_is_a_success_case_in_the_committed_goldens() {
    for checkpoint in CHECKPOINTS {
        let golden = CheckpointGoldenData::for_checkpoint(checkpoint.subdir());
        assert!(
            golden.available(),
            "no committed golden index for '{}'",
            checkpoint.subdir()
        );
        let cases: Vec<String> = golden
            .index()
            .into_iter()
            .filter(|c| !c.expects_error)
            .map(|c| c.name)
            .collect();
        // A CI shard records only some families; a name of a family it left out is not expected.
        let missing: Vec<&str> = EXPECTED
            .iter()
            .filter(|(family, _)| golden.has_family(family))
            .map(|(_, name)| *name)
            .filter(|name| !cases.iter().any(|c| c == name))
            .collect();
        assert!(
            missing.is_empty(),
            "{}: not a success case in index.json: {missing:?}",
            checkpoint.subdir()
        );
    }
}

/// The router end-to-end tests compare a real engine with these cases (`router_end_to_end_tests`),
/// which no other replay reads, so their absence would only show there.
#[test]
fn the_router_cases_are_recorded_in_the_committed_goldens() {
    let router = split_subset::router();
    assert!(!router.is_empty());
    for (checkpoint, name) in router {
        let golden = CheckpointGoldenData::for_checkpoint(&checkpoint);
        assert!(
            golden.available(),
            "no committed golden index for '{checkpoint}'"
        );
        assert!(
            golden
                .index()
                .iter()
                .any(|case| case.name == name && !case.expects_error),
            "{checkpoint}: router case {name} is not a success case in index.json"
        );
    }
}
