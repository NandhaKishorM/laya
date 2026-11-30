namespace Laya.Tests;

/// <summary>
/// The golden cases replayed through the real ONNX graph, on both layouts (fused, and split:
/// <c>encoder.onnx</c> + <c>head.onnx</c>). Every other case of every family, the refusals included, is replayed
/// on the parity stub (<c>ParityStubTests</c>).
/// </summary>
/// <remarks>
/// <para>
/// Rationale: the split replay re-ran every golden a second time for a property that is about
/// artifact loading rather than batch semantics (maintainer's remark on PR #1359,
/// https://github.com/NandhaKishorM/laya/pull/1359#issuecomment-6400726102). What is specific to the
/// split layout is the encoder-to-head handoff (hidden states, marker positions, masks), so the
/// subset keeps every question type (choice, score, noul), both batch shapes (one row, and a
/// padded multi-row batch of states of different widths), a max_len-truncated row, the marker
/// axis at its smallest and largest, and long-document windows. Every checkpoint replays all of
/// them, with the same tolerances as the fused replay.
/// </para>
/// <para>
/// Cases outside the subset are left out of the theory data of the split tests, never skipped, so
/// the skip guard keeps its meaning; a subset case whose split artifacts are missing still skips
/// in <see cref="AllEnginesFixture.RequireSplit"/> and so still fails the guard. The names, each with the
/// reason it is kept, are in <c>tools/parity_subset.json</c>, which <c>tools/dump_golden.py</c> reads too, so the
/// real-weights regeneration records exactly the batch cases the replay uses. The Rust SDK keeps the identical
/// list in <c>laya-rust/tests/common/split_subset.rs</c>. The same file names <c>router_cases</c>, recorded on real
/// weights too for the router end-to-end tests; they are not part of this subset.
/// </para>
/// </remarks>
internal static class SplitLayoutSubset
{
    private const string FileName = "parity_subset.json";

    private static readonly Lazy<HashSet<string>> NamesLazy = new(Load);

    /// <summary>Every name in the subset.</summary>
    public static IReadOnlyCollection<string> AllNames => NamesLazy.Value;

    /// <summary>Whether <paramref name="info"/> is replayed through the real graph.</summary>
    public static bool Contains(GoldenCaseInfo info) => NamesLazy.Value.Contains(info.Name);

    // tools/parity_subset.json, found by walking up from the test binary to the SDK's tools directory.
    private static HashSet<string> Load()
    {
        for (var dir = new DirectoryInfo(AppContext.BaseDirectory); dir is not null; dir = dir.Parent)
        {
            var candidate = Path.Combine(dir.FullName, "tools", FileName);
            if (!File.Exists(candidate)) continue;
            using var doc = System.Text.Json.JsonDocument.Parse(File.ReadAllBytes(candidate));
            return new(doc.RootElement.GetProperty("cases").EnumerateObject().Select(p => p.Name), StringComparer.Ordinal);
        }
        throw new FileNotFoundException($"{FileName} not found in a tools directory above {AppContext.BaseDirectory}");
    }
}
