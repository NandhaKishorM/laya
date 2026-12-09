using System.Numerics;
using System.Text.Json;

namespace Laya.Tests;

/// <summary>
/// <see cref="LanguageDetection.Analyse(object?, bool)"/> with <c>explain</c>: every entry of
/// <c>golden/routing/lang_explain_probe.json</c>, recorded from Python's <c>lang.analyse(state, explain=True)</c>.
/// Model-free.
/// </summary>
public sealed class LanguageDiagnosticsTests
{
    private static readonly Lazy<JsonDocument> Probe = new(() => RoutingGoldenData.Load("lang_explain_probe.json"));

    public static IEnumerable<object[]> ExplainCases() =>
        [.. Probe.Value.RootElement.EnumerateArray().Select(e => new object[] { e.GetProperty("label").GetString()! })];

    private static JsonElement Find(string label)
    {
        foreach (var e in Probe.Value.RootElement.EnumerateArray())
            if (e.GetProperty("label").GetString() == label) return e;
        throw new InvalidOperationException($"no lang_explain_probe.json entry labelled '{label}'");
    }

    [Fact]
    public void ProbeHasEveryRecordedCase()
    {
        Assert.Equal(305, Probe.Value.RootElement.GetArrayLength());
        Assert.Equal(Probe.Value.RootElement.GetArrayLength(), ExplainCases().Select(c => (string)c[0]).Distinct().Count());
    }

    [Theory]
    [MemberData(nameof(ExplainCases))]
    public void ExplainedAnalysisMatchesPython(string label)
    {
        var e = Find(label);
        var state = ExplainGolden.DecodeState(e.GetProperty("state"));
        var want = e.GetProperty("analyse");

        var got = LanguageDetection.Analyse(state, explain: true);

        ExplainGolden.AssertAnalysis(want, got);
        ExplainGolden.AssertDiagnostic(want.GetProperty("diagnostic"), got.Diagnostic);
    }

    [Theory]
    [MemberData(nameof(ExplainCases))]
    public void ExplainOffHasNoDiagnosticAndTheSameAnalysis(string label)
    {
        var e = Find(label);
        var state = ExplainGolden.DecodeState(e.GetProperty("state"));
        var want = e.GetProperty("analyse");

        // The one-argument overload and an explicit `false` are the same thing, and neither reports a diagnostic.
        var implicitOff = LanguageDetection.Analyse(state);
        var explicitOff = LanguageDetection.Analyse(state, explain: false);

        Assert.Null(implicitOff.Diagnostic);
        Assert.Null(explicitOff.Diagnostic);
        ExplainGolden.AssertAnalysis(want, implicitOff);
        ExplainGolden.AssertAnalysis(want, explicitOff);
    }

    // The path rules the corpus pins, spelt out so a failure names the rule rather than a label.

    [Theory]
    [InlineData("explain/key_129_chars")]
    [InlineData("explain/key_129_astral_chars")]
    [InlineData("explain/key_nested_beyond_limit_stays_none")]
    [InlineData("explain/key_none_then_list_index_stays_none")]
    [InlineData("explain/key_int_64_bits")]
    [InlineData("explain/key_int_negative_64_bits")]
    [InlineData("explain/key_bool_is_not_int")]
    public void UnboundedKeysDropThePathButKeepTheLeafAndLine(string label)
    {
        var e = Find(label);
        var got = LanguageDetection.Analyse(ExplainGolden.DecodeState(e.GetProperty("state")), explain: true);

        var source = Assert.IsType<LanguageDiagnosticSource>(got.Diagnostic?.Source);
        Assert.Null(source.Path);
        Assert.True(source.LeafIndex >= 1);
        Assert.True(source.Line >= 1);
    }

    [Theory]
    [InlineData("explain/key_int_max_63_bits")]
    [InlineData("explain/key_int_min_63_bits")]
    public void SixtyThreeBitIntKeysStayInThePathAsLongs(string label)
    {
        var e = Find(label);
        var got = LanguageDetection.Analyse(ExplainGolden.DecodeState(e.GetProperty("state")), explain: true);

        var path = Assert.IsAssignableFrom<IReadOnlyList<object>>(got.Diagnostic?.Source?.Path);
        Assert.IsType<long>(path[^1]);
    }

    [Fact]
    public void ExplainedNullStateReportsTheWholeStateStage()
    {
        var got = LanguageDetection.Analyse(null, explain: true);
        Assert.Equal("whole_state", got.Diagnostic?.Stage);
        Assert.Null(got.Diagnostic?.Source);
        Assert.Null(LanguageDetection.Analyse(null).Diagnostic);
    }
}

/// <summary>Decoders and comparers shared by the explain tests, so each reads a golden the same way.</summary>
internal static class ExplainGolden
{
    /// <summary>
    /// A golden state as the CLR object Python held. Like <see cref="RoutingGoldenData.ToClr"/>, except that
    /// <c>{"$map": [[key, value], ...]}</c> (a dict with a non-string key, see <c>tools/explain_cases.py</c>) becomes an
    /// insertion-ordered dictionary whose keys keep their JSON type: <see cref="long"/>, <see cref="BigInteger"/> when
    /// past 64 bits, <see cref="bool"/> or <see cref="string"/>.
    /// </summary>
    public static object? DecodeState(JsonElement element)
    {
        switch (element.ValueKind)
        {
            case JsonValueKind.Object:
                if (element.TryGetProperty("$map", out var pairs))
                {
                    var typed = new OrderedDictionary<object, object?>();
                    foreach (var pair in pairs.EnumerateArray())
                        typed[DecodeState(pair[0])!] = DecodeState(pair[1]);
                    return typed;
                }
                var map = new OrderedDictionary<string, object?>(StringComparer.Ordinal);
                foreach (var p in element.EnumerateObject()) map[p.Name] = DecodeState(p.Value);
                return map;
            case JsonValueKind.Array:
                return element.EnumerateArray().Select(DecodeState).ToList();
            case JsonValueKind.Number:
                if (element.GetRawText().AsSpan().IndexOfAny('.', 'e', 'E') >= 0) return element.GetDouble();
                return element.TryGetInt64(out var l) ? l : BigInteger.Parse(element.GetRawText());
            default:
                return RoutingGoldenData.ToClr(element);
        }
    }

    public static string? NullableString(JsonElement obj, string prop) =>
        obj.TryGetProperty(prop, out var v) && v.ValueKind != JsonValueKind.Null ? v.GetString() : null;

    /// <summary>Every recorded field of an analysis except its diagnostic.</summary>
    public static void AssertAnalysis(JsonElement want, LanguageAnalysis got)
    {
        Assert.Equal(want.GetProperty("script").GetString(), got.Script);
        Assert.Equal(NullableString(want, "language"), got.Language);
        Assert.Equal(want.GetProperty("is_english").GetBoolean(), got.IsEnglish);
        Assert.Equal(want.GetProperty("language_undecided").GetBoolean(), got.LanguageUndecided);
        Assert.Equal(want.GetProperty("diacritic_rate").GetDouble(), got.DiacriticRate, 1e-9);
        Assert.Equal(want.GetProperty("non_latin_fraction").GetDouble(), got.NonLatinFraction, 1e-9);
        Assert.Equal(NullableString(want, "mixed_segment"), got.MixedSegment);

        var wantProfile = want.GetProperty("script_profile").EnumerateObject()
            .ToDictionary(p => p.Name, p => p.Value.GetDouble(), StringComparer.Ordinal);
        Assert.Equal(wantProfile.Count, got.ScriptProfile.Count);
        foreach (var (k, v) in wantProfile)
        {
            Assert.True(got.ScriptProfile.TryGetValue(k, out var actual), $"missing script '{k}'");
            Assert.Equal(v, actual, 1e-9);
        }
    }

    /// <summary>Stage, reason, and the source's leaf index, path (element types and values) and 1-based line.</summary>
    public static void AssertDiagnostic(JsonElement want, LanguageDiagnostic? got)
    {
        Assert.NotNull(got);
        Assert.Equal(want.GetProperty("stage").GetString(), got!.Stage);
        Assert.Equal(NullableString(want, "reason"), got.Reason);

        var wantSource = want.GetProperty("source");
        if (wantSource.ValueKind == JsonValueKind.Null)
        {
            Assert.Null(got.Source);
            return;
        }
        Assert.NotNull(got.Source);
        Assert.Equal(wantSource.GetProperty("leaf_index").GetInt32(), got.Source!.LeafIndex);
        Assert.Equal(wantSource.GetProperty("line").GetInt32(), got.Source.Line);

        var wantPath = wantSource.GetProperty("path");
        if (wantPath.ValueKind == JsonValueKind.Null)
        {
            Assert.Null(got.Source.Path);
            return;
        }
        Assert.NotNull(got.Source.Path);
        var elements = wantPath.EnumerateArray().ToArray();
        Assert.Equal(elements.Length, got.Source.Path!.Count);
        for (var i = 0; i < elements.Length; i++)
        {
            if (elements[i].ValueKind == JsonValueKind.String)
                Assert.Equal(elements[i].GetString(), Assert.IsType<string>(got.Source.Path[i]));
            else
                Assert.Equal(elements[i].GetInt64(), Assert.IsType<long>(got.Source.Path[i]));
        }
    }
}
