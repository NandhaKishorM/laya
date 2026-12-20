using System.Text.Json;

namespace Laya.Tests;

/// <summary>
/// <see cref="LayaRouter.PredictBatch(IReadOnlyList{LayaBatchRequest}, LayaBatchOptions?, LayaBatchDiagnostics?)"/>
/// and its <see cref="SortByLengthReport"/>: every entry of <c>golden/routing/predict_batch_diagnostics_probe.json</c>,
/// recorded from Python's <c>Router.predict_batch(..., diagnostics=sink)</c> over stub agents. Model-free.
/// </summary>
public sealed class PredictBatchDiagnosticsTests
{
    private static readonly Lazy<JsonDocument> Probe = new(() => RoutingGoldenData.Load("predict_batch_diagnostics_probe.json"));

    public static IEnumerable<object[]> Cases() =>
        [.. Probe.Value.RootElement.EnumerateArray().Select(e => new object[] { e.GetProperty("label").GetString()! })];

    private static JsonElement Find(string label)
    {
        foreach (var e in Probe.Value.RootElement.EnumerateArray())
            if (e.GetProperty("label").GetString() == label) return e;
        throw new InvalidOperationException($"no predict_batch_diagnostics_probe.json entry labelled '{label}'");
    }

    /// <summary>Answers nothing, records what it was handed, and throws when told to.</summary>
    private sealed class StubPredictor(string name, Dictionary<string, List<(int States, int? BatchSize, bool Sort)>> calls, bool fails)
        : ILayaBatchPredictor
    {
        public LayaResult Predict(object? state, QuestionSet questions) => throw new NotSupportedException();

        public IReadOnlyList<LayaResult> PredictBatch(
            IReadOnlyList<object?> states, QuestionSet questions, LayaBatchOptions? options = null)
        {
            if (!calls.TryGetValue(name, out var list)) calls[name] = list = [];
            list.Add((states.Count, options?.BatchSize, options?.SortByLength ?? false));
            if (fails) throw new InvalidOperationException($"stub agent {name} failed");
            return [.. states.Select(_ => new LayaResult(name, [], new Dictionary<string, Answer>(StringComparer.Ordinal), new Usage(0, 0)))];
        }
    }

    private sealed class Run
    {
        public IReadOnlyList<LayaResult>? Results;
        public Exception? Error;
        public Dictionary<string, List<(int States, int? BatchSize, bool Sort)>> Calls { get; } = [];
        public LayaBatchDiagnostics Sink { get; } = new();
    }

    private static SortByLengthReport Sentinel { get; } = new(-1, -1, -1, -1);

    private static Run Execute(JsonElement e, bool seedSink)
    {
        var run = new Run();
        if (seedSink) run.Sink.SortByLength = Sentinel;
        var failing = ExplainGolden.NullableString(e, "failing_model");
        var kwargs = e.GetProperty("call_kwargs");
        var options = new LayaBatchOptions
        {
            BatchSize = kwargs.TryGetProperty("batch_size", out var bs) ? bs.GetInt32() : null,
            SortByLength = kwargs.TryGetProperty("sort_by_length", out var sort) && sort.GetBoolean(),
        };
        var requests = e.GetProperty("requests").EnumerateArray().Select(r => new LayaBatchRequest
        {
            State = ExplainGolden.DecodeState(r.GetProperty("state")),
            Questions = GoldenData.BuildQuestions(r.GetProperty("questions")),
            Model = ExplainGolden.NullableString(r, "model"),
        }).ToArray();

        using var router = new LayaRouter(null, ck =>
        {
            var name = LayaOptions.CheckpointSubfolder(ck);
            return new StubPredictor(name, run.Calls, name == failing);
        });
        try { run.Results = router.PredictBatch(requests, options, run.Sink); }
        catch (InvalidOperationException ex) { run.Error = ex; }
        return run;
    }

    [Fact]
    public void ProbeHasEveryRecordedCase() => Assert.Equal(17, Probe.Value.RootElement.GetArrayLength());

    [Theory]
    [MemberData(nameof(Cases))]
    public void SortReportAndCallsMatchPython(string label)
    {
        var e = Find(label);
        var run = Execute(e, seedSink: true);

        var wantError = e.GetProperty("error");
        if (wantError.ValueKind == JsonValueKind.Null)
        {
            Assert.Null(run.Error);
            var wantModels = e.GetProperty("models").EnumerateArray().Select(m => m.GetString()).ToArray();
            Assert.Equal(wantModels, run.Results!.Select(r => LayaOptions.CheckpointSubfolder(r.Routing!.Model)));
        }
        else
        {
            Assert.Equal(wantError.GetProperty("message").GetString(), run.Error?.Message);
        }

        // The sink: the report Python stored, or exactly what the caller left in it.
        var wantSink = e.GetProperty("diagnostics");
        if (wantSink.TryGetProperty("sort_by_length", out var wantReport))
        {
            Assert.Equal(
                new SortByLengthReport(
                    wantReport.GetProperty("groups").GetInt32(),
                    wantReport.GetProperty("reordered").GetInt32(),
                    NullableInt(wantReport, "smallest"),
                    NullableInt(wantReport, "largest")),
                run.Sink.SortByLength);
        }
        else
        {
            Assert.Same(Sentinel, run.Sink.SortByLength);
        }

        // What each stub agent was handed, per model and in call order.
        var wantCalls = e.GetProperty("calls").EnumerateObject().ToDictionary(p => p.Name, p => p.Value);
        Assert.Equal(wantCalls.Keys.Order(StringComparer.Ordinal), run.Calls.Keys.Order(StringComparer.Ordinal));
        foreach (var (model, list) in wantCalls)
        {
            var want = list.EnumerateArray()
                .Select(c => (c.GetProperty("states").GetInt32(), NullableInt(c, "batch_size"), c.GetProperty("sort_by_length").GetBoolean()))
                .ToArray();
            Assert.Equal(want, run.Calls[model].Select(c => (c.States, c.BatchSize, c.Sort)).ToArray());
        }
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void SinkIsNullBeforeTheCallAndOnlyTheReportIsEverStored(string label)
    {
        var e = Find(label);
        var run = Execute(e, seedSink: false);

        var stored = e.GetProperty("diagnostics").TryGetProperty("sort_by_length", out _);
        Assert.Equal(stored, run.Sink.SortByLength is not null);
    }

    [Fact]
    public void ErrorCasesLeaveTheSinkUntouched()
    {
        foreach (var label in new[] { "first_group_raises", "second_group_raises" })
        {
            var run = Execute(Find(label), seedSink: true);
            Assert.NotNull(run.Error);
            Assert.Same(Sentinel, run.Sink.SortByLength);
        }
        // The second group failed after the first had already answered.
        var second = Execute(Find("second_group_raises"), seedSink: true);
        Assert.Equal(["english", "multilingual"], second.Calls.Keys.Order(StringComparer.Ordinal));
    }

    [Fact]
    public void SortOffAndEmptyRequestsLeaveTheSinkUntouched()
    {
        foreach (var label in new[] { "knob_off_leaves_sink_untouched", "knob_off_explicit_false",
                                      "interleaved_schemas_unsorted", "empty_requests_leave_sink_untouched" })
        {
            var run = Execute(Find(label), seedSink: true);
            Assert.Null(run.Error);
            Assert.Same(Sentinel, run.Sink.SortByLength);
        }
    }

    [Fact]
    public void NoSinkIsTheSameAsTheOldOverload()
    {
        var e = Find("two_groups_batch_between_sizes");
        var calls = new Dictionary<string, List<(int States, int? BatchSize, bool Sort)>>();
        using var router = new LayaRouter(null, ck => new StubPredictor(LayaOptions.CheckpointSubfolder(ck), calls, false));
        var requests = e.GetProperty("requests").EnumerateArray().Select(r => new LayaBatchRequest
        {
            State = ExplainGolden.DecodeState(r.GetProperty("state")),
            Questions = GoldenData.BuildQuestions(r.GetProperty("questions")),
            Model = ExplainGolden.NullableString(r, "model"),
        }).ToArray();
        var options = new LayaBatchOptions { BatchSize = 3, SortByLength = true };

        Assert.Equal(6, router.PredictBatch(requests, options, null).Count);
        Assert.Equal(6, router.PredictBatch(requests, options).Count);
    }

    private static int? NullableInt(JsonElement obj, string prop) =>
        obj.TryGetProperty(prop, out var v) && v.ValueKind != JsonValueKind.Null ? v.GetInt32() : null;
}
