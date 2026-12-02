using System.Text.Json;

namespace Laya.Tests;

/// <summary>
/// The batch cases replayed on the parity stub: no graph, only <c>rl_agent_config.json</c> and the tokenizer.
/// </summary>
/// <remarks>
/// <para>
/// <c>tools/dump_golden.py --stub</c> runs the real <c>ONNXAgent</c> with <c>onnxruntime.InferenceSession</c> patched to
/// the stub of <c>laya-go/scripts/gen_go_fixtures.py</c> and records every batch case, error cases included, into
/// <c>golden-stub/&lt;checkpoint&gt;</c> with the stub's call log. Here <see cref="LayaEngine.CreateWithParityStub"/> feeds
/// the same cases through the same formula, so a difference in an answer or in a call comes from tokenization,
/// collation, chunking or post-processing, which is what the replay is for.
/// </para>
/// <para>
/// A checkpoint whose goldens or tokenizer are missing skips (never silently passes), so the skip guard
/// (<c>tools/check_test_skips.py</c>) fails the run.
/// </para>
/// </remarks>
public sealed class ParityStubTests(ParityStubEngines engines) : IClassFixture<ParityStubEngines>
{
    public static IEnumerable<object[]> Checkpoints() =>
        TestArtifacts.ParityCheckpoints.Select(checkpoint => new object[] { checkpoint });

    public static IEnumerable<object[]> StubCases() =>
        from checkpoint in TestArtifacts.ParityCheckpoints
        where GoldenData.StubFor(checkpoint).Available
        from info in GoldenData.StubFor(checkpoint).Index
        select new object[] { checkpoint, info };

    // A missing golden-stub directory yields no StubCases rows, so each checkpoint asks for its own.
    [Theory]
    [MemberData(nameof(Checkpoints))]
    public void StubGoldensAreRecorded(LayaCheckpoint checkpoint)
    {
        if (!GoldenData.StubFor(checkpoint).Available)
            Assert.Skip($"no golden data for '{checkpoint}'; run laya-dotnet/tools/dump_golden.py --stub");
        Assert.Contains(GoldenData.StubFor(checkpoint).Index, info => !info.ExpectsError);
        Assert.Contains(GoldenData.StubFor(checkpoint).Index, info => info.ExpectsError);
    }

    // The port of the stub against the vectors the Python stub recorded: outputs and call log, exactly.
    [Fact]
    public void StubMatchesTheRecordedPortVectors()
    {
        using var doc = JsonDocument.Parse(File.ReadAllBytes(PortFile()));
        var vectors = doc.RootElement.GetProperty("vectors").EnumerateArray().ToArray();
        Assert.NotEmpty(vectors);
        for (var v = 0; v < vectors.Length; v++)
        {
            var vector = vectors[v];
            var ids = Matrix(vector.GetProperty("input_ids"), e => e.GetInt64());
            var mask = Matrix(vector.GetProperty("attention_mask"), e => e.GetInt64());
            var pos = Matrix(vector.GetProperty("marker_pos"), e => e.GetInt64());
            var pmask = Matrix(vector.GetProperty("marker_mask"), e => e.GetBoolean());
            var qtype = vector.GetProperty("qtype").EnumerateArray().Select(e => e.GetInt64()).ToArray();
            var markerCounts = Enumerable.Range(0, pmask.Count).Select(r => pmask.Row(r).Count(m => m)).ToArray();
            var batch = new CollatedBatch(ids.Rows, ids.Columns, pos.Columns, ids.Flat, mask.Flat, pos.Flat, pmask.Flat,
                                          qtype, markerCounts, (int)mask.Flat.Sum());

            var (logits, acts, run) = ParityStub.Answer(batch);

            Assert.Equal(Matrix(vector.GetProperty("logits"), e => (float)e.GetDouble()).Flat, logits);
            Assert.Equal(Matrix(vector.GetProperty("act_logits"), e => (float)e.GetDouble()).Flat, acts);
            AssertCall(vector.GetProperty("call"), run, $"vector {v}");
        }
    }

    [Theory]
    [MemberData(nameof(StubCases))]
    public void ReplaysBatchCase(LayaCheckpoint checkpoint, GoldenCaseInfo info)
    {
        TestArtifacts.For(checkpoint).RequireTokenizer();
        using var doc = GoldenData.StubFor(checkpoint).Load(info);
        var root = doc.RootElement;
        CalibrationFixture.AssertIsTheRecordedFile(root);
        var engine = engines.Get(checkpoint, CalibrationFixture.Recorded(root));
        var states = PredictParityTests.BatchStates(root);
        var questions = GoldenData.BuildQuestions(root.GetProperty("questions"));
        var options = PredictParityTests.BatchOptions(root.GetProperty("options"));
        var label = $"{checkpoint}/{info.Name}";

        IReadOnlyList<LayaResult>? got = null;
        ArgumentException? error = null;
        IReadOnlyList<ParityStubRun> calls;
        lock (engine)
        {
            engine.ClearParityStubLog();
            if (info.ExpectsError)
                error = Assert.ThrowsAny<ArgumentException>(() => engine.PredictBatch(states, questions, options));
            else
                got = engine.PredictBatch(states, questions, options);
            calls = engine.ParityStubLog;
        }

        if (error is not null)
            Assert.StartsWith(root.GetProperty("error_message").GetString()!, error.Message, StringComparison.Ordinal);
        else
            PredictParityTests.AssertBatchResults(root, got!, label);

        var expected = root.GetProperty("stub_calls").EnumerateArray().ToArray();
        Assert.True(expected.Length == calls.Count, $"{label}: {calls.Count} stub runs, Python made {expected.Length}");
        for (var i = 0; i < expected.Length; i++) AssertCall(expected[i], calls[i], $"{label} run {i}");
    }

    private static void AssertCall(JsonElement want, ParityStubRun got, string label)
    {
        Assert.True(want.GetProperty("rows").GetInt32() == got.Rows, $"{label}: rows");
        Assert.True(want.GetProperty("length").GetInt32() == got.Length, $"{label}: length");
        Assert.True(want.GetProperty("markers").GetInt32() == got.Markers, $"{label}: markers");
        Assert.Equal(want.GetProperty("id_sums").EnumerateArray().Select(e => e.GetInt64()), got.IdSums);
        Assert.Equal(want.GetProperty("tokens").EnumerateArray().Select(e => e.GetInt32()), got.Tokens);
        Assert.Equal(want.GetProperty("marker_sums").EnumerateArray().Select(e => e.GetInt64()), got.MarkerSums);
        Assert.Equal(want.GetProperty("qtypes").EnumerateArray().Select(e => e.GetInt32()), got.QTypes);
    }

    /// <summary>A row-major matrix read from a JSON array of arrays.</summary>
    private sealed record Grid<T>(int Rows, int Columns, T[] Flat)
    {
        public int Count => Rows;

        public IEnumerable<T> Row(int row) => Flat.Skip(row * Columns).Take(Columns);
    }

    private static Grid<T> Matrix<T>(JsonElement array, Func<JsonElement, T> read)
    {
        var rows = array.EnumerateArray().Select(row => row.EnumerateArray().Select(read).ToArray()).ToArray();
        return new Grid<T>(rows.Length, rows.Length == 0 ? 0 : rows[0].Length, [.. rows.SelectMany(row => row)]);
    }

    // golden-stub/stub_port.json, beside the per-checkpoint directories.
    private static string PortFile()
    {
        for (var dir = new DirectoryInfo(AppContext.BaseDirectory); dir is not null; dir = dir.Parent)
        {
            var candidate = Path.Combine(dir.FullName, "golden-stub", "stub_port.json");
            if (File.Exists(candidate)) return candidate;
        }
        throw new FileNotFoundException($"golden-stub/stub_port.json not found above {AppContext.BaseDirectory}; run dump_golden.py --stub");
    }
}

/// <summary>One stub engine per checkpoint (and one more with the calibration file the recorded calibration cases used).</summary>
public sealed class ParityStubEngines : IDisposable
{
    private readonly Dictionary<(LayaCheckpoint, bool), LayaEngine> _engines = [];
    private readonly Lock _gate = new();

    // The recorded language cases name one table of per-language temperatures; an engine that has it answers every
    // other case as one without (a language is only looked up when a call names one).
    private static IEnumerable<KeyValuePair<string, LayaLangTemperature?>>? LangTemperatures(LayaCheckpoint checkpoint)
    {
        var golden = GoldenData.StubFor(checkpoint);
        foreach (var info in golden.Index)
        {
            using var doc = golden.Load(info);
            if (CallOptions.LangTemperatures(doc.RootElement) is { } table) return table;
        }
        return null;
    }

    internal LayaEngine Get(LayaCheckpoint checkpoint, bool calibrated)
    {
        lock (_gate)
        {
            if (!_engines.TryGetValue((checkpoint, calibrated), out var engine))
            {
                engine = LayaEngine.CreateWithParityStub(TestArtifacts.For(checkpoint).Directory, new LayaOptions
                {
                    LangTemperatures = LangTemperatures(checkpoint),
                    Calibration = calibrated ? CalibrationFixture.Path : null,
                });
                _engines[(checkpoint, calibrated)] = engine;
            }
            return engine;
        }
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        foreach (var engine in _engines.Values) engine.Dispose();
    }
}
