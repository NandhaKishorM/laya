using Laya.Tokenization;
using System.Text.Json;

namespace Laya.Tests;

/// <summary>
/// Every golden case (plain, shortlist, long and batch; the refusals included) replayed on the parity stub: no graph,
/// only <c>rl_agent_config.json</c> and the tokenizer.
/// </summary>
/// <remarks>
/// <para>
/// <c>tools/dump_golden.py --stub</c> runs the real <c>ONNXAgent</c> with <c>onnxruntime.InferenceSession</c> patched to
/// the stub of <c>laya-go/scripts/gen_go_fixtures.py</c> and records every case, error cases included, into
/// <c>golden-stub/&lt;checkpoint&gt;</c> with the stub's call log. Here <see cref="LayaEngine.CreateWithParityStub"/> feeds
/// the same cases through the same formula, so a difference in an answer or in a call comes from tokenization,
/// collation, chunking, windowing or post-processing, which is what the replay is for. Only the
/// <see cref="SplitLayoutSubset"/> is replayed through the real graph.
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

    private static IEnumerable<object[]> Cases(Func<GoldenCaseInfo, bool> family) =>
        from checkpoint in TestArtifacts.ParityCheckpoints
        where GoldenData.StubFor(checkpoint).Available
        from info in GoldenData.StubFor(checkpoint).Index.Where(family)
        select new object[] { checkpoint, info };

    public static IEnumerable<object[]> BatchCases() => Cases(i => i.Kind == "batch");

    public static IEnumerable<object[]> PlainCases() => Cases(i => i.Kind is null && !i.ExpectsError);

    public static IEnumerable<object[]> PlainErrorCases() => Cases(i => i.Kind is null && i.ExpectsError);

    public static IEnumerable<object[]> LongCases() => Cases(i => i.Kind == "long" && !i.ExpectsError);

    public static IEnumerable<object[]> LongErrorCases() => Cases(i => i.Kind == "long" && i.ExpectsError);

    public static IEnumerable<object[]> ShortlistCases() => Cases(i => i.Kind == "shortlist");


    // A missing golden-stub directory yields no StubCases rows, so each checkpoint asks for its own.
    [Theory]
    [MemberData(nameof(Checkpoints))]
    public void StubGoldensAreRecorded(LayaCheckpoint checkpoint)
    {
        if (!GoldenData.StubFor(checkpoint).Available)
            Assert.Skip($"no golden data for '{checkpoint}'; run laya-dotnet/tools/dump_golden.py --stub");
        var index = GoldenData.StubFor(checkpoint).Index;
        foreach (var kind in new[] { null, "batch", "long" })
        {
            Assert.Contains(index, info => info.Kind == kind && !info.ExpectsError);
            Assert.Contains(index, info => info.Kind == kind && info.ExpectsError);
        }
        Assert.Contains(index, info => info.Kind == "shortlist");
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

    private LayaEngine EngineFor(LayaCheckpoint checkpoint, JsonElement root)
    {
        TestArtifacts.For(checkpoint).RequireTokenizer();
        CalibrationFixture.AssertIsTheRecordedFile(root);
        return engines.Get(checkpoint, CalibrationFixture.Recorded(root));
    }

    [Theory]
    [MemberData(nameof(BatchCases))]
    public void ReplaysBatchCase(LayaCheckpoint checkpoint, GoldenCaseInfo info)
    {
        using var doc = GoldenData.StubFor(checkpoint).Load(info);
        var root = doc.RootElement;
        var engine = EngineFor(checkpoint, root);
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
            AssertRecordedError(root, error);
        else
            PredictParityTests.AssertBatchResults(root, got!, label);
        AssertCalls(root, calls, label);
    }

    // Python's own session-run shapes against this port's chunk planning, over this port's own
    // token counts: each state's width (its longest question row) must equal Python's, and the
    // planned runs must be the ones Python made.
    [Theory]
    [MemberData(nameof(BatchCases))]
    public void PlansTheRecordedSessionRuns(LayaCheckpoint checkpoint, GoldenCaseInfo info)
    {
        using var doc = GoldenData.StubFor(checkpoint).Load(info);
        var root = doc.RootElement;
        var engine = EngineFor(checkpoint, root);
        var states = PredictParityTests.BatchStates(root);
        var questions = GoldenData.BuildQuestions(root.GetProperty("questions"));
        if (info.ExpectsError || questions.Count == 0 || states.Count == 0) return;

        var options = PredictParityTests.BatchOptions(root.GetProperty("options"));
        using var tokenizer = new HfTokenizer(engine.Artifacts.TokenizerPath);
        var maxLen = options.MaxLen ?? engine.Config.MaxLen;
        var headMaxLen = options.HeadMaxLen ?? engine.Config.HeadMaxLen;
        var widths = states.Select(state => questions.Max(q =>
            SequenceBuilder.Build(tokenizer, state, q.Value, maxLen, headMaxLen,
                                  PythonJson.IsListState(state)).Ids.Length)).ToArray();
        Assert.Equal(root.GetProperty("state_widths").EnumerateArray().Select(w => w.GetInt32()), widths);

        var runs = new List<int[]>();
        BatchPlanning.Execute<int, int>(
            [.. Enumerable.Range(0, states.Count).Cast<object?>()], options.BatchSize, options.SortByLength,
            part => [.. part.Select(index => widths[(int)index!])],
            width => width,
            chunk =>
            {
                runs.Add([chunk.Count * questions.Count, chunk.Max()]);
                return [.. chunk];
            });
        Assert.Equal(
            root.GetProperty("runs").EnumerateArray().Select(r => r.EnumerateArray().Select(d => d.GetInt32()).ToArray()),
            runs);
    }

    [Theory]
    [MemberData(nameof(PlainCases))]
    public void ReplaysPlainCase(LayaCheckpoint checkpoint, GoldenCaseInfo info) => ReplayPlain(checkpoint, info);

    // The legend of a score question keeps the exact rendered JSON text of its levels: one case of the plain replay.
    [Theory]
    [MemberData(nameof(Checkpoints))]
    public void StructuredScoreLegendsAreRenderedText(LayaCheckpoint checkpoint)
    {
        if (!GoldenData.StubFor(checkpoint).Available)
            Assert.Skip($"no golden data for '{checkpoint}'; run laya-dotnet/tools/dump_golden.py --stub");
        ReplayPlain(checkpoint, GoldenData.StubFor(checkpoint).Index.Single(i => i.Name == "criterion_shapes"));
    }

    private void ReplayPlain(LayaCheckpoint checkpoint, GoldenCaseInfo info)
    {
        using var doc = GoldenData.StubFor(checkpoint).Load(info);
        var root = doc.RootElement;
        var engine = EngineFor(checkpoint, root);
        var state = GoldenData.ToClr(root.GetProperty("state"));
        var questions = GoldenData.BuildQuestions(root.GetProperty("questions"));
        var options = CallOptions.Predict(root);

        LayaResult got;
        IReadOnlyList<ParityStubRun> calls;
        lock (engine)
        {
            engine.ClearParityStubLog();
            got = engine.Predict(state, questions, options);
            calls = engine.ParityStubLog;
        }

        var label = $"{checkpoint}/{info.Name}";
        PredictParityTests.AssertResults([root.GetProperty("result")], [got], label);
        AssertCalls(root, calls, label);
    }

    // Tokenization is where a port most plausibly goes wrong: a divergence of one token shifts every marker after it.
    // Compared with the ids recorded from the real HuggingFace tokenizer, which do not depend on the weights.
    [Theory]
    [MemberData(nameof(PlainCases))]
    public void BuildsTheRecordedSequenceForEveryQuestion(LayaCheckpoint checkpoint, GoldenCaseInfo info)
    {
        using var tok = new HfTokenizer(TestArtifacts.For(checkpoint).RequireTokenizer());
        using var doc = GoldenData.StubFor(checkpoint).Load(info);
        var root = doc.RootElement;
        var state = GoldenData.ToClr(root.GetProperty("state"));
        var questions = GoldenData.BuildQuestions(root.GetProperty("questions"));
        var config = engines.Get(checkpoint, calibrated: false).Config;
        var maxLen = config.MaxLen;
        var headMaxLen = config.HeadMaxLen;
        // A case that passes its own token budget was recorded with it (Python: system_one(max_len=...)).
        if (root.TryGetProperty("options", out var options))
        {
            maxLen = CallOptions.Budget(options, "max_len") ?? maxLen;
            headMaxLen = CallOptions.Budget(options, "head_max_len") ?? headMaxLen;
        }

        foreach (var recorded in root.GetProperty("per_question").EnumerateArray())
        {
            var id = recorded.GetProperty("id").GetString()!;
            var question = questions[id];

            // The order the sequence was recorded with (only written when the question has one): the
            // markers and ids below are in slot order, so they are only comparable if it was applied.
            if (recorded.TryGetProperty("option_order", out var recordedOrder))
                Assert.Equal(GoldenData.Ints(recordedOrder), question.OptionOrder);
            else
                Assert.Null(question.OptionOrder);

            // The rendered option strings come first: they are the readable form of the divergence,
            // so a mismatch here explains a mismatch in the ids below.
            Assert.Equal([.. recorded.GetProperty("options").EnumerateArray().Select(e => e.GetString()!)],
                         SequenceBuilder.RenderOptions(question));
            Assert.Equal(recorded.GetProperty("instructions").GetString(),
                         SequenceBuilder.RenderInstructions(question));

            var (ids, markers) = SequenceBuilder.Build(tok, state, question, maxLen, headMaxLen);
            Assert.Equal(GoldenData.Ints(recorded.GetProperty("markers")), markers);
            Assert.Equal(GoldenData.Ints(recorded.GetProperty("input_ids")), ids);
        }
    }

    // State serialization is checkpoint-independent (it is the same JSON serializer for all), but every checkpoint
    // records the whole corpus of state shapes.
    [Theory]
    [MemberData(nameof(PlainCases))]
    public void SerializesStateExactlyAsPythonDoes(LayaCheckpoint checkpoint, GoldenCaseInfo info)
    {
        using var doc = GoldenData.StubFor(checkpoint).Load(info);
        var root = doc.RootElement;
        var state = GoldenData.ToClr(root.GetProperty("state"));
        Assert.Equal(root.GetProperty("serialized_state").GetString(), PythonJson.State(state));
    }

    [Theory]
    [MemberData(nameof(PlainErrorCases))]
    public void RejectsTheSameQuestionsPythonRejects(LayaCheckpoint checkpoint, GoldenCaseInfo info)
    {
        using var doc = GoldenData.StubFor(checkpoint).Load(info);
        var root = doc.RootElement;
        var engine = EngineFor(checkpoint, root);
        var state = GoldenData.ToClr(root.GetProperty("state"));
        var questions = GoldenData.BuildQuestions(root.GetProperty("questions"));
        var options = CallOptions.Predict(root);

        ArgumentException error;
        IReadOnlyList<ParityStubRun> calls;
        lock (engine)
        {
            engine.ClearParityStubLog();
            error = Assert.Throws<ArgumentException>(() => engine.Predict(state, questions, options));
            calls = engine.ParityStubLog;
        }

        AssertRecordedError(root, error);
        AssertCalls(root, calls, $"{checkpoint}/{info.Name}");
    }

    [Theory]
    [MemberData(nameof(LongCases))]
    public void ReplaysLongCase(LayaCheckpoint checkpoint, GoldenCaseInfo info)
    {
        using var doc = GoldenData.StubFor(checkpoint).Load(info);
        var root = doc.RootElement;
        var engine = EngineFor(checkpoint, root);
        var label = $"{checkpoint}/{info.Name}";

        IReadOnlyList<ParityStubRun>? calls = null;
        lock (engine)
        {
            engine.ClearParityStubLog();
            PredictParityTests.AssertLongPrediction(engine, root, info, label, () => calls = engine.ParityStubLog);
        }
        AssertCalls(root, calls!, label);
    }

    [Theory]
    [MemberData(nameof(LongErrorCases))]
    public void ReplaysLongError(LayaCheckpoint checkpoint, GoldenCaseInfo info)
    {
        using var doc = GoldenData.StubFor(checkpoint).Load(info);
        var root = doc.RootElement;
        var engine = EngineFor(checkpoint, root);
        var options = root.GetProperty("options");

        ArgumentException error;
        IReadOnlyList<ParityStubRun> calls;
        lock (engine)
        {
            engine.ClearParityStubLog();
            error = Assert.Throws<ArgumentException>(() => engine.PredictLong(
                GoldenData.ToClr(root.GetProperty("state"))!, GoldenData.BuildQuestions(root.GetProperty("questions")),
                PredictParityTests.LongInt(options, "window"), PredictParityTests.LongInt(options, "stride"),
                options.TryGetProperty("aggregate", out var aggregate) ? aggregate.GetString()! : "auto",
                PredictParityTests.LongInt(options, "batch_size")));
            calls = engine.ParityStubLog;
        }

        AssertRecordedError(root, error);
        AssertCalls(root, calls, $"{checkpoint}/{info.Name}");
    }

    /// <summary>Tolerance for the shortlist's raw (unrounded) cosine scores.</summary>
    private const double ScoreTolerance = 1e-9;

    /// <summary>Tolerance for the 4-dp probabilities and confidence, as in <see cref="PredictParityTests"/>.</summary>
    private const double ProbTolerance = 2e-4;

    // The embedding shortlist end to end, over <see cref="HashingEmbedder"/>, the deterministic demo embedder the
    // golden was recorded with.
    [Theory]
    [MemberData(nameof(ShortlistCases))]
    public void ReplaysShortlistCase(LayaCheckpoint checkpoint, GoldenCaseInfo info)
    {
        using var doc = GoldenData.StubFor(checkpoint).Load(info);
        var root = doc.RootElement;
        var engine = EngineFor(checkpoint, root);
        var state = GoldenData.ToClr(root.GetProperty("state"));
        var questions = GoldenData.BuildQuestions(root.GetProperty("questions"));
        var k = root.GetProperty("shortlist_k").GetInt32();

        LayaResult result;
        IReadOnlyList<ParityStubRun> calls;
        lock (engine)
        {
            engine.ClearParityStubLog();
            result = LayaShortlist.Predict(engine, state, questions, HashingEmbedder.Embed, k);
            calls = engine.ParityStubLog;
        }

        AssertCalls(root, calls, $"{checkpoint}/{info.Name}");

        var expected = root.GetProperty("result");
        Assert.Equal("laya-rl-agent-onnx", expected.GetProperty("model").GetString());
        Assert.Equal("laya-rl-agent", result.Model);

        // Every question the shortlist narrowed or passed through, then every answer.
        foreach (var entry in expected.GetProperty("shortlist").EnumerateObject())
        {
            var wantShortlist = entry.Value;
            var gotShortlist = result.Shortlist![entry.Name];
            Assert.Equal(
                [.. wantShortlist.GetProperty("labels").EnumerateArray().Select(e => e.GetString()!)],
                gotShortlist.Labels);
            Assert.Equal(wantShortlist.GetProperty("n").GetInt32(), gotShortlist.N);
            Assert.Equal(wantShortlist.GetProperty("passthrough").GetBoolean(), gotShortlist.Passthrough);

            // A question the shortlist passed through records no scores.
            if (wantShortlist.GetProperty("scores").ValueKind == JsonValueKind.Array)
            {
                Assert.Equal(wantShortlist.GetProperty("k").GetInt32(), gotShortlist.K);
                var wantScores = wantShortlist.GetProperty("scores").EnumerateArray().Select(e => e.GetDouble()).ToArray();
                Assert.NotNull(gotShortlist.Scores);
                Assert.Equal(wantScores.Length, gotShortlist.Scores!.Count);
                for (var i = 0; i < wantScores.Length; i++)
                    Assert.Equal(wantScores[i], gotShortlist.Scores[i], ScoreTolerance);
            }
        }

        var answers = expected.GetProperty("answers");
        Assert.Equal([.. answers.EnumerateObject().Select(p => p.Name)], result.Ids);
        foreach (var entry in answers.EnumerateObject())
        {
            var want = entry.Value;
            var got = result[entry.Name];
            var where = $"{checkpoint}/{info.Name}/{entry.Name}";
            switch (got.Type)
            {
                case QuestionType.Choice: PredictParityTests.AssertChoice(want, got.AsChoice(), where); break;
                case QuestionType.Score: PredictParityTests.AssertScore(want, got.AsScore(), where); break;
                default:
                    PredictParityTests.AssertClose(want.GetProperty("noul").GetDouble(), got.AsNoul().Probability,
                                                   ProbTolerance, where);
                    break;
            }
        }
    }

    // The recorded text is a prefix of the message: ArgumentException appends the parameter name.
    private static void AssertRecordedError(JsonElement root, ArgumentException error) =>
        Assert.StartsWith(root.GetProperty("error_message").GetString()!, error.Message, StringComparison.Ordinal);

    // The stub runs the engine made, against the ones Python's stub logged: the refusals made none.
    private static void AssertCalls(JsonElement root, IReadOnlyList<ParityStubRun> calls, string label)
    {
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
