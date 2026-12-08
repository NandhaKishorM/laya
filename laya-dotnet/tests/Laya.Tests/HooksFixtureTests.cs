using System.Globalization;
using System.Text.Json;
using static Laya.Tests.HooksFixture;

namespace Laya.Tests;

/// <summary>
/// Replays the Python-recorded cases of <c>laya-java/fixtures/hooks.json</c> that concern the engine, with no checkpoint: the hook
/// types and registry, <c>dispatch</c>, <c>ctx.skip</c>, the timeouts, <c>aggregate_usage</c>, the composition order and the
/// <c>predict_batch</c> hook events, over <see cref="LayaEngine.ForHookDispatch"/> (inference replaced by a fake whose result
/// <c>i</c> is <c>110 + i</c>). The cases .NET cannot take (Python-only shapes) are listed below with the reason, and each list is
/// pinned to its recorded count, so a new case must be looked at rather than silently dropped.
/// </summary>
[Collection(WarningStateCollection.Name)]
public sealed class HooksFixtureTests : IDisposable
{
    public HooksFixtureTests() { LayaHooks.ClearDefaultHooks(); WarnOnce.Reset(); }

    public void Dispose() => LayaHooks.ClearDefaultHooks();

    private static LayaEngine Engine(Func<IReadOnlyList<object?>, QuestionSet, int?, int?, IReadOnlyList<LayaResult>> infer,
                                     IEnumerable<ILayaHook>? installed = null, bool raise = true) =>
        LayaEngine.ForHookDispatch(infer, hooks: installed, raise: raise);

    private static LayaEngine Engine(IEnumerable<ILayaHook>? installed = null, bool raise = true) =>
        Engine((states, _, _, _) => FakeResults(states.Count), installed, raise);

    private static TheoryData<string> Cases(string section, string key = "case") =>
        new(Section(section).Select(c => c.GetProperty(key).GetString()!));

    public static TheoryData<string> DispatchCases => Cases("dispatch");
    public static TheoryData<string> SkipCases => Cases("skip");
    public static TheoryData<string> UsageCases => Cases("usage");
    public static TheoryData<string> RegistryCases => Cases("registry");
    public static TheoryData<string> CompositionCases => Cases("composition");
    public static TheoryData<string> PredictBatchCases => Cases("predict_batch");
    public static TheoryData<string> TimeoutInputs => Cases("timeouts", "input");

    private static JsonElement Find(string section, string key, string value) =>
        Section(section).Single(c => c.GetProperty(key).GetString() == value);

    // ── events, normalise, as_sequence ───────────────────────────────────────

    [Fact]
    public void TheSixEventsAreThePythonNamesInOrder() =>
        Assert.Equal(Strings(Root.GetProperty("events")), HookEvents.Names);

    // Python refuses an object with no event, a class, or a non-callable attribute or argument. .NET hooks are typed
    // (ILayaHook, Action<PredictContext>), so none of those can be written; the one refusal it has is a null entry.
    private static readonly string[] PythonOnlyRefusals =
    [
        "a class rather than an instance", "an object implementing no event", "an event attribute that is not callable",
        "a plain object", "a non-callable on_predict_start", "a non-callable on_predict_end",
    ];

    [Fact]
    public void NormaliseRefusalsArePythonOnlyExceptNull()
    {
        Assert.Equal(PythonOnlyRefusals, Section("normalise_refusals").Select(c => c.GetProperty("input").GetString()));
        Assert.Throws<ArgumentNullException>(() => LayaHooks.Normalise([null!]));
        using var engine = Engine();
        Assert.Throws<ArgumentNullException>(() => engine.AddHook(null!));
    }

    [Fact]
    public void AnySequenceOfHooksIsAcceptedAtItsLength()
    {
        var recorder = new Recorder();
        var hook = new StubHook("h", recorder);
        var cases = Section("as_sequence").ToList();
        Assert.Equal(5, cases.Count);
        foreach (var c in cases)
        {
            var n = c.GetProperty("length").GetInt32();
            using var engine = Engine();
            engine.AddHooks(Enumerable.Repeat<ILayaHook>(hook, n));
            Assert.Equal(n, engine.Hooks.Count);
        }
    }

    // ── default hooks ────────────────────────────────────────────────────────

    [Fact]
    public void TheDefaultHooksApiFollowsTheRecordedSequence()
    {
        var api = Root.GetProperty("default_hooks_api");
        var recorder = new Recorder();
        var probe = new StubHook("probe", recorder);
        var added = new StubHook("added", recorder);
        void Check(string key) => Assert.Equal(Strings(api.GetProperty(key)), LayaHooks.DefaultHooks().Cast<StubHook>().Select(h => h.Name));

        LayaHooks.SetDefaultHooks([probe]);
        Check("after_set");
        // The returned list is a read-only snapshot, so the recorded "mutate the copy" step has nothing to mutate: what it
        // pins is that a list taken earlier does not follow the registry.
        var snapshot = LayaHooks.DefaultHooks();
        Check("mutating_the_returned_list_changes_nothing");
        LayaHooks.AddDefaultHook(added);
        Assert.Single(snapshot);
        Check("after_add");
        LayaHooks.ClearDefaultHooks();
        Check("after_clear");
    }

    // ── dispatch (hooks.py dispatch) ─────────────────────────────────────────

    [Theory]
    [MemberData(nameof(DispatchCases))]
    public void DispatchCallsTheChainAsRecorded(string name)
    {
        var c = Find("dispatch", "case", name);
        var ev = (HookEvent)Array.IndexOf(HookEvents.Names, c.GetProperty("event").GetString());
        var recorder = new Recorder();
        var chain = new List<ILayaHook>();
        foreach (var h in c.GetProperty("chain").EnumerateArray())
        {
            var hookName = h.GetProperty("name").GetString()!;
            var events = new HashSet<string>(Strings(h.GetProperty("events")));
            var behaviour = new Dictionary<string, string>();
            if (h.GetProperty("behaviour").ValueKind == JsonValueKind.String) behaviour[c.GetProperty("event").GetString()!] = h.GetProperty("behaviour").GetString()!;
            chain.Add(new StubHook(hookName, recorder, events, behaviour));
        }
        var ctx = new PredictContext(["s0", "s1", "s2"], QuestionsOf("q"));
        var raise = c.GetProperty("raise_errors").GetBoolean();
        Exception? error = null;
        var warned = Warnings(() =>
        {
            try { LayaHooks.Dispatch(chain, ev, ctx, raise); }
            catch (Exception exc) { error = exc; }
        });
        Assert.Equal(Strings(c.GetProperty("calls")), recorder.Calls.Select(x => x.Call));
        if (c.GetProperty("raised").ValueKind == JsonValueKind.Object)
            Assert.Equal(c.GetProperty("raised").GetProperty("message").GetString(), error?.Message);
        else
            Assert.Null(error);
        Assert.Equal(Strings(c.GetProperty("warnings")), warned);
        if (c.GetProperty("results").ValueKind == JsonValueKind.Number)
            Assert.Equal(c.GetProperty("results").GetInt32(), ctx.Results!.Count);
        else
            Assert.Null(ctx.Results);
    }

    // ── ctx.skip ─────────────────────────────────────────────────────────────

    [Theory]
    [MemberData(nameof(SkipCases))]
    public void SkipTakesTheRecordedCounts(string name)
    {
        var c = Find("skip", "case", name);
        var ctx = new PredictContext([.. Enumerable.Repeat<object?>("s", c.GetProperty("states").GetInt32())], QuestionsOf("q"));
        var results = new List<LayaResult>();
        for (var i = 0; i < c.GetProperty("results").GetInt32(); i++) results.Add(Prediction(10 + i));
        if (c.GetProperty("accepted").GetBoolean())
        {
            ctx.Skip(results);
            Assert.Equal(c.GetProperty("assigned").EnumerateArray().Select(e => e.GetInt32()), ctx.Results!.Select(r => r.Usage.InputTokens));
        }
        else
        {
            var error = Assert.Throws<ArgumentException>(() => ctx.Skip(results));
            Assert.Equal(c.GetProperty("error").GetString(), error.Message);
            Assert.Null(ctx.Results);
        }
    }

    // ── aggregate_usage ──────────────────────────────────────────────────────

    // A usage that is None, and token counts that are floats, are Python-only shapes: Usage is a struct of two ints.
    private static readonly string[] PythonOnlyUsage = ["a-null-usage-block", "a-float-is-truncated"];

    [Theory]
    [MemberData(nameof(UsageCases))]
    public void AggregateUsageSumsAsRecorded(string name)
    {
        if (PythonOnlyUsage.Contains(name)) return;       // pinned, see below
        var c = Find("usage", "case", name);
        int Tokens(JsonElement r, string key) => r.TryGetProperty(key, out var v) && v.ValueKind == JsonValueKind.Number ? v.GetInt32() : 0;
        var results = c.GetProperty("results").EnumerateArray()
            .Select(r => new LayaResult("m", [], new(StringComparer.Ordinal), new Usage(Tokens(r, "input_tokens"), Tokens(r, "output_tokens")))).ToList();
        var total = c.GetProperty("total");
        Assert.Equal(new Usage(total.GetProperty("input_tokens").GetInt32(), total.GetProperty("output_tokens").GetInt32()), LayaHooks.AggregateUsage(results));
    }

    [Fact]
    public void ThePythonOnlyUsageCasesArePinned() =>
        Assert.Equal(PythonOnlyUsage, Section("usage").Select(c => c.GetProperty("case").GetString()!).Where(PythonOnlyUsage.Contains));

    // ── validate_timeout ─────────────────────────────────────────────────────

    // Python's int and str inputs: .NET takes a double, so an integer prints with a ".0" ("got 0.0"), and a string is not a number.
    private static readonly string[] PythonOnlyTimeouts = ["'0.5'", "0", "-1"];

    [Theory]
    [MemberData(nameof(TimeoutInputs))]
    public void ValidateTimeoutAnswersAsRecorded(string input)
    {
        var c = Find("timeouts", "input", input);
        if (input == "None")
        {
            Assert.Null(LayaHooks.ValidateTimeout(null));
            return;
        }
        if (input == "'0.5'") return;                        // a string
        var seconds = input switch
        {
            "inf" => double.PositiveInfinity, "-inf" => double.NegativeInfinity, "nan" => double.NaN,
            _ => double.Parse(input, CultureInfo.InvariantCulture),
        };
        if (c.GetProperty("accepted").GetBoolean())
        {
            Assert.Equal(seconds, LayaHooks.ValidateTimeout(seconds));
            Assert.Equal(c.GetProperty("seconds").GetString(), LayaHooks.FormatG(seconds));
            return;
        }
        var error = Assert.Throws<ArgumentException>(() => LayaHooks.ValidateTimeout(seconds));
        var want = c.GetProperty("error").GetString()!;
        if (input is "0" or "-1") want = want.Replace("got " + input, "got " + input + ".0");   // an int in Python
        Assert.Equal(want, error.Message);
    }

    [Fact]
    public void ThePythonOnlyTimeoutInputsArePinned() =>
        Assert.Equal(PythonOnlyTimeouts.Order(), Section("timeouts").Select(c => c.GetProperty("input").GetString()!).Where(PythonOnlyTimeouts.Contains).Order());

    // ── the registry ─────────────────────────────────────────────────────────

    [Theory]
    [MemberData(nameof(RegistryCases))]
    public void TheRegistryFollowsTheRecordedScript(string name)
    {
        var c = Find("registry", "case", name);
        using var engine = Engine();
        var recorder = new Recorder();
        var named = new Dictionary<string, StubHook>();
        StubHook Get(string n) => named.TryGetValue(n, out var h) ? h : named[n] = new StubHook(n, recorder);
        ILayaHook[] Names(string list) =>
            [.. list.Split(['[', ']', ','], StringSplitOptions.RemoveEmptyEntries).Select(Get)];
        string Installed() => string.Join(",", engine.Hooks.Cast<StubHook>().Select(h => h.Name));
        var undo = new Dictionary<string, IDisposable>();
        var script = Strings(c.GetProperty("script"));
        var steps = c.GetProperty("steps").EnumerateArray().ToList();
        for (var i = 0; i < script.Length; i++)
        {
            Assert.Equal(script[i], steps[i].GetProperty("op").GetString());
            var colon = script[i].IndexOf(':');
            var verb = script[i][..colon];
            var rest = script[i][(colon + 1)..];
            switch (verb)
            {
                case "add": engine.AddHooks(Names(rest)); break;
                case "remove":
                    Assert.Equal(steps[i].GetProperty("returned").GetBoolean(), engine.RemoveHook(Get(rest)));
                    break;
                case "enter":
                    var split = rest.IndexOf(':');
                    undo[rest[..split]] = engine.HooksInstalled(Names(rest[(split + 1)..]));
                    break;
                case "exit": undo[rest].Dispose(); break;
                default: throw new InvalidOperationException("unknown op " + script[i]);
            }
            Assert.Equal(string.Join(",", Strings(steps[i].GetProperty("hooks"))), Installed());
        }
        Assert.Equal(string.Join(",", Strings(c.GetProperty("final"))), Installed());
    }

    // ── composition (defaults, installed, per call, callables) ───────────────

    // .NET takes one start callable and one end callable per call (LayaHookCallOptions), where Python takes lists of them.
    private static readonly string[] SeveralCallables = ["several-start-callables-keep-their-order"];

    [Theory]
    [MemberData(nameof(CompositionCases))]
    public void CompositionOrderIsDefaultsInstalledPerCallThenCallables(string name)
    {
        var c = Find("composition", "case", name);
        var start = Strings(c.GetProperty("on_predict_start"));
        var end = Strings(c.GetProperty("on_predict_end"));
        if (start.Length > 1 || end.Length > 1)
        {
            Assert.Contains(name, SeveralCallables);        // pinned
            return;
        }
        var recorder = new Recorder();
        var starts = new HashSet<string> { "on_predict_start" };
        ILayaHook Make(string n) => new StubHook(n, recorder, starts);
        LayaHooks.SetDefaultHooks([.. Strings(c.GetProperty("defaults")).Select(Make)]);
        using var engine = Engine(Strings(c.GetProperty("installed")).Select(Make));
        var notes = new List<string>();
        var options = new LayaBatchOptions
        {
            Hooks = [.. Strings(c.GetProperty("hooks")).Select(Make)],
            OnPredictStart = start.Length == 1 ? _ => notes.Add("start:" + start[0]) : null,
            OnPredictEnd = end.Length == 1 ? _ => notes.Add("end:" + end[0]) : null,
        };
        if (c.GetProperty("skip_defaults").GetBoolean())
        {
            using (LayaHooks.SuppressDefaults())
                engine.PredictBatch(["s"], QuestionsOf("q"), options);
        }
        else
        {
            engine.PredictBatch(["s"], QuestionsOf("q"), options);
        }
        Assert.Equal(Strings(c.GetProperty("order")), recorder.Calls.Select(x => x.Name).Concat(notes));
    }

    [Fact]
    public void TheSeveralCallablesCasesArePinned() =>
        Assert.Equal(SeveralCallables, Section("composition")
            .Where(c => c.GetProperty("on_predict_start").GetArrayLength() > 1 || c.GetProperty("on_predict_end").GetArrayLength() > 1)
            .Select(c => c.GetProperty("case").GetString()!));

    // ── predict_batch (onnx_agent.py:389-451) ────────────────────────────────

    [Theory]
    [MemberData(nameof(PredictBatchCases))]
    public void PredictBatchFiresTheRecordedEvents(string name)
    {
        var c = Find("predict_batch", "case", name);
        var recorder = new Recorder();
        ILayaHook Make(JsonElement h) => new StubHook(h.GetProperty("name").GetString()!, recorder, null, BehaviourOf(h.GetProperty("behaviour")));
        LayaHooks.SetDefaultHooks([.. c.GetProperty("defaults").EnumerateArray().Select(Make)]);

        var inferenceRaises = c.GetProperty("inference_raises").GetBoolean();
        var ran = false;
        string[] inferStates = [], inferQuestions = [];
        int? inferMaxLen = null, inferHeadMaxLen = null;
        using var engine = Engine((states, questions, maxLen, headMaxLen) =>
        {
            ran = true;
            inferStates = [.. states.Select(s => s?.ToString() ?? "")];
            inferQuestions = [.. questions.Ids];
            (inferMaxLen, inferHeadMaxLen) = (maxLen, headMaxLen);
            return inferenceRaises ? throw new InvalidOperationException("the graph refused this batch") : FakeResults(states.Count);
        }, c.GetProperty("installed").EnumerateArray().Select(Make), c.GetProperty("hooks_raise").GetBoolean());

        IReadOnlyList<LayaResult>? result = null;
        Exception? error = null;
        var warned = Warnings(() =>
        {
            try
            {
                result = engine.PredictBatch([.. Strings(c.GetProperty("states"))], QuestionsOf(Strings(c.GetProperty("questions"))),
                    new LayaBatchOptions { Hooks = [.. c.GetProperty("hooks").EnumerateArray().Select(Make)] });
            }
            catch (Exception exc) { error = exc; }
        });

        if (c.GetProperty("inference").ValueKind == JsonValueKind.Object)
        {
            var want = c.GetProperty("inference");
            Assert.True(ran, "inference did not run");
            Assert.Equal(Strings(want.GetProperty("states")), inferStates);
            Assert.Equal(Strings(want.GetProperty("questions")), inferQuestions);
            var overrides = want.GetProperty("overrides");
            Assert.Equal(overrides.TryGetProperty("max_len", out var m) ? m.GetInt32() : null, inferMaxLen);
            Assert.Equal(overrides.TryGetProperty("head_max_len", out var h) ? h.GetInt32() : null, inferHeadMaxLen);
        }
        else
        {
            Assert.False(ran, "inference ran, the fixture says a hook answered the call");
        }

        var wantCalls = c.GetProperty("calls").EnumerateArray().ToList();
        Assert.Equal(wantCalls.Count, recorder.Calls.Count);
        var runIds = new HashSet<string>();
        for (var i = 0; i < wantCalls.Count; i++)
        {
            var w = wantCalls[i];
            var g = recorder.Calls[i];
            runIds.Add(g.RunId);
            Assert.Equal(w.GetProperty("call").GetString(), g.Call);
            Assert.Equal(Strings(w.GetProperty("states")), g.States);
            Assert.Equal(Strings(w.GetProperty("questions")), g.Questions);
            Assert.Equal(w.GetProperty("model").GetString(), g.Model);
            Assert.Equal(w.GetProperty("max_len").ValueKind == JsonValueKind.Null ? null : w.GetProperty("max_len").GetInt32(), g.MaxLen);
            Assert.Equal(w.GetProperty("head_max_len").ValueKind == JsonValueKind.Null ? null : w.GetProperty("head_max_len").GetInt32(), g.HeadMaxLen);
            Assert.Equal(w.GetProperty("results").ValueKind == JsonValueKind.Null ? null : w.GetProperty("results").EnumerateArray().Select(e => e.GetInt32()).ToArray(), g.Results);
            var usage = w.GetProperty("usage");
            Assert.Equal(usage.ValueKind == JsonValueKind.Null ? (Usage?)null
                : new Usage(usage.GetProperty("input_tokens").GetInt32(), usage.GetProperty("output_tokens").GetInt32()), g.Usage);
            Assert.Equal(NullableString(w.GetProperty("error")), g.Error);
            Assert.Equal(w.GetProperty("elapsed_ms_set").GetBoolean(), g.ElapsedSet);
        }
        if (c.GetProperty("one_run_id_per_call").GetBoolean()) Assert.True(runIds.Count <= 1, "hooks saw several run ids");
        if (c.GetProperty("run_id_hex_length").ValueKind == JsonValueKind.Number)
            Assert.All(runIds, id => Assert.Equal(c.GetProperty("run_id_hex_length").GetInt32(), id.Length));

        if (c.GetProperty("raised").ValueKind == JsonValueKind.Object)
        {
            var raised = c.GetProperty("raised");
            Assert.Equal(raised.GetProperty("message").GetString(), error?.Message);
            // A second failure rides along (Python's __context__) as Data["laya.hook_error"].
            if (raised.GetProperty("context").ValueKind != JsonValueKind.Null)
                Assert.IsAssignableFrom<Exception>(error!.Data[LayaEngine.HookErrorKey]);
            else
                Assert.False(error!.Data.Contains(LayaEngine.HookErrorKey));
            Assert.Null(result);
        }
        else
        {
            Assert.Null(error);
            Assert.Equal(c.GetProperty("result").EnumerateArray().Select(e => e.GetInt32()), result!.Select(r => r.Usage.InputTokens));
        }
        Assert.Equal(Strings(c.GetProperty("warnings")), warned);
    }

    // ── null states reach the start hooks (agent.py predict_batch) ───────────

    private static readonly QuestionSet OneQuestion = new() { ["q"] = Question.Noul("is it") };

    private sealed class ErrorSeen(List<Exception?> seen) : BaseHook
    {
        public override void OnError(PredictContext ctx) => seen.Add(ctx.Error);
    }

    [Fact]
    public void NullStatesAStartHookRepairsAreScoredAndOnesNoHookTouchesAreRefused()
    {
        using var engine = Engine();
        var repaired = engine.PredictBatch(null!, OneQuestion,
            new LayaBatchOptions { OnPredictStart = ctx => ctx.States = ["a", "b"] });
        Assert.Equal(2, repaired.Count);

        var skipped = engine.PredictBatch(null!, OneQuestion, new LayaBatchOptions { OnPredictStart = ctx => ctx.Skip(FakeResults(1)) });
        Assert.Single(skipped);

        var errors = new List<Exception?>();
        var refused = Assert.Throws<ArgumentNullException>(() => engine.PredictBatch(null!, OneQuestion,
            new LayaBatchOptions { Hooks = [new ErrorSeen(errors)] }));
        Assert.Equal("states", refused.ParamName);
        Assert.Same(refused, Assert.Single(errors));
    }
}
