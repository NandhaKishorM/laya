using System.Diagnostics;

namespace Laya.Tests;

/// <summary>
/// The engine's hook dispatch (<c>onnx_agent.py</c> <c>predict_batch</c> and <c>predict_long</c>) over the real english checkpoint:
/// event order, <c>skip</c>, the abstention gate before the end hooks, error chaining, raise versus warn, timeouts,
/// <c>hooks_concurrent</c>, default-hook suppression and the windows of <c>PredictLong</c>. Skipped when the checkpoint is absent.
/// It joins <see cref="WarningStateCollection"/> because it sets process-wide default hooks and reads the warn-once channel, so it
/// loads its own engine once per class (shared by its tests) instead of the all-engines fixture.
/// </summary>
[Collection(WarningStateCollection.Name)]
public sealed class EngineHooksTests : IClassFixture<EngineHooksTests.OneEngine>, IDisposable
{
    /// <summary>The english engine, loaded on first use and shared by this class's tests.</summary>
    public sealed class OneEngine : IDisposable
    {
        private LayaEngine? _engine;

        internal LayaEngine Engine => _engine ??= LayaEngine.Create(new LayaOptions
        {
            ModelDirectory = TestArtifacts.For(LayaCheckpoint.English).RequireModel(),
        });

        public void Dispose() => _engine?.Dispose();
    }

    private readonly LayaEngine _engine;

    public EngineHooksTests(OneEngine fixture)
    {
        _engine = fixture.Engine;
        LayaHooks.ClearDefaultHooks();
        foreach (var hook in _engine.Hooks) _engine.RemoveHook(hook);
        _engine.HooksRaise = true;
        _engine.HooksTimeout = null;
        WarnOnce.Reset();
    }

    public void Dispose()
    {
        LayaHooks.ClearDefaultHooks();
        foreach (var hook in _engine.Hooks) _engine.RemoveHook(hook);
        _engine.HooksRaise = true;
        _engine.HooksTimeout = null;
    }

    private static string ModelDirectory => TestArtifacts.For(LayaCheckpoint.English).Directory;

    private static readonly QuestionSet Questions = new() { ["urgent"] = Question.Noul("is it urgent"), ["topic"] = Question.Choice("topic", "billing", "bug") };

    private sealed class Recorder(List<string> log, string name) : BaseHook
    {
        public override void OnPredictStart(PredictContext ctx) => log.Add($"{name}.start");
        public override void OnPredictEnd(PredictContext ctx) => log.Add($"{name}.end");
        public override void OnError(PredictContext ctx) => log.Add($"{name}.error");
    }

    private sealed class Fn(Action<PredictContext>? start = null, Action<PredictContext>? end = null, Action<PredictContext>? error = null) : ILayaHook
    {
        public void OnPredictStart(PredictContext ctx) => start?.Invoke(ctx);
        public void OnPredictEnd(PredictContext ctx) => end?.Invoke(ctx);
        public void OnError(PredictContext ctx) => error?.Invoke(ctx);
    }

    private sealed class Capture : TraceListener
    {
        internal readonly List<string> Messages = [];
        public override void Write(string? message) { }
        public override void WriteLine(string? message) { }
        public override void TraceEvent(TraceEventCache? eventCache, string source, TraceEventType eventType, int id, string? format, params object?[]? args) =>
            Messages.Add(args is null ? format ?? "" : string.Format(format ?? "", args));
    }

    private static List<string> Warnings(Action action)
    {
        var capture = new Capture();
        WarnOnce.Reset();
        Trace.Listeners.Add(capture);
        try { action(); }
        finally { Trace.Listeners.Remove(capture); }
        return [.. capture.Messages.Where(m => m.StartsWith("laya:", StringComparison.Ordinal))];
    }

    private static LayaResult Cached(int tokens = 7) => new("cached", [], new(StringComparer.Ordinal), new Usage(tokens, 0));

    private static readonly IReadOnlyList<object?> Two = ["hello one", "hello two"];

    // ── default hooks (hooks.py:205-248) ─────────────────────────────────────

    [Fact]
    public void DefaultHooksAreACopyAndFollowSetAddAndClear()
    {
        var a = new BaseHook();
        var b = new BaseHook();
        LayaHooks.SetDefaultHooks([a]);
        LayaHooks.AddDefaultHook(b);
        var seen = LayaHooks.DefaultHooks();
        Assert.Equal([a, b], seen);
        LayaHooks.AddDefaultHooks([a]);
        Assert.Equal(2, seen.Count);
        Assert.Equal(3, LayaHooks.DefaultHooks().Count);
        LayaHooks.SetDefaultHooks();
        Assert.Empty(LayaHooks.DefaultHooks());
        LayaHooks.SetDefaultHooks(onPredictStart: _ => { }, onPredictEnd: _ => { });
        Assert.Equal(2, LayaHooks.DefaultHooks().Count);
        LayaHooks.ClearDefaultHooks();
        Assert.Empty(LayaHooks.DefaultHooks());
    }

    [Fact]
    public void TheCallRunsDefaultsThenInstalledThenPerCallHooksThenTheCallbacks()
    {
        var log = new List<string>();
        LayaHooks.SetDefaultHooks([new Recorder(log, "default")]);
        var installed = new Recorder(log, "installed");
        using (_engine.HooksInstalled(installed))
        {
            _engine.PredictBatch(Two, Questions, new LayaBatchOptions
            {
                Hooks = [new Recorder(log, "call")],
                OnPredictStart = _ => log.Add("callback.start"),
                OnPredictEnd = _ => log.Add("callback.end"),
            });
        }
        Assert.Equal(["default.start", "installed.start", "call.start", "callback.start",
                      "default.end", "installed.end", "call.end", "callback.end"], log);
    }

    [Fact]
    public void DefaultsAreReadAtCallTimeAndSuppressedUnderTheNestedCallScope()
    {
        var log = new List<string>();
        _engine.Predict("hello", Questions);          // none yet
        LayaHooks.AddDefaultHook(new Recorder(log, "late"));
        _engine.Predict("hello", Questions);
        Assert.Equal(["late.start", "late.end"], log);
        log.Clear();
        using (LayaHooks.SuppressDefaults())
            _engine.Predict("hello", Questions);
        Assert.Empty(log);
        _engine.Predict("hello", Questions);          // restored on leaving the scope
        Assert.Equal(2, log.Count);
    }

    [Fact]
    public async Task TheDefaultsSuppressionFollowsTheAsyncFlowOnly()
    {
        var log = new List<string>();
        LayaHooks.AddDefaultHook(new Recorder(log, "d"));
        using (LayaHooks.SuppressDefaults())
        {
            await Task.Yield();
            _engine.Predict("hello", Questions);
        }
        Assert.Empty(log);
        await Task.Run(() => _engine.Predict("hello", Questions));
        Assert.Equal(2, log.Count);
    }

    // ── the registry (hooks.py:402-487) ──────────────────────────────────────

    [Fact]
    public void AddRemoveAndTheScopedInstallWorkByIdentity()
    {
        var a = new BaseHook();
        var b = new BaseHook();
        Assert.Same(_engine, _engine.AddHook(a));
        _engine.AddHooks([b, a]);
        Assert.Equal([a, b, a], _engine.Hooks);
        Assert.True(_engine.RemoveHook(a));                  // every copy
        Assert.Equal([b], _engine.Hooks);
        Assert.False(_engine.RemoveHook(a));
        Assert.True(_engine.RemoveHook(b));
        Assert.Empty(_engine.Hooks);
    }

    [Fact]
    public void ABlockRestoresThePreviousListAndKeepsWhatWasAddedInsideIt()
    {
        var kept = new BaseHook();
        var scoped = new BaseHook();
        var inside = new BaseHook();
        _engine.AddHook(kept);
        using (_engine.HooksInstalled(kept, scoped))
        {
            Assert.Equal([kept, kept, scoped], _engine.Hooks);
            _engine.AddHook(inside);
        }
        Assert.Equal([kept, inside], _engine.Hooks);          // one copy of `kept` stays, the block's own copy goes
    }

    [Fact]
    public void OverlappingBlocksEachRemoveOnlyTheirOwnHooks()
    {
        var one = new BaseHook();
        var two = new BaseHook();
        var first = _engine.HooksInstalled(one);
        var second = _engine.HooksInstalled([two]);
        first.Dispose();
        Assert.Equal([two], _engine.Hooks);
        first.Dispose();                                      // idempotent
        second.Dispose();
        Assert.Empty(_engine.Hooks);
    }

    [Fact]
    public void ACallReadsASnapshotSoAHookMayChangeTheListMidCall()
    {
        var log = new List<string>();
        var late = new Recorder(log, "late");
        var adder = new Fn(start: _ => _engine.AddHook(late));
        using (_engine.HooksInstalled(adder))
        {
            _engine.Predict("hello", Questions);
            Assert.Empty(log);                                // not part of this call
            _engine.Predict("hello", Questions);
            Assert.Equal(["late.start", "late.end"], log);
        }
    }

    // ── predict_batch dispatch (onnx_agent.py:389-451) ───────────────────────

    [Fact]
    public void TheStartHookRunsBeforeTheInputChecksSoItCanFixAMissingState()
    {
        var fixer = new Fn(start: ctx => ctx.States = ["hello"]);
        var results = _engine.PredictBatch([null], Questions, new LayaBatchOptions { Hooks = [fixer] });
        Assert.Single(results);
    }

    [Fact]
    public void ANullStateStillFailsAfterTheStartHookAndFiresTheErrorAndEndHooks()
    {
        var log = new List<string>();
        var error = Assert.Throws<ArgumentNullException>(() =>
            _engine.PredictBatch([null], Questions, new LayaBatchOptions { Hooks = [new Recorder(log, "r")] }));
        Assert.Equal("state must not be None; pass a string, dict, or list", error.Message);
        Assert.Equal(["r.start", "r.error", "r.end"], log);
        Assert.Throws<ArgumentNullException>(() => _engine.Predict(null, Questions));
    }

    [Fact]
    public void SkipShortCircuitsInferenceButTheEndHooksStillSeeTheResults()
    {
        IReadOnlyList<LayaResult>? atEnd = null;
        var results = _engine.PredictBatch(Two, Questions, new LayaBatchOptions
        {
            OnPredictStart = ctx => ctx.Skip([Cached(), Cached()]),
            OnPredictEnd = ctx => atEnd = ctx.Results,
        });
        Assert.Equal(2, results.Count);
        Assert.Equal("cached", results[0].Model);
        Assert.Same(results, atEnd);
        Assert.All(results, r => Assert.Equal(0, r.Count));       // the model never ran: an answer would carry the two questions
    }

    [Fact]
    public void AWrongSkipCountFailsInsideTheHookUnderTheCallersPolicy()
    {
        var log = new List<string>();
        void Bad(PredictContext ctx) => ctx.Skip([Cached(), Cached(), Cached()]);
        var error = Assert.Throws<ArgumentException>(() => _engine.PredictBatch(Two, Questions,
            new LayaBatchOptions { Hooks = [new Recorder(log, "r")], OnPredictStart = Bad }));
        Assert.Contains("(2); got 3", error.Message);
        Assert.Equal(["r.start", "r.error", "r.end"], log);

        var warned = Warnings(() => _engine.PredictBatch(Two, Questions, new LayaBatchOptions { OnPredictStart = Bad, HooksRaise = false }));
        Assert.Equal(["laya: hook _StartAdapter.on_predict_start failed: ctx.skip() takes one result for the whole call or one per state in ctx.states (2); got 3"], warned);
    }

    [Fact]
    public void TheContextCarriesUsageElapsedModelAndTheAgentAtTheEnd()
    {
        PredictContext? start = null, end = null;
        _engine.PredictBatch(Two, Questions, new LayaBatchOptions
        {
            OnPredictStart = ctx => start = new PredictContext(ctx.States, ctx.Questions) { Usage = ctx.Usage, ElapsedMs = ctx.ElapsedMs, RunId = ctx.RunId },
            OnPredictEnd = ctx => end = ctx,
        });
        Assert.Null(start!.Usage);
        Assert.Null(start.ElapsedMs);
        Assert.Equal(end!.RunId, start.RunId);
        Assert.Equal(LayaHooks.AggregateUsage(end.Results!), end.Usage);
        Assert.True(end.Usage!.Value.InputTokens > 0);
        Assert.True(end.ElapsedMs >= 0);
        Assert.Same(_engine, end.Agent);
        Assert.NotNull(end.Model);
        Assert.Null(end.Error);
    }

    [Fact]
    public void TheAbstentionGateRunsBeforeTheEndHooks()
    {
        string? seen = null;
        _engine.PredictBatch(Two, Questions, new LayaBatchOptions
        {
            MinConfidence = MinConfidence.Of(0.99),
            OnPredictEnd = ctx => seen = ctx.Results![0]["urgent"].Abstention,
        });
        Assert.NotNull(seen);
    }

    [Fact]
    public void AnEndHookMayReplaceTheResultsAndTheCallerGetsThem()
    {
        var results = _engine.PredictBatch(Two, Questions, new LayaBatchOptions
        {
            OnPredictEnd = ctx => ctx.Results = [Cached(1)],
        });
        Assert.Equal("cached", Assert.Single(results).Model);
    }

    [Fact]
    public void AStartHookMayRewriteTheStatesTheQuestionsAndTheBudget()
    {
        var results = _engine.PredictBatch(Two, Questions, new LayaBatchOptions
        {
            OnPredictStart = ctx =>
            {
                ctx.States = ["hello one two three"];
                ctx.Questions = new QuestionSet { ["only"] = Question.Noul("x") };
                ctx.MaxLen = 200;
            },
        });
        var one = Assert.Single(results);                       // one state, one question: what the hook set is what was scored
        Assert.Equal(["only"], one.Ids);
    }

    [Fact]
    public void AFailureReachesTheCallerAndAnErrorHookFailureRidesAlongInData()
    {
        var log = new List<string>();
        var hookError = new InvalidOperationException("error hook");
        var hooks = new ILayaHook[]
        {
            new Fn(start: _ => throw new ArgumentException("start boom"), error: _ => throw hookError),
            new Recorder(log, "later"),
        };
        var error = Assert.Throws<ArgumentException>(() => _engine.Predict("hello", Questions, new LayaPredictOptions { Hooks = hooks }));
        Assert.Equal("start boom", error.Message);
        Assert.Same(hookError, error.Data[LayaEngine.HookErrorKey]);
        Assert.Equal(["later.end"], log);                       // the failing error hook stops the error dispatch, the end hooks still run
    }

    [Fact]
    public void AnEndHookFailureAfterAFailureIsChainedNotRaised()
    {
        var endError = new InvalidOperationException("end boom");
        var error = Assert.Throws<ArgumentNullException>(() => _engine.PredictBatch([null], Questions,
            new LayaBatchOptions { Hooks = [new Fn(end: _ => throw endError)] }));
        Assert.Same(endError, error.Data[LayaEngine.HookErrorKey]);
    }

    [Fact]
    public void AnEndHookFailureOnASuccessfulCallIsRaised()
    {
        Assert.Throws<InvalidOperationException>(() => _engine.Predict("hello", Questions,
            new LayaPredictOptions { OnPredictEnd = _ => throw new InvalidOperationException("end boom") }));
    }

    [Fact]
    public void HooksRaiseFalseWarnsOncePerSiteWithPythonsTextAndTheCallContinues()
    {
        var hook = new Fn(start: _ => throw new InvalidOperationException("boom"));
        var warned = Warnings(() =>
        {
            for (var i = 0; i < 3; i++)
                Assert.NotNull(_engine.Predict("hello", Questions, new LayaPredictOptions { Hooks = [hook], HooksRaise = false }));
        });
        Assert.Equal(["laya: hook Fn.on_predict_start failed: boom"], warned);
    }

    [Fact]
    public void AHookFailureUnderPredictLongWarnsOnceWhateverTheCallSite()
    {
        // hooks.py:557-562 warns with stacklevel=2: the library line that called dispatch, never the user's call.
        var hook = new Fn(start: _ => throw new InvalidOperationException("boom"));
        var options = new LayaLongOptions { Hooks = [hook], HooksRaise = false };
        var warned = Warnings(() =>
        {
            _engine.PredictLong("hello there", Questions, options);
            _engine.PredictLong("hello there", Questions, options);   // a second, distinct call site
        });
        Assert.Equal(["laya: hook Fn.on_predict_start failed: boom"], warned);
    }

    [Fact]
    public void ThePerCallPolicyOverridesTheEnginesAndNullInheritsIt()
    {
        var hook = new Fn(start: _ => throw new InvalidOperationException("boom"));
        _engine.HooksRaise = false;
        try
        {
            var warned = Warnings(() => _engine.Predict("hello", Questions, new LayaPredictOptions { Hooks = [hook] }));   // inherits: warns
            Assert.Single(warned);
            Assert.Throws<InvalidOperationException>(() =>
                _engine.Predict("hello", Questions, new LayaPredictOptions { Hooks = [hook], HooksRaise = true }));       // overrides: raises
        }
        finally { _engine.HooksRaise = true; }
        Assert.Throws<InvalidOperationException>(() => _engine.Predict("hello", Questions, new LayaPredictOptions { Hooks = [hook] }));
        Assert.Single(Warnings(() => _engine.Predict("hello", Questions, new LayaPredictOptions { Hooks = [hook], HooksRaise = false })));
    }

    // ── timeouts (hooks.py:502-535) ──────────────────────────────────────────

    private sealed class Slow(TimeSpan delay) : ILayaHook
    {
        public void OnPredictStart(PredictContext ctx) => Thread.Sleep(delay);
    }

    [Fact]
    public void AnOverrunningHookThrowsATimeoutWithPythonsTextAndItsThreadIsAbandoned()
    {
        var watch = Stopwatch.StartNew();
        var error = Assert.Throws<TimeoutException>(() => _engine.Predict("hello", Questions,
            new LayaPredictOptions { Hooks = [new Slow(TimeSpan.FromSeconds(5))], HooksTimeout = 0.5 }));
        Assert.Equal("laya: hook Slow.on_predict_start exceeded 0.5s", error.Message);
        Assert.True(watch.Elapsed < TimeSpan.FromSeconds(4), "the call must not wait for the hook");
    }

    [Fact]
    public void TheTimeoutOfTheCallOverridesTheEnginesAndAFastHookPasses()
    {
        _engine.HooksTimeout = 0.5;
        try
        {
            var slow = new Slow(TimeSpan.FromMilliseconds(1500));
            Assert.Throws<TimeoutException>(() => _engine.Predict("hello", Questions, new LayaPredictOptions { Hooks = [slow] }));
            Assert.NotNull(_engine.Predict("hello", Questions, new LayaPredictOptions { Hooks = [slow], HooksTimeout = 30 }));
        }
        finally { _engine.HooksTimeout = null; }
    }

    [Fact]
    public void ATimeoutWarnsUnderHooksRaiseFalse()
    {
        var warned = Warnings(() => _engine.Predict("hello", Questions,
            new LayaPredictOptions { Hooks = [new Slow(TimeSpan.FromSeconds(2))], HooksTimeout = 0.5, HooksRaise = false }));
        Assert.Equal(["laya: hook Slow.on_predict_start failed: laya: hook Slow.on_predict_start exceeded 0.5s"], warned);
    }

    [Fact]
    public void AnInvalidPerCallTimeoutIsRefusedBeforeAnyHookRuns()
    {
        var log = new List<string>();
        var error = Assert.Throws<ArgumentException>(() => _engine.Predict("hello", Questions,
            new LayaPredictOptions { Hooks = [new Recorder(log, "r")], HooksTimeout = -2.5 }));
        Assert.Equal("hooks_timeout must be a positive finite number or None; got -2.5", error.Message);
        Assert.Empty(log);
    }

    private static readonly AsyncLocal<string?> Ambient = new();

    [Fact]
    public void ATimedHookSeesTheCallersAmbientContextOnItsOwnThread()
    {
        Ambient.Value = "request-7";
        string? seen = null;
        int? thread = null;
        _engine.Predict("hello", Questions, new LayaPredictOptions
        {
            HooksTimeout = 30,
            OnPredictStart = _ => { seen = Ambient.Value; thread = Environment.CurrentManagedThreadId; },
        });
        Assert.Equal("request-7", seen);
        Assert.NotEqual(Environment.CurrentManagedThreadId, thread);
    }

    [Fact]
    public void AHookFailureOnTheTimeoutThreadKeepsItsOriginalType()
    {
        var error = Assert.Throws<NotSupportedException>(() => _engine.Predict("hello", Questions,
            new LayaPredictOptions { HooksTimeout = 30, OnPredictStart = _ => throw new NotSupportedException("nope") }));
        Assert.Equal("nope", error.Message);
    }

    // ── hooks_concurrent=false (a re-entrant lock) ───────────────────────────

    private sealed class Overlap : ILayaHook
    {
        private int _inside;
        internal int Max;

        public void OnPredictStart(PredictContext ctx)
        {
            var now = Interlocked.Increment(ref _inside);
            lock (this) Max = Math.Max(Max, now);
            Thread.Sleep(40);
            Interlocked.Decrement(ref _inside);
        }
    }

    [Fact]
    public void WithoutConcurrencyHookCallsAreSerialisedAndWithItTheyOverlap()
    {
        foreach (var (concurrent, expectOverlap) in new[] { (false, false), (true, true) })
        {
            using var engine = LayaEngine.Create(new LayaOptions { ModelDirectory = ModelDirectory, HooksConcurrent = concurrent });
            Assert.Equal(concurrent, engine.HooksConcurrent);
            var hook = new Overlap();
            engine.AddHook(hook);
            Parallel.For(0, 4, new ParallelOptions { MaxDegreeOfParallelism = 4 }, _ => engine.Predict("hello", Questions));
            if (expectOverlap) Assert.True(hook.Max > 1, "concurrent hook calls should overlap");
            else Assert.Equal(1, hook.Max);
        }
    }

    [Fact]
    public void TheSerialisingLockIsReentrantSoAHookMayCallTheEngine()
    {
        using var engine = LayaEngine.Create(new LayaOptions { ModelDirectory = ModelDirectory, HooksConcurrent = false });
        var depth = 0;
        engine.AddHook(new Fn(start: _ =>
        {
            if (Interlocked.Increment(ref depth) == 1) engine.Predict("hello", Questions);
        }));
        Assert.NotNull(engine.Predict("hello", Questions));
        Assert.Equal(2, depth);
    }

    // ── installed on the engine at creation ──────────────────────────────────

    [Fact]
    public void OptionsInstallHooksCallbacksAndPolicyOnTheEngine()
    {
        var log = new List<string>();
        using var engine = LayaEngine.Create(new LayaOptions
        {
            ModelDirectory = ModelDirectory,
            Hooks = [new Recorder(log, "h")], OnPredictStart = _ => log.Add("s"), OnPredictEnd = _ => log.Add("e"),
            HooksRaise = false, HooksTimeout = 12.5,
        });
        Assert.False(engine.HooksRaise);
        Assert.Equal(12.5, engine.HooksTimeout);
        Assert.Equal(3, engine.Hooks.Count);
        engine.Predict("hello", Questions);
        Assert.Equal(["h.start", "s", "h.end", "e"], log);
    }

    // ── AsyncHook ────────────────────────────────────────────────────────────

    private sealed class AsyncAudit(List<string> log) : IAsyncLayaHook
    {
        public async Task OnPredictStartAsync(PredictContext ctx)
        {
            await Task.Delay(20);
            log.Add("start");
        }

        public Task OnPredictEndAsync(PredictContext ctx) => throw new InvalidOperationException("async end boom");
    }

    private sealed class InlineContext : SynchronizationContext
    {
        public override void Post(SendOrPostCallback d, object? state) => d(state);
    }

    [Fact]
    public void AnAsyncHookRunsToCompletionAndItsFailureIsTheHooksFailure()
    {
        var log = new List<string>();
        var hook = new AsyncHook(new AsyncAudit(log));
        var error = Assert.Throws<InvalidOperationException>(() => _engine.Predict("hello", Questions, new LayaPredictOptions { Hooks = [hook] }));
        Assert.Equal("async end boom", error.Message);
        Assert.Equal(["start"], log);
        Assert.Equal("AsyncHook", hook.GetType().Name);
        Assert.StartsWith("AsyncHook(", hook.ToString());
    }

    [Fact]
    public void AnAsyncHookDoesNotDeadlockUnderASynchronisationContext()
    {
        var log = new List<string>();
        var previous = SynchronizationContext.Current;
        SynchronizationContext.SetSynchronizationContext(new InlineContext());
        try
        {
            _engine.Predict("hello", Questions, new LayaPredictOptions
            {
                Hooks = [new AsyncHook(new AsyncAudit(log))], HooksRaise = false, HooksTimeout = 30,
            });
        }
        finally { SynchronizationContext.SetSynchronizationContext(previous); }
        Assert.Equal(["start"], log);
        Assert.Throws<ArgumentNullException>(() => new AsyncHook(null!));
    }

    // ── predict_long: the windows are the states ─────────────────────────────

    private static readonly string LongState = string.Join(' ', Enumerable.Repeat("word", 700));

    [Fact]
    public void ALongCallFiresTheHooksOnceWithEveryWindowAsAState()
    {
        var starts = new List<int>();
        var ends = new List<int>();
        var result = _engine.PredictLong(LongState, Questions, new LayaLongOptions
        {
            Window = 100,
            OnPredictStart = ctx => starts.Add(ctx.States.Count),
            OnPredictEnd = ctx => ends.Add(ctx.Results!.Count),
        });
        Assert.Single(starts);
        Assert.True(starts[0] > 1);
        Assert.Equal(starts, ends);
        Assert.Equal(starts[0], result.Usage.Windows);
        Assert.NotNull(result["urgent"].Window);
    }

    [Fact]
    public void ASingleWindowCallReportsOneWindowAndAHooksAnswerReportsNone()
    {
        var read = _engine.PredictLong("hello there", Questions, new LayaLongOptions());
        Assert.Equal(1, read.Usage.Windows);
        var answered = _engine.PredictLong("hello there", Questions, new LayaLongOptions { OnPredictStart = ctx => ctx.Skip([Cached()]) });
        Assert.Equal(0, answered.Usage.Windows);
        Assert.Equal("cached", answered.Model);
    }

    [Fact]
    public void AStartHookThatAnswersTheDocumentPassesThroughWithAWarning()
    {
        LayaResult? result = null;
        var warned = Warnings(() => result = _engine.PredictLong(LongState, Questions,
            new LayaLongOptions { Window = 100, OnPredictStart = ctx => ctx.Skip([Cached()]) }));
        Assert.Equal("cached", result!.Model);
        Assert.Equal(0, result.Usage.Windows);
        Assert.Equal(["laya: predict_long: a hook answered the state before it was scanned, so no window decided the result and none is reported"], warned);
    }

    [Fact]
    public void AnAnswerPerWindowIsRefusedWithPythonsText()
    {
        var error = Assert.Throws<ArgumentException>(() => _engine.PredictLong(LongState, Questions, new LayaLongOptions
        {
            Window = 100, OnPredictStart = ctx => ctx.Skip([.. ctx.States.Select(_ => Cached())]),
        }));
        Assert.Matches(@"^predict_long: a start hook answered this state with \d+ results; ctx\.skip\(\) takes one result for the document, not one per window$", error.Message);
    }

    [Fact]
    public void ARewrittenWindowListAttributesNoWindowAndAnEmptyOneAggregatesNothing()
    {
        var rewritten = _engine.PredictLong(LongState, Questions,
            new LayaLongOptions { Window = 100, OnPredictStart = ctx => ctx.States = ["hello one", "hello two"] });
        Assert.Equal(2, rewritten.Usage.Windows);
        Assert.Null(rewritten["urgent"].Window);

        LayaResult? none = null;
        var warned = Warnings(() => none = _engine.PredictLong(LongState, Questions,
            new LayaLongOptions { Window = 100, OnPredictStart = ctx => ctx.States = [] }));
        Assert.Equal(0, none!.Count);
        Assert.Equal(0, none.Usage.Windows);
        Assert.Equal(["laya: predict_long: a start hook left no states to score, so the call aggregated nothing and returns no answers"], warned);
    }

    [Fact]
    public void AStartHookThatShrinksTheRoomAfterTheScanWasSizedIsRefused()
    {
        var error = Assert.Throws<ArgumentException>(() => _engine.PredictLong(LongState, Questions,
            new LayaLongOptions { OnPredictStart = ctx => ctx.MaxLen = 120 }));
        var head = _engine.Config.HeadMaxLen;
        Assert.StartsWith($"predict_long: after the start hooks ran, the questions and token budget (max_len=120 head_max_len={head}) leave", error.Message);
        Assert.Contains($"(max_len={_engine.Config.MaxLen} head_max_len={head})", error.Message);
    }

    [Fact]
    public void TheBudgetCheckIsNotSwitchedOffByHooksRaiseFalse()
    {
        Assert.Throws<ArgumentException>(() => _engine.PredictLong(LongState, Questions,
            new LayaLongOptions { HooksRaise = false, OnPredictStart = ctx => ctx.MaxLen = 120 }));
    }

    [Fact]
    public void AStartHookThatEnlargesAQuestionInPlaceIsRefused()
    {
        // The same Question object, a mutable instructions list the hook grows: only a by-value snapshot sees it (agent.py deepcopy).
        var prompt = new List<object?> { "topic" };
        var questions = new QuestionSet { ["topic"] = Question.Choice(prompt, "billing", "bug") };
        var error = Assert.Throws<ArgumentException>(() => _engine.PredictLong(LongState, questions, new LayaLongOptions
        {
            Window = 400,
            OnPredictStart = ctx => { for (var i = 0; i < 60; i++) ((List<object?>)ctx.Questions!["topic"].Instructions).Add("a longer instruction fragment " + i); },
        }));
        Assert.StartsWith("predict_long: after the start hooks ran, the questions and token budget", error.Message);
    }

    [Fact]
    public void ALongCallFailureFiresTheErrorHookOnce()
    {
        var log = new List<string>();
        Assert.Throws<InvalidOperationException>(() => _engine.PredictLong(LongState, Questions, new LayaLongOptions
        {
            Window = 100, Hooks = [new Recorder(log, "r")], OnPredictStart = _ => throw new InvalidOperationException("boom"),
        }));
        Assert.Equal(["r.start", "r.error", "r.end"], log);
    }

    [Fact]
    public void WithNoHooksTheLongAndBatchPathsAreUnchanged()
    {
        var plain = _engine.PredictLong(LongState, Questions, new LayaLongOptions { Window = 100 });
        var hooked = _engine.PredictLong(LongState, Questions, new LayaLongOptions { Window = 100, Hooks = [new BaseHook()] });
        Assert.Equal(plain.Usage, hooked.Usage);
        foreach (var id in plain.Ids)
        {
            Assert.Equal(plain[id].Window, hooked[id].Window);
            Assert.Equal(plain[id].AnswerConfidence, hooked[id].AnswerConfidence);
        }
        Assert.Empty(_engine.PredictBatch([], Questions));
    }
}
