using System.Diagnostics;

namespace Laya.Tests;

/// <summary>
/// Router hooks, model-free: the router parts of <c>tests/test_hooks.py</c>, <c>tests/test_router.py</c> and
/// <c>tests/test_router_batch.py</c> (<c>router.py</c> route, load, unload, predict, predict_long, route_batch and
/// predict_batch) over fake predictors, and over an engine with fake inference (<see cref="LayaEngine.ForHookDispatch"/>) where
/// the engine's own hooks matter. The recorded Python cases are replayed by <see cref="RouterHooksFixtureTests"/>.
/// </summary>
[Collection(WarningStateCollection.Name)]
public sealed class RouterHooksTests : IDisposable
{
    private static readonly QuestionSet Questions = new() { ["dept"] = Question.Choice("Which team?", "billing", "tech") };
    private static readonly QuestionSet Other = new() { ["urgent"] = Question.Noul("is it urgent") };

    public RouterHooksTests()
    {
        LayaHooks.ClearDefaultHooks();
        WarnOnce.Reset();
    }

    public void Dispose() => LayaHooks.ClearDefaultHooks();

    // ── fakes ────────────────────────────────────────────────────────────────

    private static LayaResult Answered(string model, int tokens = 0) =>
        new(model, [], new Dictionary<string, Answer>(StringComparer.Ordinal), new Usage(tokens, 0));

    // The state is the result's model, so each result says which request it answered. Every capability a router looks for.
    private sealed class FakePredictor(string name, Func<Exception?>? fail = null) : ILayaCallPredictor, ILayaBatchPredictor, ILayaLongPredictor
    {
        public List<(object? State, QuestionSet Questions, LayaPredictOptions? Options)> Predicts { get; } = [];
        public List<(IReadOnlyList<object?> States, QuestionSet Questions, LayaBatchOptions? Options)> Batches { get; } = [];
        public List<(object State, QuestionSet Questions)> Scans { get; } = [];

        public LayaResult Predict(object? state, QuestionSet questions) => Predict(state, questions, (LayaPredictOptions?)null);

        public LayaResult Predict(object? state, QuestionSet questions, LayaPredictOptions? options)
        {
            Predicts.Add((state, questions, options));
            if (fail?.Invoke() is { } error) throw error;
            return Answered($"{name}:{state}", 3);
        }

        public IReadOnlyList<LayaResult> PredictBatch(
            IReadOnlyList<object?> states, QuestionSet questions, LayaBatchOptions? options = null)
        {
            Batches.Add(([.. states], questions, options));
            if (fail?.Invoke() is { } error) throw error;
            return [.. states.Select(s => Answered($"{name}:{s}", 5))];
        }

        public LayaResult PredictLong(object state, QuestionSet questions, int? window = null, int? stride = null,
                                      string aggregate = "auto", int? batchSize = null)
        {
            Scans.Add((state, questions));
            if (fail?.Invoke() is { } error) throw error;
            return Answered($"{name}:scan:{state}");
        }
    }

    private sealed class PlainPredictor : ILayaPredictor
    {
        public LayaResult Predict(object? state, QuestionSet questions) => Answered("plain");
    }

    private sealed class Rig : IDisposable
    {
        public Dictionary<LayaCheckpoint, FakePredictor> Predictors { get; } = [];

        /// <summary>What every checkpoint's inference throws, when set.</summary>
        public Exception? Fail { get; set; }

        public LayaRouter Router { get; }

        public Rig(LayaRouterOptions? options = null, Func<LayaCheckpoint, Exception?>? failBuild = null) =>
            Router = new LayaRouter(options, checkpoint =>
            {
                if (failBuild?.Invoke(checkpoint) is { } error) throw error;
                return Predictors[checkpoint] = new FakePredictor(LayaOptions.CheckpointSubfolder(checkpoint), () => Fail);
            });

        public FakePredictor this[LayaCheckpoint checkpoint] => Predictors[checkpoint];

        public void Dispose() => Router.Dispose();
    }

    private static Rig NewRig(params ILayaHook[] hooks) => new(new LayaRouterOptions { Hooks = hooks, Default = LayaCheckpoint.English });

    /// <summary>Logs every event with the context it saw.</summary>
    private sealed class Probe(List<string>? log = null, string name = "") : BaseHook
    {
        public List<string> Events { get; } = log ?? [];
        public List<PredictContext> Contexts { get; } = [];
        public Action<PredictContext>? OnStart, OnEnd, OnErr, OnRte, OnLoadAction;

        private void See(string ev, PredictContext ctx)
        {
            Events.Add(name + ev);
            Contexts.Add(ctx);
        }

        public override void OnPredictStart(PredictContext ctx) { See("start", ctx); OnStart?.Invoke(ctx); }
        public override void OnPredictEnd(PredictContext ctx) { See("end", ctx); OnEnd?.Invoke(ctx); }
        public override void OnError(PredictContext ctx) { See("error", ctx); OnErr?.Invoke(ctx); }
        public override void OnRoute(PredictContext ctx) { See("route", ctx); OnRte?.Invoke(ctx); }
        public override void OnLoad(PredictContext ctx) { See("load", ctx); OnLoadAction?.Invoke(ctx); }
        public override void OnEvict(PredictContext ctx) => See("evict", ctx);
    }

    private static RouteDecision Pinned(LayaCheckpoint model) => new(model, "pinned by hook", null, null);

    // ── on_route (router.py:424, 1292) ───────────────────────────────────────

    [Fact]
    public void OnRouteSeesTheDecisionAndMayReplaceIt()
    {
        var hook = new Probe { OnRte = ctx => ctx.Decision = Pinned(LayaCheckpoint.Multilingual) };
        using var rig = NewRig(hook);
        var decision = rig.Router.Route("hello", Questions, null, null, null, null, (LayaRouteOptions?)null);
        Assert.Equal(LayaCheckpoint.Multilingual, decision.Model);
        Assert.Equal("pinned by hook", decision.Reason);
        var ctx = Assert.Single(hook.Contexts);
        Assert.Equal(["hello"], ctx.States);
        Assert.Same(Questions, ctx.Questions);
        Assert.Same(rig.Router, ctx.Router);
        Assert.Null(ctx.Model);
        Assert.Null(ctx.Agent);
    }

    [Fact]
    public void ThePlainRouteOverloadsRunOnRouteToo()
    {
        var hook = new Probe { OnRte = ctx => ctx.Decision = Pinned(LayaCheckpoint.TypedDecisions) };
        using var rig = NewRig(hook);
        Assert.Equal(LayaCheckpoint.TypedDecisions, rig.Router.Route("hello", Questions).Model);
        Assert.Equal(LayaCheckpoint.TypedDecisions, rig.Router.Route("hello", Questions, null, null, null, null).Model);
        Assert.Equal(2, hook.Events.Count);
    }

    [Fact]
    public void ExplainAndHooksReachOneRouteAndOneRouteBatchTogether()
    {
        // Python's route(..., hooks=..., explain=True) and route_batch(..., explain=True): the hook sees the decision with
        // its diagnostic, and the installed hooks still run for the explain-only overloads.
        var log = new List<string>();
        var explained = new List<bool>();
        var installed = new Probe(log, "installed.") { OnRte = ctx => explained.Add(ctx.Decision?.Detection?.Diagnostic is not null) };
        var call = new LayaRouteOptions { Hooks = [new Probe(log, "call.")] };
        using var rig = NewRig(installed);
        Assert.NotNull(rig.Router.Route("hello", Questions, null, null, null, null, call, true).Detection?.Diagnostic);
        Assert.NotNull(rig.Router.Route("hello", Questions, null, null, null, true).Detection?.Diagnostic);
        LayaBatchRequest[] batch = [new() { State = "hello", Questions = Questions }, new() { State = "good morning", Questions = Questions }];
        Assert.All(rig.Router.RouteBatch(batch, call, true), d => Assert.NotNull(d.Detection?.Diagnostic));
        Assert.All(rig.Router.RouteBatch(batch, true), d => Assert.NotNull(d.Detection?.Diagnostic));
        Assert.Null(rig.Router.Route("hello", Questions, null, null, null, null, call).Detection?.Diagnostic);
        Assert.Equal([true, true, true, true, true, true, false], explained);
        Assert.Equal(
            ["installed.route", "call.route", "installed.route", "installed.route", "call.route", "installed.route",
             "call.route", "installed.route", "installed.route", "installed.route", "call.route"],
            log);
    }

    [Fact]
    public void TheSortReportCountsOnlyTheGroupsThatReachedACheckpoint()
    {
        // router.py predict_batch: a request a start hook answers from a cache joins no question group, so the report counts
        // the three that ran (one group of three, which reorders under BatchSize 2) and not the cached one.
        using var rig = NewRig(new Probe { OnStart = ctx => { if (Equals(ctx.States[0], "cached")) ctx.Skip([Answered("cached")]); } });
        LayaBatchRequest[] batch =
        [
            new() { State = "a", Questions = Questions, Model = "english" },
            new() { State = "b", Questions = Questions, Model = "english" },
            new() { State = "c", Questions = Questions, Model = "english" },
            new() { State = "cached", Questions = Questions, Model = "english" },
        ];
        var sink = new LayaBatchDiagnostics();
        var results = rig.Router.PredictBatch(batch, new LayaBatchOptions { BatchSize = 2, SortByLength = true }, sink);
        Assert.Equal("cached", results[3].Model);
        Assert.Equal(new SortByLengthReport(1, 1, 3, 3), sink.SortByLength);
        Assert.Equal(3, Assert.Single(rig[LayaCheckpoint.English].Batches).States.Count);
    }

    [Fact]
    public void OnRouteSeesTheOriginalDecisionAndQuestionsDefaultToEmpty()
    {
        RouteDecision? seen = null;
        PredictContext? seenCtx = null;
        var hook = new Probe { OnRte = ctx => { seen = ctx.Decision; seenCtx = ctx; } };
        using var rig = NewRig(hook);
        using var plain = new LayaRouter(new LayaRouterOptions { Default = LayaCheckpoint.English });
        var expected = plain.Route("hello");
        Assert.Equal((expected.Model, expected.Reason), (rig.Router.Route("hello").Model, expected.Reason));
        Assert.Equal((expected.Model, expected.Reason), (seen!.Model, seen.Reason));
        Assert.Empty(seenCtx!.Questions);
    }

    private sealed class StartOnly : ILayaHook
    {
        public void OnPredictStart(PredictContext ctx) { }
    }

    private sealed class CountingRoute(Action count) : ILayaHook
    {
        public void OnRoute(PredictContext ctx) => count();
    }

    private sealed class ExplicitRoute(Action count) : ILayaHook
    {
        void ILayaHook.OnRoute(PredictContext ctx) => count();
    }

    private class RouteBase : BaseHook
    {
    }

    private sealed class RouteOverride : RouteBase
    {
        public override void OnRoute(PredictContext ctx) { }
    }

    private sealed class AsyncRoute : IAsyncLayaHook
    {
        public Task OnRouteAsync(PredictContext ctx) => Task.CompletedTask;
    }

    private sealed class AsyncStart : IAsyncLayaHook
    {
        public Task OnPredictStartAsync(PredictContext ctx) => Task.CompletedTask;
    }

    private sealed class BothRoutes : ILayaHook, IAsyncLayaHook
    {
        public Task OnRouteAsync(PredictContext ctx) => Task.CompletedTask;
    }

    [Fact]
    public void TheOnRouteCacheIsKeyedByWhetherTheHookIsWrappedAsWellAsByType()
    {
        var both = new BothRoutes();
        Assert.False(LayaRouter.HasOnRoute([both]));                    // directly: only the inherited ILayaHook.OnRoute default
        Assert.True(LayaRouter.HasOnRoute([new AsyncHook(both)]));      // wrapped: OnRouteAsync is its own
        Assert.False(LayaRouter.HasOnRoute([both]));
    }

    [Fact]
    public void HasOnRouteMeansAHookProvidesItsOwnImplementation()
    {
        Assert.False(LayaRouter.HasOnRoute([]));
        Assert.False(LayaRouter.HasOnRoute([new BaseHook(), new RouteBase(), new StartOnly()]));
        Assert.False(LayaRouter.HasOnRoute(LayaHooks.Normalise(null, _ => { }, _ => { })));
        Assert.True(LayaRouter.HasOnRoute([new RouteOverride()]));
        Assert.True(LayaRouter.HasOnRoute([new CountingRoute(() => { })]));
        Assert.True(LayaRouter.HasOnRoute([new ExplicitRoute(() => { })]));
        Assert.True(LayaRouter.HasOnRoute([new BaseHook(), new RouteOverride()]));
        Assert.True(LayaRouter.HasOnRoute([new AsyncHook(new AsyncRoute())]));
        Assert.False(LayaRouter.HasOnRoute([new AsyncHook(new AsyncStart())]));
    }

    [Fact]
    public void AHookThatOnlyInheritsTheDefaultNeverGetsAContextForARoute()
    {
        var calls = 0;
        using var rig = NewRig(new StartOnly(), new RouteBase());
        rig.Router.Route("hello", Questions);
        using var counting = NewRig(new StartOnly(), new CountingRoute(() => calls++), new ExplicitRoute(() => calls += 10));
        counting.Router.Route("hello", Questions);
        Assert.Equal(11, calls);
    }

    [Fact]
    public void AClearedDecisionIsRefused()
    {
        using var rig = NewRig(new Probe { OnRte = ctx => ctx.Decision = null });
        var error = Assert.Throws<InvalidOperationException>(() => rig.Router.Route("hello", Questions));
        Assert.Equal("an on_route hook cleared ctx.Decision", error.Message);
    }

    [Fact]
    public void PerCallHooksAndPolicyApplyToRoute()
    {
        var perCall = new Probe();
        using var rig = NewRig();
        rig.Router.Route("hello", Questions, null, null, null, null, new LayaRouteOptions { Hooks = [perCall] });
        Assert.Equal(["route"], perCall.Events);
        Assert.Empty(rig.Router.Hooks);

        var failing = new Probe { OnRte = _ => throw new InvalidOperationException("boom") };
        Assert.Throws<InvalidOperationException>(() => rig.Router.Route("hello", Questions, null, null, null, null,
            new LayaRouteOptions { Hooks = [failing] }));
        var warnings = Warnings(() => Assert.Equal(LayaCheckpoint.English, rig.Router.Route(
            "hello", Questions, null, null, null, null, new LayaRouteOptions { Hooks = [failing], HooksRaise = false }).Model));
        Assert.Equal(["laya: hook Probe.on_route failed: boom"], warnings);
    }

    [Fact]
    public void AnInvalidPerCallTimeoutIsRefusedAfterRouting()
    {
        using var rig = NewRig(new Probe());
        var error = Assert.Throws<ArgumentException>(() => rig.Router.Route(
            "hello", Questions, null, null, null, null, new LayaRouteOptions { HooksTimeout = 0 }));
        Assert.Equal("hooks_timeout must be a positive finite number or None; got 0.0", error.Message);
    }

    [Fact]
    public void ARouterTimeoutBoundsEveryHook()
    {
        var slow = new Probe { OnRte = _ => Thread.Sleep(2000) };
        using var rig = new Rig(new LayaRouterOptions { Hooks = [slow], HooksTimeout = 0.5 });
        var error = Assert.Throws<TimeoutException>(() => rig.Router.Route("hello", Questions));
        Assert.Equal("laya: hook Probe.on_route exceeded 0.5s", error.Message);
        Assert.Throws<ArgumentException>(() => new LayaRouter(new LayaRouterOptions { HooksTimeout = -1 }));
    }

    // ── router hook settings ────────────────────────────────────────────────

    [Fact]
    public void RouterHookSettingsFollowTheEngineOnes()
    {
        var log = new List<string>();
        using var router = new LayaRouter(new LayaRouterOptions
        {
            Hooks = [new Probe(log, "h.")], OnPredictStart = _ => log.Add("fn.start"), HooksRaise = false,
            HooksConcurrent = false, HooksTimeout = 2,
        });
        Assert.Equal(2, router.Hooks.Count);
        Assert.False(router.HooksRaise);
        Assert.False(router.HooksConcurrent);
        Assert.Equal(2.0, router.HooksTimeout);
        router.HooksTimeout = null;
        Assert.Null(router.HooksTimeout);
        var added = new BaseHook();
        Assert.Same(router, router.AddHook(added));
        Assert.True(router.RemoveHook(added));
        Assert.False(router.RemoveHook(added));
        using (router.HooksInstalled(added)) Assert.Contains(added, router.Hooks);
        Assert.DoesNotContain(added, router.Hooks);
        Assert.Throws<ArgumentNullException>(() => router.AddHook(null!));
    }

    [Fact]
    public void TheEngineTemplateRefusesTheHookFamily()
    {
        var error = Assert.Throws<ArgumentException>(() => new LayaRouter(new LayaRouterOptions
        {
            EngineOptions = new LayaOptions { Hooks = [new BaseHook()], HooksRaise = false, HooksTimeout = 1 },
        }));
        Assert.Equal("Router sets 'hooks', 'hooks_raise', 'hooks_timeout' itself; set them on LayaRouterOptions "
                     + "instead of LayaRouterOptions.EngineOptions", error.Message);
    }

    // ── lifecycle (router.py:1029, 1159, 1237) ───────────────────────────────

    [Fact]
    public void LoadFiresOnLoadPerBuildAndOnEvictForWhatItPushedOut()
    {
        var hook = new Probe();
        using var rig = new Rig(new LayaRouterOptions { Hooks = [hook], MaxLoaded = 1, Default = LayaCheckpoint.English });
        var english = rig.Router.Load("english");
        rig.Router.Load("english");                       // resident: nothing fires
        rig.Router.Load("multilingual");                  // evicts english
        Assert.Equal(["load", "evict", "load"], hook.Events);
        Assert.Equal(["english", "english", "multilingual"], hook.Contexts.Select(c => c.Model));
        Assert.Same(english, hook.Contexts[0].Agent);
        Assert.Null(hook.Contexts[1].Agent);
        Assert.Empty(hook.Contexts[0].States);
        Assert.Empty(hook.Contexts[0].Questions);
        Assert.Same(rig.Router, hook.Contexts[0].Router);
    }

    [Fact]
    public void AnEvictionComesBeforeTheLoadThatCausedIt()
    {
        var hook = new Probe();
        using var rig = new Rig(new LayaRouterOptions { Hooks = [hook], MaxLoaded = 1 });
        rig.Router.Load("english");
        hook.Events.Clear();
        rig.Router.Load("multilingual");
        Assert.Equal(["evict", "load"], hook.Events);
    }

    [Fact]
    public void AttachFiresNothingAndUnloadFiresOnEvictForWhatItFreed()
    {
        var hook = new Probe();
        using var rig = new Rig(new LayaRouterOptions { Hooks = [hook] });
        rig.Router.Attach("english", new FakePredictor("attached"));
        Assert.Empty(hook.Events);
        rig.Router.Load("multilingual");
        hook.Events.Clear();
        hook.Contexts.Clear();

        rig.Router.Unload("typed-decisions");             // not resident
        Assert.Empty(hook.Events);
        rig.Router.Unload("english");
        Assert.Equal(["evict"], hook.Events);
        Assert.Equal("english", hook.Contexts[0].Model);
        rig.Router.Load("english");
        hook.Events.Clear();
        hook.Contexts.Clear();
        rig.Router.Unload();
        Assert.Equal(["evict", "evict"], hook.Events);
        Assert.Equal(["multilingual", "english"], hook.Contexts.Select(c => c.Model));
    }

    [Fact]
    public void PreloadFiresOnLoadForEachCheckpointItBuilds()
    {
        var hook = new Probe();
        using var rig = new Rig(new LayaRouterOptions { Hooks = [hook], MaxLoaded = 1 });
        rig.Router.Attach("english", new FakePredictor("attached"));
        rig.Router.Preload();
        Assert.Equal(["load", "load"], hook.Events);
        Assert.Equal(["multilingual", "typed-decisions"], hook.Contexts.Select(c => c.Model));
        Assert.Equal(3, rig.Router.Loaded.Count);
    }

    [Fact]
    public void PreloadingAtConstructionAnnouncesTheLoads()
    {
        var hook = new Probe();
        using var router = new LayaRouter(new LayaRouterOptions { Hooks = [hook], Preload = true }, c => new FakePredictor(c.ToString()));
        Assert.Equal(["load", "load", "load"], hook.Events);
    }

    [Fact]
    public void DisposingTheRouterFiresOnEvictForWhatWasResident()
    {
        var hook = new Probe();
        var rig = new Rig(new LayaRouterOptions { Hooks = [hook] });
        rig.Router.Load("english");
        hook.Events.Clear();
        rig.Dispose();
        Assert.Equal(["evict"], hook.Events);
        rig.Dispose();
        Assert.Single(hook.Events);
    }

    [Fact]
    public void LifecycleEventsSeeTheDefaultsAndInstalledHooksButNeverACallsOwn()
    {
        var defaults = new Probe();
        var installed = new Probe();
        var perCall = new Probe();
        LayaHooks.SetDefaultHooks([defaults]);
        using var rig = new Rig(new LayaRouterOptions { Hooks = [installed], Default = LayaCheckpoint.English });
        rig.Router.Predict("hello", Questions, null, null, null, null, new LayaPredictOptions { Hooks = [perCall] });
        Assert.Equal(["route", "load", "start", "end"], defaults.Events);
        Assert.Equal(["route", "load", "start", "end"], installed.Events);
        Assert.Equal(["route", "start", "end"], perCall.Events);
    }

    [Fact]
    public async Task AnOnLoadHookMayCallTheRouterWithoutDeadlocking()
    {
        LayaRouter? router = null;
        var hook = new Probe { OnLoadAction = ctx => { if (ctx.Model == "multilingual") _ = router!.Load("typed-decisions"); } };
        using var rig = new Rig(new LayaRouterOptions { Hooks = [hook], MaxLoaded = 3, HooksConcurrent = false });
        router = rig.Router;
        var task = Task.Run(() => rig.Router.Load("multilingual"), TestContext.Current.CancellationToken);
        await task.WaitAsync(TimeSpan.FromSeconds(20), TestContext.Current.CancellationToken);
        Assert.Equal(new[] { LayaCheckpoint.Multilingual, LayaCheckpoint.TypedDecisions }.OrderBy(c => c), rig.Router.Loaded.OrderBy(c => c));
    }

    [Fact]
    public void AFailingLifecycleHookFailsTheLoadAndTheCallStillEnds()
    {
        var trace = new Probe();
        var failing = new Probe { OnLoadAction = _ => throw new InvalidOperationException("load hook") };
        using var rig = NewRig(trace, failing);
        var error = Assert.Throws<InvalidOperationException>(() => rig.Router.Predict("hello", Questions));
        Assert.Equal("load hook", error.Message);
        Assert.Equal(["route", "load", "error", "end"], trace.Events);
        // The lease was given back, so the checkpoint can be freed.
        rig.Router.Unload();
    }

    // ── predict (router.py:1463) ─────────────────────────────────────────────

    [Fact]
    public void PredictRunsRouteLoadStartEndWithOneContext()
    {
        var hook = new Probe();
        using var rig = NewRig(hook);
        var result = rig.Router.Predict("hello", Questions);
        Assert.Equal(["route", "load", "start", "end"], hook.Events);
        var start = hook.Contexts[2];
        var end = hook.Contexts[3];
        Assert.Same(start, end);
        Assert.Equal(LayaCheckpoint.English, start.Decision!.Model);
        Assert.Equal("english", start.Model);
        Assert.Same(rig[LayaCheckpoint.English], start.Agent);
        Assert.Same(rig.Router, start.Router);
        Assert.Equal(["hello"], start.States);
        Assert.Equal("english:hello", result.Model);
        Assert.Equal(LayaCheckpoint.English, result.Routing!.Model);
        Assert.Same(result, end.Results![0]);
        Assert.Equal(new Usage(3, 0), end.Usage);
        Assert.NotNull(end.ElapsedMs);
        // route, load and predict are separate contexts, as in Python (test_router.py run ids).
        Assert.NotSame(hook.Contexts[0], start);
        Assert.NotEqual(hook.Contexts[0].RunId, start.RunId);
    }

    [Fact]
    public void ElapsedTimeStartsAfterRouteAndLoad()
    {
        var hook = new Probe();
        using var rig = new Rig(new LayaRouterOptions { Hooks = [hook] }, _ => { Thread.Sleep(30); return null; });
        var before = Stopwatch.GetTimestamp() / (double)Stopwatch.Frequency;
        rig.Router.Predict("hello", Questions);
        Assert.True(hook.Contexts[2].StartedAt - before >= 0.029, "started_at was taken before the checkpoint loaded");
    }

    [Fact]
    public void ARouteReplacementIsWhatPredictRoutesTo()
    {
        var hook = new Probe { OnRte = ctx => ctx.Decision = Pinned(LayaCheckpoint.Multilingual) };
        using var rig = NewRig(hook);
        var result = rig.Router.Predict("hello", Questions);
        Assert.Equal("multilingual:hello", result.Model);
        Assert.Equal("pinned by hook", result.Routing!.Reason);
        Assert.Equal("multilingual", hook.Contexts[2].Model);
    }

    [Fact]
    public void AStartHookRewritesTheStateQuestionsAndBudgetThatReachTheCheckpoint()
    {
        using var rig = NewRig(new Probe
        {
            OnStart = ctx => { ctx.States = ["redacted"]; ctx.Questions = Other; ctx.MaxLen = 77; ctx.HeadMaxLen = 11; },
        });
        var result = rig.Router.Predict("secret", Questions, new LayaPredictOptions { MaxLen = 5 });
        var call = Assert.Single(rig[LayaCheckpoint.English].Predicts);
        Assert.Equal("redacted", call.State);
        Assert.Same(Other, call.Questions);
        Assert.Equal(77, call.Options!.MaxLen);
        Assert.Equal(11, call.Options.HeadMaxLen);
        Assert.Equal("english:redacted", result.Model);
    }

    [Fact]
    public void TheCallsBudgetSeedsTheContext()
    {
        var hook = new Probe();
        using var rig = NewRig(hook);
        rig.Router.Predict("secret", Questions, new LayaPredictOptions { MaxLen = 5, HeadMaxLen = 9 });
        Assert.Equal((5, 9), (hook.Contexts[2].MaxLen, hook.Contexts[2].HeadMaxLen));
        Assert.Equal(5, rig[LayaCheckpoint.English].Predicts[0].Options!.MaxLen);
    }

    [Fact]
    public void ASkippedCallReturnsTheCachedResultWithRoutingAndNeverReachesTheCheckpoint()
    {
        var hook = new Probe { OnStart = ctx => ctx.Skip([Answered("cached", 9)]) };
        using var rig = NewRig(hook);
        var result = rig.Router.Predict("hello", Questions);
        Assert.Equal("cached", result.Model);
        Assert.Equal(LayaCheckpoint.English, result.Routing!.Model);
        Assert.Empty(rig[LayaCheckpoint.English].Predicts);
        Assert.Equal(["route", "load", "start", "end"], hook.Events);
        Assert.Equal(new Usage(9, 0), hook.Contexts[^1].Usage);
    }

    [Fact]
    public void ACachedResultKeepsARoutingItAlreadyCarries()
    {
        var keep = Pinned(LayaCheckpoint.TypedDecisions);
        using var rig = NewRig(new Probe { OnStart = ctx => ctx.Skip([Answered("cached").WithRouting(keep)]) });
        Assert.Same(keep, rig.Router.Predict("hello", Questions).Routing);
    }

    [Fact]
    public void AnEndHooksReplacementIsWhatIsReturnedAndAnEmptyOneFailsTheCall()
    {
        using var rig = NewRig(new Probe { OnEnd = ctx => ctx.Results = [Answered("replaced")] });
        Assert.Equal("replaced", rig.Router.Predict("hello", Questions).Model);
        using var empty = NewRig(new Probe { OnEnd = ctx => ctx.Results = [] });
        Assert.Throws<IndexOutOfRangeException>(() => empty.Router.Predict("hello", Questions));
        using var cleared = NewRig(new Probe { OnEnd = ctx => ctx.Results = null });
        Assert.Throws<InvalidOperationException>(() => cleared.Router.Predict("hello", Questions));
    }

    [Fact]
    public void MinConfidenceGatesACachedResultBeforeTheEndHooks()
    {
        var uncertain = new ChoiceAnswer("billing", [new("billing", 0.5), new("tech", 0.5)], 0.5, 0.5, new ActionInfo(1.0));
        var cached = new LayaResult("cached", ["dept"], new Dictionary<string, Answer>(StringComparer.Ordinal) { ["dept"] = uncertain }, new Usage(0, 0));
        var hook = new Probe { OnStart = ctx => ctx.Skip([cached]) };
        using var rig = NewRig(hook);
        var gated = rig.Router.Predict("hello", Questions, new LayaPredictOptions { MinConfidence = MinConfidence.Of(0.9) });
        Assert.True(gated["dept"].LowConfidence);
        Assert.True(hook.Contexts[^1].Results![0]["dept"].LowConfidence);
        Assert.False(uncertain.LowConfidence);
    }

    [Fact]
    public void ARouteFailureEndsWithErrorThenEndAndHasNoStart()
    {
        var failing = new Probe { OnRte = _ => throw new InvalidOperationException("route failed") };
        using var rig = NewRig(failing);
        var error = Assert.Throws<InvalidOperationException>(() => rig.Router.Predict("hello", Questions));
        Assert.Equal(["route", "error", "end"], failing.Events);
        var ctx = failing.Contexts[1];
        Assert.Same(error, ctx.Error);
        Assert.Null(ctx.Decision);
        Assert.Null(ctx.Model);
        Assert.Null(ctx.Agent);
        Assert.Same(ctx, failing.Contexts[2]);
    }

    [Fact]
    public void ALoadFailureKeepsTheDecisionAndTheModelButNoAgent()
    {
        var hook = new Probe();
        using var rig = new Rig(new LayaRouterOptions { Hooks = [hook], Default = LayaCheckpoint.English },
            _ => new InvalidOperationException("load failed"));
        var error = Assert.Throws<InvalidOperationException>(() => rig.Router.Predict("hello", Questions));
        Assert.Equal(["route", "error", "end"], hook.Events);
        var ctx = hook.Contexts[1];
        Assert.Same(error, ctx.Error);
        Assert.Equal(LayaCheckpoint.English, ctx.Decision!.Model);
        Assert.Equal("english", ctx.Model);
        Assert.Null(ctx.Agent);
        Assert.Null(ctx.Results);
    }

    [Fact]
    public void AnInferenceFailureReachesTheCallerWithTheErrorHooksRun()
    {
        var hook = new Probe();
        using var rig = NewRig(hook);
        var failure = new InvalidOperationException("inference failed");
        rig.Fail = failure;
        var error = Assert.Throws<InvalidOperationException>(() => rig.Router.Predict("hello", Questions));
        Assert.Same(failure, error);
        Assert.Equal(["route", "load", "start", "error", "end"], hook.Events);
        Assert.Same(error, hook.Contexts[^1].Error);
        Assert.Null(hook.Contexts[^1].Results);
    }

    [Fact]
    public void AFailingStartHookKeepsTheCheckpointFromRunning()
    {
        var hook = new Probe { OnStart = _ => throw new InvalidOperationException("start failed") };
        using var rig = NewRig(hook);
        Assert.Throws<InvalidOperationException>(() => rig.Router.Predict("hello", Questions));
        Assert.Equal(["route", "load", "start", "error", "end"], hook.Events);
        Assert.Empty(rig[LayaCheckpoint.English].Predicts);
    }

    [Fact]
    public void AnErrorHookFailureRidesOnTheCallsOwnError()
    {
        var hook = new Probe
        {
            OnRte = _ => throw new InvalidOperationException("route failed"),
            OnErr = _ => throw new FormatException("error hook failed"),
        };
        using var rig = NewRig(hook);
        var error = Assert.Throws<InvalidOperationException>(() => rig.Router.Predict("hello", Questions));
        Assert.Equal("route failed", error.Message);
        Assert.IsType<FormatException>(error.Data[LayaEngine.HookErrorKey]);
        Assert.Equal(["route", "error", "end"], hook.Events);
    }

    [Fact]
    public void AnEndHookFailureOnASuccessfulCallFailsTheCallButOnAFailedOneRidesAlong()
    {
        using var rig = NewRig(new Probe { OnEnd = _ => throw new FormatException("end failed") });
        Assert.Throws<FormatException>(() => rig.Router.Predict("hello", Questions));

        using var rig2 = NewRig(new Probe
        {
            OnEnd = _ => throw new FormatException("end failed"), OnStart = _ => throw new InvalidOperationException("start failed"),
        });
        var error = Assert.Throws<InvalidOperationException>(() => rig2.Router.Predict("hello", Questions));
        Assert.Equal("end failed", ((Exception)error.Data[LayaEngine.HookErrorKey]!).Message);
    }

    [Fact]
    public void HooksRaiseFalseWarnsAndTheCallCompletes()
    {
        var failing = new Probe { OnStart = _ => throw new InvalidOperationException("start failed") };
        using var rig = new Rig(new LayaRouterOptions { Hooks = [failing], HooksRaise = false });
        var warnings = Warnings(() => Assert.Equal("multilingual:hello", rig.Router.Predict("hello", Questions).Model));
        Assert.Equal(["laya: hook Probe.on_predict_start failed: start failed"], warnings);
        // A call's own policy beats the router's.
        Assert.Throws<InvalidOperationException>(() => rig.Router.Predict(
            "hello", Questions, null, null, null, null, new LayaPredictOptions { HooksRaise = true }));
    }

    [Fact]
    public void PerCallHooksWrapTheWholeCallIncludingOnRoute()
    {
        var perCall = new Probe();
        using var rig = NewRig();
        rig.Router.Predict("hello", Questions, null, null, null, null, new LayaPredictOptions
        {
            Hooks = [perCall], OnPredictEnd = _ => perCall.Events.Add("fn.end"),
        });
        Assert.Equal(["route", "start", "end", "fn.end"], perCall.Events);
    }

    [Fact]
    public void ARouterLevelCallbackPairWrapsRouteAndInference()
    {
        var log = new List<string>();
        using var rig = new Rig(new LayaRouterOptions
        {
            OnPredictStart = ctx => log.Add("start:" + ctx.Decision!.Model),
            OnPredictEnd = ctx => log.Add("end:" + ctx.Results!.Count),
        });
        rig.Router.Predict("hello", Questions);
        Assert.Equal(["start:Multilingual", "end:1"], log);
    }

    [Fact]
    public void AnInvalidCallTimeoutIsRefusedBeforeAnythingRuns()
    {
        var hook = new Probe();
        using var rig = NewRig(hook);
        Assert.Throws<ArgumentException>(() => rig.Router.Predict(
            "hello", Questions, null, null, null, null, new LayaPredictOptions { HooksTimeout = double.NaN }));
        Assert.Empty(hook.Events);
        Assert.Empty(rig.Router.Loaded);
    }

    [Fact]
    public void AnInvalidMinConfidenceAndANullStateAreRefusedBeforeAnyHook()
    {
        var hook = new Probe();
        using var rig = NewRig(hook);
        Assert.Throws<ArgumentException>(() => rig.Router.Predict("hello", Questions, new LayaPredictOptions { MinConfidence = MinConfidence.Of(2.0) }));
        Assert.Throws<ArgumentNullException>(() => rig.Router.Predict(null, Questions));
        Assert.Empty(hook.Events);
    }

    // ── nested engine calls: default-hook suppression (router.py:1577) ───────

    private static LayaEngine FakeEngine() =>
        LayaEngine.ForHookDispatch((states, _, _, _) => [.. states.Select(s => Answered("fake:" + s, 4))]);

    [Fact]
    public void ADefaultHookFiresOnceForARouterCallAndTheEnginesOwnHooksStillRun()
    {
        using var engine = FakeEngine();
        var defaults = new Probe(name: "default.");
        var router = new Probe(name: "router.");
        var engineHook = new Probe(name: "engine.");
        engine.AddHook(engineHook);
        LayaHooks.SetDefaultHooks([defaults]);
        using var rig = new Rig(new LayaRouterOptions { Hooks = [router], Default = LayaCheckpoint.English });
        rig.Router.Attach("english", engine);
        rig.Router.Predict("hello", Questions);
        Assert.Equal(["default.route", "default.start", "default.end"], defaults.Events);
        Assert.Equal(["router.route", "router.start", "router.end"], router.Events);
        Assert.Equal(["engine.start", "engine.end"], engineHook.Events);
        // Once the router call is over the engine takes the defaults again.
        defaults.Events.Clear();
        engine.Predict("hello", Questions);
        Assert.Equal(["default.start", "default.end"], defaults.Events);
    }

    [Fact]
    public void ABatchSuppressesTheDefaultsForTheEngineToo()
    {
        using var engine = FakeEngine();
        var defaults = new Probe(name: "default.");
        LayaHooks.SetDefaultHooks([defaults]);
        using var rig = new Rig(new LayaRouterOptions { Default = LayaCheckpoint.English });
        rig.Router.Attach("english", engine);
        rig.Router.PredictBatch([Request("hello", Questions), Request("hello", Questions)]);
        Assert.Equal(["default.route", "default.route", "default.start", "default.start", "default.end", "default.end"], defaults.Events);
    }

    // ── predict_long (router.py:1660) ────────────────────────────────────────

    [Fact]
    public void PredictLongWrapsTheScanInTheCallsHooksAndASkipWins()
    {
        var hook = new Probe();
        using var rig = NewRig(hook);
        var scanned = rig.Router.PredictLong("hello", Questions, null);
        Assert.Equal(["route", "load", "start", "end"], hook.Events);
        Assert.Equal("english:scan:hello", scanned.Model);
        Assert.Equal(LayaCheckpoint.English, scanned.Routing!.Model);

        hook.OnStart = ctx => ctx.Skip([Answered("answered")]);
        var skipped = rig.Router.PredictLong("hello", Questions, null);
        Assert.Equal("answered", skipped.Model);
        Assert.Single(rig[LayaCheckpoint.English].Scans);
    }

    [Fact]
    public void AStartHookRewriteReachesTheScan()
    {
        using var rig = NewRig(new Probe { OnStart = ctx => { ctx.States = ["rewritten"]; ctx.Questions = Other; } });
        rig.Router.PredictLong("original", Questions, null);
        var scan = Assert.Single(rig[LayaCheckpoint.English].Scans);
        Assert.Equal("rewritten", scan.State);
        Assert.Same(Other, scan.Questions);
    }

    [Fact]
    public void ATypedPredictLongTakesTheCallHooks()
    {
        var perCall = new Probe();
        using var rig = NewRig();
        rig.Router.PredictLong("hello", Questions, null, null, null, null, new LayaLongOptions { Hooks = [perCall], Window = 8 });
        Assert.Equal(["route", "start", "end"], perCall.Events);
        Assert.Throws<ArgumentException>(() => rig.Router.PredictLong("hello", Questions, new LayaLongOptions { Lang = "de" }));
    }

    [Fact]
    public void AScanOfAnAgentWithoutPredictLongFailsInsideTheHookedCall()
    {
        var hook = new Probe();
        using var rig = NewRig(hook);
        rig.Router.Attach("english", new PlainPredictor());
        var error = Assert.Throws<NotSupportedException>(() => rig.Router.PredictLong("hello", Questions, null));
        Assert.StartsWith("PlainPredictor has no PredictLong", error.Message, StringComparison.Ordinal);
        Assert.Equal(["route", "start", "error", "end"], hook.Events);
    }

    // ── route_batch (router.py:1759) ─────────────────────────────────────────

    private static LayaBatchRequest Request(object state, QuestionSet? questions = null, string? model = null, int? maxLen = null) =>
        new() { State = state, Questions = questions ?? Questions, Model = model, MaxLen = maxLen };

    [Fact]
    public void RouteBatchRunsOnRoutePerRequestAndHonoursAReplacement()
    {
        var hook = new Probe { OnRte = ctx => { if ((string)ctx.States[0]! == "two") ctx.Decision = Pinned(LayaCheckpoint.TypedDecisions); } };
        using var rig = NewRig(hook);
        var decisions = rig.Router.RouteBatch([Request("one"), Request("two"), Request("three", model: "ml")]);
        Assert.Equal(["route", "route", "route"], hook.Events);
        Assert.Equal([LayaCheckpoint.English, LayaCheckpoint.TypedDecisions, LayaCheckpoint.Multilingual], decisions.Select(d => d.Model));
        Assert.Equal(["one", "two", "three"], hook.Contexts.Select(c => c.States[0]));
        Assert.All(hook.Contexts, c => Assert.Same(Questions, c.Questions));
        Assert.Empty(rig.Router.Loaded);
    }

    [Fact]
    public void RouteBatchTakesPerCallHooksAndSkipsEverythingWhenNoneRoutes()
    {
        var perCall = new Probe();
        using var rig = NewRig(new StartOnly());
        rig.Router.RouteBatch([Request("one"), Request("two")], new LayaRouteOptions { Hooks = [perCall] });
        Assert.Equal(["route", "route"], perCall.Events);
        // An empty batch returns before anything is validated, as Python's does.
        Assert.Empty(rig.Router.RouteBatch([], new LayaRouteOptions { HooksTimeout = 0 }));
        var timeout = Assert.Throws<ArgumentException>(() => rig.Router.RouteBatch([Request("one")], new LayaRouteOptions { HooksTimeout = 0 }));
        Assert.StartsWith("hooks_timeout must be", timeout.Message, StringComparison.Ordinal);
    }

    // ── predict_batch (router.py:1866) ───────────────────────────────────────

    [Fact]
    public void PredictBatchGivesEveryRequestItsOwnContextAndEndsInReverse()
    {
        var hook = new Probe();
        using var rig = NewRig(hook);
        var results = rig.Router.PredictBatch([Request("one"), Request("two", model: "ml"), Request("three")]);
        Assert.Equal(["route", "route", "route", "load", "start", "start", "end", "end", "load", "start", "end"], hook.Events);
        var starts = hook.Contexts.Where((_, i) => hook.Events[i] == "start").ToList();
        var ends = hook.Contexts.Where((_, i) => hook.Events[i] == "end").ToList();
        Assert.Equal(3, starts.Select(c => c.RunId).Distinct().Count());
        Assert.Equal(["one", "three", "two"], starts.Select(c => (string)c.States[0]!));
        Assert.Equal(["three", "one", "two"], ends.Select(c => (string)c.States[0]!));
        Assert.All(starts, c => Assert.Same(rig.Router, c.Router));
        Assert.Equal(["english:one", "multilingual:two", "english:three"], results.Select(r => r.Model));
        Assert.Equal([LayaCheckpoint.English, LayaCheckpoint.Multilingual, LayaCheckpoint.English], results.Select(r => r.Routing!.Model));
        Assert.Equal(new Usage(5, 0), ends[0].Usage);
        Assert.All(ends, c => Assert.NotNull(c.ElapsedMs));
        Assert.Equal("multilingual", starts[2].Model);
        Assert.Equal(LayaCheckpoint.Multilingual, starts[2].Decision!.Model);
        Assert.Same(rig[LayaCheckpoint.Multilingual], starts[2].Agent);
        Assert.Same(results[0], ends[1].Results![0]);
    }

    [Fact]
    public void PredictBatchStartHooksRewriteWhatReachesTheCheckpointAndSkipKeepsAStateOut()
    {
        var hook = new Probe
        {
            OnStart = ctx =>
            {
                var state = (string)ctx.States[0]!;
                if (state == "x") ctx.Skip([Answered("cached", 2)]);
                else if (state == "secret") ctx.States = ["redacted"];
                else if (state == "wide") ctx.MaxLen = 31;
                else if (state == "q") ctx.Questions = Other;
            },
        };
        using var rig = NewRig(hook);
        var results = rig.Router.PredictBatch([Request("secret"), Request("x"), Request("wide"), Request("q"), Request("plain")]);
        var calls = rig[LayaCheckpoint.English].Batches;
        // Grouped on what the start hooks left: the default group, then the wide one, then the rewritten questions.
        Assert.Equal([["redacted", "plain"], ["wide"], ["q"]], calls.Select(c => c.States.Select(s => (string)s!).ToArray()));
        Assert.Equal([null, 31, null], calls.Select(c => c.Options?.MaxLen));
        Assert.Same(Other, calls[2].Questions);
        Assert.Equal(["english:redacted", "cached", "english:wide", "english:q", "english:plain"], results.Select(r => r.Model));
        Assert.Equal(LayaCheckpoint.English, results[1].Routing!.Model);
    }

    [Fact]
    public void ARequestsOwnBudgetSeedsItsContextAndSplitsTheGroup()
    {
        var hook = new Probe();
        using var rig = NewRig(hook);
        rig.Router.PredictBatch([Request("a"), Request("b", maxLen: 40), Request("c")]);
        var calls = rig[LayaCheckpoint.English].Batches;
        Assert.Equal([["a", "c"], ["b"]], calls.Select(c => c.States.Select(s => (string)s!).ToArray()));
        Assert.Equal(40, hook.Contexts.Where((_, i) => hook.Events[i] == "start").First(c => (string)c.States[0]! == "b").MaxLen);
    }

    [Fact]
    public void PredictBatchHandsTheCheckpointNeitherHooksNorHookPolicy()
    {
        var perCall = new Probe();
        using var rig = NewRig();
        rig.Router.PredictBatch([Request("a")], new LayaBatchOptions
        {
            BatchSize = 3, SortByLength = true, Hooks = [perCall], HooksRaise = false, HooksTimeout = 5,
            OnPredictStart = _ => { },
        });
        var call = Assert.Single(rig[LayaCheckpoint.English].Batches);
        Assert.Equal(3, call.Options!.BatchSize);
        Assert.True(call.Options.SortByLength);
        Assert.Null(call.Options.Hooks);
        Assert.Null(call.Options.OnPredictStart);
        Assert.Null(call.Options.HooksRaise);
        Assert.Null(call.Options.HooksTimeout);
        Assert.Equal(["route", "start", "end"], perCall.Events);
    }

    [Fact]
    public void AGroupFailureEndsEveryStartedRequestWithTheErrorCachedOnesIncluded()
    {
        var hook = new Probe { OnStart = ctx => { if ((string)ctx.States[0]! == "hit") ctx.Skip([Answered("cached")]); } };
        using var rig = NewRig(hook);
        var failure = new InvalidOperationException("batch failed");
        rig.Fail = failure;
        var error = Assert.Throws<InvalidOperationException>(
            () => rig.Router.PredictBatch([Request("a"), Request("hit"), Request("b")]));
        Assert.Same(failure, error);
        Assert.Equal(["start", "start", "start", "error", "end", "error", "end", "error", "end"],
            hook.Events.SkipWhile(e => e != "start"));
        var failed = hook.Contexts.Where((_, i) => hook.Events[i] == "error").ToList();
        Assert.Equal(["b", "hit", "a"], failed.Select(c => (string)c.States[0]!));
        Assert.All(failed, c => Assert.Same(failure, c.Error));
        Assert.All(failed, c => Assert.NotNull(c.ElapsedMs));
    }

    private sealed class FailingSecondBatch(FakePredictor inner) : ILayaBatchPredictor
    {
        public int Calls;

        public LayaResult Predict(object? state, QuestionSet questions) => inner.Predict(state, questions);

        public IReadOnlyList<LayaResult> PredictBatch(IReadOnlyList<object?> states, QuestionSet questions, LayaBatchOptions? options = null)
        {
            if (++Calls == 2) throw new InvalidOperationException("second group failed");
            return inner.PredictBatch(states, questions, options);
        }
    }

    [Fact]
    public void ALaterQuestionGroupsFailureEndsTheEarlierGroupToo()
    {
        var hook = new Probe();
        using var rig = NewRig(hook);
        var failing = new FailingSecondBatch(new FakePredictor("english"));
        rig.Router.Attach("english", failing);
        Assert.Throws<InvalidOperationException>(() => rig.Router.PredictBatch([Request("a"), Request("b", Other)]));
        Assert.Equal(2, failing.Calls);
        Assert.Equal(2, hook.Events.Count(e => e == "error"));
        Assert.Equal(2, hook.Events.Count(e => e == "end"));
    }

    [Fact]
    public void ALoadFailureInABatchRunsNoStartAndNoEnd()
    {
        var hook = new Probe();
        using var rig = new Rig(new LayaRouterOptions { Hooks = [hook], Default = LayaCheckpoint.English },
            c => c == LayaCheckpoint.Multilingual ? new InvalidOperationException("load failed") : null);
        Assert.Throws<InvalidOperationException>(() => rig.Router.PredictBatch([Request("a"), Request("b", model: "ml")]));
        // english answered and ended; multilingual never loaded, so nothing started there.
        Assert.Equal(["route", "route", "load", "start", "end"], hook.Events);
    }

    [Fact]
    public void AnEndHookFailureOnASuccessfulBatchRaisesTheFirstOneAfterEveryRequestEnded()
    {
        var ended = new List<string>();
        var hook = new Probe
        {
            OnEnd = ctx =>
            {
                var state = (string)ctx.States[0]!;
                ended.Add(state);
                if (state != "a") throw new InvalidOperationException("end failed for " + state);
            },
        };
        using var rig = NewRig(hook);
        var error = Assert.Throws<InvalidOperationException>(() => rig.Router.PredictBatch([Request("a"), Request("b"), Request("c")]));
        Assert.Equal(["c", "b", "a"], ended);
        Assert.Equal("end failed for c", error.Message);
    }

    [Fact]
    public void AnEndHookFailureOnAFailedRequestRidesOnTheBatchError()
    {
        var hook = new Probe { OnEnd = _ => throw new FormatException("end failed") };
        using var rig = NewRig(hook);
        rig.Fail = new InvalidOperationException("batch failed");
        var error = Assert.Throws<InvalidOperationException>(() => rig.Router.PredictBatch([Request("a"), Request("b")]));
        Assert.Equal("batch failed", error.Message);
        Assert.IsType<FormatException>(error.Data[LayaEngine.HookErrorKey]);
        Assert.Equal(2, hook.Events.Count(e => e == "end"));
    }

    [Fact]
    public void ACheckpointWithoutBatchSupportFailsAfterTheStartHooksRan()
    {
        var hook = new Probe();
        using var rig = NewRig(hook);
        rig.Router.Attach("english", new PlainPredictor());
        var error = Assert.Throws<NotSupportedException>(() => rig.Router.PredictBatch([Request("a")]));
        Assert.StartsWith("PlainPredictor has no PredictBatch", error.Message, StringComparison.Ordinal);
        Assert.Equal(["route", "start", "error", "end"], hook.Events);
    }

    [Fact]
    public void ADefaultHookReachesPredictBatchAndAnInvalidThresholdIsRefusedFirst()
    {
        var defaults = new Probe();
        LayaHooks.SetDefaultHooks([defaults]);
        using var rig = new Rig(new LayaRouterOptions { Default = LayaCheckpoint.English });
        rig.Router.PredictBatch([Request("a")], new LayaBatchOptions { MinConfidence = MinConfidence.Of(0.5) });
        Assert.Equal(["route", "load", "start", "end"], defaults.Events);
        defaults.Events.Clear();
        Assert.Throws<ArgumentException>(() => rig.Router.PredictBatch([Request("a")], new LayaBatchOptions { MinConfidence = MinConfidence.Of(3.0) }));
        Assert.Empty(defaults.Events);
    }

    [Fact]
    public void AnEmptyBatchRunsNoHooksAndLoadsNothing()
    {
        var hook = new Probe();
        using var rig = NewRig(hook);
        Assert.Empty(rig.Router.PredictBatch([]));
        Assert.Empty(hook.Events);
        Assert.Empty(rig.Router.Loaded);
    }

    // ── helpers ──────────────────────────────────────────────────────────────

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
}
