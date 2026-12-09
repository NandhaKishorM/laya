namespace Laya.Tests;

/// <summary>
/// Hooks, model-free: the types and the registry of <c>laya/hooks.py</c> (<c>PredictContext.skip</c>, <c>normalise_hooks</c>,
/// <c>validate_timeout</c>, <c>aggregate_usage</c>, the process-wide defaults). The engine's dispatch needs a checkpoint and is
/// covered by <see cref="EngineHooksTests"/>.
/// </summary>
[Collection(WarningStateCollection.Name)]
public sealed class HooksTests : IDisposable
{
    public HooksTests() => LayaHooks.ClearDefaultHooks();

    public void Dispose() => LayaHooks.ClearDefaultHooks();

    private static readonly QuestionSet Questions = new() { ["urgent"] = Question.Noul("is it urgent"), ["topic"] = Question.Choice("topic", "billing", "bug") };

    private static LayaResult Cached(int tokens = 7) => new("cached", [], new(StringComparer.Ordinal), new Usage(tokens, 0));

    // ── PredictContext.Skip (hooks.py:57-77) ─────────────────────────────────

    [Fact]
    public void SkipTakesOneResultPerStateOrOneForTheWholeCall()
    {
        var ctx = new PredictContext(["a", "b", "c"], Questions);
        ctx.Skip([Cached()]);
        Assert.Single(ctx.Results!);
        ctx.Skip([Cached(), Cached(), Cached()]);
        Assert.Equal(3, ctx.Results!.Count);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(2)]
    [InlineData(4)]
    public void SkipRefusesAnyOtherCountWithPythonsText(int count)
    {
        var ctx = new PredictContext(["a", "b", "c"], Questions);
        var error = Assert.Throws<ArgumentException>(() => ctx.Skip([.. Enumerable.Repeat(Cached(), count)]));
        Assert.Equal($"ctx.skip() takes one result for the whole call or one per state in ctx.states (3); got {count}", error.Message);
        Assert.Null(ctx.Results);
    }

    [Fact]
    public void AContextIsComparedByIdentityAndStartsWithPythonsDefaults()
    {
        var a = new PredictContext(["a"], Questions);
        var b = new PredictContext(["a"], Questions);
        Assert.False(a.Equals(b));
        Assert.Equal(32, a.RunId.Length);
        Assert.NotEqual(a.RunId, b.RunId);
        Assert.Null(a.Results);
        Assert.Null(a.Usage);
        Assert.Null(a.ElapsedMs);
        Assert.Null(a.Error);
        Assert.Null(a.MaxLen);
        Assert.True(a.StartedAt > 0);
    }

    // ── normalise_hooks, timeouts, usage ─────────────────────────────────────

    [Fact]
    public void ANullHookEntryIsRefusedWithPythonsText()
    {
        var error = Assert.Throws<ArgumentNullException>(() => LayaHooks.AddDefaultHooks([null!]));
        Assert.Equal("hooks entries must implement at least one of on_predict_start, on_predict_end, on_route, on_load, "
                     + "on_evict, on_error; got NoneType. Pass a plain callable as on_predict_start=/on_predict_end= instead.", error.Message);
    }

    [Fact]
    public void NormaliseFlattensHooksThenTheStartThenTheEndCallable()
    {
        var hook = new BaseHook();
        var list = LayaHooks.Normalise([hook], _ => { }, _ => { });
        Assert.Equal(3, list.Count);
        Assert.Same(hook, list[0]);
        Assert.Equal("_StartAdapter", list[1].GetType().Name);
        Assert.Equal("_EndAdapter", list[2].GetType().Name);
    }

    [Theory]
    [InlineData(0.0, "0.0")]
    [InlineData(-1.5, "-1.5")]
    [InlineData(double.NaN, "nan")]
    [InlineData(double.PositiveInfinity, "inf")]
    [InlineData(double.NegativeInfinity, "-inf")]
    public void ValidateTimeoutRefusesWhatPythonRefuses(double value, string shown)
    {
        var error = Assert.Throws<ArgumentException>(() => LayaHooks.ValidateTimeout(value));
        Assert.Equal($"hooks_timeout must be a positive finite number or None; got {shown}", error.Message);
    }

    [Fact]
    public void ValidateTimeoutPassesNullAndPositiveNumbersThrough()
    {
        Assert.Null(LayaHooks.ValidateTimeout(null));
        Assert.Equal(0.25, LayaHooks.ValidateTimeout(0.25));
        Assert.Equal(1e-9, LayaHooks.ValidateTimeout(1e-9));
    }

    [Theory]
    [InlineData(0.05, "0.05")]
    [InlineData(1.0, "1")]
    [InlineData(30.0, "30")]
    [InlineData(0.0001, "0.0001")]
    [InlineData(0.00001, "1e-05")]
    [InlineData(100000.0, "100000")]
    [InlineData(1000000.0, "1e+06")]
    [InlineData(1234567.0, "1.23457e+06")]
    [InlineData(2.5, "2.5")]
    [InlineData(0.30000000000000004, "0.3")]
    public void TheTimeoutIsPrintedAsPercentG(double value, string text) => Assert.Equal(text, LayaHooks.FormatG(value));

    [Fact]
    public void AggregateUsageSumsTheTokens()
    {
        var total = LayaHooks.AggregateUsage([new LayaResult("m", [], new(), new Usage(3, 1)), new LayaResult("m", [], new(), new Usage(4, 2))]);
        Assert.Equal(new Usage(7, 3), total);
        Assert.Equal(new Usage(0, 0), LayaHooks.AggregateUsage([]));
    }
    [Fact]
    public void AnEngineRefusesABadTimeoutBeforeItLoadsAnything()
    {
        // Python validates the hook arguments first (onnx_agent.py:137-142), so a missing checkpoint is never reached.
        var missing = Path.Combine(Path.GetTempPath(), "laya-no-such-checkpoint-" + Guid.NewGuid().ToString("N"));
        var error = Assert.Throws<ArgumentException>(() => LayaEngine.Create(new LayaOptions { ModelDirectory = missing, HooksTimeout = 0 }));
        Assert.Equal("hooks_timeout must be a positive finite number or None; got 0.0", error.Message);
    }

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
}
