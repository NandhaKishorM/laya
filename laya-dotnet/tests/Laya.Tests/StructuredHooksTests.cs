using System.Text.Json.Nodes;

namespace Laya.Tests;

/// <summary>
/// Python's <c>decide</c> and <c>decide_batch</c> hand every keyword they do not read (<c>hooks=</c>, <c>on_predict_start=</c>,
/// ...) to <c>runner.predict</c> / <c>runner.predict_batch</c>, so the per-call hooks of <see cref="LayaPredictOptions"/> and
/// <see cref="LayaBatchOptions"/> fire for a decision exactly as for a prediction. Model-free: an engine with fake inference.
/// </summary>
[Collection(WarningStateCollection.Name)]
public sealed class StructuredHooksTests : IDisposable
{
    private static readonly JsonNode Schema = JsonNode.Parse("""{"properties": {"ok": {"type": "boolean"}}}""")!;

    public StructuredHooksTests() => LayaHooks.ClearDefaultHooks();

    public void Dispose() => LayaHooks.ClearDefaultHooks();

    private sealed class Counter : BaseHook
    {
        public int Starts, Ends;
        public override void OnPredictStart(PredictContext ctx) => Starts += ctx.States.Count;
        public override void OnPredictEnd(PredictContext ctx) => Ends++;
    }

    private static LayaEngine Fake() =>
        LayaEngine.ForHookDispatch((states, _, _, _) =>
            [.. states.Select(_ => new LayaResult("m", [], new Dictionary<string, Answer>(StringComparer.Ordinal), new Usage(1, 0)))]);

    [Fact]
    public void AnEngineDecisionFiresTheCallsHooks()
    {
        using var engine = Fake();
        var hook = new Counter();
        var ended = 0;
        engine.Decide("x", Schema, new LayaPredictOptions { Hooks = [hook], OnPredictEnd = _ => ended++ });
        Assert.Equal((1, 1, 1), (hook.Starts, hook.Ends, ended));
        engine.DecideDetailed("x", Schema, null, new LayaPredictOptions { Hooks = [hook] });
        Assert.Equal((2, 2), (hook.Starts, hook.Ends));
    }

    [Fact]
    public void AnEngineBatchDecisionFiresTheCallsHooksOnce()
    {
        using var engine = Fake();
        var hook = new Counter();
        var started = 0;
        engine.DecideBatch(["a", "b", "c"], Schema, new LayaBatchOptions { Hooks = [hook], OnPredictStart = _ => started++ });
        Assert.Equal((3, 1, 1), (hook.Starts, hook.Ends, started));
        engine.DecideBatchDetailed(["a"], Schema, null, new LayaBatchOptions { Hooks = [hook] });
        Assert.Equal((4, 2), (hook.Starts, hook.Ends));
    }

    [Fact]
    public void ARouterDecisionFiresTheCallsHooks()
    {
        using var engine = Fake();
        using var router = new LayaRouter(new LayaRouterOptions { Default = LayaCheckpoint.English });
        router.Attach("english", engine);
        var hook = new Counter();
        router.Decide("x", Schema, options: new LayaPredictOptions { Hooks = [hook] });
        Assert.Equal((1, 1), (hook.Starts, hook.Ends));
        router.DecideBatch(["a", "b"], Schema, options: new LayaBatchOptions { Hooks = [hook] });
        // A router gives each request of a batch its own context.
        Assert.Equal((3, 3), (hook.Starts, hook.Ends));
    }

    [Fact]
    public void ADecisionRunsTheEnginesInstalledAndTheProcessWideHooks()
    {
        using var engine = Fake();
        var installed = new Counter();
        var global = new Counter();
        engine.AddHook(installed);
        LayaHooks.SetDefaultHooks([global]);
        engine.Decide("x", Schema);
        engine.DecideBatch(["a", "b"], Schema);
        Assert.Equal((3, 2), (installed.Starts, installed.Ends));
        Assert.Equal((3, 2), (global.Starts, global.Ends));
    }
}
