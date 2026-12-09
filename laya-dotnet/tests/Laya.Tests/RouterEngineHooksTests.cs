namespace Laya.Tests;

/// <summary>
/// The router's hand-off to a real engine (router.py:1577): a router call runs the process-wide default hooks itself, so the
/// engine it calls does not run them a second time, scan included. Needs the english checkpoint and is skipped without it.
/// </summary>
[Collection(WarningStateCollection.Name)]
public sealed class RouterEngineHooksTests : IClassFixture<EngineHooksTests.OneEngine>, IDisposable
{
    private readonly LayaEngine _engine;

    public RouterEngineHooksTests(EngineHooksTests.OneEngine fixture)
    {
        _engine = fixture.Engine;
        LayaHooks.ClearDefaultHooks();
        foreach (var hook in _engine.Hooks) _engine.RemoveHook(hook);
        WarnOnce.Reset();
    }

    public void Dispose() => LayaHooks.ClearDefaultHooks();

    private sealed class Counting(List<string> log) : BaseHook
    {
        public override void OnRoute(PredictContext ctx) => log.Add("route");
        public override void OnPredictStart(PredictContext ctx) => log.Add("start");
        public override void OnPredictEnd(PredictContext ctx) => log.Add("end");
    }

    [Fact]
    public void AScanSuppressesTheDefaultsForTheEngineToo()
    {
        var log = new List<string>();
        LayaHooks.SetDefaultHooks([new Counting(log)]);
        using var router = new LayaRouter(new LayaRouterOptions { Default = LayaCheckpoint.English });
        router.Attach("english", _engine);
        var questions = new QuestionSet { ["urgent"] = Question.Noul("is it urgent") };
        var result = router.PredictLong(string.Join(' ', Enumerable.Repeat("word", 700)), questions, null);
        Assert.Equal(["route", "start", "end"], log);
        Assert.True(result.Usage.Windows > 1);
    }
}
