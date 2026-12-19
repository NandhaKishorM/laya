using System.Collections;
using System.Text.Json;

namespace Laya.Tests;

/// <summary>
/// <see cref="LayaRouter.Route(object?, QuestionSet?, string?, string?, string?, bool)"/> and
/// <see cref="LayaRouter.RouteBatch(IReadOnlyList{LayaBatchRequest}, bool)"/> with <c>explain</c>: every entry of
/// <c>golden/routing/route_explain_probe.json</c> and <c>route_batch_explain_probe.json</c>, recorded from Python's
/// <c>Router.route(..., explain=True)</c> / <c>route_batch(..., explain=True)</c>. Model-free: routing builds no checkpoint.
/// </summary>
public sealed class RouteExplainTests
{
    private static readonly Lazy<JsonDocument> RouteProbe = new(() => RoutingGoldenData.Load("route_explain_probe.json"));
    private static readonly Lazy<JsonDocument> BatchProbe = new(() => RoutingGoldenData.Load("route_batch_explain_probe.json"));

    private static LayaRouter NewRouter(JsonElement routerKwargs)
    {
        var installed = ExplainGolden.NullableString(routerKwargs, "lang_guess");
        var options = new LayaRouterOptions { LangGuess = installed is null ? null : LangGuess.FromCode(installed) };
        if (routerKwargs.TryGetProperty("auto_task_detection", out var atd)) options.AutoTaskDetection = atd.GetBoolean();
        if (routerKwargs.TryGetProperty("default", out var def)) options.Default = LayaRouter.NormaliseName(def.GetString()!);
        // A router that must not build anything: routing alone never loads a checkpoint.
        return new LayaRouter(options, ck => throw new InvalidOperationException($"routing built the {ck} checkpoint"));
    }

    private static string Name(LayaCheckpoint c) => LayaOptions.CheckpointSubfolder(c);

    private static void AssertDecision(JsonElement want, RouteDecision got, bool explained)
    {
        Assert.Equal(want.GetProperty("model").GetString(), Name(got.Model));
        Assert.Equal(want.GetProperty("reason").GetString(), got.Reason);
        Assert.Equal(ExplainGolden.NullableString(want, "workflow"), got.Workflow);

        var wantDetection = want.GetProperty("detection");
        if (wantDetection.ValueKind == JsonValueKind.Null)
        {
            Assert.Null(got.Detection);
            return;
        }
        Assert.NotNull(got.Detection);
        ExplainGolden.AssertAnalysis(wantDetection, got.Detection!);
        if (explained) ExplainGolden.AssertDiagnostic(wantDetection.GetProperty("diagnostic"), got.Detection!.Diagnostic);
        else Assert.Null(got.Detection!.Diagnostic);
    }

    // ── route ────────────────────────────────────────────────────────────────

    public static IEnumerable<object[]> RouteCases() =>
        [.. RouteProbe.Value.RootElement.EnumerateArray().Select(e => new object[] { e.GetProperty("label").GetString()! })];

    private static JsonElement FindRoute(string label)
    {
        foreach (var e in RouteProbe.Value.RootElement.EnumerateArray())
            if (e.GetProperty("label").GetString() == label) return e;
        throw new InvalidOperationException($"no route_explain_probe.json entry labelled '{label}'");
    }

    private sealed record RouteArgs(object? State, QuestionSet? Questions, string? Model, string? Task, string? Lang, LangGuess? Guess);

    private static RouteArgs ArgsOf(JsonElement e, object? stateOverride = null, bool useOverride = false)
    {
        var kwargs = e.GetProperty("route_kwargs");
        QuestionSet? questions = null;
        if (kwargs.TryGetProperty("questions", out var q) && q.ValueKind != JsonValueKind.Null)
            questions = GoldenData.BuildQuestions(q);
        var guess = ExplainGolden.NullableString(kwargs, "lang_guess");
        return new RouteArgs(
            useOverride ? stateOverride : ExplainGolden.DecodeState(kwargs.GetProperty("state")),
            questions,
            ExplainGolden.NullableString(kwargs, "model"),
            ExplainGolden.NullableString(kwargs, "task"),
            ExplainGolden.NullableString(kwargs, "lang"),
            guess is null ? null : LangGuess.FromCode(guess));
    }

    [Fact]
    public void RouteProbeHasEveryRecordedCase() =>
        Assert.Equal(26, RouteProbe.Value.RootElement.GetArrayLength());

    [Theory]
    [MemberData(nameof(RouteCases))]
    public void ExplainedRouteMatchesPython(string label)
    {
        var e = FindRoute(label);
        var a = ArgsOf(e);
        using var router = NewRouter(e.GetProperty("router_kwargs"));

        var decision = router.Route(a.State, a.Questions, a.Model, a.Task, a.Lang, a.Guess, explain: true);

        AssertDecision(e.GetProperty("decision"), decision, explained: true);
    }

    [Theory]
    [MemberData(nameof(RouteCases))]
    public void ExplainedRouteWithoutALangGuessOverloadMatchesPython(string label)
    {
        var e = FindRoute(label);
        var a = ArgsOf(e);
        if (a.Guess is not null) return; // the per-call guess has its own overload, covered above
        using var router = NewRouter(e.GetProperty("router_kwargs"));

        var decision = router.Route(a.State, a.Questions, a.Model, a.Task, a.Lang, explain: true);

        AssertDecision(e.GetProperty("decision"), decision, explained: true);
    }

    [Theory]
    [MemberData(nameof(RouteCases))]
    public void ExplainOffRouteIsTheOldRouteWithNoDiagnostic(string label)
    {
        var e = FindRoute(label);
        var a = ArgsOf(e);
        using var router = NewRouter(e.GetProperty("router_kwargs"));

        var viaOld = router.Route(a.State, a.Questions, a.Model, a.Task, a.Lang, a.Guess);
        var viaFalse = router.Route(a.State, a.Questions, a.Model, a.Task, a.Lang, a.Guess, explain: false);

        AssertDecision(e.GetProperty("decision"), viaOld, explained: false);
        AssertDecision(e.GetProperty("decision"), viaFalse, explained: false);
        if (a.Guess is null)
        {
            AssertDecision(e.GetProperty("decision"), router.Route(a.State, a.Questions, a.Model, a.Task, a.Lang), explained: false);
            AssertDecision(e.GetProperty("decision"), router.Route(a.State, a.Questions, a.Model, a.Task, a.Lang, false), explained: false);
        }
    }

    /// <summary>A state whose every access throws: a route that reads it fails the test.</summary>
    private sealed class UnreadableState : IList
    {
        private static InvalidOperationException Read() => new("the state was read");
        public object? this[int index] { get => throw Read(); set => throw Read(); }
        public bool IsFixedSize => throw Read();
        public bool IsReadOnly => throw Read();
        public int Count => throw Read();
        public bool IsSynchronized => throw Read();
        public object SyncRoot => throw Read();
        public int Add(object? value) => throw Read();
        public void Clear() => throw Read();
        public bool Contains(object? value) => throw Read();
        public void CopyTo(Array array, int index) => throw Read();
        public IEnumerator GetEnumerator() => throw Read();
        public int IndexOf(object? value) => throw Read();
        public void Insert(int index, object? value) => throw Read();
        public void Remove(object? value) => throw Read();
        public void RemoveAt(int index) => throw Read();
    }

    [Theory]
    [MemberData(nameof(RouteCases))]
    public void RoutesWithoutDetectionNeverReadTheState(string label)
    {
        var e = FindRoute(label);
        if (e.GetProperty("decision").GetProperty("detection").ValueKind != JsonValueKind.Null) return;
        var a = ArgsOf(e, new UnreadableState(), useOverride: true);
        using var router = NewRouter(e.GetProperty("router_kwargs"));

        var decision = router.Route(a.State, a.Questions, a.Model, a.Task, a.Lang, a.Guess, explain: true);

        AssertDecision(e.GetProperty("decision"), decision, explained: true);
    }

    // ── route_batch ──────────────────────────────────────────────────────────

    public static IEnumerable<object[]> BatchCases() =>
        [.. BatchProbe.Value.RootElement.EnumerateArray().Select(e => new object[] { e.GetProperty("label").GetString()! })];

    private static JsonElement FindBatch(string label)
    {
        foreach (var e in BatchProbe.Value.RootElement.EnumerateArray())
            if (e.GetProperty("label").GetString() == label) return e;
        throw new InvalidOperationException($"no route_batch_explain_probe.json entry labelled '{label}'");
    }

    private static LayaBatchRequest[] RequestsOf(JsonElement e) =>
        [.. e.GetProperty("requests").EnumerateArray().Select(r =>
        {
            var guess = ExplainGolden.NullableString(r, "lang_guess");
            return new LayaBatchRequest
            {
                State = ExplainGolden.DecodeState(r.GetProperty("state")),
                Questions = GoldenData.BuildQuestions(r.GetProperty("questions")),
                Model = ExplainGolden.NullableString(r, "model"),
                Task = ExplainGolden.NullableString(r, "task"),
                Lang = ExplainGolden.NullableString(r, "lang"),
                LangGuess = guess is null ? null : LangGuess.FromCode(guess),
            };
        })];

    [Fact]
    public void BatchProbeHasEveryRecordedCase() =>
        Assert.Equal(5, BatchProbe.Value.RootElement.GetArrayLength());

    [Theory]
    [MemberData(nameof(BatchCases))]
    public void ExplainedRouteBatchMatchesPythonInInputOrder(string label)
    {
        var e = FindBatch(label);
        using var router = NewRouter(e.GetProperty("router_kwargs"));

        var got = router.RouteBatch(RequestsOf(e), explain: true);

        var want = e.GetProperty("decisions").EnumerateArray().ToArray();
        Assert.Equal(want.Length, got.Count);
        for (var i = 0; i < want.Length; i++) AssertDecision(want[i], got[i], explained: true);
    }

    [Theory]
    [MemberData(nameof(BatchCases))]
    public void ExplainOffRouteBatchIsTheOldRouteBatchWithNoDiagnostic(string label)
    {
        var e = FindBatch(label);
        using var router = NewRouter(e.GetProperty("router_kwargs"));
        var requests = RequestsOf(e);
        var want = e.GetProperty("decisions").EnumerateArray().ToArray();

        foreach (var got in new[] { router.RouteBatch(requests), router.RouteBatch(requests, explain: false) })
        {
            Assert.Equal(want.Length, got.Count);
            for (var i = 0; i < want.Length; i++) AssertDecision(want[i], got[i], explained: false);
        }
    }
}
