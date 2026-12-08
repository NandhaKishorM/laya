using System.Globalization;
using System.Text.Json;
using System.Text.RegularExpressions;
using static Laya.Tests.HooksFixture;

namespace Laya.Tests;

/// <summary>
/// Replays the Python-recorded router hook cases of <c>laya-go/fixtures/go_extra.json</c> (<c>router.hooks</c>,
/// <c>router.hook_batches</c> and <c>router.timeout_text</c>), with no checkpoint: <c>Route</c> and <c>RouteBatch</c> with
/// <c>OnRoute</c> hooks installed as defaults, on the router and per call, over the real router (a route loads nothing). Read in
/// place from the repository; never copied or edited.
/// </summary>
[Collection(WarningStateCollection.Name)]
public sealed partial class RouterHooksFixtureTests : IDisposable
{
    private static readonly Lazy<JsonDocument> Doc = new(() =>
    {
        for (var dir = new DirectoryInfo(AppContext.BaseDirectory); dir is not null; dir = dir.Parent)
        {
            var candidate = Path.Combine(dir.FullName, "laya-go", "fixtures", "go_extra.json");
            if (File.Exists(candidate)) return JsonDocument.Parse(File.ReadAllBytes(candidate));
        }
        throw new FileNotFoundException("laya-go/fixtures/go_extra.json was not found above " + AppContext.BaseDirectory);
    });

    private static JsonElement Family(string name) => Doc.Value.RootElement.GetProperty("router").GetProperty(name);

    // The recorded sizes: a case added or dropped must be looked at, not silently replayed or missed.
    private const int HookCases = 339, BatchCases = 42, TextCases = 26;

    public RouterHooksFixtureTests() { LayaHooks.ClearDefaultHooks(); WarnOnce.Reset(); }

    public void Dispose() => LayaHooks.ClearDefaultHooks();

    private static TheoryData<int> Indexes(string family) =>
        new(Enumerable.Range(0, Family(family).GetArrayLength()));

    public static TheoryData<int> HookIndexes => Indexes("hooks");
    public static TheoryData<int> BatchIndexes => Indexes("hook_batches");
    public static TheoryData<int> TextIndexes => Indexes("timeout_text");

    [Fact]
    public void TheRecordedFamiliesHaveTheirPinnedSizes()
    {
        Assert.Equal(HookCases, Family("hooks").GetArrayLength());
        Assert.Equal(BatchCases, Family("hook_batches").GetArrayLength());
        Assert.Equal(TextCases, Family("timeout_text").GetArrayLength());
    }

    // ── the stubs ────────────────────────────────────────────────────────────

    private sealed record Seen(string Hook, string Model, string Reason, string[] States, string[] Questions,
                               int RunIdLength, bool RunIdShared, bool RouterIsSelf);

    private sealed class Rec
    {
        internal readonly List<Seen> Calls = [];
        internal readonly List<string> RunIds = [];
        internal LayaRouter? Router;
    }

    // The fixture's hook with an on_route: records what the context holds, then acts out its behaviour.
    private sealed class RouteStub(string name, string behaviour, Rec rec) : ILayaHook
    {
        public void OnRoute(PredictContext ctx)
        {
            lock (rec)
            {
                rec.RunIds.Add(ctx.RunId);
                rec.Calls.Add(new Seen(name, LayaOptions.CheckpointSubfolder(ctx.Decision!.Model), ctx.Decision.Reason,
                    [.. ctx.States.Select(StateName)], [.. ctx.Questions.Ids], ctx.RunId.Length,
                    ctx.RunId == rec.RunIds[0], ReferenceEquals(ctx.Router, rec.Router)));
            }
            var colon = behaviour.IndexOf(':');
            var kind = colon < 0 ? behaviour : behaviour[..colon];
            var arg = colon < 0 ? "" : behaviour[(colon + 1)..];
            switch (kind)
            {
                case "replace" or "replace_raise":
                    ctx.Decision = new RouteDecision(LayaRouter.NormaliseName(arg), "replaced by " + name, null, null);
                    break;
                case "suffix":
                    ctx.Decision = ctx.Decision! with { Reason = ctx.Decision.Reason + "|" + name };
                    break;
            }
            switch (kind)
            {
                case "raise" or "replace_raise": throw new InvalidOperationException("boom from " + name);
                case "sleep": Thread.Sleep(TimeSpan.FromSeconds(double.Parse(arg, CultureInfo.InvariantCulture))); break;
            }
        }

        private static string StateName(object? state) => state switch
        {
            string s => s,
            System.Collections.IDictionary => "<dict>",
            List<object?> => "<list>",
            _ => "<" + state?.GetType().Name + ">",
        };
    }

    // A hook the fixture gives no on_route: it implements none, so a route must not count it.
    private sealed class OtherStub : BaseHook
    {
        public override void OnPredictEnd(PredictContext ctx) { }
    }

    // Python names the hook's class after the hook; .NET prints its own class name, so both are read as one.
    [GeneratedRegex(@"laya: hook \w+\.on_route (exceeded|failed)")]
    private static partial Regex HookNamed();

    // Python's int timeouts print as "got 0"; .NET takes a double, so they print "got 0.0".
    [GeneratedRegex(@"^(hooks_timeout must be a positive finite number or None; got -?\d+)$")]
    private static partial Regex IntTimeout();

    private static string DotNet(string text) =>
        IntTimeout().Replace(HookNamed().Replace(text, "laya: hook RouteStub.on_route $1"), "$1.0");

    // The fixture was recorded with every warning shown; .NET prints a repeated (site, text) once, as Python's default warnings
    // filter does (WarnOnce), so a repeat in the recording is compared once.
    private static string[] DotNet(IEnumerable<string> texts) => [.. texts.Select(DotNet).Distinct()];

    // ── building a case ──────────────────────────────────────────────────────

    private sealed record Built(LayaRouter? Router, Exception? NewError, Rec Rec, LayaRouteOptions Call);

    private static double? Seconds(JsonElement v) => v.ValueKind == JsonValueKind.Null ? null : v.GetDouble();

    private static Built Build(JsonElement c)
    {
        var rec = new Rec();
        List<ILayaHook> installed = [], perCall = [], defaults = [];
        foreach (var h in c.GetProperty("chain").EnumerateArray())
        {
            var name = h.GetProperty("name").GetString()!;
            ILayaHook hook = Strings(h.GetProperty("events")).Contains("on_route")
                ? new RouteStub(name, h.GetProperty("behaviour").GetString()!, rec)
                : new OtherStub();
            (h.GetProperty("where").GetString() switch { "default" => defaults, "installed" => installed, _ => perCall }).Add(hook);
        }
        var options = new LayaRouterOptions { Hooks = installed };
        foreach (var p in c.GetProperty("router").EnumerateObject())
        {
            switch (p.Name)
            {
                case "hooks_raise": options.HooksRaise = p.Value.GetBoolean(); break;
                case "hooks_timeout": options.HooksTimeout = p.Value.GetDouble(); break;
                case "hooks_concurrent": options.HooksConcurrent = p.Value.GetBoolean(); break;
                case "auto_task_detection": options.AutoTaskDetection = p.Value.GetBoolean(); break;
                default: throw new InvalidOperationException("unhandled router kwarg " + p.Name);
            }
        }
        bool? callRaise = null;
        double? callTimeout = null;
        foreach (var p in c.GetProperty("call").EnumerateObject())
        {
            switch (p.Name)
            {
                case "hooks_raise": callRaise = p.Value.GetBoolean(); break;
                case "hooks_timeout": callTimeout = p.Value.GetDouble(); break;
                default: throw new InvalidOperationException("unhandled call kwarg " + p.Name);
            }
        }
        var call = new LayaRouteOptions { Hooks = perCall, HooksRaise = callRaise, HooksTimeout = callTimeout };
        LayaHooks.ClearDefaultHooks();
        LayaHooks.SetDefaultHooks(defaults);
        try
        {
            var router = new LayaRouter(options);
            rec.Router = router;
            return new Built(router, null, rec, call);
        }
        catch (ArgumentException exc)
        {
            return new Built(null, exc, rec, call);
        }
    }

    private static (object? State, QuestionSet? Questions, string? Model, string? Task, string? Lang) Request(JsonElement kw)
    {
        object? state = null;
        QuestionSet? questions = null;
        string? model = null, task = null, lang = null;
        foreach (var p in kw.EnumerateObject())
        {
            switch (p.Name)
            {
                case "state": state = GoldenData.ToClr(p.Value); break;
                case "questions": questions = p.Value.ValueKind == JsonValueKind.Null ? null : GoldenData.BuildQuestions(p.Value); break;
                case "model": model = p.Value.GetString(); break;
                case "task": task = p.Value.GetString(); break;
                case "lang": lang = p.Value.GetString(); break;
                default: throw new InvalidOperationException("unhandled route kwarg " + p.Name);
            }
        }
        return (state, questions, model, task, lang);
    }

    private static void CheckCalls(Rec rec, JsonElement want)
    {
        var wanted = want.EnumerateArray().ToList();
        Assert.Equal(wanted.Count, rec.Calls.Count);
        for (var i = 0; i < wanted.Count; i++)
        {
            var w = wanted[i];
            var g = rec.Calls[i];
            Assert.Equal(w.GetProperty("hook").GetString(), g.Hook);
            Assert.Equal(w.GetProperty("model").GetString(), g.Model);
            Assert.Equal(w.GetProperty("reason").GetString(), g.Reason);
            Assert.Equal(Strings(w.GetProperty("states")), g.States);
            Assert.Equal(Strings(w.GetProperty("questions")), g.Questions);
            Assert.Equal(w.GetProperty("run_id_len").GetInt32(), g.RunIdLength);
            Assert.Equal(w.GetProperty("run_id_shared").GetBoolean(), g.RunIdShared);
            Assert.Equal(w.GetProperty("router_is_self").GetBoolean(), g.RouterIsSelf);
        }
    }

    private static void CheckDecision(RouteDecision got, JsonElement want)
    {
        Assert.Equal(want.GetProperty("model").GetString(), LayaOptions.CheckpointSubfolder(got.Model));
        Assert.Equal(want.GetProperty("reason").GetString(), got.Reason);
        Assert.Equal(NullableString(want.GetProperty("workflow")), got.Workflow);
        var det = want.GetProperty("detection");
        if (det.ValueKind == JsonValueKind.Null)
        {
            Assert.Null(got.Detection);
            return;
        }
        var d = got.Detection!;
        Assert.Equal(det.GetProperty("script").GetString(), d.Script);
        Assert.Equal(NullableString(det.GetProperty("language")), d.Language);
        Assert.Equal(det.GetProperty("is_english").GetBoolean(), d.IsEnglish);
        Assert.Equal(det.GetProperty("language_undecided").GetBoolean(), d.LanguageUndecided);
        Assert.Equal(det.GetProperty("non_latin_fraction").GetDouble(), d.NonLatinFraction, 12);
        Assert.Equal(det.GetProperty("diacritic_rate").GetDouble(), d.DiacriticRate, 12);
        Assert.Equal(NullableString(det.GetProperty("mixed_segment")), d.MixedSegment);
    }

    // ── Route ────────────────────────────────────────────────────────────────

    [Theory]
    [MemberData(nameof(HookIndexes))]
    public void RouteFiresTheRecordedHooks(int index)
    {
        var c = Family("hooks")[index];
        var built = Build(c);
        if (c.TryGetProperty("router_error", out var refused))
        {
            Assert.Equal(DotNet(refused.GetString()!), built.NewError?.Message);
            return;
        }
        Assert.Null(built.NewError);
        var (state, questions, model, task, lang) = Request(c.GetProperty("route"));
        RouteDecision? decision = null;
        Exception? error = null;
        var warned = Warnings(() =>
        {
            try { decision = built.Router!.Route(state, questions, model, task, lang, null, built.Call); }
            catch (Exception exc) { error = exc; }
        });
        using var router = built.Router!;
        CheckCalls(built.Rec, c.GetProperty("calls"));
        Assert.Equal(DotNet(Strings(c.GetProperty("warnings"))), warned);
        if (c.TryGetProperty("error", out var want) && want.ValueKind == JsonValueKind.Object)
        {
            Assert.Equal(DotNet(want.GetProperty("message").GetString()!), error?.Message);
            return;
        }
        Assert.Null(error);
        CheckDecision(decision!, c.GetProperty("decision"));
    }

    // ── RouteBatch ───────────────────────────────────────────────────────────

    [Theory]
    [MemberData(nameof(BatchIndexes))]
    public void RouteBatchFiresTheRecordedHooks(int index)
    {
        var c = Family("hook_batches")[index];
        var built = Build(c);
        Assert.Null(built.NewError);
        using var router = built.Router!;
        var requests = new List<LayaBatchRequest>();
        foreach (var item in c.GetProperty("requests").EnumerateArray())
        {
            var (state, questions, model, task, lang) = Request(item);
            requests.Add(new LayaBatchRequest { State = state, Questions = questions ?? new QuestionSet(), Model = model, Task = task, Lang = lang });
        }
        IReadOnlyList<RouteDecision>? decisions = null;
        Exception? error = null;
        var warned = Warnings(() =>
        {
            try { decisions = router.RouteBatch(requests, built.Call); }
            catch (Exception exc) { error = exc; }
        });
        CheckCalls(built.Rec, c.GetProperty("calls"));
        Assert.Equal(DotNet(Strings(c.GetProperty("warnings"))), warned);
        if (c.TryGetProperty("error", out var want) && want.ValueKind == JsonValueKind.Object)
        {
            Assert.Equal(DotNet(want.GetProperty("message").GetString()!), error?.Message);
            return;
        }
        Assert.Null(error);
        var wanted = c.GetProperty("decisions").EnumerateArray().ToList();
        Assert.Equal(wanted.Count, decisions!.Count);
        for (var i = 0; i < wanted.Count; i++) CheckDecision(decisions[i], wanted[i]);
    }

    // ── the text of a timeout ────────────────────────────────────────────────

    [Theory]
    [MemberData(nameof(TextIndexes))]
    public void TheTimeoutIsPrintedAsPercentG(int index)
    {
        var c = Family("timeout_text")[index];
        Assert.Equal(c.GetProperty("text").GetString(), LayaHooks.FormatG(c.GetProperty("seconds").GetDouble()));
    }
}
