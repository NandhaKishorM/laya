using System.Diagnostics;
using System.Text.Json;

namespace Laya.Tests;

/// <summary>
/// The Python-recorded hook cases in <c>laya-java/fixtures/hooks.json</c> (written by <c>laya-java/scripts/gen_fixtures.py</c>,
/// <c>hook_dispatch()</c>, with stub hooks and a fake forward pass) and the stub hook and fake inference that replay them. Read in
/// place from the repository; never copied or edited.
/// </summary>
internal static class HooksFixture
{
    private static readonly Lazy<JsonDocument> Doc = new(() =>
    {
        for (var dir = new DirectoryInfo(AppContext.BaseDirectory); dir is not null; dir = dir.Parent)
        {
            var candidate = Path.Combine(dir.FullName, "laya-java", "fixtures", "hooks.json");
            if (File.Exists(candidate)) return JsonDocument.Parse(File.ReadAllBytes(candidate));
        }
        throw new FileNotFoundException("laya-java/fixtures/hooks.json was not found above " + AppContext.BaseDirectory);
    });

    internal static JsonElement Root => Doc.Value.RootElement;

    internal static IEnumerable<JsonElement> Section(string name) => Root.GetProperty(name).EnumerateArray();

    internal static string[] Strings(JsonElement list) => [.. list.EnumerateArray().Select(e => e.GetString()!)];

    internal static string? NullableString(JsonElement e) => e.ValueKind == JsonValueKind.Null ? null : e.GetString();

    /// <summary>Python's <c>predict_batch</c> stand-in: result <c>i</c> carries 110 + i input tokens (and 100 + i output tokens).</summary>
    internal static LayaResult Prediction(int input) => new("stub", [], new(StringComparer.Ordinal), new Usage(input, input - 10));

    internal static IReadOnlyList<LayaResult> FakeResults(int count) => [.. Enumerable.Range(0, count).Select(i => Prediction(110 + i))];

    internal static QuestionSet QuestionsOf(params string[] ids)
    {
        var set = new QuestionSet();
        foreach (var id in ids) set[id] = Question.Noul("q " + id);
        return set;
    }

    private sealed class Capture : TraceListener
    {
        internal readonly List<string> Messages = [];
        public override void Write(string? message) { }
        public override void WriteLine(string? message) { }
        public override void TraceEvent(TraceEventCache? eventCache, string source, TraceEventType eventType, int id, string? format, params object?[]? args) =>
            Messages.Add(args is null ? format ?? "" : string.Format(format ?? "", args));
    }

    /// <summary>The <c>laya:</c> warnings <paramref name="action"/> printed, with the warn-once memory reset first.</summary>
    internal static List<string> Warnings(Action action)
    {
        var capture = new Capture();
        WarnOnce.Reset();
        Trace.Listeners.Add(capture);
        try { action(); }
        finally { Trace.Listeners.Remove(capture); }
        return [.. capture.Messages.Where(m => m.StartsWith("laya:", StringComparison.Ordinal))];
    }

    internal sealed record HookCall(
        string Name, string Event, string[] States, string[] Questions, string? Model, int? MaxLen, int? HeadMaxLen,
        int[]? Results, Usage? Usage, string? Error, bool ElapsedSet, string RunId)
    {
        internal string Call => Name + "." + Event;
    }

    /// <summary>What the stub hooks saw, in order.</summary>
    internal sealed class Recorder
    {
        internal readonly List<HookCall> Calls = [];
        internal void Add(HookCall call) { lock (Calls) Calls.Add(call); }
    }

    /// <summary>
    /// The fixture's hook: implements the events in <c>events</c> (an empty set means all), records what the context holds, then
    /// acts out <c>behaviour[event]</c>. Its type name, <c>StubHook</c>, is what the recorded warnings carry.
    /// </summary>
    internal sealed class StubHook(string name, Recorder recorder, IReadOnlySet<string>? events = null,
                                   IReadOnlyDictionary<string, string>? behaviour = null) : ILayaHook
    {
        internal string Name => name;

        public void OnPredictStart(PredictContext ctx) => Fire("on_predict_start", ctx);
        public void OnPredictEnd(PredictContext ctx) => Fire("on_predict_end", ctx);
        public void OnRoute(PredictContext ctx) => Fire("on_route", ctx);
        public void OnLoad(PredictContext ctx) => Fire("on_load", ctx);
        public void OnEvict(PredictContext ctx) => Fire("on_evict", ctx);
        public void OnError(PredictContext ctx) => Fire("on_error", ctx);

        private void Fire(string ev, PredictContext ctx)
        {
            if (events is { Count: > 0 } && !events.Contains(ev)) return;
            recorder.Add(new HookCall(name, ev, [.. ctx.States.Select(s => s?.ToString() ?? "")], [.. ctx.Questions.Ids], ctx.Model,
                ctx.MaxLen, ctx.HeadMaxLen, ctx.Results?.Select(r => r.Usage.InputTokens).ToArray(), ctx.Usage,
                ctx.Error?.Message, ctx.ElapsedMs is not null, ctx.RunId));
            if (behaviour is null || !behaviour.TryGetValue(ev, out var act) || act.Length == 0) return;
            var colon = act.IndexOf(':');
            var kind = colon < 0 ? act : act[..colon];
            var arg = colon < 0 ? "" : act[(colon + 1)..];
            switch (kind)
            {
                case "raise": throw new InvalidOperationException("boom from " + name);
                case "skip": ctx.Skip([.. Enumerable.Range(0, int.Parse(arg)).Select(i => Prediction(10 + i))]); break;
                case "states": ctx.States = arg.Split(','); break;
                case "questions": ctx.Questions = QuestionsOf(arg.Split(',')); break;
                case "max_len": ctx.MaxLen = int.Parse(arg); break;
                case "head_max_len": ctx.HeadMaxLen = int.Parse(arg); break;
                case "results": ctx.Results = [Prediction(510)]; break;
                default: throw new InvalidOperationException("unknown behaviour " + act);
            }
        }
    }

    internal static Dictionary<string, string> BehaviourOf(JsonElement e)
    {
        var map = new Dictionary<string, string>();
        if (e.ValueKind == JsonValueKind.Object)
            foreach (var p in e.EnumerateObject()) map[p.Name] = p.Value.GetString()!;
        return map;
    }
}
