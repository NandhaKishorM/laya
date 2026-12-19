using System.Diagnostics;
using System.Text.Json;

namespace Laya.Tests;

/// <summary>
/// Replays <c>golden/routing/register_probe.json</c>, recorded from Python's own <c>Router</c> with a stub in place of
/// <c>laya.Agent</c> over the scenarios of <c>tools/router_register_cases.py</c>: <c>register</c>, <c>unregister</c>,
/// <c>resolve</c>, <c>registered</c>, <c>attach</c>, <c>load</c>, <c>preload</c> and <c>unload</c> with their results or error
/// texts, the registry after each step, the <c>on_load</c> / <c>on_evict</c> events, the near-typo warnings and what each build was
/// given. Fake predictors stand in for the engine, so no model is loaded. It joins <see cref="WarningStateCollection"/> because it
/// sets environment variables and reads the warn-once channel.
/// </summary>
[Collection(WarningStateCollection.Name)]
public sealed class RegisterProbeTests
{
    private const string StateText = "Please refund the duplicate charge on invoice 4411";

    private sealed class Built(string name, LayaRouter.BuildSpec spec) : ILayaPredictor
    {
        public string Name { get; } = name;
        public LayaRouter.BuildSpec Spec { get; } = spec;

        public LayaResult Predict(object? state, QuestionSet questions) =>
            new(Name, [], new Dictionary<string, Answer>(StringComparer.Ordinal), new Usage(0, 0));
    }

    private sealed class Attached(string name) : ILayaPredictor
    {
        public string Name { get; } = name;

        public LayaResult Predict(object? state, QuestionSet questions) =>
            new(Name, [], new Dictionary<string, Answer>(StringComparer.Ordinal), new Usage(0, 0));
    }

    private sealed class Recorder : BaseHook
    {
        public readonly List<string[]> Events = [];
        public override void OnLoad(PredictContext ctx) => Events.Add(["on_load", ctx.Model!]);
        public override void OnEvict(PredictContext ctx) => Events.Add(["on_evict", ctx.Model!]);
    }

    private sealed class Capture : TraceListener
    {
        public readonly List<string> Messages = [];
        public override void Write(string? message) { }
        public override void WriteLine(string? message) { }
        public override void TraceEvent(TraceEventCache? eventCache, string source, TraceEventType eventType, int id, string? format, params object?[]? args) =>
            Messages.Add(args is null ? format ?? "" : string.Format(format ?? "", args));
    }

    [Fact]
    public void EveryScenarioMatchesPython()
    {
        var cases = RoutingGoldenData.Load("register_probe.json").RootElement.GetProperty("cases");
        var scenarios = 0;
        var steps = 0;
        foreach (var scenario in cases.EnumerateArray())
        {
            steps += Replay(scenario);
            scenarios++;
        }
        Assert.True(scenarios >= 50, "probe has too few scenarios: " + scenarios);
        Assert.True(steps >= 250, "probe has too few steps: " + steps);
    }

    private static int Replay(JsonElement scenario)
    {
        var label = scenario.GetProperty("label").GetString()!;
        var envValues = new List<(string, string?)>();
        if (scenario.GetProperty("env") is { ValueKind: JsonValueKind.Object } env)
            foreach (var p in env.EnumerateObject()) envValues.Add((p.Name, p.Value.GetString()));
        using var scope = new EnvScope([.. envValues]);
        var recorder = new Recorder();
        var options = OptionsOf(scenario.GetProperty("router"), recorder);

        var built = scenario.GetProperty("built");
        var constructed = Warned(() =>
            Outcome(label + "/constructor", built, () => LayaRouter.WithBuilder(options, Build), isConstruction: true));
        if (!built.TryGetProperty("ok", out _)) return 0;
        Assert.Equal(built.GetProperty("warnings").EnumerateArray().Select(w => w.GetString()), constructed.Warnings);
        using var router = (LayaRouter)constructed.Value!;
        recorder.Events.Clear();

        var count = 0;
        foreach (var step in scenario.GetProperty("steps").EnumerateArray())
        {
            var stepLabel = $"{label}/{count}:{step.GetProperty("op").GetString()}";
            var run = Warned(() => Run(router, step, stepLabel));
            AssertState(step.GetProperty("state"), router, recorder, run.Warnings, stepLabel);
            recorder.Events.Clear();
            count++;
        }
        return count;
    }

    private static ILayaPredictor Build(string name, LayaRouter.BuildSpec spec) => new Built(name, spec);

    // ── the router of a scenario ──────────────────────────────────────────────

    private static LayaRouterOptions OptionsOf(JsonElement kwargs, Recorder recorder)
    {
        var options = new LayaRouterOptions { Hooks = [recorder] };
        foreach (var p in kwargs.EnumerateObject())
        {
            switch (p.Name)
            {
                case "models":
                    options.Models = [.. p.Value.EnumerateObject().Select(m => KeyValuePair.Create(m.Name, SourceOf(m.Value)))];
                    break;
                case "default": options.DefaultName = p.Value.GetString(); break;
                case "max_loaded": options.MaxLoaded = p.Value.GetInt32(); break;
                case "standalone_repos": options.StandaloneRepos = p.Value.GetBoolean(); break;
                case "revision": options.Revision = p.Value.GetString(); break;
                case "revisions":
                    options.Revisions = p.Value.EnumerateObject().ToDictionary(r => r.Name, r => r.Value.GetString());
                    break;
                case "sha256_digests":
                    options.Sha256Digests = p.Value.EnumerateObject().ToDictionary(
                        d => d.Name,
                        d => d.Value.ValueKind == JsonValueKind.Null
                            ? null
                            : (IReadOnlyDictionary<string, string>?)d.Value.EnumerateObject().ToDictionary(f => f.Name, f => f.Value.GetString()!));
                    break;
                default: throw new InvalidOperationException("unknown router argument " + p.Name);
            }
        }
        return options;
    }

    // A source of a constructor argument: a string, a pair of strings, or none.
    private static CheckpointSource? SourceOf(JsonElement value) => value.ValueKind switch
    {
        JsonValueKind.Null => null,
        JsonValueKind.String => CheckpointSource.Of(value.GetString()!),
        JsonValueKind.Array => CheckpointSource.Of(
            value[0].GetString()!, value.GetArrayLength() > 1 ? value[1].GetString() : null),
        _ => throw new InvalidOperationException("not a constructor source: " + value),
    };

    // What Python was given: a string, a tuple (an array here), None, or a value of another type.
    private static object? ObjectOf(JsonElement value, bool nested = false) => value.ValueKind switch
    {
        JsonValueKind.Null => null,
        JsonValueKind.String => value.GetString(),
        JsonValueKind.True => true,
        JsonValueKind.False => false,
        JsonValueKind.Number => value.TryGetInt64(out var integer) ? (object)integer : value.GetDouble(),
        JsonValueKind.Array => nested
            ? value.EnumerateArray().Select(e => ObjectOf(e, true)).ToList()   // Python keeps an inner array a list
            : value.EnumerateArray().Select(e => ObjectOf(e, true)).ToArray(),
        _ => value.EnumerateObject().ToDictionary(p => p.Name, p => ObjectOf(p.Value, true)),
    };

    // ── steps ─────────────────────────────────────────────────────────────────

    private static object? Run(LayaRouter router, JsonElement step, string label)
    {
        var args = step.GetProperty("args");
        var result = step.GetProperty("result");
        string Text(string name) => args.GetProperty(name).GetString()!;
        string? Maybe(string name) =>
            args.TryGetProperty(name, out var v) && v.ValueKind != JsonValueKind.Null ? v.GetString() : null;

        object? value = step.GetProperty("op").GetString() switch
        {
            "register" => Outcome(label, result, () => router.Register(
                Text("name"), ObjectOf(args.GetProperty("source")), Maybe("description"))),
            "unregister" => Outcome(label, result, () => { router.Unregister(Text("name")); return null; }),
            "resolve" => Outcome(label, result, () => router.Resolve(Text("name"))),
            "route" => Outcome(label, result, () =>
            {
                var decision = router.Route(args.TryGetProperty("state", out var s) ? s.GetString() : StateText, null,
                    Maybe("model"), Maybe("task"), null);
                return new Dictionary<string, string> { ["model"] = decision.Name, ["reason"] = decision.Reason };
            }),
            "attach" => Outcome(label, result, () => { router.Attach(Text("name"), new Attached(Text("name"))); return null; }),
            "load" => Outcome(label, result, () => Loaded(router.Load(Text("name")))),
            "preload" => Outcome(label, result, () =>
            {
                router.Preload(args.GetProperty("names") is { ValueKind: JsonValueKind.Array } names
                    ? names.EnumerateArray().Select(n => n.GetString()!).ToList()
                    : null);
                return null;
            }),
            "unload" => Outcome(label, result, () => { router.Unload(Maybe("name")); return null; }),
            "setenv" => Outcome(label, result, () =>
            {
                Environment.SetEnvironmentVariable(Text("name"), Maybe("value"));
                return null;
            }),
            var other => throw new InvalidOperationException("unknown op " + other),
        };
        return value;
    }

    // What the build received (Python's stub Agent records the same four), or the attached agent that was resident.
    private static object Loaded(ILayaPredictor predictor) => predictor switch
    {
        Built built => new Dictionary<string, object?>
        {
            ["repo"] = built.Spec.Source!.Repo,
            ["subfolder"] = built.Spec.Source.Subfolder,
            ["revision"] = built.Spec.Revision,
            ["expected_sha256"] = built.Spec.ExpectedSha256,
        },
        Attached attached => new Dictionary<string, object?> { ["resident"] = attached.Name },
        _ => throw new InvalidOperationException("unexpected predictor"),
    };

    // Python's result of a call: {"ok": value}, or the exception type and text. A ValueError and a TypeError are both an
    // ArgumentException here.
    private static object? Outcome(string label, JsonElement want, Func<object?> run, bool isConstruction = false)
    {
        if (want.TryGetProperty("ok", out var ok))
        {
            var got = run();
            if (!isConstruction) AssertJson(ok, got, label);
            return got;
        }
        var type = want.GetProperty("error_type").GetString();
        var ex = Assert.ThrowsAny<Exception>(() => run());
        Assert.True(type is "ValueError" or "TypeError" && ex.GetType() == typeof(ArgumentException),
            $"{label}: Python raised {type}, got {ex.GetType().Name}: {ex.Message}");
        Assert.Equal(want.GetProperty("error_message").GetString(), ex.Message);
        return null;
    }

    private static (object? Value, string[] Warnings) Warned(Func<object?> run)
    {
        var capture = new Capture();
        WarnOnce.Reset();
        Trace.Listeners.Add(capture);
        object? value;
        try { value = run(); }
        finally { Trace.Listeners.Remove(capture); }
        return (value, [.. capture.Messages.Where(m => m.StartsWith("laya: checkpoint name", StringComparison.Ordinal))]);
    }

    // ── the state after a step ────────────────────────────────────────────────

    private static void AssertState(JsonElement want, LayaRouter router, Recorder recorder, string[] warnings, string label)
    {
        AssertJson(want.GetProperty("registered"),
            router.Registered.Select(kv => new object?[] { kv.Key, kv.Value.Source, kv.Value.Description }).ToList(), label + "/registered");
        AssertJson(want.GetProperty("models"), router.ModelNames, label + "/models");
        AssertJson(want.GetProperty("loaded"), router.LoadedNames, label + "/loaded");
        AssertJson(want.GetProperty("default"), router.DefaultName, label + "/default");
        AssertJson(want.GetProperty("revisions"), router.RevisionPins, label + "/revisions");
        AssertJson(want.GetProperty("sha256_digests"), router.DigestPins, label + "/sha256_digests");
        AssertJson(want.GetProperty("events"), recorder.Events, label + "/events");
        AssertJson(want.GetProperty("warnings"), warnings, label + "/warnings");
    }

    private static void AssertJson(JsonElement want, object? got, string label)
    {
        var actual = JsonSerializer.SerializeToElement(got);
        Assert.True(Same(want, actual), $"{label}: Python recorded {want.GetRawText()}, got {actual.GetRawText()}");
    }

    // Structural equality; an object's members are compared as a set, an array's in order.
    private static bool Same(JsonElement a, JsonElement b)
    {
        if (a.ValueKind != b.ValueKind) return false;
        switch (a.ValueKind)
        {
            case JsonValueKind.Object:
                var left = a.EnumerateObject().ToDictionary(p => p.Name, p => p.Value);
                var right = b.EnumerateObject().ToDictionary(p => p.Name, p => p.Value);
                return left.Count == right.Count && left.All(kv => right.TryGetValue(kv.Key, out var other) && Same(kv.Value, other));
            case JsonValueKind.Array:
                return a.GetArrayLength() == b.GetArrayLength() && a.EnumerateArray().Zip(b.EnumerateArray()).All(p => Same(p.First, p.Second));
            case JsonValueKind.String:
                return a.GetString() == b.GetString();
            case JsonValueKind.Number:
                return a.GetRawText() == b.GetRawText();
            default:
                return true;
        }
    }
}
