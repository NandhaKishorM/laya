using System.Globalization;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;

namespace Laya.Tests;

/// <summary>
/// Replays <c>golden/routing/option_stability_probe.json</c> (recorded by <c>tools/option_stability_cases.py</c> from Python's own
/// <c>laya.hooks</c>) with no checkpoint: CPython's <c>random.Random</c> and CRC-32, <c>make_variants</c>, <c>decide_reliability</c>,
/// <c>calibrate_reliability</c>, every constructor refusal, and full <c>on_predict_start</c> to <c>on_predict_end</c> runs over
/// hand-built results (directly, and through <see cref="LayaEngine.ForHookDispatch"/>). The inputs a typed SDK cannot state
/// (a string threshold, a boolean count, a list-form criteria) are flagged <c>python_only</c> in the probe and pinned by count.
/// </summary>
[Collection(WarningStateCollection.Name)]
public sealed class OptionStabilityTests : IDisposable
{
    public OptionStabilityTests() { LayaHooks.ClearDefaultHooks(); WarnOnce.Reset(); }

    public void Dispose() => LayaHooks.ClearDefaultHooks();

    // The recorded sizes: a case added or dropped must be looked at, not silently replayed or missed.
    private const int RandomSeeds = 13, VariantCases = 31, DecideCases = 88, CalibrateCases = 50, CalibratePythonOnly = 12,
        ConstructorCases = 94, ConstructorPythonOnly = 28, RunCases = 89, RunPythonOnly = 1, SortCases = 11, SortPythonOnly = 5, SurrogateCases = 16, SurrogatePythonOnly = 13;

    private static readonly Lazy<JsonDocument> Doc = new(() => RoutingGoldenData.Load("option_stability_probe.json"));

    private static JsonElement Root => Doc.Value.RootElement;

    private static IEnumerable<JsonElement> Section(string name) => Root.GetProperty(name).EnumerateArray();

    private static JsonElement Find(string section, string label) =>
        Section(section).Single(c => c.GetProperty("label").GetString() == label);

    private static TheoryData<string> Labels(string section, Func<JsonElement, bool>? keep = null) =>
        new(Section(section).Where(c => keep?.Invoke(c) ?? true).Select(c => c.GetProperty("label").GetString()!));

    private static bool PythonOnly(JsonElement c) => c.TryGetProperty("python_only", out var p) && p.GetBoolean();

    public static TheoryData<string> VariantLabels => Labels("variants");
    public static TheoryData<string> CalibrateLabels => Labels("calibrate", c => !c.GetProperty("label").GetString()!.Contains("(python only)"));
    public static TheoryData<string> ConstructorLabels => Labels("constructor", c => !PythonOnly(c));
    public static TheoryData<string> RunLabels => Labels("runs", c => !PythonOnly(c));
    public static TheoryData<string> EngineRunLabels => Labels("runs", c => !PythonOnly(c) && c.GetProperty("flow").GetString() == "normal"
        && c.GetProperty("shape").GetString() == "list" && c.GetProperty("states").GetArrayLength() > 0
        && c.GetProperty("states").EnumerateArray().All(s => s.ValueKind != JsonValueKind.Null));   // the engine refuses a null state

    // ── JSON to values ─────────────────────────────────────────────────────

    private static double? Num(JsonElement e) => e.ValueKind switch
    {
        JsonValueKind.Null => null,
        JsonValueKind.Number => e.GetDouble(),
        JsonValueKind.Object when e.TryGetProperty("$float", out var f) => f.GetString() switch
        {
            "nan" => double.NaN,
            "inf" => double.PositiveInfinity,
            "-inf" => double.NegativeInfinity,
            var other => throw new InvalidOperationException(other),
        },
        _ => throw new InvalidOperationException("not a number: " + e),
    };

    private static ulong Seed(JsonElement e) =>
        e.ValueKind == JsonValueKind.Object ? ulong.Parse(e.GetProperty("$int").GetString()!, CultureInfo.InvariantCulture) : e.GetUInt64();

    private static List<string> Strings(JsonElement e) => [.. e.EnumerateArray().Select(x => x.GetString()!)];

    private static string? Str(JsonElement e) => e.ValueKind == JsonValueKind.Null ? null : e.GetString();

    // ── PythonRandom and CRC-32 ────────────────────────────────────────────

    [Fact]
    public void RandomMatchesCPythonForEverySeed()
    {
        var seeds = Root.GetProperty("random").GetProperty("seeds").EnumerateArray().ToList();
        Assert.Equal(RandomSeeds, seeds.Count);
        var count = Root.GetProperty("random").GetProperty("digest_count").GetInt32();
        foreach (var entry in seeds)
        {
            var seed = Seed(entry.GetProperty("seed"));
            var rng = new PythonRandom(seed);
            Assert.Equal(entry.GetProperty("first").EnumerateArray().Select(x => x.GetUInt32()), Enumerable.Range(0, 8).Select(_ => rng.NextUInt32()));

            // 1500 outputs pass the 624-word state refill twice.
            rng = new PythonRandom(seed);
            var stream = string.Join(",", Enumerable.Range(0, count).Select(_ => rng.NextUInt32().ToString(CultureInfo.InvariantCulture)));
            Assert.Equal(entry.GetProperty("digest").GetString(), Convert.ToHexStringLower(SHA256.HashData(Encoding.ASCII.GetBytes(stream))));

            foreach (var shuffle in entry.GetProperty("shuffles").EnumerateArray())
            {
                var order = Enumerable.Range(0, shuffle.GetProperty("n").GetInt32()).ToList();
                new PythonRandom(seed).Shuffle(order);
                Assert.Equal(shuffle.GetProperty("order").EnumerateArray().Select(x => x.GetInt32()), order);
            }
        }
    }

    [Fact]
    public void Crc32MatchesZlib()
    {
        var cases = Root.GetProperty("random").GetProperty("crc32").EnumerateArray().ToList();
        Assert.Equal(9, cases.Count);
        foreach (var c in cases)
            Assert.Equal(c.GetProperty("crc32").GetUInt32(), Crc32.Of(Encoding.UTF8.GetBytes(c.GetProperty("text").GetString()!)));
    }

    [Fact]
    public void RandomBelowRejectsByBitLength()
    {
        // n = 1 needs one bit and always draws 0 or 1 until it is below 1; n = 5 needs three bits, so values 5..7 are redrawn.
        var rng = new PythonRandom(42);
        for (var i = 0; i < 2000; i++) Assert.InRange(rng.RandBelow(5), 0, 4);
        Assert.Equal(0, new PythonRandom(7).RandBelow(1));
    }

    // ── constants ──────────────────────────────────────────────────────────

    [Fact]
    public void ConstantsAreThePythonOnes()
    {
        var constants = Root.GetProperty("constants");
        Assert.Equal(Strings(constants.GetProperty("all_variants")), OptionStabilityHook.AllVariants);
        Assert.Equal("::rel", constants.GetProperty("separator").GetString());
        var presets = constants.GetProperty("presets");
        Assert.Equal(presets.EnumerateObject().Select(p => p.Name).Order(StringComparer.Ordinal), OptionStabilityHook.VariantPresets.Keys.Order(StringComparer.Ordinal));
        foreach (var p in presets.EnumerateObject())
        {
            var got = OptionStabilityHook.VariantPresets[p.Name];
            if (p.Value.ValueKind == JsonValueKind.Null) Assert.Null(got);
            else Assert.Equal(Strings(p.Value), got);
        }
    }

    // ── make_variants ──────────────────────────────────────────────────────

    [Fact]
    public void RecordedSizesAreCurrent()
    {
        Assert.Equal(VariantCases, Section("variants").Count());
        Assert.Equal(DecideCases, Section("decide").Count());
        Assert.Equal(CalibrateCases, Section("calibrate").Count());
        Assert.Equal(CalibratePythonOnly, Section("calibrate").Count(c => c.GetProperty("label").GetString()!.Contains("(python only)")));
        Assert.Equal(ConstructorCases, Section("constructor").Count());
        Assert.Equal(ConstructorPythonOnly, Section("constructor").Count(PythonOnly));
        Assert.Equal(RunCases, Section("runs").Count());
        Assert.Equal(RunPythonOnly, Section("runs").Count(PythonOnly));
        Assert.Equal(SortCases, Section("distinct_sort").Count());
        Assert.Equal(SortPythonOnly, Section("distinct_sort").Count(PythonOnly));
        Assert.Equal(SurrogateCases, Section("surrogates").Count());
        Assert.Equal(SurrogatePythonOnly, Section("surrogates").Count(PythonOnly));
        foreach (var name in new[] { "variants", "calibrate", "constructor", "runs" })
        {
            var labels = Section(name).Select(c => c.GetProperty("label").GetString()).ToList();
            Assert.Equal(labels.Count, labels.Distinct().Count());
        }
    }

    [Theory]
    [MemberData(nameof(VariantLabels))]
    public void MakeVariantsMatchesPython(string label)
    {
        var c = Find("variants", label);
        var kwargs = c.GetProperty("kwargs");
        var include = kwargs.TryGetProperty("include", out var inc) ? Strings(inc) : null;
        var got = OptionStabilityHook.MakeVariants(
            Strings(c.GetProperty("labels")), c.GetProperty("seed").GetString()!,
            kwargs.TryGetProperty("n_shuffles", out var n) ? n.GetInt32() : 3,
            kwargs.TryGetProperty("relabel", out var r) ? r.GetBoolean() : true,
            include,
            kwargs.TryGetProperty("reorder", out var ro) ? ro.GetBoolean() : true);
        var want = c.GetProperty("variants").EnumerateArray().ToList();
        Assert.Equal(want.Select(v => v[0].GetString()), got.Select(v => v.Name));
        Assert.Equal(want.Select(v => v[2].GetBoolean()), got.Select(v => v.Relabelled));
        for (var i = 0; i < want.Count; i++)
            Assert.Equal(Strings(want[i][1]), got[i].Order);
    }

    [Fact]
    public void MakeVariantsTakesTheSeedAsUtf8()
    {
        // A NUL is a byte like any other, and an astral character is four bytes, not two UTF-16 units.
        var a = OptionStabilityHook.MakeVariants(["a", "b", "c", "d"], "x\0y");
        var b = OptionStabilityHook.MakeVariants(["a", "b", "c", "d"], "x");
        Assert.NotEqual(a.Select(v => string.Join("", v.Order)), b.Select(v => string.Join("", v.Order)));
        Assert.Equal(a.Select(v => string.Join("", v.Order)), OptionStabilityHook.MakeVariants(["a", "b", "c", "d"], "x\0y").Select(v => string.Join("", v.Order)));
    }

    // ── decide_reliability and calibrate_reliability ───────────────────────

    [Fact]
    public void DecideReliabilityMatchesPython()
    {
        foreach (var c in Section("decide"))
            Assert.Equal(Str(c.GetProperty("result")),
                OptionStabilityHook.DecideReliability(c.GetProperty("soft").GetDouble(), Num(c.GetProperty("accept")), Num(c.GetProperty("escalate"))));
    }

    [Theory]
    [MemberData(nameof(CalibrateLabels))]
    public void CalibrateReliabilityMatchesPython(string label)
    {
        var c = Find("calibrate", label);
        var scores = c.GetProperty("scores").EnumerateArray().Select(e => Num(e)!.Value).ToList();
        var correct = c.GetProperty("correct").EnumerateArray().Select(e => e.GetBoolean()).ToList();
        var kwargs = c.GetProperty("kwargs");
        var target = kwargs.TryGetProperty("target_accuracy", out var t) ? Num(t)!.Value : 0.90;
        var maxEscalate = kwargs.TryGetProperty("max_escalate_accuracy", out var m) ? Num(m)!.Value : 1.0 / 3;
        if (c.TryGetProperty("error", out var error))
        {
            var thrown = Assert.Throws<ArgumentException>(() => OptionStabilityHook.CalibrateReliability(scores, correct, target, maxEscalate));
            Assert.Equal(error.GetProperty("text").GetString(), thrown.Message);
            return;
        }
        var got = OptionStabilityHook.CalibrateReliability(scores, correct, target, maxEscalate);
        var want = c.GetProperty("result").EnumerateArray().Select(e => e.GetDouble()).ToList();
        Assert.Equal(want, [got.Accept, got.Escalate]);
    }

    [Fact]
    public void CalibrateReliabilityDoesNotMutateItsEvidence()
    {
        var scores = new List<double> { 0.9, 0.1, 0.5 };
        var correct = new List<bool> { true, false, false };
        Assert.Equal((0.9, 0.5), OptionStabilityHook.CalibrateReliability(scores, correct));
        Assert.Equal([0.9, 0.1, 0.5], scores);
        Assert.Equal([true, false, false], correct);
    }

    [Fact]
    public void CalibratedCutsReplayThroughDecide()
    {
        var cuts = OptionStabilityHook.CalibrateReliability([0.9, 0.9], [true, false]);
        Assert.Equal((1.01, 0.0), cuts);
        Assert.Equal("VERIFY", OptionStabilityHook.DecideReliability(0.9, cuts.Accept, cuts.Escalate));
        Assert.Null(OptionStabilityHook.DecideReliability(0.99, null));
        Assert.Equal("ACCEPT", OptionStabilityHook.DecideReliability(0.0, 0.0, 0.0));
        Assert.Equal("VERIFY", OptionStabilityHook.DecideReliability(1.0, 1.01, 0.0));
    }

    // ── constructor ────────────────────────────────────────────────────────

    private static object? Probes(JsonElement e) => e.ValueKind switch
    {
        JsonValueKind.Null => null,
        JsonValueKind.String => e.GetString(),
        _ => Strings(e),
    };

    private static OptionStabilityHook Build(JsonElement kw)
    {
        double? accept = kw.TryGetProperty("accept", out var a) ? Num(a) : throw new InvalidOperationException("accept is required");
        double? escalate = kw.TryGetProperty("escalate", out var e) ? Num(e) : throw new InvalidOperationException("escalate is required");
        return new OptionStabilityHook(
            accept, escalate,
            probes: kw.TryGetProperty("probes", out var p) ? Probes(p) : null,
            nShuffles: kw.TryGetProperty("n_shuffles", out var n) ? n.GetInt32() : 3,
            relabel: kw.TryGetProperty("relabel", out var r) ? r.GetBoolean() : true,
            renameMaxOptions: kw.TryGetProperty("rename_max_options", out var m) ? m.GetInt32() : 20,
            variants: kw.TryGetProperty("variants", out var v) ? Probes(v) : null,
            seed: kw.TryGetProperty("seed", out var s) ? Str(s) : null);
    }

    [Theory]
    [MemberData(nameof(ConstructorLabels))]
    public void ConstructorMatchesPython(string label)
    {
        var c = Find("constructor", label);
        if (c.TryGetProperty("error", out var error))
        {
            var thrown = Assert.Throws<ArgumentException>(() => Build(c.GetProperty("kwargs")));
            Assert.Equal(error.GetProperty("text").GetString(), thrown.Message);
            return;
        }
        var hook = Build(c.GetProperty("kwargs"));
        var kept = c.GetProperty("kept");
        Assert.Equal(Num(kept.GetProperty("accept")), hook.Accept);
        Assert.Equal(Num(kept.GetProperty("escalate")), hook.Escalate);
        Assert.Equal(kept.GetProperty("probes").ValueKind == JsonValueKind.Null ? null : Strings(kept.GetProperty("probes")), hook.Probes);
        Assert.Equal(kept.GetProperty("n_shuffles").GetInt32(), hook.NShuffles);
        Assert.Equal(kept.GetProperty("relabel").GetBoolean(), hook.Relabel);
        Assert.Equal(kept.GetProperty("rename_max_options").GetInt32(), hook.RenameMaxOptions);
        Assert.Equal(kept.GetProperty("include").ValueKind == JsonValueKind.Null ? null : Strings(kept.GetProperty("include")), hook.Include);
        Assert.Equal(Str(kept.GetProperty("seed")), hook.Seed);
    }

    [Fact]
    public void ConstructorRefusalsAreArgumentExceptionsForBothPythonTypes()
    {
        // Python raises TypeError for a probes/variants value that is neither text nor a sequence; both arrive as ArgumentException.
        Assert.Equal("probes must be a string or sequence of probe names, got int",
            Assert.Throws<ArgumentException>(() => new OptionStabilityHook(0.8, 0.6, probes: 5)).Message);
        Assert.Equal("variants must be a string preset or sequence of names, got float",
            Assert.Throws<ArgumentException>(() => new OptionStabilityHook(0.8, 0.6, variants: 2.5)).Message);
        Assert.Equal("unknown probe types [1]; choose from 'reorder', 'rename'",
            Assert.Throws<ArgumentException>(() => new OptionStabilityHook(0.8, 0.6, probes: new object[] { 1L })).Message);
        Assert.Equal("unknown variant names [1]; choose from ['reversed', 'shuffle1', 'shuffle2', 'shuffle3', 'letters', 'letters_reversed', 'letters_shuffle']",
            Assert.Throws<ArgumentException>(() => new OptionStabilityHook(0.8, 0.6, variants: new object[] { 1L })).Message);
        var hook = new OptionStabilityHook(0.8, 0.6, probes: new[] { "rename", "reorder", "rename" }, variants: new[] { "letters" });
        Assert.Equal(["rename", "reorder"], hook.Probes);
        Assert.Equal(["letters"], hook.Include);
    }

    // ── runs ───────────────────────────────────────────────────────────────

    private static ChoiceQuestion Choice(Question q) => (ChoiceQuestion)q;

    private static string Show(object? value) => PythonFloat.Repr(value);

    // The probe writes NaN as {"$float": "nan"}; a description that is that marker is the number.
    private static object? Fix(object? value) =>
        value is IEnumerable<KeyValuePair<string, object?>> map && map.ToList() is [{ Key: "$float", Value: string text }]
            ? text switch { "nan" => double.NaN, "inf" => double.PositiveInfinity, _ => double.NegativeInfinity }
            : value;

    private static QuestionSet BuildQuestions(JsonElement recorded)
    {
        var built = GoldenData.BuildQuestions(recorded);
        var set = new QuestionSet();
        foreach (var (id, q) in built)
            set[id] = q is ChoiceQuestion c && c.Options.Any(o => !ReferenceEquals(Fix(o.Value), o.Value))
                ? Question.Choice(c.Instructions, c.Options.Select(o => new KeyValuePair<string, object?>(o.Key, Fix(o.Value))))
                : q;
        return set;
    }

    private static void SameQuestions(JsonElement recorded, QuestionSet got)
    {
        var want = recorded.EnumerateObject().ToList();
        Assert.Equal(want.Select(p => p.Name), got.Ids);
        foreach (var p in want)
        {
            var q = got[p.Name];
            var def = p.Value;
            Assert.Equal(def.GetProperty("type").GetString(), q.Type.ToString().ToLowerInvariant());
            Assert.Equal(Show(GoldenData.ToClr(def.GetProperty("instructions"))), Show(q.Instructions));
            if (q is not ChoiceQuestion choice) continue;
            var crit = def.GetProperty("criteria").EnumerateObject().ToList();
            Assert.Equal(crit.Select(o => o.Name), choice.Options.Select(o => o.Key));
            Assert.Equal(crit.Select(o => Show(Fix(GoldenData.ToClr(o.Value)))), choice.Options.Select(o => Show(o.Value)));
        }
    }

    private static LayaResult Result(JsonElement r)
    {
        var order = new List<string>();
        var byId = new Dictionary<string, Answer>(StringComparer.Ordinal);
        foreach (var p in r.GetProperty("answers").EnumerateObject())
        {
            order.Add(p.Name);
            var a = p.Value;
            var action = new ActionInfo(0.5);
            byId[p.Name] = a.GetProperty("type").GetString() switch
            {
                "choice" => new ChoiceAnswer(a.GetProperty("choice").GetString()!,
                    [.. a.GetProperty("probabilities").EnumerateObject().Select(o => new KeyValuePair<string, double>(o.Name, o.Value.GetDouble()))],
                    a.GetProperty("confidence").GetDouble(), a.GetProperty("answer_confidence").GetDouble(), action),
                "score" => new ScoreAnswer(a.GetProperty("score").GetDouble(), [], [], a.GetProperty("confidence").GetDouble(),
                    a.GetProperty("answer_confidence").GetDouble(), action),
                "noul" => new NoulAnswer(a.GetProperty("noul").GetDouble(), a.GetProperty("confidence").GetDouble(),
                    a.GetProperty("answer_confidence").GetDouble(), action),
                var other => throw new InvalidOperationException(other),
            };
        }
        var u = r.GetProperty("usage");
        var usage = new Usage(u.TryGetProperty("input_tokens", out var inTok) ? inTok.GetInt32() : 0,
            u.TryGetProperty("output_tokens", out var outTok) ? outTok.GetInt32() : 0)
        {
            TruncatedQuestions = u.TryGetProperty("truncated_questions", out var tq) ? Strings(tq) : null,
            Options = u.TryGetProperty("options", out var opts)
                ? opts.EnumerateObject().ToDictionary(o => o.Name,
                    o => new OptionUsage(o.Value.GetProperty("total").GetInt32(), o.Value.GetProperty("distinct").GetInt32(),
                        o.Value.GetProperty("tokens_per_option").ValueKind == JsonValueKind.Null ? null : o.Value.GetProperty("tokens_per_option").GetInt32()),
                    StringComparer.Ordinal)
                : null,
        };
        return new LayaResult("fake", order, byId, usage);
    }

    private static List<JsonElement> Items(JsonElement results) =>
        results.ValueKind == JsonValueKind.Object ? [results] : [.. results.EnumerateArray()];

    private static void SameReliability(JsonElement want, ReliabilityInfo? got)
    {
        Assert.NotNull(got);
        Assert.Equal(Strings(want.GetProperty("probes")), got.Probes);
        Assert.Equal(want.GetProperty("option_layout").GetString(), got.OptionLayout);
        Assert.Equal(Str(want.GetProperty("decision")), got.Decision);
        Assert.Equal(Num(want.GetProperty("soft_stability")), got.SoftStability);
        Assert.Equal(Num(want.GetProperty("stability")), got.Stability);
        Assert.Equal(Num(want.GetProperty("rename_stability")), got.RenameStability);
        Assert.Equal(Num(want.GetProperty("reorder_stability")), got.ReorderStability);
        Assert.Equal(want.GetProperty("n_variants").GetInt32(), got.NVariants);
        Assert.Equal(Strings(want.GetProperty("distinct_choices")), got.DistinctChoices);
        Assert.Equal(want.GetProperty("variant_choices").EnumerateObject().Select(p => (p.Name, p.Value.GetString())),
            got.VariantChoices.Select(p => (p.Key, p.Value)));
        Assert.Equal(want.GetProperty("variant_support").EnumerateObject().Select(p => (p.Name, p.Value.GetDouble())),
            got.VariantSupport.Select(p => (p.Key, p.Value)));
    }

    private static void SameResults(JsonElement want, IReadOnlyList<LayaResult> got, string context)
    {
        var items = Items(want);
        Assert.Equal(items.Count, got.Count);
        for (var i = 0; i < items.Count; i++)
        {
            var answers = items[i].GetProperty("answers").EnumerateObject().ToList();
            Assert.True(answers.Select(p => p.Name).SequenceEqual(got[i].Ids), $"{context}: ids of result {i}: want {string.Join(",", answers.Select(p => p.Name))}, got {string.Join(",", got[i].Ids)}");
            foreach (var p in answers)
            {
                var answer = got[i][p.Name];
                var a = p.Value;
                Assert.Equal(a.GetProperty("type").GetString(), answer.Type.ToString().ToLowerInvariant());
                if (answer is not ChoiceAnswer choice)
                {
                    Assert.False(a.TryGetProperty("reliability", out _), context);
                    continue;
                }
                Assert.Equal(a.GetProperty("choice").GetString(), choice.Choice);
                Assert.Equal(a.GetProperty("probabilities").EnumerateObject().Select(o => (o.Name, o.Value.GetDouble())),
                    choice.Probabilities.Select(o => (o.Key, o.Value)));
                if (a.TryGetProperty("reliability", out var rel)) SameReliability(rel, choice.Reliability);
                else Assert.Null(choice.Reliability);
            }

            var u = items[i].GetProperty("usage");
            var usage = got[i].Usage;
            Assert.Equal(u.TryGetProperty("input_tokens", out var inTok) ? inTok.GetInt32() : 0, usage.InputTokens);
            if (u.TryGetProperty("truncated_questions", out var tq)) Assert.Equal(Strings(tq), usage.TruncatedQuestions);
            else Assert.Null(usage.TruncatedQuestions);
            if (u.TryGetProperty("options", out var opts))
            {
                Assert.Equal(opts.EnumerateObject().Select(o => o.Name), usage.Options!.Keys);
                foreach (var o in opts.EnumerateObject())
                {
                    var got1 = usage.Options![o.Name];
                    Assert.Equal(o.Value.GetProperty("total").GetInt32(), got1.Total);
                    Assert.Equal(o.Value.GetProperty("distinct").GetInt32(), got1.Distinct);
                }
            }
            else Assert.Null(usage.Options);
        }
    }

    private static (OptionStabilityHook Hook, List<object?> States, QuestionSet Questions) Setup(JsonElement run)
    {
        var hook = Build(run.GetProperty("ctor"));
        if (run.GetProperty("layout").ValueKind != JsonValueKind.Null) hook.LayoutOverride = run.GetProperty("layout").GetString();
        var states = run.GetProperty("states").EnumerateArray().Select(GoldenData.ToClr).ToList();
        return (hook, states, BuildQuestions(run.GetProperty("questions")));
    }

    private static List<string> Warned(JsonElement run) =>
        [.. run.GetProperty("warnings").EnumerateArray().Select(w => w.GetString()!)];

    [Theory]
    [MemberData(nameof(RunLabels))]
    public void HookRunMatchesPython(string label)
    {
        var run = Find("runs", label);
        var (hook, states, questions) = Setup(run);
        var ctx = new PredictContext(states, questions);

        var warnings = HooksFixture.Warnings(() =>
        {
            if (run.TryGetProperty("start_error", out var error))
            {
                var thrown = Assert.Throws<ArgumentException>(() => hook.OnPredictStart(ctx));
                Assert.Equal(error.GetProperty("text").GetString(), thrown.Message);
                return;
            }
            hook.OnPredictStart(ctx);
        });
        Assert.Equal(Warned(run), warnings);
        if (run.TryGetProperty("start_error", out _))
        {
            Assert.Equal(run.GetProperty("plans_after").GetInt32(), hook.PendingRuns);
            return;
        }

        SameQuestions(run.GetProperty("start_questions"), ctx.Questions);
        var flow = run.GetProperty("flow").GetString();
        if (flow == "none")
        {
            hook.OnPredictEnd(ctx);
            Assert.Null(ctx.Results);
            return;
        }

        ctx.Results = [.. Items(run.GetProperty("results_in")).Select(Result)];
        if (flow == "error")
        {
            hook.OnError(ctx);
            Assert.Equal(run.GetProperty("plans_after_error").GetInt32(), hook.PendingRuns);
        }
        hook.OnPredictEnd(ctx);
        Assert.Equal(run.GetProperty("plans_after").GetInt32(), hook.PendingRuns);
        SameResults(run.GetProperty("results_out"), ctx.Results, label);
    }

    [Theory]
    [MemberData(nameof(EngineRunLabels))]
    public void HookRunMatchesPythonThroughTheEnginesHookDispatch(string label)
    {
        var run = Find("runs", label);
        var (hook, states, questions) = Setup(run);
        if (run.TryGetProperty("start_error", out _)) return;
        var recorded = Items(run.GetProperty("results_in")).Select(Result).ToList();
        QuestionSet? seen = null;
        using var engine = LayaEngine.ForHookDispatch((s, q, _, _) => { seen = q; return recorded; }, hooks: [hook]);

        var results = engine.PredictBatch(states, questions);

        if (seen is not null) SameQuestions(run.GetProperty("start_questions"), seen);
        Assert.Equal(0, hook.PendingRuns);
        SameResults(run.GetProperty("results_out"), results, label);
    }

    // ── lone surrogates ────────────────────────────────────────────────────

    public static TheoryData<string> SurrogateLabels => Labels("surrogates");

    // A UTF-16 string holds the recorded code points as they are (the probe never puts a low surrogate after a high one).
    private static string Text(JsonElement points) => string.Concat(points.EnumerateArray().Select(p => Point(p.GetInt32())));

    private static string Point(int cp) => cp is >= 0xD800 and <= 0xDFFF ? ((char)cp).ToString() : char.ConvertFromUtf32(cp);

    [Theory]
    [MemberData(nameof(SurrogateLabels))]
    public void ALoneSurrogateSeedIsRefusedAsPythonRefusesIt(string label)
    {
        var c = Find("surrogates", label);
        var text = Text(c.GetProperty("points"));
        var kind = c.GetProperty("kind").GetString();
        QuestionSet Asked() => new() { ["ask"] = Question.Choice("where", "north", "south", "east", "west") };
        void Run()
        {
            if (kind == "make_variants")
            {
                var got = OptionStabilityHook.MakeVariants(["north", "south", "east", "west"], text);
                Assert.Equal(c.GetProperty("variants").EnumerateArray().Select(v => v[0].GetString()), got.Select(v => v.Name));
                return;
            }
            var single = kind == "hook_state_single_option";
            var hook = new OptionStabilityHook(0.8, 0.6, seed: kind!.StartsWith("hook_seed", StringComparison.Ordinal) ? text : null);
            var states = kind == "hook_seed_two_states" ? ["a", "b"] : new List<object?> { kind.StartsWith("hook_state", StringComparison.Ordinal) ? text : "x" };
            var questions = single ? new QuestionSet { ["ask"] = Question.Choice("only", "a") } : Asked();
            var ctx = new PredictContext(states, questions);
            hook.OnPredictStart(ctx);
            Assert.Equal(c.GetProperty("questions").EnumerateArray().Select(q => q.GetString()), ctx.Questions.Ids);
        }
        if (c.TryGetProperty("error", out var error))
        {
            var thrown = Assert.Throws<ArgumentException>(Run);
            Assert.Equal(error.GetProperty("type").GetString() + ": " + error.GetProperty("text").GetString(), thrown.Message);
        }
        else Run();
    }

    // ── distinct choices sort by code point ────────────────────────────────

    public static TheoryData<string> SortLabels => Labels("distinct_sort");

    [Theory]
    [MemberData(nameof(SortLabels))]
    public void DistinctChoicesSortByCodePointAsPythonSorts(string label)
    {
        var c = Find("distinct_sort", label);
        var labels = c.GetProperty("labels").EnumerateArray().Select(p => Text(p)).ToList();
        var want = c.GetProperty("sorted").EnumerateArray().Select(p => Text(p));
        Assert.Equal(want, OptionStabilityHook.SortedDistinct(labels));
    }

    // ── the seed of a state that is not text ───────────────────────────────

    private static List<string> RelKeys(object state, string id = "ask")
    {
        var ctx = new PredictContext([state], new QuestionSet { [id] = Question.Choice("where", "north", "east", "south", "west") });
        new OptionStabilityHook(0.8, 0.6).OnPredictStart(ctx);
        return [.. ((ChoiceQuestion)ctx.Questions[id + "::rel2"]).Options.Select(o => o.Key)];
    }

    [Fact]
    public void AStateIsSeededWithItsPythonReprWhateverItsCollectionType()
    {
        // Python on {"a": "b"}, labels north, east, south, west, id ask: rel2 shows east, south, west, north.
        string[] want = ["east", "south", "west", "north"];
        Assert.Equal(want, RelKeys(new OrderedDictionary<string, object?> { ["a"] = "b" }));
        Assert.Equal(want, RelKeys(new Dictionary<string, string> { ["a"] = "b" }));
        Assert.Equal(want, RelKeys(new SortedDictionary<string, string> { ["a"] = "b" }));
        Assert.Equal(want, RelKeys(new List<KeyValuePair<string, object?>> { new("a", "b") }));
        Assert.Equal(RelKeys(new List<object?> { 1L, 2L }), RelKeys(new List<int> { 1, 2 }));
        Assert.Equal(RelKeys(new List<object?> { 1L, 2L }), RelKeys(new[] { 1, 2 }));
        Assert.Equal(RelKeys(new List<object?> { 1L, 2L }), RelKeys(new[] { (byte)1, (byte)2 }.Select(b => (object)b).ToArray()));
        Assert.Equal(RelKeys(new Dictionary<string, object?> { ["k"] = new List<object?> { 1L, 2.5, null, true } }),
            RelKeys(new Dictionary<string, List<object?>> { ["k"] = new() { 1, 2.5f, null, true } }));
        Assert.Equal(RelKeys(new Dictionary<string, object?> { ["k"] = new Dictionary<string, object?> { ["j"] = 3.0 } }),
            RelKeys(new Dictionary<string, Dictionary<string, decimal>> { ["k"] = new() { ["j"] = 3m } }));
    }

    [Fact]
    public void ThePythonReprOfAStateIsWhatSeedsIt()
    {
        Assert.Equal("{'a': 'b'}", OptionStabilityHook.PyRepr(new Dictionary<string, string> { ["a"] = "b" }));
        Assert.Equal("[1, 2]", OptionStabilityHook.PyRepr(new List<int> { 1, 2 }));
        Assert.Equal("[1, 2]", OptionStabilityHook.PyRepr(new[] { 1, 2 }));
        Assert.Equal("{'k': [1, 2.5, None, True, 3.0]}",
            OptionStabilityHook.PyRepr(new Dictionary<string, List<object?>> { ["k"] = new() { 1UL, 2.5f, null, true, 3m } }));
        Assert.Equal("[1, 'x']", OptionStabilityHook.PyRepr((1, "x")));
        Assert.Equal("{'a': 1}", OptionStabilityHook.PyRepr(new List<KeyValuePair<string, object?>> { new("a", 1) }));
        Assert.Equal("{'a': 1}", OptionStabilityHook.PyRepr(new ReadOnlyPairs()));
    }

    // ── identity in the #1493 comparison ───────────────────────────────────

    [Fact]
    public void ADescriptionObjectIsEqualToItselfEvenWhenItIsNaN()
    {
        // Python reuses crit[orig], so a letters rename of {"A": nan, "B": nan} renders the original's own objects and is dropped.
        object nan = double.NaN;
        var hook = new OptionStabilityHook(0.8, 0.6, probes: "rename", variants: new[] { "letters" });
        var ctx = new PredictContext(["x"], new QuestionSet { ["ask"] = Question.Choice("pick", ("A", nan), ("B", nan)) });
        hook.OnPredictStart(ctx);
        Assert.Equal(["ask"], ctx.Questions.Ids);

        // Distinct NaN objects are never equal, so the swapped rename of {"A": nan1, "B": nan2} is a new question.
        var ctx2 = new PredictContext(["x"], new QuestionSet { ["ask"] = Question.Choice("pick", ("A", double.NaN), ("B", double.NaN)) });
        new OptionStabilityHook(0.8, 0.6, probes: "rename", variants: new[] { "letters_reversed" }).OnPredictStart(ctx2);
        Assert.Equal(["ask", "ask::rel1"], ctx2.Questions.Ids);
    }

    // ── what the probe cannot say ──────────────────────────────────────────

    private static LayaResult ChoiceResult(string qid, string choice, params (string Label, double P)[] probs) =>
        new("fake", [qid], new Dictionary<string, Answer>
        {
            [qid] = new ChoiceAnswer(choice, [.. probs.Select(p => new KeyValuePair<string, double>(p.Label, p.P))], 0.7, 0.8, new ActionInfo(0.5)),
        }, new Usage(1, 0));

    [Fact]
    public void TheCallersQuestionsAreNotMutated()
    {
        var hook = new OptionStabilityHook(0.77, 0.61, seed: "s");
        var original = Question.Choice("which", ("a", "first"), ("b", "second"));
        var questions = new QuestionSet { ["q"] = original };
        var ctx = new PredictContext(["x"], questions);
        hook.OnPredictStart(ctx);
        Assert.Equal(1, questions.Count);
        Assert.Same(original, questions["q"]);
        Assert.NotSame(questions, ctx.Questions);
        Assert.Same(original, ctx.Questions["q"]);
        Assert.True(ctx.Questions.Count > 1);
        Assert.All(ctx.Questions.Ids.Skip(1), id => Assert.StartsWith("q::rel", id));
        hook.OnError(ctx);
        Assert.Equal(0, hook.PendingRuns);
    }

    [Fact]
    public void AnAnswerWithoutAReliabilityHasNone()
    {
        var answer = ChoiceResult("q", "a", ("a", 1.0))["q"];
        Assert.Null(answer.AsChoice().Reliability);
    }

    [Fact]
    public void TwoRunsKeepTheirOwnPlans()
    {
        var hook = new OptionStabilityHook(0.77, 0.61, seed: "s");
        var one = new PredictContext(["x"], new QuestionSet { ["q"] = Question.Choice("which", "a", "b", "c") });
        var two = new PredictContext(["y"], new QuestionSet { ["q"] = Question.Choice("which", "a", "b", "c") });
        hook.OnPredictStart(one);
        hook.OnPredictStart(two);
        Assert.Equal(2, hook.PendingRuns);
        hook.OnError(one);
        Assert.Equal(1, hook.PendingRuns);
        hook.OnPredictEnd(two);
        Assert.Equal(0, hook.PendingRuns);
    }

    [Fact]
    public void ARunWithoutQuestionsKeepsNoPlan()
    {
        var hook = new OptionStabilityHook(0.77, 0.61);
        var ctx = new PredictContext(["x"], new QuestionSet());
        hook.OnPredictStart(ctx);
        Assert.Equal(0, hook.PendingRuns);
        ctx.Results = [ChoiceResult("q", "a", ("a", 1.0))];
        hook.OnPredictEnd(ctx);
        Assert.Null(ctx.Results[0]["q"].AsChoice().Reliability);
    }

    [Fact]
    public void ReliabilityIsAttachedToTheRightAnswerOfARealisticResult()
    {
        // Four options, every variant answering "north" with 0.7: stable, soft stability 0.7, so VERIFY under 0.77 / 0.61.
        var hook = new OptionStabilityHook(0.77, 0.61, seed: "s");
        var questions = new QuestionSet { ["ask"] = Question.Choice("where", ("north", "up"), ("south", "down"), ("east", "right"), ("west", "left")) };
        var ctx = new PredictContext(["state"], questions);
        hook.OnPredictStart(ctx);
        var answers = new Dictionary<string, Answer>(StringComparer.Ordinal);
        foreach (var (id, question) in ctx.Questions)
        {
            var options = ((ChoiceQuestion)question).Options;
            var up = options.Single(o => (string?)o.Value == "up").Key;
            var rest = options.Where(o => o.Key != up).Select(o => new KeyValuePair<string, double>(o.Key, 0.3 / 3));
            answers[id] = new ChoiceAnswer(up, [new KeyValuePair<string, double>(up, 0.7), .. rest], 0.5, 0.7, new ActionInfo(0.5));
        }
        ctx.Results = [new LayaResult("fake", [.. ctx.Questions.Ids], answers, new Usage(10, 0))];
        hook.OnPredictEnd(ctx);

        var result = ctx.Results[0];
        Assert.Equal(["ask"], result.Ids);
        var rel = result["ask"].AsChoice().Reliability!;
        Assert.Equal("north", result["ask"].AsChoice().Choice);
        Assert.Equal("VERIFY", rel.Decision);
        Assert.Equal(1.0, rel.Stability);
        Assert.Equal(["north"], rel.DistinctChoices);
        Assert.Equal(8, rel.NVariants);
        Assert.Equal(["reorder", "rename"], rel.Probes);
        Assert.Equal("sequential", rel.OptionLayout);
        Assert.Equal(0.7, rel.SoftStability!.Value, 6);
    }

    // Not a dictionary and not a list: a sequence of pairs.
    // Python's == compares an int with an int or a float exactly: 2**53 + 1 != 2.0**53, and two
    // different ints above 2**53 stay apart even though they round to the same double.
    [Theory]
    [InlineData(9007199254740993UL, 9007199254740992.0, false)]
    [InlineData(9007199254740992UL, 9007199254740992.0, true)]
    [InlineData(18446744073709551615UL, 18446744073709551614UL, false)]
    [InlineData(1UL, true, true)]
    [InlineData(3UL, 3.5, false)]
    public void DescriptionsCompareAsPythonIntsAndFloatsDo(object a, object b, bool equal)
    {
        var pyEq = typeof(OptionStabilityHook).GetMethod("PyEq", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Static)!;
        Assert.Equal(equal, (bool)pyEq.Invoke(null, [a, b])!);
        Assert.Equal(equal, (bool)pyEq.Invoke(null, [b, a])!);
    }

    private sealed class ReadOnlyPairs : IEnumerable<KeyValuePair<string, int>>
    {
        public IEnumerator<KeyValuePair<string, int>> GetEnumerator() { yield return new("a", 1); }
        System.Collections.IEnumerator System.Collections.IEnumerable.GetEnumerator() => GetEnumerator();
    }
}
