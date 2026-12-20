using System.Text.Json;
using System.Text.Json.Nodes;

namespace Laya.Tests;

/// <summary>
/// <c>LayaRouter.Decide</c> and <c>DecideBatch</c> against Python's <c>Router.decide</c> / <c>decide_batch</c> over stub agents
/// (<c>golden/routing/structured_probe.json</c>, section <c>router</c>): what each checkpoint received and what came back. The
/// stub answers are the recorded ones, so no rule is re-derived here. Plus the API-shape errors Python has no call for.
/// </summary>
public sealed class StructuredRouterTests
{
    private sealed record Call(
        string Model, string Entry, string?[] States, string? Lang, int? MaxLen, int? HeadMaxLen, int? BatchSize, bool Sorted);

    private sealed class Stub(string name, List<Call> log, Dictionary<string, JsonElement> answers, bool hasLangTemperatures)
        : ILayaCallPredictor, ILayaBatchPredictor, ILayaLangTemperatures
    {
        public bool HasLangTemperatures => hasLangTemperatures;

        private LayaResult Answered(object? state)
        {
            var text = (string)state!;
            var byId = new Dictionary<string, Answer>(StringComparer.Ordinal);
            var order = new List<string>();
            foreach (var entry in answers[text].EnumerateObject())
            {
                order.Add(entry.Name);
                byId[entry.Name] = StructuredJson.ToAnswer(entry.Value);
            }
            return new LayaResult(name, order, byId, new Usage(text.Length, 0));
        }

        public LayaResult Predict(object? state, QuestionSet questions) => Predict(state, questions, null);

        public LayaResult Predict(object? state, QuestionSet questions, LayaPredictOptions? options)
        {
            log.Add(new(name, "system_one", [(string?)state], options?.Lang, options?.MaxLen, options?.HeadMaxLen, null, false));
            return Answered(state);
        }

        public IReadOnlyList<LayaResult> PredictBatch(
            IReadOnlyList<object?> states, QuestionSet questions, LayaBatchOptions? options = null)
        {
            log.Add(new(name, "predict_batch", [.. states.Cast<string?>()], options?.Lang, options?.MaxLen, options?.HeadMaxLen,
                        options?.BatchSize, options?.SortByLength ?? false));
            return [.. states.Select(Answered)];
        }
    }

    private static readonly Lazy<JsonDocument> Probe = new(() => RoutingGoldenData.Load("structured_probe.json"));
    private static JsonElement Section => Probe.Value.RootElement.GetProperty("router");

    public static IEnumerable<object[]> Cases() =>
        Enumerable.Range(0, Section.GetArrayLength()).Select(i => new object[] { i });

    private static LayaRouter RouterOver(List<Call> log, JsonElement recorded)
    {
        var answers = recorded.TryGetProperty("stub_answers", out var stubbed)
            ? stubbed.EnumerateObject().ToDictionary(p => p.Name, p => p.Value, StringComparer.Ordinal)
            : [];
        var has = recorded.GetProperty("has_lang_temperatures");
        return new LayaRouter(null, checkpoint =>
        {
            var name = LayaOptions.CheckpointSubfolder(checkpoint);
            return new Stub(name, log, answers, has.GetProperty(name).GetBoolean());
        });
    }

    private static string? Str(JsonElement obj, string name) =>
        obj.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.String ? v.GetString() : null;

    private static int? Int(JsonElement obj, string name) =>
        obj.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.Number ? v.GetInt32() : null;

    private static void AssertAnswers(JsonElement want, IReadOnlyDictionary<string, Answer> got, string at)
    {
        Assert.Equal(want.EnumerateObject().Select(p => p.Name), got.Keys);
        foreach (var entry in want.EnumerateObject())
        {
            var answer = got[entry.Name];
            Assert.Equal(entry.Value.GetProperty("type").GetString(), SequenceBuilder.TypeName(answer.Type));
            Assert.Equal(StructuredJson.Num(entry.Value.GetProperty("confidence")), answer.Confidence);
            Assert.Equal(StructuredJson.Num(entry.Value.GetProperty("answer_confidence")), answer.AnswerConfidence);
            ConfidenceGateTests.AssertGateFields(entry.Value, answer, $"{at}/{entry.Name}");
        }
    }

    private static void AssertItem(
        JsonElement want, bool schemaMode, JsonObject? values, IReadOnlyDictionary<string, Answer>? raw, DecisionResult? details, string at)
    {
        if (details is not null)
        {
            // With questions, Python's values are the raw answers (`dict(answers)`): the same keys, in answer order.
            if (!schemaMode) Assert.Equal(details.Answers.Keys, details.Values.Select(p => p.Key));
            else StructuredJson.AssertSame(want.GetProperty("values"), details.Values, at + ".values");
            AssertAnswers(want.GetProperty("answers"), details.Answers, at);
            foreach (var p in want.GetProperty("confidence").EnumerateObject())
                Assert.Equal(StructuredJson.Num(p.Value), details.Confidence[p.Name]);
            foreach (var p in want.GetProperty("answer_confidence").EnumerateObject())
                Assert.Equal(p.Value.ValueKind == JsonValueKind.Null ? (double?)null : StructuredJson.Num(p.Value), details.AnswerConfidence[p.Name]);
            foreach (var p in want.GetProperty("probabilities").EnumerateObject())
            {
                Assert.Equal(p.Value.EnumerateObject().Select(q => q.Name), details.Probabilities[p.Name].Keys);
                foreach (var q in p.Value.EnumerateObject()) Assert.Equal(StructuredJson.Num(q.Value), details.Probabilities[p.Name][q.Name]);
            }
            Assert.Equal(want.GetProperty("usage").GetProperty("input_tokens").GetInt32(), details.Usage.InputTokens);
            var routing = want.GetProperty("routing");
            Assert.Equal(Str(routing, "model"), LayaOptions.CheckpointSubfolder(details.Routing!.Model));
            Assert.Equal(Str(routing, "reason"), details.Routing.Reason);
        }
        else if (values is not null) StructuredJson.AssertSame(want, values, at);
        else AssertAnswers(want, raw!, at);
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void RouterDecideHandsTheCheckpointsAndReturnsWhatPythonsRouterDoes(int index)
    {
        var want = Section[index];
        var args = want.GetProperty("args");
        var batch = want.GetProperty("kind").GetString() == "decide_batch";
        var details = args.TryGetProperty("return_details", out var flag) && flag.ValueKind == JsonValueKind.True;
        var log = new List<Call>();
        using var router = RouterOver(log, want);
        var (schema, questions, options) = StructuredProbeTests.DecideArguments(args);
        var guess = Str(args, "lang_guess") is { } code ? LangGuess.FromCode(code) : null;
        var model = Str(args, "model");
        var task = Str(args, "task");
        var lang = Str(args, "lang");

        var result = want.GetProperty("result");
        if (batch)
        {
            var states = args.GetProperty("states").EnumerateArray().Select(GoldenData.ToClr).ToList();
            var batchOptions = StructuredProbeTests.BatchOptionsOf(args);
            var expected = result.EnumerateArray().ToArray();
            if (details)
            {
                var got = router.DecideBatchDetailed(states, schema, questions, model, task, lang, guess, batchOptions);
                Assert.Equal(expected.Length, got.Count);
                for (var i = 0; i < got.Count; i++) AssertItem(expected[i], schema is not null, null, null, got[i], $"[{i}]");
            }
            else if (schema is not null)
            {
                var got = router.DecideBatch(states, schema, model, task, lang, guess, batchOptions);
                Assert.Equal(expected.Length, got.Count);
                for (var i = 0; i < got.Count; i++) AssertItem(expected[i], true, got[i], null, null, $"[{i}]");
            }
            else
            {
                var got = router.DecideBatch(states, questions!, model, task, lang, guess, batchOptions);
                Assert.Equal(expected.Length, got.Count);
                for (var i = 0; i < got.Count; i++) AssertItem(expected[i], false, null, got[i], null, $"[{i}]");
            }
        }
        else
        {
            var state = GoldenData.ToClr(args.GetProperty("state"));
            if (details) AssertItem(result, schema is not null, null, null, router.DecideDetailed(state, schema, questions, model, task, lang, guess, options), "decide");
            else if (schema is not null) AssertItem(result, true, router.Decide(state, schema, model, task, lang, guess, options), null, null, "decide");
            else AssertItem(result, false, null, router.Decide(state, questions!, model, task, lang, guess, options), null, "decide");
        }

        var calls = want.GetProperty("calls").EnumerateArray().ToArray();
        Assert.Equal(
            calls.Select(c => (Text(c.GetProperty("model")), Text(c.GetProperty("entry")),
                string.Join('\u0001', c.GetProperty("states").EnumerateArray().Select(Text)), Str(c.GetProperty("kwargs"), "lang"),
                Int(c.GetProperty("kwargs"), "max_len"), Int(c.GetProperty("kwargs"), "head_max_len"),
                Int(c.GetProperty("kwargs"), "batch_size"),
                c.GetProperty("kwargs").TryGetProperty("sort_by_length", out var sorted) && sorted.ValueKind == JsonValueKind.True)),
            log.Select(c => (c.Model, c.Entry, string.Join('\u0001', c.States), c.Lang, c.MaxLen, c.HeadMaxLen, c.BatchSize, c.Sorted)));
    }

    private static string Text(JsonElement element) => element.GetString()!;

    // ── guards that have no Python call to be tested against ───────────────────

    private static readonly QuestionSet Questions = new() { ["q"] = Question.Noul("Is it?") };

    [Fact]
    public void ARouterRefusesALanguageInTheBatchOptionsItAlreadyTakesAsAnArgument()
    {
        using var router = RouterOver([], Section[0]);
        var error = Assert.Throws<ArgumentException>(() =>
            router.DecideBatch(["x"], Questions, options: new LayaBatchOptions { Lang = "de" }));
        Assert.Contains("lang argument", error.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void ARouterRefusesALanguageInThePredictOptionsItAlreadyTakesAsAnArgument()
    {
        using var router = RouterOver([], Section[0]);
        var error = Assert.Throws<ArgumentException>(() =>
            router.Decide("x", Questions, options: new LayaPredictOptions { Lang = "de" }));
        Assert.Contains("lang argument", error.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void DetailsOfAQuestionsDecisionHoldTheRawAnswersAsValues()
    {
        var recorded = Section.EnumerateArray().First(c => c.GetProperty("label").GetString() == "decide with questions and details");
        using var router = RouterOver([], recorded);
        var (_, questions, _) = StructuredProbeTests.DecideArguments(recorded.GetProperty("args"));
        var state = recorded.GetProperty("args").GetProperty("state").GetString();
        var details = router.DecideDetailed(state, null, questions);
        Assert.Equal(details.Answers.Keys, details.Values.Select(p => p.Key));
    }
}
