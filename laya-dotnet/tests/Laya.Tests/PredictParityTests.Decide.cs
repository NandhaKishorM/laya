using System.Text.Json;
using System.Text.Json.Nodes;

namespace Laya.Tests;

public sealed partial class PredictParityTests
{
    private static bool IsDecideKind(GoldenCaseInfo info) => info.Kind is "decide" or "decide_batch";

    // The structured decide cases are replayed on the fused layout only; the split layout's subset lists no decide case.
    public static IEnumerable<object[]> DecideSuccessCases() =>
        from checkpoint in TestArtifacts.ParityCheckpoints
        where GoldenData.For(checkpoint).Available
        from info in GoldenData.For(checkpoint).Index.Where(i => IsDecideKind(i) && !i.ExpectsError)
        select new object[] { checkpoint, info };

    public static IEnumerable<object[]> DecideErrorCases() =>
        from checkpoint in TestArtifacts.ParityCheckpoints
        where GoldenData.For(checkpoint).Available
        from info in GoldenData.For(checkpoint).Index.Where(i => IsDecideKind(i) && i.ExpectsError)
        select new object[] { checkpoint, info };

    private static (JsonNode? Schema, QuestionSet? Questions) DecideInputs(JsonElement root) =>
        (root.TryGetProperty("schema", out var schema) ? StructuredJson.Node(schema) : null,
         root.TryGetProperty("questions", out var questions) ? GoldenData.BuildQuestions(questions) : null);

    [Theory]
    [MemberData(nameof(DecideSuccessCases))]
    public void ReproducesDecideCases(LayaCheckpoint checkpoint, GoldenCaseInfo info)
    {
        using var doc = GoldenData.For(checkpoint).Load(info);
        var root = doc.RootElement;
        var engine = fixture.RequireFor(checkpoint, root);
        var (schema, questions) = DecideInputs(root);
        var details = root.GetProperty("details").GetBoolean();
        var want = root.GetProperty("result");
        var label = $"{checkpoint}/{info.Name}";

        if (info.Kind == "decide")
        {
            var state = GoldenData.ToClr(root.GetProperty("state"));
            var options = CallOptions.Predict(root);
            if (details) AssertDecision(want, engine.DecideDetailed(state, schema, questions, options), schema is not null, label);
            else if (schema is not null) StructuredJson.AssertSame(want, engine.Decide(state, schema, options), label);
            else AssertRawAnswers(want, engine.Decide(state, questions!, options), label);
        }
        else
        {
            var states = BatchStates(root);
            var options = BatchOptions(root.GetProperty("options"));
            var expected = want.EnumerateArray().ToArray();
            if (details)
            {
                var got = engine.DecideBatchDetailed(states, schema, questions, options);
                Assert.Equal(expected.Length, got.Count);
                for (var s = 0; s < expected.Length; s++) AssertDecision(expected[s], got[s], schema is not null, $"{label}[{s}]");
            }
            else if (schema is not null)
            {
                var got = engine.DecideBatch(states, schema, options);
                Assert.Equal(expected.Length, got.Count);
                for (var s = 0; s < expected.Length; s++) StructuredJson.AssertSame(expected[s], got[s], $"{label}[{s}]");
            }
            else
            {
                var got = engine.DecideBatch(states, questions!, options);
                Assert.Equal(expected.Length, got.Count);
                for (var s = 0; s < expected.Length; s++) AssertRawAnswers(expected[s], got[s], $"{label}[{s}]");
            }
        }
    }

    [Theory]
    [MemberData(nameof(DecideErrorCases))]
    public void RefusesWhatPythonsDecideRefuses(LayaCheckpoint checkpoint, GoldenCaseInfo info)
    {
        using var doc = GoldenData.For(checkpoint).Load(info);
        var root = doc.RootElement;
        var engine = fixture.RequireFor(checkpoint, root);
        var (schema, questions) = DecideInputs(root);

        var error = Assert.ThrowsAny<ArgumentException>(() =>
        {
            if (info.Kind == "decide")
                engine.DecideDetailed(GoldenData.ToClr(root.GetProperty("state")), schema, questions, CallOptions.Predict(root));
            else
                engine.DecideBatchDetailed(BatchStates(root), schema, questions, BatchOptions(root.GetProperty("options")));
        });

        // ArgumentException appends the parameter name, so the recorded text is a prefix of the message.
        Assert.StartsWith(root.GetProperty("error_message").GetString()!, error.Message, StringComparison.Ordinal);
        Assert.Equal(root.GetProperty("error_type").GetString() == "SchemaError", error is LayaSchemaException);
        Assert.Equal(root.GetProperty("error_type").GetString() == "TypeError", error is ArgumentNullException);
    }

    internal static void AssertRawAnswers(JsonElement want, IReadOnlyDictionary<string, Answer> got, string where)
    {
        Assert.Equal([.. want.EnumerateObject().Select(p => p.Name)], got.Keys);
        foreach (var entry in want.EnumerateObject())
        {
            var at = $"{where}/{entry.Name}";
            var answer = got[entry.Name];
            Assert.Equal(entry.Value.GetProperty("type").GetString(), SequenceBuilder.TypeName(answer.Type));
            AssertClose(entry.Value.GetProperty("confidence").GetDouble(), answer.Confidence, ProbTolerance, $"{at}.confidence");
            AssertClose(entry.Value.GetProperty("answer_confidence").GetDouble(), answer.AnswerConfidence, ProbTolerance, $"{at}.answer_confidence");
            ConfidenceGateTests.AssertGateFields(entry.Value, answer, at);
            switch (answer.Type)
            {
                case QuestionType.Choice: AssertChoice(entry.Value, answer.AsChoice(), at); break;
                case QuestionType.Score: AssertScore(entry.Value, answer.AsScore(), at); break;
                default: AssertClose(entry.Value.GetProperty("noul").GetDouble(), answer.AsNoul().Probability, ProbTolerance, at); break;
            }
        }
    }

    internal static void AssertDecision(JsonElement want, DecisionResult got, bool schemaMode, string where)
    {
        // With questions Python's values are the raw answers (`values = dict(answers)`): the keys here, the content in Answers.
        if (schemaMode) StructuredJson.AssertSame(want.GetProperty("values"), got.Values, where + ".values");
        else Assert.Equal([.. want.GetProperty("values").EnumerateObject().Select(p => p.Name)], got.Values.Select(p => p.Key));
        AssertRawAnswers(want.GetProperty("answers"), got.Answers, where);
        Assert.Equal(want.GetProperty("usage").GetProperty("input_tokens").GetInt32(), got.Usage.InputTokens);
        Assert.Null(got.Routing);

        foreach (var p in want.GetProperty("confidence").EnumerateObject())
            AssertClose(p.Value.GetDouble(), got.Confidence[p.Name], ProbTolerance, $"{where}.confidence[{p.Name}]");
        foreach (var p in want.GetProperty("answer_confidence").EnumerateObject())
        {
            if (p.Value.ValueKind == JsonValueKind.Null) Assert.Null(got.AnswerConfidence[p.Name]);
            else AssertClose(p.Value.GetDouble(), got.AnswerConfidence[p.Name]!.Value, ProbTolerance, $"{where}.answer_confidence[{p.Name}]");
        }
        var probabilities = want.GetProperty("probabilities");
        Assert.Equal([.. probabilities.EnumerateObject().Select(p => p.Name)], got.Probabilities.Keys);
        foreach (var p in probabilities.EnumerateObject())
        {
            Assert.Equal([.. p.Value.EnumerateObject().Select(q => q.Name)], got.Probabilities[p.Name].Keys);
            foreach (var q in p.Value.EnumerateObject())
                AssertClose(q.Value.GetDouble(), got.Probabilities[p.Name][q.Name], ProbTolerance, $"{where}.probabilities[{p.Name}][{q.Name}]");
        }
    }
}
