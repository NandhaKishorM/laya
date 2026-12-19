using System.Collections.ObjectModel;
using System.Globalization;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace Laya.Tests;

/// <summary>What the structured-decide tests share: recorded JSON read back into typed answers, and JSON compared as Python wrote it.</summary>
internal static class StructuredJson
{
    /// <summary>A recorded number, or one of the strings the dumper uses for the non-finite ones; anything else is "no usable number".</summary>
    internal static double Num(JsonElement value) => value.ValueKind switch
    {
        JsonValueKind.Number => value.GetDouble(),
        JsonValueKind.String => value.GetString() switch
        {
            "nan" => double.NaN,
            "inf" => double.PositiveInfinity,
            "-inf" => double.NegativeInfinity,
            _ => double.NaN,
        },
        _ => double.NaN,
    };

    private static double Field(JsonElement raw, string name) => raw.TryGetProperty(name, out var value) ? Num(value) : double.NaN;

    /// <summary>The typed answer a recorded raw answer stands for, with the gate's verdict if the recording has one.</summary>
    internal static Answer ToAnswer(JsonElement raw)
    {
        var confidence = Field(raw, "confidence");
        var answerConfidence = Field(raw, "answer_confidence");
        var action = new ActionInfo(0.5);
        Answer answer;
        switch (raw.GetProperty("type").GetString())
        {
            case "choice":
            {
                var probs = raw.GetProperty("probabilities").EnumerateObject()
                    .Select(p => new KeyValuePair<string, double>(p.Name, Num(p.Value))).ToList();
                answer = new ChoiceAnswer(raw.GetProperty("choice").GetString()!, probs, confidence, answerConfidence, action);
                break;
            }
            case "score":
            {
                var probs = raw.GetProperty("probabilities").EnumerateObject()
                    .OrderBy(p => int.Parse(p.Name, CultureInfo.InvariantCulture)).Select(p => Num(p.Value)).ToArray();
                answer = new ScoreAnswer(Num(raw.GetProperty("score")),
                                         [.. probs.Select((_, i) => (object?)i.ToString(CultureInfo.InvariantCulture))], probs,
                                         confidence, answerConfidence, action);
                break;
            }
            case "noul":
                answer = new NoulAnswer(Num(raw.GetProperty("noul")), confidence, answerConfidence, action);
                break;
            default:
                throw new InvalidOperationException("not a typed answer");
        }
        var low = raw.TryGetProperty("low_confidence", out var flag) && flag.ValueKind == JsonValueKind.True;
        if (!low && !raw.TryGetProperty("abstention", out _)) return answer;
        return answer.WithGate(low,
            raw.TryGetProperty("abstention", out var state) ? state.GetString()! : GateStates.Abstained,
            raw.TryGetProperty("abstention_threshold", out var threshold) ? Num(threshold) : 0.0);
    }

    internal static IReadOnlyDictionary<string, Answer> ToAnswers(JsonElement answers)
    {
        var map = new Dictionary<string, Answer>(StringComparer.Ordinal);
        foreach (var entry in answers.EnumerateObject()) map[entry.Name] = ToAnswer(entry.Value);
        return new ReadOnlyDictionary<string, Answer>(map);
    }

    /// <summary>A recorded value against a JSON node: same kinds, same members in the same order, numbers by their text.</summary>
    internal static void AssertSame(JsonElement want, JsonNode? got, string at)
    {
        switch (want.ValueKind)
        {
            case JsonValueKind.Null:
                Assert.True(got is null, at + " should be null");
                break;
            case JsonValueKind.True:
            case JsonValueKind.False:
                Assert.True(got is JsonValue v && v.GetValueKind() == want.ValueKind, at + " should be a boolean");
                Assert.Equal(want.GetBoolean(), got!.GetValue<bool>());
                break;
            case JsonValueKind.String:
                Assert.True(got is JsonValue s && s.GetValueKind() == JsonValueKind.String, at + " should be a string");
                Assert.Equal(want.GetString(), got!.GetValue<string>());
                break;
            case JsonValueKind.Number:
                Assert.True(got is JsonValue n && n.GetValueKind() == JsonValueKind.Number, at + " should be a number");
                Assert.Equal(want.GetRawText(), got!.ToJsonString());
                break;
            case JsonValueKind.Array:
                var array = Assert.IsType<JsonArray>(got);
                Assert.Equal(want.GetArrayLength(), array.Count);
                var i = 0;
                foreach (var item in want.EnumerateArray()) AssertSame(item, array[i], $"{at}[{i++}]");
                break;
            case JsonValueKind.Object:
                var obj = Assert.IsType<JsonObject>(got);
                Assert.Equal(want.EnumerateObject().Select(p => p.Name), obj.Select(p => p.Key));
                foreach (var p in want.EnumerateObject()) AssertSame(p.Value, obj[p.Name], $"{at}.{p.Name}");
                break;
            default:
                throw new InvalidOperationException(want.ValueKind.ToString());
        }
    }

    /// <summary>A question as the JSON Python's question dict dumps to.</summary>
    internal static JsonObject ToJson(Question question)
    {
        var obj = new JsonObject
        {
            ["type"] = SequenceBuilder.TypeName(question.Type),
            ["instructions"] = SchemaPlanner.ToNode(question.Instructions),
        };
        switch (question)
        {
            case ChoiceQuestion choice:
                var criteria = new JsonObject();
                foreach (var option in choice.Options) criteria[option.Key] = null;
                obj["criteria"] = criteria;
                break;
            case ScoreQuestion score:
                obj["criteria"] = new JsonArray([.. score.Levels.Select(l => SchemaPlanner.ToNode(l))]);
                break;
        }
        return obj;
    }

    internal static JsonObject ToJson(QuestionSet questions)
    {
        var obj = new JsonObject();
        foreach (var (id, question) in questions) obj[id] = ToJson(question);
        return obj;
    }

    /// <summary>The .NET exception a recorded Python one maps to (the type an exact-type assertion expects).</summary>
    internal static Type ErrorType(string pythonType) => pythonType switch
    {
        "SchemaError" => typeof(LayaSchemaException),
        "ValueError" or "TypeError" => typeof(ArgumentException),
        "OverflowError" => typeof(OverflowException),
        _ => throw new InvalidOperationException(pythonType),
    };

    internal static void AssertThrows(JsonElement error, Func<object?> action)
    {
        var type = ErrorType(error.GetProperty("error_type").GetString()!);
        var thrown = Assert.Throws(type, () => action());
        Assert.Equal(error.GetProperty("error_message").GetString(), thrown.Message);
    }

    internal static JsonNode? Node(JsonElement element) => JsonNode.Parse(element.GetRawText());
}

/// <summary>
/// Model-free tests of structured decisions: Python's own <c>laya/structured.py</c> over the synthetic inputs of
/// <c>tools/structured_cases.py</c> (<c>golden/routing/structured_probe.json</c>): every schema's planned fields,
/// questions and error text, the projection and details of synthetic answers, and the order of the argument checks.
/// </summary>
public sealed class StructuredProbeTests
{
    private static readonly Lazy<JsonDocument> Probe = new(() => RoutingGoldenData.Load("structured_probe.json"));
    private static JsonElement Root => Probe.Value.RootElement;

    public static IEnumerable<object[]> Indices(string section) =>
        Enumerable.Range(0, Root.GetProperty(section).GetArrayLength()).Select(i => new object[] { i });

    public static IEnumerable<object[]> SchemaCases() => Indices("schemas");
    public static IEnumerable<object[]> AnswerCases() => Indices("answers");

    [Fact]
    public void TheLimitsAreThePythonOnes()
    {
        var limits = Root.GetProperty("limits");
        Assert.Equal(LayaStructured.MaxProperties, limits.GetProperty("max_properties").GetInt32());
        Assert.Equal(LayaStructured.MaxOptions, limits.GetProperty("max_options").GetInt32());
        Assert.Equal(LayaStructured.MaxScoreLevels, limits.GetProperty("max_score_levels").GetInt32());
    }

    // ── plan_from_json_schema / questions_from_json_schema ────────────────────

    [Theory]
    [MemberData(nameof(SchemaCases))]
    public void SchemasArePlannedLikePython(int index)
    {
        var want = Root.GetProperty("schemas")[index];
        var label = want.GetProperty("label").GetString();
        var schema = StructuredJson.Node(want.GetProperty("schema"));

        if (want.TryGetProperty("error_type", out _))
        {
            StructuredJson.AssertThrows(want, () => LayaStructured.QuestionsFromJsonSchema(schema));
            return;
        }

        var fields = SchemaPlanner.Plan(SchemaPlanner.FromNode(schema));
        var expected = want.GetProperty("fields").EnumerateArray().ToArray();
        Assert.Equal(expected.Select(f => f.GetProperty("name").GetString()), fields.Select(f => f.Name));
        for (var i = 0; i < expected.Length; i++)
        {
            var at = $"{label}/{fields[i].Name}";
            Assert.Equal(expected[i].GetProperty("kind").GetString(), SequenceBuilder.TypeName(fields[i].Kind));
            var minimum = expected[i].GetProperty("minimum");
            Assert.Equal(minimum.ValueKind == JsonValueKind.Null ? null : minimum.GetRawText(), fields[i].Minimum?.ToString(CultureInfo.InvariantCulture));
            var options = expected[i].GetProperty("options").EnumerateArray().ToArray();
            Assert.Equal(options.Select(o => o[0].GetString()), fields[i].Options.Select(o => o.Label));
            for (var k = 0; k < options.Length; k++)
                StructuredJson.AssertSame(options[k][1], SchemaPlanner.ToNode(fields[i].Options[k].Value), $"{at}.options[{k}]");
        }

        var questions = LayaStructured.QuestionsFromJsonSchema(schema);
        StructuredJson.AssertSame(want.GetProperty("questions"), StructuredJson.ToJson(questions), label!);
    }

    [Theory]
    [MemberData(nameof(SchemaCases))]
    public void DecideReadsAnAcceptedSchemaOnlyIfItIsAnObject(int index)
    {
        var want = Root.GetProperty("schemas")[index];
        if (!want.TryGetProperty("decide_error", out var error)) return;
        var schema = StructuredJson.Node(want.GetProperty("schema"));
        // A null schema is "no schema" to decide, which Python reports before it looks at the value.
        if (schema is null)
        {
            var none = Assert.Throws<ArgumentException>(() => Decisions.Plan(null, null, null));
            Assert.Equal("pass exactly one of schema= or questions=", none.Message);
            return;
        }
        StructuredJson.AssertThrows(error, () => Decisions.Plan(schema, null, null));
    }

    // ── answers_to_json / _details ────────────────────────────────────────────

    [Theory]
    [MemberData(nameof(AnswerCases))]
    public void AnswersAreProjectedLikePython(int index)
    {
        var want = Root.GetProperty("answers")[index];
        var schema = StructuredJson.Node(want.GetProperty("schema"));
        var answers = StructuredJson.ToAnswers(want.GetProperty("answers"));

        if (want.TryGetProperty("values_error", out var error))
        {
            StructuredJson.AssertThrows(error, () => LayaStructured.AnswersToJson(answers, schema));
            return;
        }
        var values = LayaStructured.AnswersToJson(answers, schema);
        StructuredJson.AssertSame(want.GetProperty("values"), values, "values");
    }

    [Theory]
    [MemberData(nameof(AnswerCases))]
    public void DetailsAreBuiltLikePython(int index)
    {
        var want = Root.GetProperty("answers")[index];
        if (want.TryGetProperty("details_error", out _)) throw new InvalidOperationException("no case expects _details to fail");
        var answers = StructuredJson.ToAnswers(want.GetProperty("answers"));
        var usage = want.GetProperty("usage");
        var routing = want.GetProperty("routing");
        var route = routing.ValueKind == JsonValueKind.Null ? null
            : new RouteDecision(LayaRouter.NormaliseName(routing.GetProperty("model").GetString()!),
                                routing.GetProperty("reason").GetString()!, null, null);

        var got = DecisionResult.Create([],
            answers, new Usage(usage.GetProperty("input_tokens").GetInt32(), usage.GetProperty("output_tokens").GetInt32()), route);

        var details = want.GetProperty("details");
        Assert.Equal(answers.Keys, got.Answers.Keys);
        Assert.Equal(usage.GetProperty("input_tokens").GetInt32(), got.Usage.InputTokens);
        Assert.Equal(route, got.Routing);

        var confidence = details.GetProperty("confidence");
        Assert.Equal(confidence.EnumerateObject().Select(p => p.Name), got.Confidence.Keys);
        foreach (var p in confidence.EnumerateObject()) Assert.Equal(StructuredJson.Num(p.Value), got.Confidence[p.Name]);

        var answerConfidence = details.GetProperty("answer_confidence");
        Assert.Equal(answerConfidence.EnumerateObject().Select(p => p.Name), got.AnswerConfidence.Keys);
        foreach (var p in answerConfidence.EnumerateObject())
            Assert.Equal(p.Value.ValueKind == JsonValueKind.Null ? (double?)null : StructuredJson.Num(p.Value), got.AnswerConfidence[p.Name]);

        var probabilities = details.GetProperty("probabilities");
        Assert.Equal(probabilities.EnumerateObject().Select(p => p.Name), got.Probabilities.Keys);
        foreach (var p in probabilities.EnumerateObject())
        {
            Assert.Equal(p.Value.EnumerateObject().Select(q => q.Name), got.Probabilities[p.Name].Keys);
            foreach (var q in p.Value.EnumerateObject())
                Assert.Equal(StructuredJson.Num(q.Value), got.Probabilities[p.Name][q.Name]);
        }
    }

    // ── the order in which decide checks its arguments ────────────────────────

    public static IEnumerable<object[]> ErrorOrderCases() => Indices("error_order");

    [Theory]
    [MemberData(nameof(ErrorOrderCases))]
    public void DecideChecksItsArgumentsInPythonsOrder(int index)
    {
        var want = Root.GetProperty("error_order")[index];
        var args = want.GetProperty("args");
        var batch = want.GetProperty("kind").GetString() == "decide_batch";
        // The states of a batch are a list in this SDK, and a state is anything: a string, a list or null replays.
        if (batch && args.GetProperty("states").ValueKind is not (JsonValueKind.Array or JsonValueKind.Null)) return;
        var (schema, questions, options) = DecideArguments(args);

        var thrown = Assert.ThrowsAny<ArgumentException>(() =>
        {
            using var router = new LayaRouter(null, _ => throw new InvalidOperationException("no checkpoint is built before an argument is refused"));
            if (batch)
            {
                var states = args.GetProperty("states").ValueKind == JsonValueKind.Null
                    ? null : args.GetProperty("states").EnumerateArray().Select(GoldenData.ToClr).ToList();
                router.DecideBatchDetailed(states!, schema, questions, options: BatchOptionsOf(args));
            }
            else
                router.DecideDetailed(GoldenData.ToClr(args.GetProperty("state")), schema, questions, options: options);
        });

        // Python's router names the media keywords it also accepts; this SDK has none, and says what it takes (the text
        // is the one Router.Predict has always had here, see TheRouterChecksStateAndQuestionsBeforeTheThreshold).
        Assert.Equal(want.GetProperty("error_message").GetString()!.Replace(" (or image=, audio=, video=)", "", StringComparison.Ordinal), thrown.Message);
        var type = want.GetProperty("error_type").GetString();
        if (type == "TypeError" && thrown is ArgumentNullException) return;
        Assert.Equal(StructuredJson.ErrorType(type!), thrown.GetType());
    }

    internal static (JsonNode? Schema, QuestionSet? Questions, LayaPredictOptions Options) DecideArguments(JsonElement args) =>
        (args.TryGetProperty("schema", out var schema) ? StructuredJson.Node(schema) : null,
         args.TryGetProperty("questions", out var questions) ? GoldenData.BuildQuestions(questions) : null,
         new LayaPredictOptions
         {
             MinConfidence = ConfidenceGateTests.MinConfidenceIn(args),
             MaxLen = CallOptions.Budget(args, "max_len"),
             HeadMaxLen = CallOptions.Budget(args, "head_max_len"),
         });

    internal static LayaBatchOptions BatchOptionsOf(JsonElement args) => new()
    {
        BatchSize = args.TryGetProperty("batch_size", out var size) && size.ValueKind == JsonValueKind.Number ? size.GetInt32() : null,
        SortByLength = args.TryGetProperty("sort_by_length", out var sort) && sort.ValueKind == JsonValueKind.True,
        MinConfidence = ConfidenceGateTests.MinConfidenceIn(args),
        MaxLen = CallOptions.Budget(args, "max_len"),
        HeadMaxLen = CallOptions.Budget(args, "head_max_len"),
    };
}
