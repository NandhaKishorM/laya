using System.Text.Json.Nodes;

namespace Laya.Tests;

/// <summary>
/// The shape of the structured-decision API where Python's call has no counterpart: the JSON node types a schema may
/// arrive as, the answers a caller supplies, and the arguments a typed signature adds a check for.
/// </summary>
public sealed class StructuredApiTests
{
    private static JsonNode Parse(string json) => JsonNode.Parse(json)!;

    private sealed class Silent : ILayaCallPredictor, ILayaBatchPredictor
    {
        public LayaResult Predict(object? state, QuestionSet questions) => throw new InvalidOperationException("not reached");
        public LayaResult Predict(object? state, QuestionSet questions, LayaPredictOptions? options) => throw new InvalidOperationException("not reached");
        public IReadOnlyList<LayaResult> PredictBatch(IReadOnlyList<object?> states, QuestionSet questions, LayaBatchOptions? options = null) =>
            throw new InvalidOperationException("not reached");
    }

    private static LayaRouter Router() => new(null, _ => new Silent());

    [Fact]
    public void ASchemaErrorIsAnArgumentExceptionCarryingPythonsText()
    {
        var error = Assert.Throws<LayaSchemaException>(() => LayaStructured.QuestionsFromJsonSchema(Parse("""{"properties": {}}""")));
        Assert.IsAssignableFrom<ArgumentException>(error);
        Assert.Equal("'properties' must be a non-empty object", error.Message);
    }

    [Fact]
    public void ANullSchemaIsNotAJsonSchemaObject()
    {
        var error = Assert.Throws<LayaSchemaException>(() => LayaStructured.QuestionsFromJsonSchema(null));
        Assert.Equal("expected a JSON schema object, got NoneType", error.Message);
        Assert.Throws<LayaSchemaException>(() => LayaStructured.AnswersToJson(new Dictionary<string, Answer>(), null));
    }

    [Fact]
    public void ANumberKeepsTheKindItsTextGaveIt()
    {
        // Integers and floats are told apart by the text (json.loads), so a bound written 3.0 is a float and is refused.
        var scale = LayaStructured.QuestionsFromJsonSchema(Parse("""{"properties": {"x": {"type": "integer", "minimum": 1, "maximum": 3}}}"""));
        Assert.Equal(["1", "2", "3"], Assert.IsType<ScoreQuestion>(scale["x"]).Levels);
        var error = Assert.Throws<LayaSchemaException>(() =>
            LayaStructured.QuestionsFromJsonSchema(Parse("""{"properties": {"x": {"type": "integer", "minimum": 1, "maximum": 3.0}}}""")));
        Assert.Equal("properties.x: a numeric field needs integer 'minimum' and 'maximum' to become a score", error.Message);
    }

    [Fact]
    public void ANodeBuiltInCodeIsReadByItsClrType()
    {
        var ints = new JsonObject
        {
            ["properties"] = new JsonObject { ["x"] = new JsonObject { ["type"] = "integer", ["minimum"] = 1, ["maximum"] = 2 } },
        };
        var question = Assert.IsType<ScoreQuestion>(LayaStructured.QuestionsFromJsonSchema(ints)["x"]);
        Assert.Equal(["1", "2"], question.Levels);

        var floats = new JsonObject
        {
            ["properties"] = new JsonObject { ["x"] = new JsonObject { ["enum"] = new JsonArray(1, 2.0, 2.5, 3L, 4.25f, 5.5m) } },
        };
        var choice = Assert.IsType<ChoiceQuestion>(LayaStructured.QuestionsFromJsonSchema(floats)["x"]);
        Assert.Equal(["1", "2.0", "2.5", "3", "4.25", "5.5"], choice.Labels);
    }

    [Fact]
    public void ChoiceValuesComeBackAsFreshCopies()
    {
        var schema = Parse("""{"properties": {"x": {"enum": [{"a": [1, 2.0]}, "y"]}}}""");
        var answers = new Dictionary<string, Answer>
        {
            ["x"] = new ChoiceAnswer("{'a': [1, 2.0]}", [new("{'a': [1, 2.0]}", 0.9), new("y", 0.1)], 0.5, 0.9, new ActionInfo(0.5)),
        };

        var first = LayaStructured.AnswersToJson(answers, schema);
        first["x"]!["a"]![0] = 99;
        var second = LayaStructured.AnswersToJson(answers, schema);

        Assert.Equal("""{"x":{"a":[1,2.0]}}""", second.ToJsonString());
    }

    [Fact]
    public void AnAnswersResultOverloadReadsTheResultsAnswers()
    {
        var schema = Parse("""{"properties": {"ok": {"type": "boolean"}}}""");
        var answers = new Dictionary<string, Answer> { ["ok"] = new NoulAnswer(0.75, 0.75, 0.75, new ActionInfo(0.5)) };
        var result = new LayaResult("m", ["ok"], answers, new Usage(1, 0));

        Assert.Equal("""{"ok":true}""", LayaStructured.AnswersToJson(result, schema).ToJsonString());
        Assert.Throws<ArgumentNullException>(() => LayaStructured.AnswersToJson((LayaResult)null!, schema));
        Assert.Throws<ArgumentNullException>(() => LayaStructured.AnswersToJson((IReadOnlyDictionary<string, Answer>)null!, schema));
    }

    // Python #1697 (`_answer_number`): a non-finite payload is no usable answer. null / list / string / non-dict payloads are
    // n/a here, answers are typed.
    private static readonly double[] NonFinite = [double.NaN, double.PositiveInfinity, double.NegativeInfinity];

    public static IEnumerable<object[]> NonFiniteValues() => NonFinite.Select(v => new object[] { v });

    private static string Project(string schema, Answer answer) =>
        LayaStructured.AnswersToJson(new Dictionary<string, Answer> { ["f"] = answer }, Parse(schema)).ToJsonString();

    private const string NoulSchema = """{"properties": {"f": {"type": "boolean"}}}""";
    private const string ScoreSchema = """{"properties": {"f": {"type": "integer", "minimum": 0, "maximum": 2}}}""";

    private static ScoreAnswer Score(double score, params double[] probabilities) =>
        new(score, [null, null, null], probabilities, 0.5, 0.5, new ActionInfo(0.5));

    [Theory]
    [MemberData(nameof(NonFiniteValues))]
    public void ANonFiniteNoulIsOmitted(double value) =>
        Assert.Equal("{}", Project(NoulSchema, new NoulAnswer(value, 0.5, 0.5, new ActionInfo(0.5))));

    [Fact]
    public void AFiniteNoulStillProjects()
    {
        Assert.Equal("""{"f":true}""", Project(NoulSchema, new NoulAnswer(0.5, 0.5, 0.5, new ActionInfo(0.5))));
        Assert.Equal("""{"f":false}""", Project(NoulSchema, new NoulAnswer(0.25, 0.5, 0.5, new ActionInfo(0.5))));
    }

    [Theory]
    [MemberData(nameof(NonFiniteValues))]
    public void ANonFiniteScoreWithoutProbabilitiesIsOmitted(double value) =>
        Assert.Equal("{}", Project(ScoreSchema, Score(value)));

    [Theory]
    [MemberData(nameof(NonFiniteValues))]
    public void ANonFiniteProbabilityWeightOmitsTheWholeScoreField(double value)
    {
        Assert.Equal("{}", Project(ScoreSchema, Score(1.0, value, 0.7, 0.3)));
        Assert.Equal("{}", Project(ScoreSchema, Score(1.0, 0.2, value, 0.8)));
        Assert.Equal("{}", Project(ScoreSchema, Score(1.0, 0.2, 0.3, value)));
    }

    [Theory]
    [MemberData(nameof(NonFiniteValues))]
    public void ANonFiniteWeightAmongTheReportedChoiceLevelsOmitsTheField(double value)
    {
        // A non-finite weight under a key that is no level (a label) is not a candidate and does not count.
        Assert.Equal("""{"f":2}""", Project(ScoreSchema, Keyed(("high", value), ("1", 0.2), ("2", 0.8))));
        Assert.Equal("{}", Project(ScoreSchema, Keyed(("1", 0.2), ("2", value))));
    }

    [Fact]
    public void FiniteScoresStillProject()
    {
        Assert.Equal("""{"f":1}""", Project(ScoreSchema, Score(1.0, 0.2, 0.7, 0.1)));
        Assert.Equal("""{"f":2}""", Project(ScoreSchema, Score(1.6)));
    }

    [Theory]
    [MemberData(nameof(NonFiniteValues))]
    public void DetailsReportANonFiniteConfidenceAsZero(double value)
    {
        var answers = new Dictionary<string, Answer> { ["f"] = new NoulAnswer(0.75, value, 0.5, new ActionInfo(0.5)) };
        var details = DecisionResult.Create(new JsonObject(), answers, new Usage(1, 0), null);
        Assert.Equal(0.0, details.Confidence["f"]);
    }

    [Theory]
    [MemberData(nameof(NonFiniteValues))]
    public void DetailsReportANonFiniteNoulAsZero(double value)
    {
        var answers = new Dictionary<string, Answer> { ["f"] = new NoulAnswer(value, 0.5, 0.5, new ActionInfo(0.5)) };
        var details = DecisionResult.Create(new JsonObject(), answers, new Usage(1, 0), null);
        Assert.Equal(1.0, details.Probabilities["f"]["false"]);
        Assert.Equal(0.0, details.Probabilities["f"]["true"]);
        Assert.Equal(0.5, details.Confidence["f"]);
    }

    [Fact]
    public void DetailsKeepFiniteConfidenceAndNoul()
    {
        var answers = new Dictionary<string, Answer> { ["f"] = new NoulAnswer(0.75, 0.6, 0.5, new ActionInfo(0.5)) };
        var details = DecisionResult.Create(new JsonObject(), answers, new Usage(1, 0), null);
        Assert.Equal(0.6, details.Confidence["f"]);
        Assert.Equal(0.25, details.Probabilities["f"]["false"]);
        Assert.Equal(0.75, details.Probabilities["f"]["true"]);
    }

    [Fact]
    public void AnEmptyPropertyNameCannotBecomeAQuestionId()
    {
        // Python allows an empty question id; a QuestionSet does not (its ids are never empty), so the schema is refused here.
        Assert.Throws<ArgumentException>(() => LayaStructured.QuestionsFromJsonSchema(Parse("""{"properties": {"": {"type": "boolean"}}}""")));
    }

    [Fact]
    public void DecideNeedsExactlyOneOfSchemaAndQuestions()
    {
        using var router = Router();
        var state = "x";
        foreach (var call in new Action[]
        {
            () => router.Decide(state, (JsonNode)null!),
            () => router.Decide(state, (QuestionSet)null!),
            () => router.DecideDetailed(state, null, null),
            () => router.DecideDetailed(state, Parse("""{"properties": {"a": {"type": "boolean"}}}"""), new QuestionSet()),
            () => router.DecideBatch(["x"], (JsonNode)null!),
            () => router.DecideBatchDetailed(["x"], null, null),
        })
            Assert.Equal("pass exactly one of schema= or questions=", Assert.Throws<ArgumentException>(call).Message);
    }

    [Fact]
    public void ABatchNeedsItsStates()
    {
        using var router = Router();
        var schema = Parse("""{"properties": {"a": {"type": "boolean"}}}""");
        var error = Assert.Throws<ArgumentNullException>(() => router.DecideBatch(null!, schema));
        Assert.Equal("states must be a sequence of states, not NoneType", error.Message);
    }

    [Fact]
    public void ABatchOfNoStatesAnswersNothingAndLoadsNothing()
    {
        using var router = Router();
        var schema = Parse("""{"properties": {"a": {"type": "boolean"}}}""");
        Assert.Empty(router.DecideBatch([], schema));
        Assert.Empty(router.DecideBatchDetailed([], schema, null, options: new LayaBatchOptions { MinConfidence = MinConfidence.Of(0.5) }));
        Assert.Empty(router.Loaded);
    }

    // ── b01d0a13: a score field projects from the level indices the answer reports ──────────────

    private const string SeveritySchema = """{"type": "object", "properties": {"x": {"type": "integer", "minimum": 3, "maximum": 7}}}""";

    private static string Project(Answer answer) => LayaStructured.AnswersToJson(new Dictionary<string, Answer> { ["x"] = answer }, Parse(SeveritySchema)).ToJsonString();

    private static ChoiceAnswer Keyed(params (string Key, double Weight)[] weights) =>
        new("a", [.. weights.Select(w => new KeyValuePair<string, double>(w.Key, w.Weight))], 0.5, 0.5, new ActionInfo(0.5));

    private static ScoreAnswer Levels(params double[] weights) => new(0, [], weights, 0.5, 0.5, new ActionInfo(0.5));

    [Fact]
    public void AScoreProjectsTheHighestReportedLevel()
    {
        Assert.Equal("""{"x":7}""", Project(Levels(0, 0, 0.1, 0, 0.9)));
        // Six entries on a five-level field: the winner is past the levels, so the field is omitted.
        Assert.Equal("{}", Project(Levels(0, 0, 0, 0, 0, 1.0)));
        // A tie goes to the first (lowest) level.
        Assert.Equal("""{"x":3}""", Project(Levels(0.5, 0.5, 0, 0, 0)));
    }

    [Theory]
    [InlineData("""{"x":7}""", "2", 0.1, "4", 0.9)]
    [InlineData("""{"x":5}""", "4", 0.5, "2", 0.5)]
    [InlineData("{}", "5", 1.0, "5", 1.0)]
    public void AScoreFieldReadsTheIndicesAChoiceAnswerReports(string expected, string k1, double w1, string k2, double w2) =>
        Assert.Equal(expected, Project(Keyed((k1, w1), (k2, w2))));

    [Fact]
    public void ALabelKeyedChoiceAnswerOnAScoreFieldProjectsNothing()
    {
        Assert.Equal("{}", Project(Keyed(("high", 0.9), ("low", 0.1))));
        // Only a canonical integer is a level: padding, a sign, a leading zero, underscores and "-0" are not.
        Assert.Equal("{}", Project(Keyed((" 2", 1.0), ("+2", 1.0), ("02", 1.0), ("1_0", 1.0), ("-0", 1.0), ("\u0663", 1.0), ("", 1.0), ("-", 1.0))));
        // A non-integer key beside an integer one is skipped, the integer one decides.
        Assert.Equal("""{"x":6}""", Project(Keyed(("high", 0.9), ("3", 0.2))));
        // A negative level is an index below the field's levels.
        Assert.Equal("{}", Project(Keyed(("-1", 0.9), ("2", 0.1))));
        Assert.Equal("""{"x":3}""", Project(Keyed(("0", 0.9), ("2", 0.1))));
    }

    [Fact]
    public void ARepeatedKeyKeepsItsLastWeightAsADictDoes() =>
        Assert.Equal("""{"x":5}""", Project(Keyed(("2", 0.1), ("3", 0.5), ("2", 0.9))));
}
