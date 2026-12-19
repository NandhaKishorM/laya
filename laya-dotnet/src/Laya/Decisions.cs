using System.Collections.ObjectModel;
using System.Globalization;
using System.Text.Json.Nodes;

namespace Laya;

/// <summary>
/// The detailed result of a <c>Decide</c> call made for details (Python <c>DecisionResult</c>, <c>laya/structured.py</c>).
/// <see cref="Values"/> is the schema-shaped output; <see cref="Confidence"/> and <see cref="Probabilities"/> are keyed by
/// field, and <see cref="Answers"/> is Laya's own answer per field.
/// </summary>
/// <remarks>
/// <see cref="AnswerConfidence"/> is <c>max(p)</c> per field -- the probability mass on the answer being reported, the same
/// quantity the <see cref="MinConfidence"/> gate compares against -- or <see langword="null"/> where the answer reported no
/// finite one, which is not the same as a reported <c>0.0</c>. It is not a claim that the number is right: reading it as
/// "about c of the answers returned at c are correct" holds only after temperatures are fitted and validated on held-out
/// data for that checkpoint and question shape. <see cref="Confidence"/> keeps the value each question type produces:
/// normalized entropy <c>1 - H(p) / log(k)</c> for choice and score, and <c>max(p_true, 1 - p_true)</c> for noul.
/// </remarks>
public sealed class DecisionResult
{
    internal DecisionResult(
        JsonObject values, IReadOnlyDictionary<string, double> confidence,
        IReadOnlyDictionary<string, IReadOnlyDictionary<string, double>> probabilities,
        IReadOnlyDictionary<string, Answer> answers, Usage usage, RouteDecision? routing,
        IReadOnlyDictionary<string, double?> answerConfidence)
    {
        Values = values;
        Confidence = confidence;
        Probabilities = probabilities;
        Answers = answers;
        Usage = usage;
        Routing = routing;
        AnswerConfidence = answerConfidence;
    }

    /// <summary>
    /// The schema-shaped values: a choice's own JSON value, an integer level, a boolean, or <see langword="null"/> for an
    /// answer below the <see cref="MinConfidence"/>; a field without a usable answer is absent. When the call was made
    /// with questions rather than a schema, the raw answers as JSON objects in Python's answer shape (Python's
    /// <c>values = dict(answers)</c>; the typed form is <see cref="Answers"/>).
    /// </summary>
    public JsonObject Values { get; }

    /// <summary>Each answer's <see cref="Answer.Confidence"/>, in answer order.</summary>
    public IReadOnlyDictionary<string, double> Confidence { get; }

    /// <summary>
    /// Each answer's probabilities: a choice's by label, a score's by level index (<c>"0"</c>, <c>"1"</c>, ...), and a
    /// noul's as <c>false</c> and <c>true</c>, each rounded to 4 decimals.
    /// </summary>
    public IReadOnlyDictionary<string, IReadOnlyDictionary<string, double>> Probabilities { get; }

    /// <summary>Laya's answer per question, in answer order.</summary>
    public IReadOnlyDictionary<string, Answer> Answers { get; }

    /// <summary>Token accounting of the prediction.</summary>
    public Usage Usage { get; }

    /// <summary>The routing decision, when a <see cref="LayaRouter"/> answered; otherwise <see langword="null"/>.</summary>
    public RouteDecision? Routing { get; }

    /// <summary>Each answer's <see cref="Answer.AnswerConfidence"/>, or <see langword="null"/> where it is not a finite number.</summary>
    public IReadOnlyDictionary<string, double?> AnswerConfidence { get; }

    /// <summary>Python's <c>_details</c>.</summary>
    internal static DecisionResult Create(JsonObject values, IReadOnlyDictionary<string, Answer> answers, Usage usage, RouteDecision? routing)
    {
        var confidence = new Dictionary<string, double>(StringComparer.Ordinal);
        var answerConfidence = new Dictionary<string, double?>(StringComparer.Ordinal);
        var probabilities = new Dictionary<string, IReadOnlyDictionary<string, double>>(StringComparer.Ordinal);
        foreach (var (name, answer) in answers)
        {
            // `_answer_number`: a non-finite confidence or noul reads as the 0.0 a missing payload gets.
            // (null, list, string and non-dict `probabilities` payloads are n/a: answers are typed.)
            confidence[name] = double.IsFinite(answer.Confidence) ? answer.Confidence : 0.0;
            answerConfidence[name] = double.IsFinite(answer.AnswerConfidence) ? answer.AnswerConfidence : null;
            var own = new Dictionary<string, double>(StringComparer.Ordinal);
            switch (answer)
            {
                case NoulAnswer noul:
                    var p0 = double.IsFinite(noul.Probability) ? noul.Probability : 0.0;
                    own["false"] = Calibration.Round4(1.0 - p0);
                    own["true"] = Calibration.Round4(p0);
                    break;
                case ChoiceAnswer choice:
                    foreach (var (label, p) in choice.Probabilities) own[label] = p;
                    break;
                case ScoreAnswer score:
                    for (var i = 0; i < score.Probabilities.Count; i++)
                        own[i.ToString(CultureInfo.InvariantCulture)] = score.Probabilities[i];
                    break;
            }
            probabilities[name] = new ReadOnlyDictionary<string, double>(own);
        }
        return new DecisionResult(
            values, new ReadOnlyDictionary<string, double>(confidence),
            new ReadOnlyDictionary<string, IReadOnlyDictionary<string, double>>(probabilities),
            new ReadOnlyDictionary<string, Answer>(new Dictionary<string, Answer>(answers, StringComparer.Ordinal)),
            usage, routing, new ReadOnlyDictionary<string, double?>(answerConfidence));
    }
}

/// <summary>What a <c>Decide</c> / <c>DecideBatch</c> call plans before it predicts, in the order of Python's <c>decide</c>.</summary>
internal sealed record DecidePlan(IReadOnlyList<SchemaField>? Fields, QuestionSet Questions, MinConfidence.Resolved? Gate);

/// <summary>The shared half of <c>Decide</c> and <c>DecideBatch</c> (Python <c>decide</c>, <c>decide_batch</c>), free of any model.</summary>
internal static class Decisions
{
    internal const string ExactlyOneText = "pass exactly one of schema= or questions=";
    internal const string StatesText = "states must be a sequence of states, not NoneType";

    /// <summary>The answers of a result as the dictionary Python holds, in question order.</summary>
    internal static IReadOnlyDictionary<string, Answer> AnswerMap(LayaResult result)
    {
        var map = new Dictionary<string, Answer>(result.Count, StringComparer.Ordinal);
        foreach (var id in result.Ids) map[id] = result[id];
        return new ReadOnlyDictionary<string, Answer>(map);
    }

    /// <summary>
    /// <c>(schema is None) == (questions is None)</c>, then (for a batch) the type check of <c>states</c>, then the
    /// <c>min_confidence</c> check, then the planning, in Python's order.
    /// </summary>
    internal static DecidePlan Plan(JsonNode? schema, QuestionSet? questions, MinConfidence? minConfidence, bool batch = false, object? states = null)
    {
        if ((schema is null) == (questions is null)) throw new ArgumentException(ExactlyOneText);
        if (batch && states is null) throw new ArgumentNullException(null, StatesText);
        var gate = minConfidence?.Check();
        if (schema is null) return new DecidePlan(null, questions!, gate);
        var fields = SchemaPlanner.Plan(SchemaPlanner.SchemaOf(schema));
        var planned = new QuestionSet();
        foreach (var field in fields) planned.Add(field.Name, field.Question);
        return new DecidePlan(fields, planned, gate);
    }

    /// <summary>The result with the gate applied after the prediction, as <c>apply_confidence_gate([result], mc)</c>.</summary>
    internal static LayaResult Gate(LayaResult result, DecidePlan plan) =>
        plan.Gate is { } gate ? ConfidenceGate.Apply(result, gate) : result;

    internal static JsonObject Values(DecidePlan plan, LayaResult result) =>
        SchemaPlanner.Project(AnswerMap(result), plan.Fields!);

    internal static DecisionResult Details(DecidePlan plan, LayaResult result)
    {
        var answers = AnswerMap(result);
        return DecisionResult.Create(
            plan.Fields is null ? RawAnswers(answers) : SchemaPlanner.Project(answers, plan.Fields), answers, result.Usage, result.Routing);
    }

    /// <summary>The answers as Python's answer dicts (<c>dict(answers)</c>), the values of a call made with questions.</summary>
    internal static JsonObject RawAnswers(IReadOnlyDictionary<string, Answer> answers)
    {
        var values = new JsonObject();
        foreach (var (id, answer) in answers) values[id] = RawAnswer(answer);
        return values;
    }

    private static JsonObject RawAnswer(Answer answer)
    {
        var raw = new JsonObject { ["type"] = SequenceBuilder.TypeName(answer.Type) };
        switch (answer)
        {
            case ChoiceAnswer choice:
                raw["choice"] = choice.Choice;
                var byLabel = new JsonObject();
                foreach (var (label, p) in choice.Probabilities) byLabel[label] = p;
                raw["probabilities"] = byLabel;
                break;
            case ScoreAnswer score:
                raw["score"] = score.Score;
                var legend = new JsonObject();
                for (var i = 0; i < score.Legend.Count; i++)
                    legend[i.ToString(CultureInfo.InvariantCulture)] = score.Legend[i] is { } level
                        ? JsonValue.Create(level as string ?? Convert.ToString(level, CultureInfo.InvariantCulture)) : null;
                raw["legend"] = legend;
                var byLevel = new JsonObject();
                for (var i = 0; i < score.Probabilities.Count; i++) byLevel[i.ToString(CultureInfo.InvariantCulture)] = score.Probabilities[i];
                raw["probabilities"] = byLevel;
                break;
            case NoulAnswer noul:
                raw["noul"] = noul.Probability;
                break;
        }
        raw["confidence"] = answer.Confidence;
        raw["answer_confidence"] = answer.AnswerConfidence;
        raw["action"] = new JsonObject { ["act_probability"] = answer.Action.ActProbability };
        if (answer.Window is { } window)
            raw["window"] = new JsonObject
            {
                ["index"] = window.Index, ["token_start"] = window.TokenStart, ["token_end"] = window.TokenEnd, ["count"] = window.Count,
            };
        if (answer.LowConfidence) raw["low_confidence"] = true;
        if (answer.Abstention is { } abstention)
        {
            raw["abstention"] = abstention;
            raw["abstention_threshold"] = answer.AbstentionThreshold;
        }
        return raw;
    }
}
