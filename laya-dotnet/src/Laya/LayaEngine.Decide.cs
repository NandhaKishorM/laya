using System.Text.Json.Nodes;

namespace Laya;

public sealed partial class LayaEngine
{
    /// <summary>
    /// Answer <paramref name="state"/> against a JSON schema and return the schema's values (Python <c>decide</c> with
    /// <c>schema=</c>): a choice's own JSON value, an integer level, a boolean, or <see langword="null"/> where
    /// <see cref="LayaPredictOptions.MinConfidence"/> flagged the answer. See <see cref="LayaStructured"/> for the supported subset.
    /// </summary>
    /// <remarks>
    /// Python's order of checks is kept: the schema must be given (here: not null), then the threshold is validated, then the
    /// schema is planned, then the state is looked at. The threshold reaches <see cref="Predict(object?, QuestionSet, LayaPredictOptions?)"/>
    /// and the gate is applied to the result once more, as Python does. A pydantic model is not accepted (Python-only).
    /// </remarks>
    /// <exception cref="ArgumentException">
    /// No schema ("pass exactly one of schema= or questions="), an invalid threshold, or a <see cref="LayaSchemaException"/>.
    /// </exception>
    public JsonObject Decide(object? state, JsonNode schema, LayaPredictOptions? options = null)
    {
        var plan = Decisions.Plan(schema, null, options?.MinConfidence);
        return Decisions.Values(plan, Decisions.Gate(Predict(state, plan.Questions, options), plan));
    }

    /// <summary>
    /// <see cref="Decide(object?, JsonNode, LayaPredictOptions?)"/> with explicit questions (Python <c>decide</c> with
    /// <c>questions=</c>): the raw answers come back, keyed by question id in question order.
    /// </summary>
    public IReadOnlyDictionary<string, Answer> Decide(object? state, QuestionSet questions, LayaPredictOptions? options = null)
    {
        var plan = Decisions.Plan(null, questions, options?.MinConfidence);
        return Decisions.AnswerMap(Decisions.Gate(Predict(state, plan.Questions, options), plan));
    }

    /// <summary>
    /// <see cref="Decide(object?, JsonNode, LayaPredictOptions?)"/> for details (Python <c>return_details=True</c>). Pass exactly
    /// one of <paramref name="schema"/> and <paramref name="questions"/>; with questions, <see cref="DecisionResult.Values"/> holds the raw answers.
    /// </summary>
    /// <exception cref="ArgumentException">Both or neither were given, with Python's text.</exception>
    public DecisionResult DecideDetailed(object? state, JsonNode? schema, QuestionSet? questions, LayaPredictOptions? options = null)
    {
        var plan = Decisions.Plan(schema, questions, options?.MinConfidence);
        return Decisions.Details(plan, Decisions.Gate(Predict(state, plan.Questions, options), plan));
    }

    /// <summary>
    /// Answer many states against one JSON schema in one batched call, in input order (Python <c>decide_batch</c> with
    /// <c>schema=</c>). The schema is planned once and the questions run through
    /// <see cref="PredictBatch(IReadOnlyList{object?}, QuestionSet, LayaBatchOptions?)"/>, which receives the batch size, ordering,
    /// language and token budgets but not the threshold; <see cref="LayaBatchOptions.MinConfidence"/> is applied to the results afterwards.
    /// </summary>
    public IReadOnlyList<JsonObject> DecideBatch(IReadOnlyList<object?> states, JsonNode schema, LayaBatchOptions? options = null)
    {
        var plan = Decisions.Plan(schema, null, options?.MinConfidence, batch: true, states);
        return [.. RunBatch(states, plan, options).Select(r => Decisions.Values(plan, r))];
    }

    /// <summary><see cref="DecideBatch(IReadOnlyList{object?}, JsonNode, LayaBatchOptions?)"/> with explicit questions: each item is the raw answers.</summary>
    public IReadOnlyList<IReadOnlyDictionary<string, Answer>> DecideBatch(
        IReadOnlyList<object?> states, QuestionSet questions, LayaBatchOptions? options = null)
    {
        var plan = Decisions.Plan(null, questions, options?.MinConfidence, batch: true, states);
        return [.. RunBatch(states, plan, options).Select(Decisions.AnswerMap)];
    }

    /// <summary>
    /// <see cref="DecideBatch(IReadOnlyList{object?}, JsonNode, LayaBatchOptions?)"/> for details, one <see cref="DecisionResult"/> per
    /// state. Pass exactly one of <paramref name="schema"/> and <paramref name="questions"/>.
    /// </summary>
    public IReadOnlyList<DecisionResult> DecideBatchDetailed(
        IReadOnlyList<object?> states, JsonNode? schema, QuestionSet? questions, LayaBatchOptions? options = null)
    {
        var plan = Decisions.Plan(schema, questions, options?.MinConfidence, batch: true, states);
        return [.. RunBatch(states, plan, options).Select(r => Decisions.Details(plan, r))];
    }

    // decide_batch hands predict_batch everything but min_confidence, then gates the results itself.
    private IReadOnlyList<LayaResult> RunBatch(IReadOnlyList<object?> states, DecidePlan plan, LayaBatchOptions? options)
    {
        var inner = options is null ? null : new LayaBatchOptions
        {
            BatchSize = options.BatchSize, SortByLength = options.SortByLength,
            Lang = options.Lang, MaxLen = options.MaxLen, HeadMaxLen = options.HeadMaxLen,
            // `hooks=`, `on_predict_start=` ... ride in `**predict_kwargs` to `predict_batch`.
            Hooks = options.Hooks, OnPredictStart = options.OnPredictStart, OnPredictEnd = options.OnPredictEnd,
            HooksRaise = options.HooksRaise, HooksTimeout = options.HooksTimeout,
        };
        return [.. PredictBatch(states, plan.Questions, inner).Select(r => Decisions.Gate(r, plan))];
    }
}
