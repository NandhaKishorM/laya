using System.Text.Json.Nodes;

namespace Laya;

public sealed partial class LayaRouter
{
    /// <summary>
    /// Route <paramref name="state"/>, then answer it against a JSON schema and return the schema's values (Python
    /// <c>Router.decide</c>). <paramref name="model"/>, <paramref name="task"/>, <paramref name="lang"/> and
    /// <paramref name="langGuess"/> route as in <see cref="Predict(object?, QuestionSet, string?, string?, string?, LangGuess?, LayaPredictOptions?)"/>,
    /// which also receives <paramref name="options"/>; see <see cref="LayaEngine.Decide(object?, JsonNode, LayaPredictOptions?)"/>.
    /// </summary>
    /// <exception cref="ArgumentException">
    /// No schema, an invalid threshold, a <see cref="LayaSchemaException"/>, or <see cref="LayaPredictOptions.Lang"/> set (use <paramref name="lang"/>).
    /// </exception>
    public JsonObject Decide(
        object? state, JsonNode schema, string? model = null, string? task = null, string? lang = null,
        LangGuess? langGuess = null, LayaPredictOptions? options = null)
    {
        var plan = Decisions.Plan(schema, null, options?.MinConfidence);
        return Decisions.Values(plan, Decisions.Gate(Predict(state, plan.Questions, model, task, lang, langGuess, options), plan));
    }

    /// <summary><see cref="Decide(object?, JsonNode, string?, string?, string?, LangGuess?, LayaPredictOptions?)"/> with explicit questions: the raw answers.</summary>
    public IReadOnlyDictionary<string, Answer> Decide(
        object? state, QuestionSet questions, string? model = null, string? task = null, string? lang = null,
        LangGuess? langGuess = null, LayaPredictOptions? options = null)
    {
        var plan = Decisions.Plan(null, questions, options?.MinConfidence);
        return Decisions.AnswerMap(Decisions.Gate(Predict(state, plan.Questions, model, task, lang, langGuess, options), plan));
    }

    /// <summary>
    /// <see cref="Decide(object?, JsonNode, string?, string?, string?, LangGuess?, LayaPredictOptions?)"/> for details; the
    /// <see cref="DecisionResult.Routing"/> records the decision. Pass exactly one of <paramref name="schema"/> and <paramref name="questions"/>.
    /// </summary>
    public DecisionResult DecideDetailed(
        object? state, JsonNode? schema, QuestionSet? questions, string? model = null, string? task = null,
        string? lang = null, LangGuess? langGuess = null, LayaPredictOptions? options = null)
    {
        var plan = Decisions.Plan(schema, questions, options?.MinConfidence);
        return Decisions.Details(plan, Decisions.Gate(Predict(state, plan.Questions, model, task, lang, langGuess, options), plan));
    }

    /// <summary>
    /// Route and answer many states against one JSON schema, in input order (Python <c>Router.decide_batch</c>): one
    /// <see cref="LayaBatchRequest"/> per state, each carrying the shared questions and the routing pins and token budgets
    /// (<paramref name="model"/>, <paramref name="task"/>, <paramref name="lang"/>, <paramref name="langGuess"/>,
    /// <see cref="LayaBatchOptions.MaxLen"/>, <see cref="LayaBatchOptions.HeadMaxLen"/>), so states may route to different
    /// checkpoints. The batch size and ordering stay call-level and <see cref="LayaBatchOptions.MinConfidence"/> is applied
    /// to the results afterwards, never passed down.
    /// </summary>
    /// <exception cref="ArgumentException">
    /// As <see cref="Decide(object?, JsonNode, string?, string?, string?, LangGuess?, LayaPredictOptions?)"/>, or
    /// <see cref="LayaBatchOptions.Lang"/> set (use <paramref name="lang"/>).
    /// </exception>
    public IReadOnlyList<JsonObject> DecideBatch(
        IReadOnlyList<object?> states, JsonNode schema, string? model = null, string? task = null, string? lang = null,
        LangGuess? langGuess = null, LayaBatchOptions? options = null)
    {
        var plan = Decisions.Plan(schema, null, options?.MinConfidence, batch: true, states);
        return [.. RunBatch(states, plan, model, task, lang, langGuess, options).Select(r => Decisions.Values(plan, r))];
    }

    /// <summary><see cref="DecideBatch(IReadOnlyList{object?}, JsonNode, string?, string?, string?, LangGuess?, LayaBatchOptions?)"/> with explicit questions: each item is the raw answers.</summary>
    public IReadOnlyList<IReadOnlyDictionary<string, Answer>> DecideBatch(
        IReadOnlyList<object?> states, QuestionSet questions, string? model = null, string? task = null, string? lang = null,
        LangGuess? langGuess = null, LayaBatchOptions? options = null)
    {
        var plan = Decisions.Plan(null, questions, options?.MinConfidence, batch: true, states);
        return [.. RunBatch(states, plan, model, task, lang, langGuess, options).Select(Decisions.AnswerMap)];
    }

    /// <summary>
    /// <see cref="DecideBatch(IReadOnlyList{object?}, JsonNode, string?, string?, string?, LangGuess?, LayaBatchOptions?)"/> for details,
    /// one <see cref="DecisionResult"/> per state. Pass exactly one of <paramref name="schema"/> and <paramref name="questions"/>.
    /// </summary>
    public IReadOnlyList<DecisionResult> DecideBatchDetailed(
        IReadOnlyList<object?> states, JsonNode? schema, QuestionSet? questions, string? model = null, string? task = null,
        string? lang = null, LangGuess? langGuess = null, LayaBatchOptions? options = null)
    {
        var plan = Decisions.Plan(schema, questions, options?.MinConfidence, batch: true, states);
        return [.. RunBatch(states, plan, model, task, lang, langGuess, options).Select(r => Decisions.Details(plan, r))];
    }

    private IReadOnlyList<LayaResult> RunBatch(
        IReadOnlyList<object?> states, DecidePlan plan, string? model, string? task, string? lang, LangGuess? langGuess,
        LayaBatchOptions? options)
    {
        // Python's router reads the routing pins and the token budgets off each request, so they ride on every one; its
        // language is the `lang` argument, which routes, so a second spelling in the options is refused as Predict refuses it.
        if (options?.Lang is not null)
            throw new ArgumentException(
                "LayaBatchOptions.Lang is not accepted by a router; pass the lang argument of DecideBatch, which routes and "
                + "selects the language's temperatures");
        var requests = states.Select(state => new LayaBatchRequest
        {
            State = state, Questions = plan.Questions, Model = model, Task = task, Lang = lang, LangGuess = langGuess,
            MaxLen = options?.MaxLen, HeadMaxLen = options?.HeadMaxLen,
        }).ToList();
        // batch_size and sort_by_length are call-level; min_confidence is gated here, after.
        // The hooks are not request keys: like `batch_size`, they go to `predict_batch` as keywords.
        var inner = new LayaBatchOptions
        {
            BatchSize = options?.BatchSize, SortByLength = options?.SortByLength ?? false,
            Hooks = options?.Hooks, OnPredictStart = options?.OnPredictStart, OnPredictEnd = options?.OnPredictEnd,
            HooksRaise = options?.HooksRaise, HooksTimeout = options?.HooksTimeout,
        };
        return [.. PredictBatch(requests, inner).Select(r => Decisions.Gate(r, plan))];
    }
}
