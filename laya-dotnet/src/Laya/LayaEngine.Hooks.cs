using System.Diagnostics;
using System.Runtime.CompilerServices;

namespace Laya;

public sealed partial class LayaEngine
{
    // Python's `hooks` / `hooks_raise` / `hooks_concurrent` / `hooks_timeout` (onnx_agent.py:137-142).
    private readonly HookRegistry _hooks;
    private readonly object? _hooksLock;
    private volatile bool _hooksRaise;
    private volatile object? _hooksTimeout;   // a boxed double, so a read is atomic

    // Test seam: when set, inference is this function instead of the model (see ForHookDispatch).
    private Func<IReadOnlyList<object?>, QuestionSet, int?, int?, IReadOnlyList<LayaResult>>? _fakeInference;
    private string? _fakeModel;

    /// <summary>
    /// An engine with no checkpoint whose inference is <paramref name="infer"/>(states, questions, maxLen, headMaxLen): it runs the
    /// real hook dispatch of <c>predict_batch</c> over a stand-in for the forward pass. Only the test project can reach it.
    /// </summary>
    internal static LayaEngine ForHookDispatch(
        Func<IReadOnlyList<object?>, QuestionSet, int?, int?, IReadOnlyList<LayaResult>> infer,
        string model = "stub-checkpoint", IEnumerable<ILayaHook>? hooks = null, bool raise = true, bool concurrent = true, double? timeout = null) =>
        new(new HookSettings(LayaHooks.Normalise(hooks), raise, concurrent, LayaHooks.ValidateTimeout(timeout)), infer, model);

    private LayaEngine(HookSettings hookSettings, Func<IReadOnlyList<object?>, QuestionSet, int?, int?, IReadOnlyList<LayaResult>> infer, string model)
    {
        _fakeModel = model;
        _hooks = new HookRegistry(hookSettings.Hooks);
        _hooksRaise = hookSettings.Raise;
        _hooksLock = hookSettings.Concurrent ? null : new object();
        _hooksTimeout = hookSettings.Timeout;
        _fakeInference = infer;
        _tokenizer = null!;
        _langTemperatures = new Dictionary<string, ResolvedLangTemperature>();
        _calibration = new([1.0, 1.0, 1.0], new Dictionary<string, double>(), null);
        Config = null!;
        Artifacts = null!;
    }

    /// <summary>The hooks installed on this engine, a snapshot, in order.</summary>
    public IReadOnlyList<ILayaHook> Hooks => _hooks.Snapshot;

    /// <summary>
    /// When <see langword="false"/> a failing hook warns and the call continues; a call can override it with
    /// <see cref="LayaHookCallOptions.HooksRaise"/>. Python's <c>hooks_raise</c>.
    /// </summary>
    public bool HooksRaise
    {
        get => _hooksRaise;
        set => _hooksRaise = value;
    }

    /// <summary>Whether hooks may run concurrently; when <see langword="false"/> they are serialised by a re-entrant lock.</summary>
    public bool HooksConcurrent => _hooksLock is null;

    /// <summary>The per-hook-call limit in seconds, or <see langword="null"/> for none; a call can override it.</summary>
    /// <exception cref="ArgumentException">On set, a non-positive or non-finite value, with Python's <c>ValueError</c> text.</exception>
    public double? HooksTimeout
    {
        get => (double?)_hooksTimeout;
        set => _hooksTimeout = LayaHooks.ValidateTimeout(value);
    }

    /// <summary>Install a hook; it runs after the defaults and the hooks installed before it. Returns the engine for chaining.</summary>
    /// <exception cref="ArgumentNullException">With Python's <c>TypeError</c> text for a null hook.</exception>
    public LayaEngine AddHook(ILayaHook hook) => AddHooks([hook]);

    /// <summary>Install a sequence of hooks. Returns the engine for chaining.</summary>
    public LayaEngine AddHooks(IEnumerable<ILayaHook> hooks)
    {
        _hooks.Add(LayaHooks.Normalise(hooks));
        return this;
    }

    /// <summary>Remove a hook by reference. True if it was installed.</summary>
    public bool RemoveHook(ILayaHook hook) => _hooks.Remove(hook);

    /// <summary>
    /// Install hooks until the returned scope is disposed, then remove them again, leaving a hook the application had already
    /// installed (even the same instance) and any added inside the block in place.
    /// </summary>
    public IDisposable HooksInstalled(params ILayaHook[] hooks) => HooksInstalled((IEnumerable<ILayaHook>)hooks);

    /// <inheritdoc cref="HooksInstalled(ILayaHook[])"/>
    public IDisposable HooksInstalled(IEnumerable<ILayaHook> hooks)
    {
        var added = LayaHooks.Normalise(hooks);
        _hooks.Add(added);
        return new HooksScope(_hooks, added);
    }

    /// <summary>The hook settings an engine is built with, validated before anything is loaded.</summary>
    private sealed record HookSettings(List<ILayaHook> Hooks, bool Raise, bool Concurrent, double? Timeout)
    {
        internal static HookSettings From(LayaOptions options) =>
            new(LayaHooks.Normalise(options.Hooks, options.OnPredictStart, options.OnPredictEnd),
                options.HooksRaise, options.HooksConcurrent, LayaHooks.ValidateTimeout(options.HooksTimeout));
    }

    private string ModelLabel => _fakeModel ?? (Artifacts.Checkpoint is { } checkpoint
        ? LayaOptions.CheckpointSubfolder(checkpoint) : Artifacts.Directory);

    /// <summary>
    /// <c>ONNXAgent.predict_batch</c> as hooks see it (onnx_agent.py:389-451): the start hooks run before the inputs are
    /// checked, a failure fires the error hooks and reaches the caller (a hook's own failure rides along in
    /// <c>Exception.Data["laya.hook_error"]</c>), and the abstention gate runs before the end hooks, which also run after a failure.
    /// </summary>
    private IReadOnlyList<LayaResult> RunHooked(
        IReadOnlyList<object?> states, QuestionSet questions, LayaHookCallOptions? call, MinConfidence.Resolved? gate,
        CallSettings settings, int? batchSize, bool sortByLength, IReadOnlyList<ILayaHook>? probes)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) == 1, this);
        var active = LayaHooks.Compose(_hooks.Snapshot, call, probes);
        var raiseErrors = call?.HooksRaise ?? _hooksRaise;
        var timeout = call?.HooksTimeout is { } perCall ? LayaHooks.ValidateTimeout(perCall) : HooksTimeout;
        var ctx = new PredictContext(states, questions)
        {
            Model = ModelLabel, Agent = this, MaxLen = settings.MaxLen, HeadMaxLen = settings.HeadMaxLen,
        };
        try
        {
            LayaHooks.Dispatch(active, HookEvent.PredictStart, ctx, raiseErrors, _hooksLock, timeout);
            if (ctx.Results is null)
            {
                // Only what survives the start hooks is validated.
                var list = (ctx.States ?? throw new ArgumentNullException("states", "predict_batch expects a list of states")).ToArray();
                var asked = ctx.Questions ?? throw new ArgumentNullException(null, "questions must be a dict of question id -> definition, got NoneType");
                foreach (var state in list) StateGuard.NotNull(state);
                ctx.Results = list.Length == 0
                    ? []
                    : InferBatch(list, asked, settings with { MaxLen = ctx.MaxLen, HeadMaxLen = ctx.HeadMaxLen }, batchSize, sortByLength);
            }
        }
        catch (Exception exc)
        {
            ctx.Error = exc;
            try
            {
                LayaHooks.Dispatch(active, HookEvent.Error, ctx, raiseErrors, _hooksLock, timeout);
            }
            catch (Exception hookExc)
            {
                exc.Data[HookErrorKey] = hookExc;
            }
            throw;
        }
        finally
        {
            ctx.ElapsedMs = (Stopwatch.GetTimestamp() / (double)Stopwatch.Frequency - ctx.StartedAt) * 1000.0;
            if (ctx.Results is not null)
            {
                ctx.Usage = LayaHooks.AggregateUsage(ctx.Results);
                if (gate is { } g) ctx.Results = [.. ctx.Results.Select(r => ConfidenceGate.Apply(r, g))];
            }
            try
            {
                if (ctx.Error is null && ctx.Results is not null) ctx.RecordScanResults?.Invoke(ctx);
                LayaHooks.Dispatch(active, HookEvent.PredictEnd, ctx, raiseErrors, _hooksLock, timeout);
            }
            catch (Exception hookExc)
            {
                if (ctx.Error is not null) ctx.Error.Data[HookErrorKey] = hookExc;
                else throw;
            }
        }
        return ctx.Results ?? throw new InvalidOperationException("an on_predict_end hook cleared ctx.Results");
    }

    /// <summary>
    /// Python's <c>predict_batch([state])[0]</c>: an end hook that left the single-state call with no results fails
    /// the call with <c>IndexError: list index out of range</c>.
    /// </summary>
    private static LayaResult Only(IReadOnlyList<LayaResult> results) =>
        results.Count > 0 ? results[0] : throw new IndexOutOfRangeException("list index out of range");

    /// <summary>The <see cref="Exception.Data"/> key under which a failed hook's exception rides on the call's own failure.</summary>
    public const string HookErrorKey = "laya.hook_error";

    private IReadOnlyList<LayaResult> InferBatch(
        IReadOnlyList<object?> list, QuestionSet questions, CallSettings call, int? batchSize, bool sortByLength)
    {
        if (_fakeInference is not null) return _fakeInference(list, questions, call.MaxLen, call.HeadMaxLen);
        // onnx_agent.py:415: no questions is an empty answer set per state, not an error.
        if (questions.Count == 0) return PredictStates(list, questions, diagnostics: true, call);
        // onnx_agent.py:882: every question is validated once (after the empty case), before anything is tokenized.
        CheckQuestions(questions);
        return BatchPlanning.Execute<EncodedState, LayaResult>(
            list, batchSize, sortByLength,
            part => EncodeStates(part, questions, call),
            encoded => encoded.Items.Max(item => item.Ids.Length),
            chunk => InferStates(chunk, questions, diagnostics: true, call.Lang));
    }

    private LayaResult PredictLongCore(object state, QuestionSet questions, int? window, int? stride,
                                       string aggregate, int? batchSize, string? lang, LayaHookCallOptions? hooks)
    {
        StateGuard.NotNull(state);
        ArgumentNullException.ThrowIfNull(questions);
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) == 1, this);
        if (aggregate != "auto")
            throw new ArgumentException("predict_long: only aggregate='auto' is supported", nameof(aggregate));
        // onnx_agent.py:600: validated before the window budget is sized and before any start hook runs.
        CheckQuestions(questions);

        int budget, step, room;
        int[] stateIds;
        lock (_tokenizerGate)
        {
            (budget, step, room) = LongPrediction.Budget(
                _tokenizer, questions, Config.MaxLen, Config.HeadMaxLen, window, stride);
        }
        // onnx_agent.py:604-614: the questions the scan was just sized against, before a start hook can rewrite them.
        // A value snapshot, not the same Question objects: a hook can mutate a mutable instructions or description in place.
        var asked = ScanEvidence.Snapshot(questions);
        lock (_tokenizerGate)
            stateIds = _tokenizer.Encode(PythonJson.State(state).Replace(_tokenizer.MaskToken, " ", StringComparison.Ordinal));
        // Predict reads the whole room the questions leave, so the default window must not
        // force a scan there; an explicit window still bounds the single pass (Python 3e9bda30).
        if (stateIds.Length <= (window is > 0 ? budget : room))
        {
            var evidence = new ScanEvidence(trackAnswers: false);
            var single = Only(RunHooked([state], questions, hooks, null, new(lang), null, false, [evidence.Probe]));
            // The same budget check as the multi-window path: a re-budgeting start hook must not leave the document half read.
            CheckScanBudget(evidence, Math.Max(budget, stateIds.Length), asked);
            // `windows` is 1 for a window the model read, 0 for a hook's answer.
            return single.WithUsage(single.Usage with { Windows = evidence.Answered ? 0 : 1 });
        }
        var spans = LongPrediction.Spans(stateIds.Length, budget, step);
        var windows = new List<object?>(spans.Count);
        lock (_tokenizerGate)
            foreach (var span in spans)
                windows.Add(_tokenizer.Decode(stateIds[span.TokenStart..span.TokenEnd]));

        var scan = new ScanEvidence(trackAnswers: true);
        var cap = LongPrediction.BatchCap(spans.Count, budget,
            Math.Max(64, Config.MaxLen - Config.HeadMaxLen - 8), batchSize);
        // A copy, so a start hook that mutates ctx.States in place cannot shift the spans.
        var results = RunHooked(new List<object?>(windows), questions, hooks, null, new(lang), cap, false, [scan.Probe]);
        CheckScanBudget(scan, budget, asked);

        if (scan.Answered)
        {
            // A hook answered the document before any window was scored: pass that answer through unattributed.
            if (results.Count != 1)
                throw new ArgumentException(
                    $"predict_long: a start hook answered this state with {results.Count} results; ctx.skip()"
                    + " takes one result for the document, not one per window");
            WarnOnce.Warn("laya: predict_long: a hook answered the state before it was scanned, so "
                + "no window decided the result and none is reported");
            return results[0].WithUsage(results[0].Usage with { Windows = 0 });
        }

        var rewritten = scan.States is not null
            && !(scan.States.Count == windows.Count && scan.States.Zip(windows).All(pair => Equals(pair.First, pair.Second)));
        if (results.Count != windows.Count && !rewritten)
            throw new ArgumentException(
                $"predict_long: the state was split into {windows.Count} windows and the call returned {results.Count} results");
        if (results.Count == 0)
        {
            WarnOnce.Warn("laya: predict_long: a start hook left no states to score, so the call"
                + " aggregated nothing and returns no answers");
            return new LayaResult(ModelName, [], new(StringComparer.Ordinal), new Usage(0, 0) { Windows = 0 });
        }

        // A replacement predict_batch may not dispatch hooks: fall back to the questions as asked.
        var questionTypes = scan.QuestionTypes ?? [.. questions.Select(q => new KeyValuePair<string, QuestionType>(q.Key, q.Value.Type))];
        var ids = new List<string>();
        var answers = new Dictionary<string, Answer>(StringComparer.Ordinal);
        foreach (var (id, type) in questionTypes)
        {
            var missing = results.Count(r => !r.TryGetAnswer(id, out _));
            if (missing > 0)
            {
                // End hooks may remove start-added questions, but must not hide a missing caller answer or an
                // inconsistent set of answers across windows.
                if (missing == results.Count && !asked.ContainsKey(id) && scan.QuestionTypes is not null) continue;
                throw new ArgumentException(
                    $"predict_long: answer {PythonStr.Repr(id)} is missing from {missing} of {results.Count} windows after prediction hooks");
            }
            var best = 0;
            double Strength(int window) => type == QuestionType.Noul
                ? results[window][id].AsNoul().Probability : results[window][id].AnswerConfidence;
            for (var i = 1; i < results.Count; i++)
                if (Strength(i) > Strength(best)) best = i;
            var original = results[best][id];
            var index = rewritten ? null : scan.AnswerIndex(id, original, best);
            // Name the window that decided; the probability is that window's, not the document's.
            answers[id] = index is { } w
                ? original.WithWindow(new WindowInfo(w, spans[w].TokenStart, spans[w].TokenEnd, results.Count))
                : original.WithoutWindow();
            ids.Add(id);
        }
        return new LayaResult(ModelName, ids, answers, LongPrediction.CombineUsage(results));
    }

    /// <summary>
    /// Raise when the budget or questions in force leave less room than the scan was sized for (agent.py
    /// <c>_check_scan_budget</c>). Called after the chain has run, not from inside it, so <c>HooksRaise = false</c> cannot switch it off.
    /// </summary>
    private void CheckScanBudget(ScanEvidence evidence, int sized, IReadOnlyDictionary<string, ScanEvidence.QuestionShape> asked)
    {
        if (evidence.Answered) return;                       // a hook answered the document; no window was scored
        var questions = evidence.Questions;
        if (questions is null || questions.Count == 0) return;
        var effMaxLen = evidence.MaxLen ?? Config.MaxLen;
        var effHead = evidence.HeadMaxLen ?? Config.HeadMaxLen;
        // Nothing the scan was sized against moved, so there is nothing to recompute.
        if (effMaxLen == Config.MaxLen && effHead == Config.HeadMaxLen && ScanEvidence.SameQuestions(questions, asked)) return;
        int room;
        lock (_tokenizerGate)
            room = questions.Ids.Min(id => SequenceBuilder.StateRoom(_tokenizer, questions[id], effMaxLen, effHead));
        if (room >= sized) return;
        throw new ArgumentException(
            $"predict_long: after the start hooks ran, the questions and token budget (max_len={effMaxLen} "
            + $"head_max_len={effHead}) leave {room} state tokens per window, but the scan was sized for {sized} from the "
            + $"agent's config (max_len={Config.MaxLen} head_max_len={Config.HeadMaxLen}). Every window would be re-truncated and parts "
            + "of the document would reach no model. Pass window=/stride= explicitly, or call predict_batch directly, if you need a start hook to change either.");
    }

    /// <summary>
    /// predict_long's recorder of what the start-hook chain left for inference to run on (agent.py <c>_start_evidence</c>): whether a
    /// hook answered the call, the states and questions that reached inference, and which window produced each answer. The probe goes
    /// last among the start hooks, so it sees exactly what inference is about to act on.
    /// </summary>
    internal sealed class ScanEvidence
    {
        private readonly bool _trackAnswers;
        // (question id, answer) by reference -> the window that produced it; null when one object was emitted for several windows.
        private Dictionary<(string, Answer), int?>? _answers;

        internal ScanEvidence(bool trackAnswers)
        {
            _trackAnswers = trackAnswers;
            Probe = new _StartAdapter(Record);
        }

        internal ILayaHook Probe { get; }

        internal bool Answered { get; private set; }

        internal List<object?>? States { get; private set; }

        internal List<KeyValuePair<string, QuestionType>>? QuestionTypes { get; private set; }

        internal QuestionSet? Questions { get; private set; }

        internal int? MaxLen { get; private set; }

        internal int? HeadMaxLen { get; private set; }

        private void Record(PredictContext ctx)
        {
            Answered = ctx.Results is not null;
            States = ctx.States is null ? [] : [.. ctx.States];
            // Only the inference schema, and not when a hook has already answered the call.
            if (ctx.Results is null && ctx.Questions is not null)
                QuestionTypes = [.. ctx.Questions.Select(q => new KeyValuePair<string, QuestionType>(q.Key, q.Value.Type))];
            // What the budget and the questions actually are once the chain has run: recorded, never judged here.
            MaxLen = ctx.MaxLen;
            HeadMaxLen = ctx.HeadMaxLen;
            Questions = ctx.Questions is { Count: > 0 } ? new QuestionSet(ctx.Questions) : new QuestionSet();
            // predict_batch calls this before any end hook, so an end observer would already see reordered rows.
            if (_trackAnswers) ctx.RecordScanResults = RecordResults;
        }

        private void RecordResults(PredictContext ctx)
        {
            if (Answered) return;
            var recorded = new Dictionary<(string, Answer), int?>();
            var index = 0;
            foreach (var result in ctx.Results!)
            {
                foreach (var id in result.Ids)
                {
                    var key = (id, result[id]);
                    recorded[key] = recorded.ContainsKey(key) ? null : index;
                }
                index++;
            }
            _answers = recorded;
        }

        /// <summary>The window that produced <paramref name="answer"/>, <paramref name="fallback"/> when no hook chain ran, null when it cannot be attributed.</summary>
        internal int? AnswerIndex(string id, Answer answer, int fallback) =>
            _answers is null ? fallback : _answers.GetValueOrDefault((id, answer));

        /// <summary>A question as the sequence builder reads it: type, rendered instructions and rendered options.</summary>
        internal sealed record QuestionShape(QuestionType Type, string Instructions, string[] Options)
        {
            public bool Equals(QuestionShape? other) =>
                other is not null && Type == other.Type && Instructions == other.Instructions && Options.AsSpan().SequenceEqual(other.Options);

            public override int GetHashCode() => HashCode.Combine(Type, Instructions, Options.Length);
        }

        /// <summary>
        /// An independent copy of the questions by value (agent.py <c>copy.deepcopy(questions)</c>), so an in-place edit to a
        /// mutable instructions or description object the caller's set still holds is seen as a change.
        /// </summary>
        internal static Dictionary<string, QuestionShape> Snapshot(QuestionSet questions) =>
            questions.ToDictionary(q => q.Key, q => new QuestionShape(
                q.Value.Type, SequenceBuilder.RenderInstructions(q.Value), [.. SequenceBuilder.RenderOptions(q.Value)]), StringComparer.Ordinal);

        internal static bool SameQuestions(QuestionSet current, IReadOnlyDictionary<string, QuestionShape> asked)
        {
            if (current.Count != asked.Count) return false;
            foreach (var (id, question) in current)
            {
                if (!asked.TryGetValue(id, out var before)) return false;
                var now = new QuestionShape(question.Type, SequenceBuilder.RenderInstructions(question), [.. SequenceBuilder.RenderOptions(question)]);
                if (!before.Equals(now)) return false;
            }
            return true;
        }
    }
}
