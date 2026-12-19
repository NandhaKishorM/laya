using System.Diagnostics;

namespace Laya;

/// <summary>
/// Mutable state passed to every hook for one call. Ports Python's <c>laya.hooks.PredictContext</c>.
/// </summary>
/// <remarks>
/// <see cref="States"/> / <see cref="Questions"/> may be rewritten by <see cref="ILayaHook.OnPredictStart"/>;
/// <see cref="Results"/> may be rewritten by <see cref="ILayaHook.OnPredictEnd"/>. A start hook can call
/// <see cref="Skip"/> to short-circuit inference with a cached result. A context is compared by identity.
/// </remarks>
public sealed class PredictContext
{
    /// <summary>Create the context of one call.</summary>
    public PredictContext(IReadOnlyList<object?> states, QuestionSet questions)
    {
        States = states;
        Questions = questions;
    }

    /// <summary>The states of the call; a single-state call carries one.</summary>
    public IReadOnlyList<object?> States { get; set; }

    /// <summary>The questions asked about every state.</summary>
    public QuestionSet Questions { get; set; }

    /// <summary>Shared by every hook of one call.</summary>
    public string RunId { get; set; } = Guid.NewGuid().ToString("N");

    /// <summary>The results: set by <see cref="Skip"/> before inference, filled in by the engine otherwise.</summary>
    public IReadOnlyList<LayaResult>? Results { get; set; }

    /// <summary>Router: the routing decision.</summary>
    public RouteDecision? Decision { get; set; }

    /// <summary>The resolved checkpoint name.</summary>
    public string? Model { get; set; }

    /// <summary>The engine that serves the call.</summary>
    public object? Agent { get; set; }

    /// <summary>The router that routed the call, if any.</summary>
    public object? Router { get; set; }

    /// <summary>Per-call token budget override; <see langword="null"/> is the checkpoint's own.</summary>
    public int? MaxLen { get; set; }

    /// <summary>Per-call question-head budget override; <see langword="null"/> is the checkpoint's own.</summary>
    public int? HeadMaxLen { get; set; }

    /// <summary>The aggregated input and output tokens, once there are results.</summary>
    public Usage? Usage { get; set; }

    /// <summary>When the call started, in seconds on the <see cref="Stopwatch"/> clock (Python's <c>time.perf_counter()</c>).</summary>
    public double StartedAt { get; set; } = Stopwatch.GetTimestamp() / (double)Stopwatch.Frequency;

    /// <summary>Milliseconds from <see cref="StartedAt"/> to the end of inference, set before the end hooks run.</summary>
    public double? ElapsedMs { get; set; }

    /// <summary>The failure of the call, set before <see cref="ILayaHook.OnError"/> and visible to the end hooks.</summary>
    public Exception? Error { get; set; }

    // predict_long's recorder of the answers inference produced; run before any end hook (agent.py _start_evidence).
    internal Action<PredictContext>? RecordScanResults { get; set; }

    /// <summary>
    /// Set cached results from a start hook; inference is skipped, end hooks still run. <paramref name="results"/>
    /// replaces the whole call, so it carries one entry per state in <see cref="States"/>, in that order; the one
    /// other accepted shape is a single entry for the whole call, which is what <c>PredictLong</c> takes as the
    /// document's answer.
    /// </summary>
    /// <exception cref="ArgumentException">The count is neither one nor <c>States.Count</c>, so the failure happens
    /// inside the hook, under the caller's <c>HooksRaise</c> policy.</exception>
    public void Skip(IReadOnlyList<LayaResult> results)
    {
        ArgumentNullException.ThrowIfNull(results);
        var states = States;
        if (states is not null && results.Count != 1 && results.Count != states.Count)
            throw new ArgumentException(
                $"ctx.skip() takes one result for the whole call or one per state in ctx.states ({states.Count}); got {results.Count}");
        Results = results;
    }
}

/// <summary>
/// Lifecycle events of a prediction. Implement any subset: every method has a no-op default, so a hook only
/// overrides the events it needs. Ports Python's <c>laya.hooks.Hook</c> protocol.
/// </summary>
public interface ILayaHook
{
    /// <summary>Before the inputs are checked; may rewrite the states, questions and budgets, or call <see cref="PredictContext.Skip"/>.</summary>
    void OnPredictStart(PredictContext ctx) { }

    /// <summary>After inference (and after the abstention gate), also after a failure; may rewrite the results.</summary>
    void OnPredictEnd(PredictContext ctx) { }

    /// <summary>A router has chosen a checkpoint.</summary>
    void OnRoute(PredictContext ctx) { }

    /// <summary>A router loaded a checkpoint.</summary>
    void OnLoad(PredictContext ctx) { }

    /// <summary>A router evicted a checkpoint.</summary>
    void OnEvict(PredictContext ctx) { }

    /// <summary>The call failed; <see cref="PredictContext.Error"/> holds the failure.</summary>
    void OnError(PredictContext ctx) { }
}

/// <summary>No-op base class: derive from it and override only the events you need. Ports Python's <c>BaseHook</c>.</summary>
public class BaseHook : ILayaHook
{
    /// <inheritdoc/>
    public virtual void OnPredictStart(PredictContext ctx) { }

    /// <inheritdoc/>
    public virtual void OnPredictEnd(PredictContext ctx) { }

    /// <inheritdoc/>
    public virtual void OnRoute(PredictContext ctx) { }

    /// <inheritdoc/>
    public virtual void OnLoad(PredictContext ctx) { }

    /// <inheritdoc/>
    public virtual void OnEvict(PredictContext ctx) { }

    /// <inheritdoc/>
    public virtual void OnError(PredictContext ctx) { }
}

/// <summary>The same events as <see cref="ILayaHook"/>, as <see cref="Task"/>-returning methods for <see cref="AsyncHook"/>.</summary>
public interface IAsyncLayaHook
{
    /// <inheritdoc cref="ILayaHook.OnPredictStart"/>
    Task OnPredictStartAsync(PredictContext ctx) => Task.CompletedTask;

    /// <inheritdoc cref="ILayaHook.OnPredictEnd"/>
    Task OnPredictEndAsync(PredictContext ctx) => Task.CompletedTask;

    /// <inheritdoc cref="ILayaHook.OnRoute"/>
    Task OnRouteAsync(PredictContext ctx) => Task.CompletedTask;

    /// <inheritdoc cref="ILayaHook.OnLoad"/>
    Task OnLoadAsync(PredictContext ctx) => Task.CompletedTask;

    /// <inheritdoc cref="ILayaHook.OnEvict"/>
    Task OnEvictAsync(PredictContext ctx) => Task.CompletedTask;

    /// <inheritdoc cref="ILayaHook.OnError"/>
    Task OnErrorAsync(PredictContext ctx) => Task.CompletedTask;
}

/// <summary>
/// Wraps a hook whose events return a <see cref="Task"/> so the synchronous engine can run it: each event is run to
/// completion on the thread pool and the caller blocks on it, as Python's <c>run_coroutine_sync</c> does, so it works
/// from a synchronous caller and from one already inside a <see cref="SynchronizationContext"/> without deadlocking.
/// Ports Python's <c>AsyncHook</c>.
/// </summary>
public sealed class AsyncHook : ILayaHook
{
    private readonly IAsyncLayaHook _hook;
    private readonly TaskScheduler _scheduler;

    /// <param name="hook">The wrapped hook.</param>
    /// <param name="scheduler">Where its tasks start; the thread pool by default. It must not be the calling thread's own scheduler.</param>
    public AsyncHook(IAsyncLayaHook hook, TaskScheduler? scheduler = null)
    {
        if (hook is null)
            throw new ArgumentNullException(null,
                $"AsyncHook wraps an object implementing at least one of {HookEvents.AllNames}; got NoneType");
        _hook = hook;
        _scheduler = scheduler ?? TaskScheduler.Default;
    }

    /// <summary>The wrapped hook.</summary>
    public IAsyncLayaHook Hook => _hook;

    private void Run(Func<Task> start) =>
        Task.Factory.StartNew(start, CancellationToken.None, TaskCreationOptions.DenyChildAttach, _scheduler)
            .Unwrap().GetAwaiter().GetResult();

    /// <inheritdoc/>
    public void OnPredictStart(PredictContext ctx) => Run(() => _hook.OnPredictStartAsync(ctx));

    /// <inheritdoc/>
    public void OnPredictEnd(PredictContext ctx) => Run(() => _hook.OnPredictEndAsync(ctx));

    /// <inheritdoc/>
    public void OnRoute(PredictContext ctx) => Run(() => _hook.OnRouteAsync(ctx));

    /// <inheritdoc/>
    public void OnLoad(PredictContext ctx) => Run(() => _hook.OnLoadAsync(ctx));

    /// <inheritdoc/>
    public void OnEvict(PredictContext ctx) => Run(() => _hook.OnEvictAsync(ctx));

    /// <inheritdoc/>
    public void OnError(PredictContext ctx) => Run(() => _hook.OnErrorAsync(ctx));

    /// <inheritdoc/>
    public override string ToString() => $"AsyncHook({_hook})";
}

/// <summary>
/// The hooks of one call, on top of the ones installed on the engine: they run after the defaults and the installed hooks.
/// Ports the <c>hooks=</c>, <c>on_predict_start=</c>, <c>on_predict_end=</c>, <c>hooks_raise=</c> and <c>hooks_timeout=</c>
/// arguments of Python's <c>predict_batch</c>.
/// </summary>
public abstract class LayaHookCallOptions
{
    /// <summary>Hooks for this call, run after the installed ones.</summary>
    public IEnumerable<ILayaHook>? Hooks { get; init; }

    /// <summary>A start hook for this call; it may rewrite the states and questions or call <see cref="PredictContext.Skip"/>.</summary>
    public Action<PredictContext>? OnPredictStart { get; init; }

    /// <summary>An end hook for this call; it may rewrite the results.</summary>
    public Action<PredictContext>? OnPredictEnd { get; init; }

    /// <summary>Overrides the engine's <c>HooksRaise</c> for this call; <see langword="null"/> inherits it.</summary>
    public bool? HooksRaise { get; init; }

    /// <summary>Overrides the engine's <c>HooksTimeout</c> (seconds) for this call; <see langword="null"/> inherits it.</summary>
    public double? HooksTimeout { get; init; }
}
