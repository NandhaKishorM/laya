using System.Collections.Concurrent;
using System.Diagnostics;
using System.Runtime.ExceptionServices;

namespace Laya;

/// <summary>
/// The hooks of one <see cref="LayaRouter.Route(object?, QuestionSet?, string?, string?, string?, LangGuess?, LayaRouteOptions?)"/>
/// or <see cref="LayaRouter.RouteBatch(IReadOnlyList{LayaBatchRequest}, LayaRouteOptions?)"/> call. Ports the <c>hooks=</c>,
/// <c>hooks_raise=</c> and <c>hooks_timeout=</c> arguments of Python's <c>Router.route</c> / <c>route_batch</c>; only an
/// <c>OnRoute</c> event runs there, so <see cref="LayaHookCallOptions.OnPredictStart"/> and
/// <see cref="LayaHookCallOptions.OnPredictEnd"/> have no effect on a route.
/// </summary>
public sealed class LayaRouteOptions : LayaHookCallOptions
{
}

public sealed partial class LayaRouter
{
    // Python's `hooks` / `hooks_raise` / `hooks_concurrent` / `hooks_timeout` (router.py:767-771).
    private readonly HookRegistry _hooks;
    private readonly object? _hooksLock;
    private volatile bool _hooksRaise;
    private volatile object? _hooksTimeout;   // a boxed double, so a read is atomic

    /// <summary>The hooks installed on this router, a snapshot, in order.</summary>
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

    /// <summary>Install a hook; it runs after the defaults and the hooks installed before it. Returns the router for chaining.</summary>
    /// <exception cref="ArgumentNullException">With Python's <c>TypeError</c> text for a null hook.</exception>
    public LayaRouter AddHook(ILayaHook hook) => AddHooks([hook]);

    /// <summary>Install a sequence of hooks. Returns the router for chaining.</summary>
    public LayaRouter AddHooks(IEnumerable<ILayaHook> hooks)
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

    // The router's hook settings, validated before anything is built (router.py:767-771).
    private static (List<ILayaHook> Hooks, double? Timeout) HookSettings(LayaRouterOptions options) =>
        (LayaHooks.Normalise(options.Hooks, options.OnPredictStart, options.OnPredictEnd),
         LayaHooks.ValidateTimeout(options.HooksTimeout));

    // router.py:415-420 and check_agent_kwargs: the hook family has its own home on the router, and an engine template
    // carrying it would fire from two registries at once.
    private static void RefuseTemplateHooks(LayaOptions template)
    {
        var reserved = new List<string>();
        if (template.Hooks is not null) reserved.Add("hooks");
        if (template.HooksConcurrent is false) reserved.Add("hooks_concurrent");
        if (template.HooksRaise is false) reserved.Add("hooks_raise");
        if (template.HooksTimeout is not null) reserved.Add("hooks_timeout");
        if (template.OnPredictEnd is not null) reserved.Add("on_predict_end");
        if (template.OnPredictStart is not null) reserved.Add("on_predict_start");
        if (reserved.Count > 0)
            throw new ArgumentException(
                $"Router sets {string.Join(", ", reserved.Select(PythonStr.Repr))} itself; set them on LayaRouterOptions "
                + "instead of LayaRouterOptions.EngineOptions");
    }

    // ── on_route ──────────────────────────────────────────────────────────────

    // Python's `_has_on_route` (router.py:424): a hook counts only if its class implements OnRoute itself, as a method of an
    // ILayaHook class or an override of BaseHook.OnRoute; the inherited no-op default does not. An AsyncHook is read through
    // to the hook it wraps.
    private static readonly ConcurrentDictionary<(Type Type, bool Wraps), bool> OnRouteCache = new();

    internal static bool HasOnRoute(IEnumerable<ILayaHook> hooks)
    {
        foreach (var hook in hooks)
        {
            var type = hook is AsyncHook wrapped ? wrapped.Hook.GetType() : hook.GetType();
            var wraps = hook is AsyncHook;
            if (OnRouteCache.GetOrAdd((type, wraps), key => key.Wraps ? ImplementsOnRoute(key.Type, typeof(IAsyncLayaHook), "OnRouteAsync", null)
                                                                  : ImplementsOnRoute(key.Type, typeof(ILayaHook), "OnRoute", typeof(BaseHook))))
                return true;
        }
        return false;
    }

    private static bool ImplementsOnRoute(Type type, Type contract, string name, Type? defaultBase)
    {
        if (!contract.IsAssignableFrom(type)) return false;
        var map = type.GetInterfaceMap(contract);
        var at = Array.FindIndex(map.InterfaceMethods, m => m.Name == name);
        var target = map.TargetMethods[at];
        // An interface default the class does not replace.
        if (target is null || target.DeclaringType == contract) return false;
        // A virtual implementation is looked up from the most derived class, so an override counts.
        if (target.IsVirtual && !target.IsFinal)
            target = type.GetMethod(name, [typeof(PredictContext)]) ?? target;
        return target.DeclaringType != defaultBase;
    }

    // ── lifecycle (router.py:1159) ────────────────────────────────────────────

    // on_load / on_evict see the defaults and the installed hooks only, never a call's own (router.py:1085, 1161).
    private void DispatchLifecycle(HookEvent ev, IReadOnlyList<LayaCheckpoint> names, object? agent = null)
    {
        foreach (var name in names)
        {
            var ctx = new PredictContext([], new QuestionSet()) { Model = CheckpointName(name), Router = this, Agent = agent };
            LayaHooks.Dispatch(LayaHooks.Compose(_hooks.Snapshot), ev, ctx, _hooksRaise, _hooksLock, HooksTimeout);
        }
    }

    // ── batch ends (router.py:2136) ───────────────────────────────────────────

    /// <summary>
    /// Finish each request of a batch the way <c>Predict</c> finishes one. <paramref name="error"/> is the exception that failed
    /// the batch, if one did: every context then fails with it and gets <c>OnError</c> before its <c>OnPredictEnd</c>. Contexts
    /// end in reverse of the order they started; every context gets its <c>OnPredictEnd</c> even if another's hooks fail, and the
    /// first such failure is thrown afterwards. On a failed context a failing hook rides on its error instead.
    /// </summary>
    private void EndContexts(
        IReadOnlyList<ILayaHook> active, List<PredictContext> contexts, bool raiseErrors, double? timeout, Exception? error = null)
    {
        var now = Stopwatch.GetTimestamp() / (double)Stopwatch.Frequency;
        foreach (var ctx in contexts)
        {
            ctx.ElapsedMs = (now - ctx.StartedAt) * 1000.0;
            if (error is not null) ctx.Error = error;
        }
        Exception? first = null;
        for (var i = contexts.Count - 1; i >= 0; i--)
        {
            var ctx = contexts[i];
            foreach (var ev in ctx.Error is not null ? new[] { HookEvent.Error, HookEvent.PredictEnd } : [HookEvent.PredictEnd])
            {
                try
                {
                    LayaHooks.Dispatch(active, ev, ctx, raiseErrors, _hooksLock, timeout);
                }
                catch (Exception hookExc)
                {
                    if (ctx.Error is not null) ctx.Error.Data[LayaEngine.HookErrorKey] = hookExc;
                    else first ??= hookExc;
                }
            }
        }
        if (first is not null) ExceptionDispatchInfo.Capture(first).Throw();
    }

    private static object? StateOf(PredictContext ctx) =>
        ctx.States is { Count: > 0 } states ? states[0] : throw new IndexOutOfRangeException("list index out of range");

    private static LayaResult FirstResult(PredictContext ctx) =>
        ctx.Results is null ? throw new InvalidOperationException("an on_predict_end hook cleared ctx.Results")
        : ctx.Results.Count > 0 ? ctx.Results[0] : throw new IndexOutOfRangeException("list index out of range");
}
