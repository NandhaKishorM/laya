using System.Globalization;
using System.Runtime.ExceptionServices;

namespace Laya;

/// <summary>The events of <see cref="ILayaHook"/> by Python's names (<c>HOOK_EVENTS</c>).</summary>
internal enum HookEvent { PredictStart, PredictEnd, Route, Load, Evict, Error }

internal static class HookEvents
{
    internal static readonly string[] Names =
        ["on_predict_start", "on_predict_end", "on_route", "on_load", "on_evict", "on_error"];

    internal static string AllNames => string.Join(", ", Names);

    internal static string Name(HookEvent ev) => Names[(int)ev];

    internal static void Invoke(ILayaHook hook, HookEvent ev, PredictContext ctx)
    {
        switch (ev)
        {
            case HookEvent.PredictStart: hook.OnPredictStart(ctx); break;
            case HookEvent.PredictEnd: hook.OnPredictEnd(ctx); break;
            case HookEvent.Route: hook.OnRoute(ctx); break;
            case HookEvent.Load: hook.OnLoad(ctx); break;
            case HookEvent.Evict: hook.OnEvict(ctx); break;
            default: hook.OnError(ctx); break;
        }
    }
}

// Python's _StartAdapter / _EndAdapter: a plain callable as a single-event hook. The class names are the ones the
// timeout and warning texts print.
internal sealed class _StartAdapter(Action<PredictContext> fn) : ILayaHook
{
    public void OnPredictStart(PredictContext ctx) => fn(ctx);
}

internal sealed class _EndAdapter(Action<PredictContext> fn) : ILayaHook
{
    public void OnPredictEnd(PredictContext ctx) => fn(ctx);
}

/// <summary>
/// The process-wide default hooks and the helpers around hook dispatch. Ports the module-level functions of Python's
/// <c>laya.hooks</c> (<c>default_hooks</c>, <c>set_default_hooks</c>, <c>add_default_hook</c>, <c>clear_default_hooks</c>,
/// <c>validate_timeout</c>, <c>aggregate_usage</c>).
/// </summary>
public static class LayaHooks
{
    private static readonly Lock DefaultsLock = new();
    private static ILayaHook[] _defaults = [];
    private static readonly AsyncLocal<bool> SkipDefaults = new();

    /// <summary>The process-wide hooks, a copy, in order. Empty unless set through <see cref="SetDefaultHooks"/>.</summary>
    public static IReadOnlyList<ILayaHook> DefaultHooks()
    {
        lock (DefaultsLock) return [.. _defaults];
    }

    /// <summary>
    /// Replace the process-wide default hooks. Defaults run before installed and per-call hooks for every engine and
    /// router in the process, so a tracer or metrics hook does not have to be threaded through every construction.
    /// </summary>
    public static void SetDefaultHooks(
        IEnumerable<ILayaHook>? hooks = null, Action<PredictContext>? onPredictStart = null,
        Action<PredictContext>? onPredictEnd = null)
    {
        var normalised = Normalise(hooks, onPredictStart, onPredictEnd);
        lock (DefaultsLock) _defaults = [.. normalised];
    }

    /// <summary>Append one hook to the process-wide defaults.</summary>
    public static void AddDefaultHook(ILayaHook hook) => AddDefaultHooks([hook]);

    /// <summary>Append a sequence of hooks to the process-wide defaults.</summary>
    public static void AddDefaultHooks(IEnumerable<ILayaHook> hooks)
    {
        var normalised = Normalise(hooks);
        lock (DefaultsLock) _defaults = [.. _defaults, .. normalised];
    }

    /// <summary>Remove every process-wide default hook.</summary>
    public static void ClearDefaultHooks()
    {
        lock (DefaultsLock) _defaults = [];
    }

    /// <summary>
    /// Return <paramref name="seconds"/> as a positive finite number, or <see langword="null"/> for no limit. A
    /// non-positive or non-finite value is refused here rather than racing the hook.
    /// </summary>
    /// <exception cref="ArgumentException">With Python's <c>ValueError</c> text.</exception>
    public static double? ValidateTimeout(double? seconds)
    {
        if (seconds is not { } value) return null;
        if (!double.IsFinite(value) || value <= 0)
            throw new ArgumentException(
                $"hooks_timeout must be a positive finite number or None; got {PythonFloat.Repr(value)}");
        return value;
    }

    /// <summary>Sum the per-state usage so a hook sees one total for the call: input and output tokens only.</summary>
    public static Usage AggregateUsage(IEnumerable<LayaResult> results)
    {
        var input = 0;
        var output = 0;
        foreach (var result in results)
        {
            input += result.Usage.InputTokens;
            output += result.Usage.OutputTokens;
        }
        return new Usage(input, output);
    }

    /// <summary>
    /// Run the rest of the current logical call without the process-wide defaults: a router that has already dispatched
    /// them calls its engines under this (Python's <c>_SKIP_DEFAULTS</c> context variable).
    /// </summary>
    internal static IDisposable SuppressDefaults()
    {
        var previous = SkipDefaults.Value;
        SkipDefaults.Value = true;
        return new Restore(previous);
    }

    private sealed class Restore(bool previous) : IDisposable
    {
        public void Dispose() => SkipDefaults.Value = previous;
    }

    /// <summary>Flatten hooks and the two convenience delegates into one ordered list; a null entry is refused.</summary>
    internal static List<ILayaHook> Normalise(
        IEnumerable<ILayaHook>? hooks = null, Action<PredictContext>? onPredictStart = null,
        Action<PredictContext>? onPredictEnd = null)
    {
        var result = new List<ILayaHook>();
        if (hooks is not null)
            foreach (var hook in hooks)
            {
                if (hook is null)
                    throw new ArgumentNullException(null,
                        $"hooks entries must implement at least one of {HookEvents.AllNames}; got NoneType. "
                        + "Pass a plain callable as on_predict_start=/on_predict_end= instead.");
                result.Add(hook);
            }
        if (onPredictStart is not null) result.Add(new _StartAdapter(onPredictStart));
        if (onPredictEnd is not null) result.Add(new _EndAdapter(onPredictEnd));
        return result;
    }

    /// <summary>
    /// The effective hook list for one call: the defaults (unless suppressed), then the installed hooks, then the per-call
    /// ones; <paramref name="probes"/> go after the per-call start hooks (predict_long's recorder).
    /// </summary>
    internal static List<ILayaHook> Compose(
        IReadOnlyList<ILayaHook> installed, LayaHookCallOptions? call = null, IReadOnlyList<ILayaHook>? probes = null)
    {
        var hooks = SkipDefaults.Value ? new List<ILayaHook>() : [.. DefaultHooks()];
        hooks.AddRange(installed);
        if (call is null && probes is null) return hooks;
        // normalise_hooks order: the hooks, the start callable, then the end callable.
        var perCall = Normalise(call?.Hooks, call?.OnPredictStart, null);
        hooks.AddRange(perCall);
        if (probes is not null) hooks.AddRange(probes);
        if (call?.OnPredictEnd is { } end) hooks.Add(new _EndAdapter(end));
        return hooks;
    }

    /// <summary>
    /// Call <paramref name="ev"/> on every hook. With <paramref name="raiseErrors"/> false a failure warns and the next hook
    /// runs. <paramref name="gate"/> serialises the calls (re-entrant). <paramref name="timeout"/> bounds each call in seconds:
    /// an overrunning hook raises <see cref="TimeoutException"/> (or warns), and its thread is abandoned, so the timeout
    /// protects the request, not the process.
    /// </summary>
    internal static void Dispatch(
        IReadOnlyList<ILayaHook> hooks, HookEvent ev, PredictContext ctx,
        bool raiseErrors = true, object? gate = null, double? timeout = null)
    {
        foreach (var hook in hooks)
        {
            try
            {
                if (gate is not null)
                    lock (gate) CallHook(hook, ev, ctx, timeout);
                else
                    CallHook(hook, ev, ctx, timeout);
            }
            catch (Exception exc)
            {
                if (raiseErrors) throw;
                // hooks.py:557-562 warns with stacklevel=2: the library line that called dispatch, so identical failures
                // from different user call sites (even under PredictLong's [WarnSite]) show once.
                WarnOnce.WarnAt("dispatch", $"laya: hook {hook.GetType().Name}.{HookEvents.Name(ev)} failed: {exc.Message}");
            }
        }
    }

    private static void CallHook(ILayaHook hook, HookEvent ev, PredictContext ctx, double? timeout)
    {
        var seconds = ValidateTimeout(timeout);
        if (seconds is not { } limit)
        {
            HookEvents.Invoke(hook, ev, ctx);
            return;
        }

        Exception? error = null;
        // The hook runs in a copy of the caller's execution context, so an AsyncLocal value (a request id, a tracing
        // span) the caller set is visible to it on the other thread.
        var context = ExecutionContext.Capture();
        var thread = new Thread(() =>
        {
            try
            {
                if (context is null) HookEvents.Invoke(hook, ev, ctx);
                else ExecutionContext.Run(context, _ => HookEvents.Invoke(hook, ev, ctx), null);
            }
            catch (Exception exc)
            {
                error = exc;
            }
        })
        { IsBackground = true, Name = "laya-hook-timeout" };
        thread.Start();
        var milliseconds = limit * 1000;
        if (!thread.Join(milliseconds >= int.MaxValue ? Timeout.Infinite : (int)Math.Ceiling(milliseconds)))
            // The thread keeps running: it cannot be interrupted. The timeout bounds the request.
            throw new TimeoutException(
                $"laya: hook {hook.GetType().Name}.{HookEvents.Name(ev)} exceeded {FormatG(limit)}s");
        if (error is not null) ExceptionDispatchInfo.Capture(error).Throw();
    }

    /// <summary>Python's <c>"%g"</c>: six significant digits, trailing zeros dropped, an exponent below -4 or from 6 up.</summary>
    internal static string FormatG(double value)
    {
        if (double.IsNaN(value)) return "nan";
        if (double.IsInfinity(value)) return value > 0 ? "inf" : "-inf";
        if (value == 0) return "0";
        var scientific = value.ToString("E5", CultureInfo.InvariantCulture);
        var exponent = int.Parse(scientific[(scientific.IndexOf('E') + 1)..], CultureInfo.InvariantCulture);
        if (exponent < -4 || exponent >= 6)
        {
            var mantissa = scientific[..scientific.IndexOf('E')];
            if (mantissa.Contains('.')) mantissa = mantissa.TrimEnd('0').TrimEnd('.');
            return $"{mantissa}e{(exponent < 0 ? '-' : '+')}{Math.Abs(exponent):00}";
        }
        var fixedText = value.ToString("F" + (5 - exponent), CultureInfo.InvariantCulture);
        return fixedText.Contains('.') ? fixedText.TrimEnd('0').TrimEnd('.') : fixedText;
    }
}

/// <summary>A runtime-mutable hook list: a call reads a snapshot, so adding or removing a hook never disturbs a call in flight.</summary>
internal sealed class HookRegistry
{
    private readonly object _mutex = new();
    private ILayaHook[] _hooks;

    internal HookRegistry(IEnumerable<ILayaHook> hooks) => _hooks = [.. hooks];

    internal IReadOnlyList<ILayaHook> Snapshot => Volatile.Read(ref _hooks);

    internal void Add(IReadOnlyList<ILayaHook> hooks)
    {
        if (hooks.Count == 0) return;
        lock (_mutex) _hooks = [.. _hooks, .. hooks];
    }

    /// <summary>Remove a hook by identity, every copy of it. True if it was installed.</summary>
    internal bool Remove(ILayaHook hook)
    {
        lock (_mutex)
        {
            var remaining = _hooks.Where(installed => !ReferenceEquals(installed, hook)).ToArray();
            var removed = remaining.Length != _hooks.Length;
            _hooks = remaining;
            return removed;
        }
    }

    /// <summary>Remove one occurrence of each hook, the most recent match by identity, leaving everything else in place.</summary>
    internal int RemoveInstances(IReadOnlyList<ILayaHook> hooks)
    {
        if (hooks.Count == 0) return 0;
        var removed = 0;
        lock (_mutex)
        {
            var current = _hooks.ToList();
            foreach (var hook in hooks)
                for (var i = current.Count - 1; i >= 0; i--)
                    if (ReferenceEquals(current[i], hook))
                    {
                        current.RemoveAt(i);
                        removed++;
                        break;
                    }
            _hooks = [.. current];
        }
        return removed;
    }
}

/// <summary>The hooks of a <c>HooksInstalled</c> block; disposing removes them again.</summary>
internal sealed class HooksScope(HookRegistry registry, IReadOnlyList<ILayaHook> added) : IDisposable
{
    private int _disposed;

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) == 0) registry.RemoveInstances(added);
    }
}
