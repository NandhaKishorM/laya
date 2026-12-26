using System.Numerics;
using System.Runtime.CompilerServices;

namespace Laya;

// The registry of checkpoint names: Python's Router.resolve, register, unregister and registered, and the checks of _add
// (router.py:946-1098).
public sealed partial class LayaRouter
{
    /// <summary>
    /// Python's <c>canonical_name</c>: trim, lowercase and resolve an alias, without asking whether the result names a checkpoint.
    /// </summary>
    internal static string CanonicalName(string name)
    {
        var key = PythonStr.Lower(PythonStr.Strip(name));
        return Aliases.TryGetValue(key, out var mapped) ? mapped : key;
    }

    /// <summary>
    /// The canonical name of a checkpoint this router knows: a built-in one, an alias, or one that was registered (Python's
    /// <c>Router.resolve</c>). Everything on the router that takes a checkpoint name goes through here, so a checkpoint registered as
    /// <c>papers</c> is accepted wherever <c>english</c> is: <c>model</c>, <c>task</c>, <see cref="Load"/>, <see cref="Unload"/>,
    /// <see cref="Preload"/>, <see cref="LayaRouterOptions.Revisions"/>. The static <see cref="NormaliseName"/> knows only the built-in ones.
    /// </summary>
    /// <exception cref="ArgumentException">The name matches no checkpoint or alias, with Python's text (the registered names are listed).</exception>
    public string Resolve(string name)
    {
        ArgumentNullException.ThrowIfNull(name);
        var key = CanonicalName(name);
        lock (_lock)
        {
            if (_models.ContainsKey(key)) return key;
            throw new ArgumentException(
                $"unknown model {PythonStr.Repr(name)}; choose one of {PyList(_modelNames)} (or an alias: {PyList(Aliases.Keys)})");
        }
    }

    /// <summary>
    /// Add a checkpoint under <paramref name="name"/>, to be served beside the built-in ones (Python's <c>Router.register</c>).
    /// Nothing is downloaded or built here: the checkpoint loads on first use like the built-in ones, is evicted and unloaded
    /// like them, and counts toward <see cref="LayaRouterOptions.MaxLoaded"/> like them.
    /// </summary>
    /// <param name="name">
    /// Lowercase letters, digits, <c>.</c>, <c>_</c> and <c>-</c>, starting with a letter or digit (no <c>/</c>, because a Hub id or a
    /// path is a source). It is trimmed and lowercased, and an alias is resolved, so <c>Papers</c> is <c>papers</c> and <c>ml</c> is
    /// <c>multilingual</c>. <c>auto</c> and <c>vega</c> are refused. A built-in name (or an alias of one) re-points that checkpoint
    /// to the source for this router.
    /// </param>
    /// <param name="source">
    /// What <c>laya.load</c> accepts: a Hub repository id, a <c>(repo, subfolder)</c> pair, or a local directory holding the exported
    /// checkpoint (see <see cref="CheckpointSource"/>; a string converts implicitly). A string that starts with <c>~</c> is a local path
    /// and is expanded. <see langword="null"/> registers the name with no source: it can be attached, not loaded.
    /// </param>
    /// <param name="description">Free text about the checkpoint, reported by <see cref="Registered"/>.</param>
    /// <returns>The canonical name.</returns>
    /// <remarks>
    /// A name within one edit of a built-in one is still registered, with a warning (through <see cref="System.Diagnostics.Trace"/>, once per call
    /// site) that names both and leaves the built-in unchanged. A nested <c>LAYA_SHA256_DIGESTS</c> entry for the name is picked up here.
    /// A refused call leaves the router as it was. Registering an existing name replaces its source and, when the source differs,
    /// unloads the resident checkpoint and fires <see cref="ILayaHook.OnEvict"/>; the same source keeps it. A build of the old source in
    /// flight is waited for, answers only the callers already waiting for it, and is never cached; a later load builds the new source.
    /// </remarks>
    /// <exception cref="ArgumentException">
    /// The name is invalid (Python's <c>ValueError</c>, in its order: the name pattern, <c>auto</c>, <c>vega</c>), or the source is not
    /// a string, a <see cref="CheckpointSource"/>, a one- or two-string pair or <see langword="null"/> (Python's <c>TypeError</c>),
    /// or a nested <c>LAYA_SHA256_DIGESTS</c> is malformed. Texts are Python's.
    /// </exception>
    [WarnSite, MethodImpl(MethodImplOptions.NoInlining)]
    public string Register(string name, CheckpointSource? source, string? description = null) =>
        RegisterCore(name, source, description);

    /// <summary>
    /// <see cref="Register(string, CheckpointSource?, string?)"/> with Python's untyped source: a string, a
    /// <see cref="CheckpointSource"/>, <see langword="null"/>, or a sequence (an array, a list or a tuple) of one or two strings, the
    /// second of which may be <see langword="null"/>. Anything else is refused with Python's <c>TypeError</c> text.
    /// </summary>
    [WarnSite, MethodImpl(MethodImplOptions.NoInlining)]
    public string Register(string name, object? source, string? description = null) =>
        RegisterCore(name, source, description);

    private string RegisterCore(string name, object? source, string? description)
    {
        string key;
        ManualResetEventSlim? pending;
        List<string> freed;
        lock (_lock)
        {
            ThrowIfDisposed();
            key = name is null ? "none" : CanonicalName(name);
            // router.py:983-986: what a refused call must put back.
            var hadModel = _models.TryGetValue(key, out var oldSource);
            var hadDigest = _pins.TryGetDigest(key, out var oldDigest);
            var hadDescription = _descriptions.TryGetValue(key, out var oldDescription);
            try
            {
                key = AddModel(name, source);
                if (!_pins.TryGetDigest(key, out _))
                {
                    // A nested LAYA_SHA256_DIGESTS names no file of this checkpoint: the empty placeholder the constructor gives every
                    // model keeps the loader from reading the nested map as an artifact map.
                    if (DigestsFromEnvByName([key], CanonicalName).TryGetValue(key, out var fromEnv))
                        _pins.SetDigest(key, fromEnv);
                }
                if (description is not null) _descriptions[key] = description;
            }
            catch
            {
                if (hadModel) _models[key] = oldSource;
                else RemoveModel(key);
                if (hadDigest) _pins.SetDigest(key, oldDigest);
                else _pins.RemoveDigest(key);
                if (hadDescription) _descriptions[key] = oldDescription!;
                else _descriptions.Remove(key);
                throw;
            }
            if (!hadModel || Equals(oldSource, _models[key])) return key;
            (pending, freed) = Retire(key);
        }
        if (pending is not null) AwaitBuild(pending);   // outside the lock, for a build of the old source
        DispatchLifecycle(HookEvent.Evict, freed);
        return key;
    }

    // Must be called with _lock held. Python's _retire_locked (router.py:1038): detaches the resident checkpoint before the
    // name can be reused, and marks a pending build so it never publishes into the replacement's cache. The build stays in
    // _loading for Unload() to see. Returns what to wait for and what was detached.
    private (ManualResetEventSlim? Pending, List<string> Freed) Retire(string key)
    {
        ManualResetEventSlim? pending = null;
        if (_loading.TryGetValue(key, out var build) && !build.Retired)
        {
            build.Retired = true;
            pending = build.Done;
        }
        return (pending, Drop(key));
    }

    /// <summary>
    /// Remove a registered checkpoint: its source, description, revision and digest entries, and the resident checkpoint (Python's
    /// <c>Router.unregister</c>). The name is gone at once: a request that names it afterwards gets the unknown-model error. A build
    /// of it in flight is waited for; its callers get the checkpoint they asked for, which is never cached. Fires
    /// <see cref="ILayaHook.OnEvict"/> when it freed a resident checkpoint.
    /// </summary>
    /// <exception cref="ArgumentException">
    /// The name is unknown, or a built-in checkpoint (re-point it with <see cref="Register(string, CheckpointSource?, string?)"/>, it cannot be removed), or this
    /// router's default.
    /// </exception>
    public void Unregister(string name)
    {
        ManualResetEventSlim? pending;
        List<string> freed;
        lock (_lock)
        {
            var key = Resolve(name);
            if (IsBuiltIn(key))
                throw new ArgumentException($"{PythonStr.Repr(key)} is a built-in checkpoint and cannot be unregistered");
            if (key == DefaultName)
                throw new ArgumentException(
                    $"{PythonStr.Repr(key)} is this Router's default checkpoint; set another default before unregistering it");
            ThrowIfDisposed();
            RemoveModel(key);
            _descriptions.Remove(key);
            _pins.Remove(key);
            (pending, freed) = Retire(key);
        }
        if (pending is not null) AwaitBuild(pending);
        DispatchLifecycle(HookEvent.Evict, freed);
    }

    /// <summary>
    /// The checkpoints registered beside the built-in ones, in order (Python's <c>Router.registered</c>): name to source and
    /// description. A name that was attached with no source is listed with a <see langword="null"/> source.
    /// </summary>
    public IReadOnlyDictionary<string, RegisteredCheckpoint> Registered
    {
        get
        {
            var result = new Dictionary<string, RegisteredCheckpoint>(StringComparer.Ordinal);
            lock (_lock)
            {
                foreach (var name in _modelNames)
                {
                    if (IsBuiltIn(name)) continue;
                    result[name] = new RegisteredCheckpoint(name, _models[name]?.ToString(), _descriptions.GetValueOrDefault(name));
                }
            }
            return result;
        }
    }

    // The registry as the probe and the tests read it.
    internal IReadOnlyList<string> ModelNames
    {
        get { lock (_lock) return [.. _modelNames]; }
    }

    internal CheckpointSource? SourceOf(string name)
    {
        lock (_lock) return _models[Resolve(name)];
    }

    internal IReadOnlyDictionary<string, string?> RevisionPins
    {
        get { lock (_lock) return _pins.Revisions(); }
    }

    internal IReadOnlyDictionary<string, IReadOnlyDictionary<string, string>?> DigestPins
    {
        get { lock (_lock) return _pins.Digests(); }
    }

    // Must be called with _lock held.
    private void RemoveModel(string key)
    {
        if (_models.Remove(key)) _modelNames.Remove(key);
    }

    // Python's _add (router.py:1054-1098), validation in this order: the name pattern, `auto`, `vega`, the source type, the pair
    // shape, the `~` expansion, then the near-typo warning; only then is anything stored. Must be called with _lock held.
    private string AddModel(string? name, object? source)
    {
        var key = name is null ? "none" : CanonicalName(name);
        if (!IsBuiltIn(key))
        {
            if (name is null || !NameRegex.IsMatch(key))
                throw new ArgumentException(
                    $"invalid checkpoint name {ReprOf(name)}: use lowercase letters, digits, '.', '_' or '-', starting with a letter or digit");
            if (key == "auto")
                throw new ArgumentException(
                    $"invalid checkpoint name {ReprOf(name)}: 'auto' means automatic routing in every model= argument");
            if (key == "vega")
                throw new ArgumentException(
                    $"invalid checkpoint name {ReprOf(name)}: it names the vega lane; pass Router(vega=...) to configure it");
        }
        var spec = CoerceSource(name, source)?.ExpandUser();
        if (!IsBuiltIn(key) && NearBuiltIn(key) is { } near)
            WarnOnce.Warn(
                $"laya: checkpoint name {PythonStr.Repr(key)} is one edit from the built-in {PythonStr.Repr(near)}; it is registered "
                + $"as a separate checkpoint and {PythonStr.Repr(near)} is unchanged.");
        if (!_models.ContainsKey(key)) _modelNames.Add(key);
        _models[key] = spec;
        return key;
    }

    // router.py:1067-1081: the source types and the pair shape, with Python's texts.
    private static CheckpointSource? CoerceSource(string? name, object? source)
    {
        switch (source)
        {
            case null: return null;
            case CheckpointSource known: return known;
            case string text: return CheckpointSource.Of(text);
        }
        var parts = SequenceOf(source);
        if (parts is null)
            throw new ArgumentException(
                $"checkpoint source for {ReprOf(name)} must be a repo id, a local path or a (repo, subfolder) pair, got {PythonTypeName(source)}");
        // `_split` pads with one None, so an empty pair, a third part, a number part and a pair of nothing are refused here.
        if (parts.Count is < 1 or > 2 || parts.Any(p => p is not (null or string)) || !parts.Any(p => p is string))
            throw new ArgumentException(
                $"checkpoint source for {ReprOf(name)} must be a repo id, a local path or a (repo, subfolder) pair of strings, got {PythonRepr(source)}");
        // Python accepts (None, "subfolder") and fails later in Agent(None); there is no repo to name here.
        if (parts[0] is not string repo)
            throw new ArgumentException(
                $"checkpoint source for {ReprOf(name)} must name a repo or a local path as the first part of the pair, got {PythonRepr(source)}");
        return CheckpointSource.Of(repo, parts.Count > 1 ? (string?)parts[1] : null);
    }

    private static List<object?>? SequenceOf(object source)
    {
        switch (source)
        {
            case ITuple tuple:
                return [.. Enumerable.Range(0, tuple.Length).Select(i => tuple[i])];
            case System.Collections.IList list:
                return [.. list.Cast<object?>()];
            default:
                return null;
        }
    }

    // Python's repr of what a caller passed as a source: an array reads as the tuple a pair is in Python, a list as a list.
    private static string PythonRepr(object? value) => value switch
    {
        null => "None",
        bool b => b ? "True" : "False",
        string s => PythonStr.Repr(s),
        sbyte or byte or short or ushort or int or uint or long or ulong => Convert.ToString(value, System.Globalization.CultureInfo.InvariantCulture)!,
        BigInteger big => big.ToString(System.Globalization.CultureInfo.InvariantCulture),
        float f => PythonFloat.Repr((double)f),
        double d => PythonFloat.Repr(d),
        ITuple or Array => PythonSequenceRepr(SequenceOf(value)!, "(", ")"),
        System.Collections.IList => PythonSequenceRepr(SequenceOf(value)!, "[", "]"),
        _ => value.ToString() ?? "None",
    };

    private static string PythonSequenceRepr(List<object?> parts, string open, string close) =>
        open + string.Join(", ", parts.Select(PythonRepr)) + (open == "(" && parts.Count == 1 ? "," : "") + close;

    // Python's type(source).__name__.
    private static string PythonTypeName(object value) => value switch
    {
        bool => "bool",
        sbyte or byte or short or ushort or int or uint or long or ulong or BigInteger => "int",
        float or double or decimal => "float",
        System.Collections.IDictionary => "dict",
        IEnumerable<KeyValuePair<string, object?>> => "dict",
        _ => value.GetType().Name,
    };

    private static string ReprOf(string? name) => name is null ? "None" : PythonStr.Repr(name);

    // Python's _near_builtin (router.py:156): the built-in name within one edit of `key`, compared with the names only, not their aliases.
    private static string? NearBuiltIn(string key)
    {
        foreach (var name in BuiltInNames)
        {
            if (Math.Abs(key.Length - name.Length) > 1) continue;
            if (EditDistance(key, name) == 1) return name;
        }
        return null;
    }

    // Python's _edit_distance (router.py:129): insert, delete, substitute and adjacent swap, which counts as one edit.
    private static int EditDistance(string left, string right)
    {
        if (left == right) return 0;
        int n = left.Length, m = right.Length;
        int[]? prev2 = null;
        var prev = new int[m + 1];
        for (var j = 0; j <= m; j++) prev[j] = j;
        for (var i = 1; i <= n; i++)
        {
            var cur = new int[m + 1];
            cur[0] = i;
            var lc = left[i - 1];
            for (var j = 1; j <= m; j++)
            {
                var rc = right[j - 1];
                var cost = lc == rc ? 0 : 1;
                var best = Math.Min(Math.Min(cur[j - 1] + 1, prev[j] + 1), prev[j - 1] + cost);
                if (prev2 is not null && j > 1 && lc == right[j - 2] && left[i - 2] == rc)
                    best = Math.Min(best, prev2[j - 2] + 1);
                cur[j] = best;
            }
            prev2 = prev;
            prev = cur;
        }
        return prev[m];
    }
}
