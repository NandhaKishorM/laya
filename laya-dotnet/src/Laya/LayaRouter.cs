using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.ExceptionServices;

namespace Laya;

/// <summary>
/// The routing outcome: which checkpoint, why, and what was detected. Ports Python's
/// <c>RouteDecision</c> (a <c>dict</c> subclass there; a plain record here, since the .NET SDK
/// has no need to serialise it as a raw dictionary).
/// </summary>
/// <remarks>
/// The checkpoint is named by <see cref="Name"/>, the canonical lowercase name, which also covers a checkpoint registered
/// with <see cref="LayaRouter.Register(string, CheckpointSource?, string?)"/>. <see cref="Model"/> is the same checkpoint as a
/// <see cref="LayaCheckpoint"/> and is only defined for the three built-in ones.
/// </remarks>
public sealed record RouteDecision
{
    /// <summary>A decision for the checkpoint called <paramref name="name"/> (a built-in or a registered one).</summary>
    /// <param name="name">The canonical checkpoint name.</param>
    /// <param name="reason">
    /// Human-readable explanation, byte-identical to Python's (including <c>%r</c>-style quoting and
    /// half-even <c>%.0f%%</c> percentage formatting).
    /// </param>
    /// <param name="detection">
    /// The language/script detection behind the decision, or <see langword="null"/> when the model
    /// was picked by an explicit <c>model</c>/<c>task</c>/<c>lang</c> argument instead.
    /// </param>
    /// <param name="workflow">
    /// The typed-decisions workflow the question ids matched, if any — reported even when
    /// <see cref="LayaRouterOptions.AutoTaskDetection"/> is off and so played no part in the decision.
    /// </param>
    public RouteDecision(string name, string reason, LanguageAnalysis? detection, string? workflow)
    {
        ArgumentNullException.ThrowIfNull(name);
        Name = name;
        Reason = reason;
        Detection = detection;
        Workflow = workflow;
    }

    /// <summary>A decision for a built-in checkpoint.</summary>
    public RouteDecision(LayaCheckpoint model, string reason, LanguageAnalysis? detection, string? workflow)
        : this(LayaOptions.CheckpointSubfolder(model), reason, detection, workflow)
    {
    }

    /// <summary>The checkpoint selected: its canonical lowercase name (Python's <c>decision.model</c>).</summary>
    public string Name { get; init; }

    /// <summary>The checkpoint selected, when it is one of the built-in three.</summary>
    /// <exception cref="InvalidOperationException">The decision names a registered checkpoint; read <see cref="Name"/>.</exception>
    public LayaCheckpoint Model
    {
        get => LayaRouter.TryBuiltIn(Name, out var checkpoint)
            ? checkpoint
            : throw new InvalidOperationException(
                $"the checkpoint {PythonStr.Repr(Name)} is a registered name, not a built-in LayaCheckpoint; read RouteDecision.Name");
        init => Name = LayaOptions.CheckpointSubfolder(value);
    }

    /// <summary>Human-readable explanation, byte-identical to Python's.</summary>
    public string Reason { get; init; }

    /// <summary>The language/script detection behind the decision, or <see langword="null"/> when an explicit argument decided.</summary>
    public LanguageAnalysis? Detection { get; init; }

    /// <summary>The typed-decisions workflow the question ids matched, if any.</summary>
    public string? Workflow { get; init; }

    /// <summary>Deconstructs a decision for a built-in checkpoint (as the record this replaced did).</summary>
    public void Deconstruct(out LayaCheckpoint model, out string reason, out LanguageAnalysis? detection, out string? workflow)
    {
        model = Model;
        reason = Reason;
        detection = Detection;
        workflow = Workflow;
    }

    // `Model` throws for a registered name, so it stays out of the text.
    private bool PrintMembers(System.Text.StringBuilder builder)
    {
        builder.Append("Name = ").Append(Name).Append(", Reason = ").Append(Reason)
            .Append(", Detection = ").Append(Detection).Append(", Workflow = ").Append(Workflow);
        return true;
    }
}

/// <summary>Options for a <see cref="LayaRouter"/>.</summary>
public sealed class LayaRouterOptions
{
    /// <summary>
    /// Template used to build each checkpoint's <see cref="LayaEngine"/>: execution provider,
    /// thread counts, <see cref="LayaOptions.AllowDownload"/>, cache directory, HuggingFace
    /// token/repo, <see cref="LayaOptions.LangTemperatures"/> and <see cref="LayaOptions.Calibration"/> are all taken from this template. <see cref="LayaOptions.Checkpoint"/> and
    /// <see cref="LayaOptions.ModelDirectory"/> on the template are ignored — the router always
    /// resolves each checkpoint through its own <see cref="LayaOptions.Checkpoint"/>-aware path
    /// (<c>LAYA_ONNX_ROOT</c>, cache, or download), the same way <see cref="LayaEngine.Create"/> does.
    /// </summary>
    public LayaOptions EngineOptions { get; set; } = new();

    /// <summary>
    /// How many checkpoints stay resident at once (least-recently-used is evicted). Default 2,
    /// matching Python's <c>Router(max_loaded=2)</c>, so alternating two languages does not reload
    /// a checkpoint on every request. Raised automatically by <see cref="LayaRouter.Attach"/> and
    /// <see cref="LayaRouter.Preload"/> to fit what they load.
    /// </summary>
    public int MaxLoaded { get; set; } = 2;

    /// <summary>
    /// Checkpoint used when a state has no letters or its Latin language is undetermined without
    /// non-English evidence. Default
    /// <see cref="LayaCheckpoint.Multilingual"/>, matching Python's default.
    /// </summary>
    // Follows the reference, which moved this to multilingual: undecided Latin text is no
    // evidence of English, and multilingual leads on 50 of the 51 languages swept.
    public LayaCheckpoint Default { get; set; } = LayaCheckpoint.Multilingual;

    /// <summary>
    /// The default as a name: a built-in checkpoint, an alias, or a checkpoint of <see cref="Models"/>
    /// (Python's <c>Router(default="papers")</c>). When set it is used instead of <see cref="Default"/>.
    /// An unknown name makes the constructor throw.
    /// </summary>
    public string? DefaultName { get; set; }

    /// <summary>
    /// Checkpoints served beside the three built-in ones, in order (Python's <c>Router(models=...)</c>): a name
    /// that is not a built-in registers a checkpoint of your own, a built-in name (or an alias) re-points that
    /// checkpoint. Each entry is checked as <see cref="LayaRouter.Register(string, CheckpointSource?, string?)"/> checks it.
    /// A name is canonicalised: trimmed, lowercased and alias-resolved, so <c>Papers</c> is <c>papers</c>.
    /// </summary>
    public IEnumerable<KeyValuePair<string, CheckpointSource?>>? Models { get; set; }

    /// <summary>
    /// Load the built-in checkpoints from their own repositories (<c>convaiinnovations/laya</c>,
    /// <c>convaiinnovations/laya-multilingual</c>, <c>convaiinnovations/laya-typed-decisions</c>, no subfolder) instead of the
    /// bundle repository's subfolders (Python's <c>Router(standalone_repos=True)</c>). Default <see langword="false"/>.
    /// </summary>
    public bool StandaloneRepos { get; set; }

    /// <summary>
    /// Whether <see cref="LayaRouter.Route(object?, QuestionSet?, string?, string?, string?)"/> may pick <see cref="LayaCheckpoint.TypedDecisions"/>
    /// on its own when the question ids match one of the four typed-decisions workflow
    /// signatures. Default <see langword="false"/>: that checkpoint is fine-tuned on specific
    /// synthetic workflows and must never be a silent default.
    /// </summary>
    public bool AutoTaskDetection { get; set; }

    /// <summary>Whether every checkpoint should be built immediately when the router is constructed.</summary>
    public bool Preload { get; set; }

    /// <summary>
    /// A language hint applied to every request, Python's <c>Router(lang_guess=...)</c>: a language
    /// code or a callback taking the state. Checked after an explicit <c>lang</c> and a per-call hint,
    /// and before the built-in detection; a hint that names no language falls through to detection.
    /// See <see cref="Laya.LangGuess"/>.
    /// </summary>
    public LangGuess? LangGuess { get; init; }

    /// <summary>
    /// Hooks installed on the router, run for every route, prediction and lifecycle event; see <see cref="ILayaHook"/>. They
    /// belong here, not on <see cref="EngineOptions"/>, which refuses them. Python's <c>Router(hooks=)</c>.
    /// </summary>
    public IEnumerable<ILayaHook>? Hooks { get; set; }

    /// <summary>A start hook installed on the router, after <see cref="Hooks"/> (Python's <c>on_predict_start=</c>).</summary>
    public Action<PredictContext>? OnPredictStart { get; set; }

    /// <summary>An end hook installed on the router, after <see cref="Hooks"/> (Python's <c>on_predict_end=</c>).</summary>
    public Action<PredictContext>? OnPredictEnd { get; set; }

    /// <summary>
    /// When <see langword="false"/>, a failing hook warns (through <see cref="System.Diagnostics.Trace"/>, once per call site) and
    /// the call continues; the default, <see langword="true"/>, lets the failure reach the caller. Python's <c>hooks_raise</c>.
    /// </summary>
    public bool HooksRaise { get; set; } = true;

    /// <summary>
    /// When <see langword="false"/>, hook calls are serialised with a re-entrant lock, for hooks that are not safe to run
    /// concurrently. Python's <c>hooks_concurrent</c>.
    /// </summary>
    public bool HooksConcurrent { get; set; } = true;

    /// <summary>
    /// Bounds each hook call, in seconds; <see langword="null"/> means no limit. See <see cref="LayaOptions.HooksTimeout"/>.
    /// The router refuses a non-positive or non-finite value with Python's <c>ValueError</c> text.
    /// </summary>
    public double? HooksTimeout { get; set; }

    /// <summary>
    /// Hub revision applied to every checkpoint (Python's <c>Router(revision=)</c>). A
    /// <see langword="null"/> or blank value pins nothing and leaves <c>LAYA_REVISION</c> in charge.
    /// <see cref="LayaOptions.Revision"/> on <see cref="EngineOptions"/> is ignored, like
    /// <see cref="LayaOptions.Checkpoint"/>.
    /// </summary>
    public string? Revision { get; set; }

    /// <summary>
    /// Per-checkpoint revisions keyed by checkpoint name or alias (Python's
    /// <c>Router(revisions=)</c>). An entry overrides <see cref="Revision"/> for that checkpoint; a
    /// <see langword="null"/> or blank entry means "no pin of its own", so it inherits
    /// <see cref="Revision"/>. An unknown name throws at construction.
    /// </summary>
    public IReadOnlyDictionary<string, string?>? Revisions { get; set; }

    /// <summary>
    /// Per-checkpoint SHA-256 digests <c>{name: {artifact: digest}}</c> (Python's
    /// <c>Router(sha256_digests=)</c>), merged file by file with <c>EngineOptions.ExpectedSha256</c>
    /// (which reaches every checkpoint) and winning for a file both name. A flat
    /// <c>LAYA_SHA256_DIGESTS</c> applies to every checkpoint; a nested one pins each checkpoint it
    /// names, and an entry here replaces the environment's for that checkpoint. A
    /// <see langword="null"/> entry names no files and masks the environment for that checkpoint.
    /// </summary>
    public IReadOnlyDictionary<string, IReadOnlyDictionary<string, string>?>? Sha256Digests { get; set; }
}

/// <summary>
/// Lazily loads Laya checkpoints and sends each request to the right one. Ports Python's
/// <c>Router</c>.
/// </summary>
/// <remarks>
/// <para>
/// <code>
/// using var router = new LayaRouter();
/// router.Predict(new { message = "Mein Konto wurde zweimal belastet" }, questions);  // -&gt; multilingual
/// router.Predict(new { message = "I was charged twice" }, questions);                // -&gt; english
/// router.Predict(state, questions, model: "typed-decisions");                        // explicit
/// </code>
/// </para>
/// <para>
/// Checkpoints are downloaded/built on first use. <see cref="LayaRouterOptions.MaxLoaded"/> caps
/// how many stay resident (least-recently-used is evicted). For a server or a demo, prefer
/// <see cref="LayaRouterOptions.Preload"/> or <see cref="Preload"/>: a cold load costs seconds,
/// while detection costs microseconds, so anything that alternates languages at
/// <c>MaxLoaded=1</c> reloads on every request.
/// </para>
/// <para>
/// <b>Lifetime.</b> Unlike Python, which relies on the garbage collector to keep an evicted
/// checkpoint alive until nothing references it, .NET must dispose the underlying
/// <see cref="LayaEngine"/> explicitly. The router protects itself: a checkpoint evicted or
/// unloaded while a router-driven <see cref="Predict(object, QuestionSet)"/> call is still
/// running on it is disposed only once that call returns, never mid-inference. <see cref="Load"/>,
/// however, hands back a bare reference with no such protection — if you keep using it after the
/// router has evicted it (e.g. by loading more checkpoints than <c>MaxLoaded</c> allows), it may
/// already be disposed. Route requests through <see cref="Predict(object, QuestionSet)"/>, or use
/// <see cref="Attach"/> to hand the router an instance you own and will dispose yourself. A <see cref="Load"/> whose checkpoint
/// name was re-registered or unregistered while it was building still returns the predictor it asked for; the router does not
/// cache it, and holds it only weakly: <c>Unload()</c> with no name, or <see cref="Dispose"/>, disposes it if it is still referenced.
/// </para>
/// </remarks>
public sealed partial class LayaRouter : ILayaLongPredictor, IDisposable
{
    // Checkpoint keys people are likely to type, mapped to their canonical name. Matches
    // Python's _ALIASES exactly.
    private static readonly Dictionary<string, string> Aliases = new(StringComparer.Ordinal)
    {
        ["en"] = "english", ["laya"] = "english", ["default"] = "english",
        ["multi"] = "multilingual", ["ml"] = "multilingual", ["laya-multilingual"] = "multilingual",
        ["typed"] = "typed-decisions", ["typed_decisions"] = "typed-decisions",
        ["laya-typed-decisions"] = "typed-decisions", ["decisions"] = "typed-decisions",
    };

    // Question-id signatures of the four typed-decisions workflows, used only when
    // AutoTaskDetection is enabled. Order matches Python's _TYPED_DECISION_WORKFLOWS.
    private static readonly (string Workflow, string[] Ids)[] TypedDecisionWorkflows =
    [
        ("agent_trace_observability", ["action", "needs_review", "outcome", "risk", "urgency"]),
        ("customer_service", ["action", "category", "churn_risk", "needs_human", "urgency"]),
        ("invoice_processing", ["discrepancy_severity", "disposition", "duplicate", "matches_order", "urgency"]),
        ("security_incidents", ["credential_compromise", "disposition", "severity", "true_positive", "urgency"]),
    ];

    private static readonly string[] BuiltInNames = ["english", "multilingual", "typed-decisions"];

    // Python's DEFAULT_MODELS and STANDALONE_MODELS (router.py:48-70): the bundle repository and one of its subfolders, or one
    // repository per checkpoint.
    private const string BundleRepo = "convaiinnovations/laya";

    private static readonly Dictionary<string, string> StandaloneRepoNames = new(StringComparer.Ordinal)
    {
        ["english"] = "convaiinnovations/laya",
        ["multilingual"] = "convaiinnovations/laya-multilingual",
        ["typed-decisions"] = "convaiinnovations/laya-typed-decisions",
    };

    // What a checkpoint name may be once it is canonical (router.py:119): no `/`, because a Hub id or a path is a source.
    private static readonly System.Text.RegularExpressions.Regex NameRegex = new(
        @"\A[a-z0-9][a-z0-9._-]*\z", System.Text.RegularExpressions.RegexOptions.CultureInvariant);

    private sealed class Slot
    {
        public required string Key { get; init; }
        public required ILayaPredictor Predictor { get; init; }
        public int Leases;
        public bool Retired;
        // False for an instance handed in via Attach: the router does not own its lifetime and
        // must never dispose it.
        public required bool OwnsDisposal { get; init; }
    }

    // Python's _InFlightBuild (router.py:580): `Done` is signalled when a build ends, and `Result` or `Error` is what the
    // callers that joined it get. A `Retired` build still answers them but is never cached. Written under _lock, and frozen
    // once the build has left _loading.
    private sealed class InFlightBuild
    {
        public readonly ManualResetEventSlim Done = new(false);
        public Exception? Error;
        public Slot? Result;
        public bool Retired;
        // Joined callers that want a lease, and whether any joined through Load, which holds none.
        public int Leasers;
        public bool Unleased;
    }

    /// <summary>What one build reads under the router's lock (Python's <c>_build</c>, router.py:1171): the source, the revision and the digests.</summary>
    internal sealed record BuildSpec(
        CheckpointSource? Source, string? Revision, IReadOnlyDictionary<string, string>? ExpectedSha256, bool IsBuiltInSource);

    private readonly Func<string, BuildSpec, ILayaPredictor> _build;
    private readonly RouterPins _pins;
    private readonly LayaOptions _template;
    private readonly bool _standaloneRepos;
    private readonly Lock _lock = new();
    // Serialises the expensive part of a build, one at a time across checkpoints; taken outside _lock, never inside it, and
    // never held while a lifecycle hook runs (router.py:845-851).
    private readonly Lock _buildLock = new();
    private readonly Dictionary<string, CheckpointSource?> _models = new(StringComparer.Ordinal);
    private readonly List<string> _modelNames = []; // insertion order, as a Python dict keeps it
    private readonly Dictionary<string, string> _descriptions = new(StringComparer.Ordinal);
    private readonly Dictionary<string, Slot> _slots = new(StringComparer.Ordinal);
    private readonly List<string> _order = []; // least-recently-used first
    private readonly Dictionary<string, InFlightBuild> _loading = new(StringComparer.Ordinal);
    private int _maxLoaded;
    private bool _disposed;
    // Predictors of retired builds that Load handed out. No lease says when the caller is done, so Unload() and Dispose
    // dispose those still alive. Held weakly: one the caller has dropped is collected, and the finalizers of its ONNX sessions
    // and tokenizers free the native memory.
    private readonly ConditionalWeakTable<ILayaPredictor, Slot> _handedOut = [];

    // Every wait for a build goes through here, so the tests can order threads without sleeping.
    internal Action<ManualResetEventSlim> AwaitBuild { get; set; } = static done => done.Wait();

    /// <summary>
    /// Checkpoint used when a state has no letters at all, when it is one of the built-in three. Read
    /// <see cref="DefaultName"/> when the default may be a registered checkpoint.
    /// </summary>
    /// <exception cref="InvalidOperationException">The default is a registered checkpoint.</exception>
    public LayaCheckpoint Default =>
        TryBuiltIn(DefaultName, out var checkpoint)
            ? checkpoint
            : throw new InvalidOperationException(
                $"the default checkpoint is the registered name {PythonStr.Repr(DefaultName)}, not a built-in LayaCheckpoint; read DefaultName");

    /// <summary>The canonical name of the checkpoint used when a state has no letters at all (Python's <c>router.default</c>).</summary>
    public string DefaultName { get; }

    /// <summary>
    /// Whether <see cref="Route(object?, QuestionSet?, string?, string?, string?)"/> may pick <see cref="LayaCheckpoint.TypedDecisions"/> on its
    /// own when the question ids match a typed-decisions workflow signature.
    /// </summary>
    public bool AutoTaskDetection { get; }

    /// <summary>
    /// The language hint installed with <see cref="LayaRouterOptions.LangGuess"/>, applied to every
    /// request after a per-call hint, or <see langword="null"/>.
    /// </summary>
    public LangGuess? LangGuess { get; }

    /// <summary>Create a router that builds real <see cref="LayaEngine"/> instances on demand.</summary>
    /// <exception cref="ArgumentException">
    /// A <see cref="LayaRouterOptions.Models"/> name or source is refused as <see cref="Register(string, CheckpointSource?, string?)"/> refuses it,
    /// or a name of <see cref="LayaRouterOptions.Revisions"/>, <see cref="LayaRouterOptions.Sha256Digests"/>, the <c>LAYA_SHA256_DIGESTS</c>
    /// variable or <see cref="LayaRouterOptions.DefaultName"/> names no checkpoint.
    /// </exception>
    [WarnSite, MethodImpl(MethodImplOptions.NoInlining)]
    public LayaRouter(LayaRouterOptions? options = null)
        : this(null, options ?? new LayaRouterOptions())
    {
    }

    /// <summary>
    /// Test-only seam: builds checkpoints via <paramref name="engineFactory"/> instead of
    /// <see cref="LayaEngine.Create"/>, so LRU/attach/preload/unload behaviour can be exercised
    /// with fake predictors and no ONNX weights. The built-in checkpoints only.
    /// </summary>
    [WarnSite, MethodImpl(MethodImplOptions.NoInlining)]
    internal LayaRouter(LayaRouterOptions? options, Func<LayaCheckpoint, ILayaPredictor> engineFactory)
        : this(ForBuiltIns(engineFactory ?? throw new ArgumentNullException(nameof(engineFactory))),
               options ?? new LayaRouterOptions())
    {
    }

    /// <summary>
    /// Test-only seam: builds every checkpoint, registered ones included, via <paramref name="build"/>, which is given the name
    /// and what the router read for it (source, revision, digests).
    /// </summary>
    [WarnSite, MethodImpl(MethodImplOptions.NoInlining)]
    internal static LayaRouter WithBuilder(LayaRouterOptions? options, Func<string, BuildSpec, ILayaPredictor> build) =>
        new(build ?? throw new ArgumentNullException(nameof(build)), options ?? new LayaRouterOptions());

    private static Func<string, BuildSpec, ILayaPredictor> ForBuiltIns(Func<LayaCheckpoint, ILayaPredictor> factory) =>
        (name, _) => factory(NormaliseName(name));

    [WarnSite, MethodImpl(MethodImplOptions.NoInlining)]
    private LayaRouter(Func<string, BuildSpec, ILayaPredictor>? build, LayaRouterOptions options)
    {
        // Python's Router.__init__ order (router.py:795-831), so the first error is the same when several
        // arguments are wrong: hooks and their timeout, the registry, revisions, the agent_kwargs check, then digests.
        var (hooks, timeout) = HookSettings(options);
        _hooks = new HookRegistry(hooks);
        _hooksRaise = options.HooksRaise;
        _hooksLock = options.HooksConcurrent ? null : new object();
        _hooksTimeout = timeout;
        _template = options.EngineOptions;
        _standaloneRepos = options.StandaloneRepos;
        _pins = new RouterPins(options.Revision);
        _build = build ?? ((name, spec) => LayaEngine.Create(OptionsFrom(name, spec)));
        foreach (var name in BuiltInNames)
        {
            _models[name] = BuiltInSource(name);
            _modelNames.Add(name);
        }
        lock (_lock)
        {
            foreach (var (name, source) in options.Models ?? [])
                AddModel(name, source);
        }
        _pins.AddRevisions(options.Revisions, Resolve);
        RefuseTemplateHooks(options.EngineOptions);
        _pins.AddDigests(_modelNames, options.Sha256Digests, Resolve);
        _maxLoaded = Math.Max(1, options.MaxLoaded);
        DefaultName = Resolve(options.DefaultName ?? LayaOptions.CheckpointSubfolder(options.Default));
        AutoTaskDetection = options.AutoTaskDetection;
        LangGuess = options.LangGuess;
        if (options.Preload) Preload();
    }

    // The source a built-in checkpoint starts with (router.py:48-70).
    private CheckpointSource BuiltInSource(string name) =>
        _standaloneRepos
            ? CheckpointSource.Of(StandaloneRepoNames[name])
            : CheckpointSource.Of(BundleRepo, name == "english" ? null : name);

    /// <summary>The checkpoint as a <see cref="LayaCheckpoint"/>, when <paramref name="name"/> is a built-in canonical name.</summary>
    internal static bool TryBuiltIn(string name, out LayaCheckpoint checkpoint)
    {
        switch (name)
        {
            case "english": checkpoint = LayaCheckpoint.English; return true;
            case "multilingual": checkpoint = LayaCheckpoint.Multilingual; return true;
            case "typed-decisions": checkpoint = LayaCheckpoint.TypedDecisions; return true;
            default: checkpoint = default; return false;
        }
    }

    private static bool IsBuiltIn(string key) => TryBuiltIn(key, out _);

    // The options one checkpoint is built with: the template, plus that checkpoint's own revision and
    // its digests merged with the template's (router.py:988-998).
    internal LayaOptions OptionsFor(LayaCheckpoint checkpoint) => OptionsFor(LayaOptions.CheckpointSubfolder(checkpoint));

    internal LayaOptions OptionsFor(string name)
    {
        BuildSpec spec;
        lock (_lock) spec = SpecFor(Resolve(name));
        return OptionsFrom(Resolve(name), spec);
    }

    // Must be called with _lock held.
    private BuildSpec SpecFor(string key)
    {
        _models.TryGetValue(key, out var source);
        return new BuildSpec(
            source, _pins.RevisionFor(key), MergeExpectedDigests(_template.ExpectedSha256, _pins.DigestEntry(key)),
            IsBuiltIn(key) && Equals(source, BuiltInSource(key)));
    }

    // The engine options for what _build read: a built-in checkpoint still on its own source keeps the cache, LAYA_ONNX_* and
    // encoder-check path it always had; any other source is a repository or directory of its own.
    private LayaOptions OptionsFrom(string key, BuildSpec spec)
    {
        if (spec.Source is not { } source) throw NoSource(key);
        LayaOptions options;
        if (spec.IsBuiltInSource && TryBuiltIn(key, out var checkpoint))
        {
            options = EngineOptions(_template, checkpoint);
            if (_standaloneRepos)
            {
                options.HuggingFaceRepo = source.Repo;
                options.HuggingFaceSubfolder = "";   // a repository of its own holds the checkpoint at its root
            }
        }
        else
        {
            // The family is not checked: nothing says which encoder a checkpoint of your own was fine-tuned from, and the
            // artifact's own config names it.
            options = EngineOptions(_template, LayaCheckpoint.Multilingual);
            if (IsLocalPath(source.Repo))
                options.ModelDirectory = string.IsNullOrEmpty(source.Subfolder) ? source.Repo : Path.Combine(source.Repo, source.Subfolder);
            else
            {
                options.HuggingFaceRepo = source.Repo;
                options.HuggingFaceSubfolder = source.Subfolder ?? "";
                options.CustomSourceFolder = CacheFolder(source);
            }
        }
        options.Revision = spec.Revision;
        options.ExpectedSha256 = spec.ExpectedSha256;
        // router.py `_build` hands the agent the source's own pair; a built-in source loads from the template's repository.
        options.CalibrationSource = (spec.IsBuiltInSource ? options.HuggingFaceRepo : source.Repo, source.Subfolder);
        return options;
    }

    private static ArgumentException NoSource(string key) =>
        new($"checkpoint {PythonStr.Repr(key)} has no source to load from: it was attached as a built Agent and is no longer "
            + "resident; attach it again, or register a path or repo");

    // Python's Agent decides this itself: an existing path, or one that cannot be a Hub id.
    private static bool IsLocalPath(string repo) =>
        System.IO.Directory.Exists(repo) || File.Exists(repo)
        || repo.StartsWith('/') || repo.StartsWith("./", StringComparison.Ordinal) || repo.StartsWith("../", StringComparison.Ordinal)
        || repo.StartsWith(".\\", StringComparison.Ordinal) || repo.StartsWith("..\\", StringComparison.Ordinal)
        || Path.IsPathRooted(repo);

    // The cache folder of a checkpoint registered from a Hub repository: one per (repo, subfolder), apart from the built-in ones.
    private static string CacheFolder(CheckpointSource source)
    {
        var text = string.IsNullOrEmpty(source.Subfolder) ? source.Repo : source.Repo + "/" + source.Subfolder;
        var sb = new System.Text.StringBuilder(text.Length);
        foreach (var c in text)
        {
            if (c == '/') sb.Append("--");
            else sb.Append(char.IsAsciiLetterOrDigit(c) || c is '.' or '-' or '_' ? c : '_');
        }
        var name = sb.ToString();
        if (name.Length == 0 || name.All(c => c == '.')) name = "_" + name;
        return "sources/" + name;
    }

    /// <summary>The options of the engine the router builds for <paramref name="checkpoint"/> from its <paramref name="template"/>.</summary>
    internal static LayaOptions EngineOptions(LayaOptions template, LayaCheckpoint checkpoint) =>
        new()
        {
            Checkpoint = checkpoint,
            HubEndpoint = template.HubEndpoint,
            ExecutionProvider = template.ExecutionProvider,
            IntraOpThreads = template.IntraOpThreads,
            InterOpThreads = template.InterOpThreads,
            AllowDownload = template.AllowDownload,
            HuggingFaceRepo = template.HuggingFaceRepo,
            HuggingFaceToken = template.HuggingFaceToken,
            CacheDirectory = template.CacheDirectory,
            DownloadProgress = template.DownloadProgress,
            // agent_kwargs reaches every checkpoint the router builds (router.py:994); each engine resolves it itself.
            LangTemperatures = template.LangTemperatures,
            Calibration = template.Calibration,
        };

    /// <summary>
    /// The per-file merge of the digests that reach every checkpoint and one checkpoint's own
    /// (Python's <c>_merge_expected_digests</c>): <see langword="null"/> when both are silent, which
    /// leaves <c>LAYA_SHA256_DIGESTS</c> its fallback; an empty map is not silent and masks it.
    /// For a file both name, <paramref name="perModel"/> wins.
    /// </summary>
    internal static IReadOnlyDictionary<string, string>? MergeExpectedDigests(
        IReadOnlyDictionary<string, string>? shared, IReadOnlyDictionary<string, string>? perModel)
    {
        if (shared is null && perModel is null) return null;
        var merged = new Dictionary<string, string>(shared ?? new Dictionary<string, string>(), StringComparer.Ordinal);
        foreach (var (file, digest) in perModel ?? new Dictionary<string, string>()) merged[file] = digest;
        return merged;
    }

    /// <summary>
    /// Python's <c>_digests_from_env</c>: <c>LAYA_SHA256_DIGESTS</c> as per-checkpoint maps when it is
    /// nested (<c>{model: {artifact: digest}}</c>), every checkpoint a nested map does not name getting
    /// an empty one; empty when it is flat, unset or unparseable (the loader reads those itself).
    /// </summary>
    /// <exception cref="ArgumentException">The value mixes the two shapes, or names an unknown model.</exception>
    internal static Dictionary<LayaCheckpoint, Dictionary<string, string>> DigestsFromEnv() =>
        DigestsFromEnvByName(BuiltInNames, name => LayaOptions.CheckpointSubfolder(NormaliseName(name)))
            .ToDictionary(kv => NormaliseName(kv.Key), kv => kv.Value);

    /// <summary>
    /// <see cref="DigestsFromEnv()"/> keyed by the names <paramref name="resolve"/> gives, for every name of <paramref name="models"/>
    /// (a router's own registry; a name <paramref name="resolve"/> refuses throws).
    /// </summary>
    internal static Dictionary<string, Dictionary<string, string>> DigestsFromEnvByName(
        IEnumerable<string> models, Func<string, string> resolve)
    {
        var result = new Dictionary<string, Dictionary<string, string>>(StringComparer.Ordinal);
        var raw = PythonStr.Strip(Environment.GetEnvironmentVariable("LAYA_SHA256_DIGESTS") ?? "");
        if (raw.Length == 0) return result;
        object? data;
        try { data = PythonJsonReader.Parse(raw); }
        catch (System.Text.Json.JsonException) { return result; }
        if (data is not IReadOnlyCollection<KeyValuePair<string, object?>> map || map.Count == 0) return result;
        if (map.All(kv => kv.Value is string)) return result;   // flat: the loader already applies it
        if (!map.All(kv => kv.Value is IEnumerable<KeyValuePair<string, object?>>))
            throw new ArgumentException(
                "LAYA_SHA256_DIGESTS must be either {artifact: digest} for every checkpoint or "
                + "{model: {artifact: digest}} per checkpoint; " + PyList(map.Select(kv => kv.Key))
                + " mixes the two or holds a value that is neither");
        foreach (var (name, files) in map)
        {
            var inner = new Dictionary<string, string>(StringComparer.Ordinal);
            foreach (var (file, digest) in (IEnumerable<KeyValuePair<string, object?>>)files!)
                inner[file] = LayaRevisions.PyStr(digest);
            result[resolve(name)] = inner;
        }
        foreach (var name in models) result.TryAdd(resolve(name), new Dictionary<string, string>(StringComparer.Ordinal));
        return result;
    }

    /// <summary>
    /// Each checkpoint's revision and digests, read at construction as Python's <c>Router.__init__</c>
    /// does (so a misspelled name fails here, not at first load), and kept by canonical name: a registered
    /// checkpoint adds and drops its own. Read and written with the router's lock held.
    /// </summary>
    private sealed class RouterPins(string? revision)
    {
        private readonly Dictionary<string, string?> _revisions = new(StringComparer.Ordinal);
        private readonly Dictionary<string, IReadOnlyDictionary<string, string>?> _digests = new(StringComparer.Ordinal);

        internal void AddRevisions(IReadOnlyDictionary<string, string?>? revisions, Func<string, string> resolve)
        {
            foreach (var (name, pin) in revisions ?? new Dictionary<string, string?>())
                _revisions[resolve(name)] = pin;
        }

        // Seeded from LAYA_SHA256_DIGESTS, then overridden checkpoint by checkpoint by the argument.
        internal void AddDigests(
            IReadOnlyList<string> models, IReadOnlyDictionary<string, IReadOnlyDictionary<string, string>?>? argument,
            Func<string, string> resolve)
        {
            foreach (var (name, files) in DigestsFromEnvByName(models, resolve)) _digests[name] = files;
            foreach (var (name, files) in argument ?? new Dictionary<string, IReadOnlyDictionary<string, string>?>())
                _digests[resolve(name)] = files;
        }

        // A null or blank entry is "no pin of its own", so the checkpoint inherits the router's.
        internal string? RevisionFor(string key) => Pin(_revisions.GetValueOrDefault(key)) ?? Pin(revision);

        // Null when the checkpoint has no entry (the loader's own env fallback applies); an empty map
        // for an entry that names no files.
        internal IReadOnlyDictionary<string, string>? DigestEntry(string key) =>
            _digests.TryGetValue(key, out var entry) ? entry ?? new Dictionary<string, string>() : null;

        // Whether an entry exists at all, a `None` one included (it opts that checkpoint out of the environment's map).
        internal bool TryGetDigest(string key, out IReadOnlyDictionary<string, string>? entry) => _digests.TryGetValue(key, out entry);

        internal void SetDigest(string key, IReadOnlyDictionary<string, string>? entry) => _digests[key] = entry;

        internal void RemoveDigest(string key) => _digests.Remove(key);

        internal void Remove(string key)
        {
            _revisions.Remove(key);
            _digests.Remove(key);
        }

        internal Dictionary<string, string?> Revisions() => new(_revisions, StringComparer.Ordinal);

        internal Dictionary<string, IReadOnlyDictionary<string, string>?> Digests() => new(_digests, StringComparer.Ordinal);

        private static string? Pin(string? value) =>
            value is not null && PythonStr.Strip(value).Length != 0 ? value : null;
    }

    // ── name resolution ──────────────────────────────────────────────────────

    /// <summary>
    /// Resolve a checkpoint name or alias (case-insensitive) to its <see cref="LayaCheckpoint"/>.
    /// </summary>
    /// <exception cref="ArgumentException">If <paramref name="name"/> matches no checkpoint or alias.</exception>
    public static LayaCheckpoint NormaliseName(string name)
    {
        ArgumentNullException.ThrowIfNull(name);
        var key = name.Trim().ToLowerInvariant();
        if (Aliases.TryGetValue(key, out var mapped)) key = mapped;
        return key switch
        {
            "english" => LayaCheckpoint.English,
            "multilingual" => LayaCheckpoint.Multilingual,
            "typed-decisions" => LayaCheckpoint.TypedDecisions,
            // Python's text, list reprs included (router.py:187): sorted(DEFAULT_MODELS), sorted(_ALIASES).
            _ => throw new ArgumentException(
                $"unknown model {PythonStr.Repr(name)}; choose one of {PyList(["english", "multilingual", "typed-decisions"])} "
                + $"(or an alias: {PyList(Aliases.Keys)})"),
        };
    }

    private static string PyList(IEnumerable<string> items) =>
        "[" + string.Join(", ", items.OrderBy(k => k, StringComparer.Ordinal).Select(PythonStr.Repr)) + "]";

    /// <summary>
    /// Name of the typed-decisions workflow whose question ids these are, else
    /// <see langword="null"/>. Requires an exact id-set match, so an unrelated schema that
    /// happens to contain <c>"urgency"</c> is never captured.
    /// </summary>
    public static string? MatchTypedDecisionsWorkflow(QuestionSet? questions)
    {
        var ids = new HashSet<string>(questions?.Ids ?? [], StringComparer.Ordinal);
        foreach (var (workflow, signature) in TypedDecisionWorkflows)
            if (ids.SetEquals(signature)) return workflow;
        return null;
    }

    // ── routing ───────────────────────────────────────────────────────────────

    /// <summary>
    /// Decide which checkpoint to use, without loading or running anything.
    /// </summary>
    /// <remarks>
    /// Precedence: explicit <paramref name="model"/> &gt; explicit <paramref name="task"/> &gt;
    /// detected workflow (opt-in via <see cref="AutoTaskDetection"/>) &gt; explicit
    /// <paramref name="lang"/> &gt; the hint installed with <see cref="LayaRouterOptions.LangGuess"/>
    /// &gt; detected script/language &gt; <see cref="Default"/>. An explicit <paramref name="lang"/>
    /// decides only when its code names a language (blank, <c>C</c>, <c>POSIX</c>, <c>und</c> ... fall through).
    /// </remarks>
    public RouteDecision Route(
        object? state, QuestionSet? questions = null,
        string? model = null, string? task = null, string? lang = null)
        => Route(state, questions, model, task, lang, null, false);

    /// <summary>
    /// <see cref="Route(object?, QuestionSet?, string?, string?, string?)"/> with Python's <c>explain</c>: the decision's
    /// <see cref="LanguageAnalysis.Diagnostic"/> is filled in, but only when built-in detection ran. An explicit model or
    /// task skips it, as does an explicit language that names one (blank, <c>C</c>, <c>POSIX</c> or <c>und</c> fall through
    /// to detection), a hint that answers, and a workflow match only when <see cref="AutoTaskDetection"/> is enabled.
    /// </summary>
    public RouteDecision Route(
        object? state, QuestionSet? questions, string? model, string? task, string? lang, bool explain)
        => Route(state, questions, model, task, lang, null, explain);

    /// <summary>
    /// <see cref="Route(object?, QuestionSet?, string?, string?, string?)"/> with Python's per-call
    /// <c>lang_guess</c> hint: checked after an explicit <paramref name="lang"/> and before the
    /// built-in detection, ahead of the hint installed with <see cref="LayaRouterOptions.LangGuess"/>.
    /// </summary>
    public RouteDecision Route(
        object? state, QuestionSet? questions,
        string? model, string? task, string? lang, LangGuess? langGuess)
        => Route(state, questions, model, task, lang, langGuess, null, false);

    /// <summary>
    /// <see cref="Route(object?, QuestionSet?, string?, string?, string?, LangGuess?)"/> with Python's <c>explain</c>; see
    /// <see cref="Route(object?, QuestionSet?, string?, string?, string?, bool)"/>. The installed hooks still run.
    /// </summary>
    public RouteDecision Route(
        object? state, QuestionSet? questions,
        string? model, string? task, string? lang, LangGuess? langGuess, bool explain)
        => Route(state, questions, model, task, lang, langGuess, null, explain);

    /// <summary>
    /// <see cref="Route(object?, QuestionSet?, string?, string?, string?, LangGuess?, LayaRouteOptions?, bool)"/> without
    /// <c>explain</c>.
    /// </summary>
    public RouteDecision Route(
        object? state, QuestionSet? questions,
        string? model, string? task, string? lang, LangGuess? langGuess, LayaRouteOptions? options)
        => Route(state, questions, model, task, lang, langGuess, options, false);

    /// <summary>
    /// <see cref="Route(object?, QuestionSet?, string?, string?, string?, LangGuess?)"/> with the hooks of one call. Ports the
    /// <c>on_route</c> dispatch of Python's <c>Router.route</c> (router.py:1292): after the decision is made, the defaults, the
    /// installed hooks and <paramref name="options"/>' hooks run <see cref="ILayaHook.OnRoute"/> with the decision in
    /// <see cref="PredictContext.Decision"/>, and the decision they leave there is what is returned. A hook may replace it, with
    /// another <see cref="RouteDecision"/>. Nothing runs, not even a context, unless at least one of the hooks implements
    /// <c>OnRoute</c> itself, as Python skips the dispatch for hooks that only inherit the default. <paramref name="explain"/>
    /// is Python's <c>explain</c> (see <see cref="Route(object?, QuestionSet?, string?, string?, string?, bool)"/>); a hook can
    /// replace the decision, its diagnostic included.
    /// </summary>
    /// <exception cref="InvalidOperationException">An <c>OnRoute</c> hook cleared <see cref="PredictContext.Decision"/>.</exception>
    public RouteDecision Route(
        object? state, QuestionSet? questions,
        string? model, string? task, string? lang, LangGuess? langGuess, LayaRouteOptions? options, bool explain)
    {
        var decision = RouteCore(state, questions, model, task, lang, langGuess, explain);
        var raiseErrors = options?.HooksRaise ?? _hooksRaise;
        var active = LayaHooks.Compose(_hooks.Snapshot, options);
        var timeout = options?.HooksTimeout is { } perCall ? LayaHooks.ValidateTimeout(perCall) : HooksTimeout;
        if (active.Count == 0 || !HasOnRoute(active)) return decision;
        return DispatchRoute(active, state, questions ?? new QuestionSet(), decision, raiseErrors, timeout);
    }

    private RouteDecision DispatchRoute(
        IReadOnlyList<ILayaHook> active, object? state, QuestionSet questions, RouteDecision decision, bool raiseErrors, double? timeout)
    {
        var ctx = new PredictContext([state], questions) { Decision = decision, Router = this };
        LayaHooks.Dispatch(active, HookEvent.Route, ctx, raiseErrors, _hooksLock, timeout);
        return ctx.Decision ?? throw new InvalidOperationException("an on_route hook cleared ctx.Decision");
    }

    // The decision itself, before any hook (Python's `_route`).
    private RouteDecision RouteCore(
        object? state, QuestionSet? questions,
        string? model, string? task, string? lang, LangGuess? langGuess, bool explain)
    {
        if (model is not null)
            return new RouteDecision(Resolve(model), $"explicit model={PythonStr.Repr(model)}", null, null);

        if (task is not null)
        {
            var normalisedTaskSpelling = task.ToLowerInvariant().Replace("-", "_");
            var key = Resolve(normalisedTaskSpelling == "typed_decisions" ? "typed-decisions" : task);
            return new RouteDecision(key, $"explicit task={PythonStr.Repr(task)}", null, null);
        }

        var workflow = MatchTypedDecisionsWorkflow(questions);
        if (workflow is not null && AutoTaskDetection)
            return new RouteDecision(LayaCheckpoint.TypedDecisions,
                $"question ids match the {PythonStr.Repr(workflow)} typed-decisions workflow", null, workflow);

        if (lang is not null)
        {
            // An explicit `lang` is decisive only when the code names a language. Blank or whitespace
            // resolves to no usable hint, so it falls through to lang_guess/detection (router.py:1242).
            var resolved = LangGuess.EnglishFromCode(lang);
            if (resolved is { } isEnglish)
                return new RouteDecision(isEnglish ? LayaCheckpoint.English : LayaCheckpoint.Multilingual,
                    $"explicit lang={PythonStr.Repr(lang)}", null, workflow);
        }

        // Caller-supplied hint, per-call first then the one installed on the router (router.py:1254).
        foreach (var (source, hint) in new[] { ("lang_guess", langGuess), ("Router(lang_guess=...)", LangGuess) })
        {
            if (hint?.Resolve(state) is { } guessEnglish)
                return new RouteDecision(guessEnglish ? LayaCheckpoint.English : LayaCheckpoint.Multilingual,
                    $"{source}: the caller identified this as {(guessEnglish ? "English" : "non-English")} text",
                    null, workflow);
        }

        var det = LanguageDetection.Analyse(state, explain);
        string model2;
        string reason;
        if (det.Script == "unknown")
        {
            model2 = DefaultName;
            reason = $"no letters detected in state; using default ({model2})";
        }
        else if (det.Script != "latin")
        {
            model2 = "multilingual";
            reason = $"non-Latin script ({det.Script}, {FormatPercent0(det.NonLatinFraction)}% of letters); "
                    + "the English checkpoint cannot read it";
        }
        else if (!det.IsEnglish)
        {
            model2 = "multilingual";
            reason = det.MixedSegment is { Length: > 0 } mixed
                ? $"Latin script, mostly English, but a line or field reads as {PythonStr.Repr(det.Language!)} "
                  + $"({PythonStr.Repr(LanguageDetection.SliceCodePoints(mixed, 60))}); the English checkpoint cannot read it"
                : det.Language is { } identified
                ? $"Latin script but language looks like {PythonStr.Repr(identified)}, not English"
                // Unidentified Latin-script language: routed on the non-English letters alone,
                // because no stopword list here covers it.
                : $"Latin script, language not identified but {FormatPercent0(det.DiacriticRate)}% "
                  + "non-English letters; not safe for the English checkpoint";
        }
        else if (det.LanguageUndecided)
        {
            model2 = DefaultName;
            reason = $"Latin script, language not identified and no non-English letters; using default ({model2})";
        }
        else
        {
            model2 = "english";
            reason = "English Latin text";
        }
        return new RouteDecision(model2, reason, det, workflow);
    }

    /// <summary>Python's <c>%.0f%%</c>: half-even rounding to the nearest integer percent.</summary>
    private static string FormatPercent0(double fraction) =>
        Math.Round(100.0 * fraction, MidpointRounding.ToEven).ToString("0", System.Globalization.CultureInfo.InvariantCulture);

    // ── loading ───────────────────────────────────────────────────────────────

    /// <summary>
    /// Return the predictor for <paramref name="name"/>, downloading and building it on first
    /// use. Concurrent callers share a single build instead of racing duplicates.
    /// </summary>
    /// <remarks>
    /// See the lifetime note on <see cref="LayaRouter"/>: the returned reference is not leased.
    /// A build fires <see cref="ILayaHook.OnEvict"/> for each checkpoint it pushed out, then <see cref="ILayaHook.OnLoad"/>
    /// (router.py:1084), after the router's lock is released, so a hook may call the router. A checkpoint that was already
    /// resident fires nothing. The build itself runs outside the router's lock, one at a time, so routing, <see cref="Register(string, CheckpointSource?, string?)"/>
    /// and <see cref="Unregister"/> are not held up behind a download.
    /// </remarks>
    /// <exception cref="ArgumentException">
    /// <paramref name="name"/> names no checkpoint, or a registered one that has no source to load from (see <see cref="Attach"/>).
    /// </exception>
    public ILayaPredictor Load(string name)
    {
        var (slot, built, evicted) = Acquire(name, lease: false);
        Announce(slot, built, evicted);
        return slot.Predictor;
    }

    // Lifecycle hooks fire after the lock is released, so a hook can safely call the router (router.py:1083).
    private void Announce(Slot slot, bool built, List<string> evicted)
    {
        DispatchLifecycle(HookEvent.Evict, evicted);
        if (built) DispatchLifecycle(HookEvent.Load, [slot.Key], slot.Predictor);
    }

    // Python's load (router.py:1102-1161): finds the resident checkpoint, or joins the build already in flight, or starts one.
    // The build runs outside _lock (a registry change or a request for another checkpoint is not held up), and `_loading` is what
    // Unregister, a changed source and Unload wait on. With `lease` the slot comes back leased, so eviction cannot dispose it
    // mid-call. Returns what was built and what that pushed out, for the caller to announce once every lock is released.
    private (Slot Slot, bool Built, List<string> Evicted) Acquire(string name, bool lease)
    {
        string key;
        InFlightBuild? previous;
        InFlightBuild inflight;
        BuildSpec spec;
        var join = false;
        // Resolved, joined and queued under one lock, so a registry change cannot fall between them.
        lock (_lock)
        {
            key = Resolve(name);
            ThrowIfDisposed();
            if (_slots.TryGetValue(key, out var existing))
            {
                Touch(key);
                if (lease) existing.Leases++;
                return (existing, false, []);
            }
            if (_loading.TryGetValue(key, out previous) && !previous.Retired)
            {
                join = true;
                if (lease) previous.Leasers++;
                else previous.Unleased = true;
                inflight = previous;
                spec = null!;
            }
            else
            {
                // Read when the load is queued (router.py:1135-1141): a later registration does not change what it builds.
                spec = SpecFor(key);
                inflight = new InFlightBuild();
                _loading[key] = inflight;
            }
        }

        if (join)
        {
            AwaitBuild(inflight.Done);
            if (inflight.Error is { } error) ExceptionDispatchInfo.Capture(error).Throw();
            return (inflight.Result!, false, []);   // its lease was counted when the build finished
        }

        try
        {
            // The retired build ahead of this one finishes first, so Unload() waiting for this one waits for the whole chain.
            if (previous is not null) AwaitBuild(previous.Done);
            lock (_buildLock)
            {
                lock (_lock)
                {
                    ThrowIfDisposed();
                    // Attached while this caller waited for the build lock.
                    if (!inflight.Retired && _slots.TryGetValue(key, out var attached))
                    {
                        Touch(key);
                        Finish(key, inflight, attached, lease);
                        return (attached, false, []);
                    }
                    if (spec.Source is null) throw NoSource(key);
                }
                var predictor = _build(key, spec);
                lock (_lock)
                {
                    if (_disposed)
                    {
                        (predictor as IDisposable)?.Dispose();
                        throw new ObjectDisposedException(GetType().FullName);
                    }
                    var slot = new Slot { Key = key, Predictor = predictor, OwnsDisposal = true };
                    if (inflight.Retired)
                    {
                        // Its callers get it; it is not cached, evicts nothing and announces nothing (router.py:1155).
                        // Disposed by the last lease, unless Load handed it out.
                        if (!lease || inflight.Unleased) _handedOut.AddOrUpdate(slot.Predictor, slot);
                        else slot.Retired = true;
                        Finish(key, inflight, slot, lease);
                        return (slot, false, []);
                    }
                    if (_slots.TryGetValue(key, out var attached))
                    {
                        // Attached while it was building: keep that one.
                        (predictor as IDisposable)?.Dispose();
                        Touch(key);
                        Finish(key, inflight, attached, lease);
                        return (attached, false, []);
                    }
                    _slots[key] = slot;
                    _order.Add(key);
                    // Leases are counted before evicting, so MaxLoaded cannot dispose what these callers are about to use.
                    Finish(key, inflight, slot, lease);
                    try
                    {
                        return (slot, true, Evict());
                    }
                    catch
                    {
                        // A victim's Dispose failed. The build is published and its joiners keep it; only this caller fails,
                        // so only its lease is given back.
                        if (lease) slot.Leases--;
                        throw;
                    }
                }
            }
        }
        catch (Exception exc)
        {
            lock (_lock)
            {
                // A published build stays as its joiners see it.
                if (inflight.Result is null)
                {
                    if (_loading.TryGetValue(key, out var current) && ReferenceEquals(current, inflight)) _loading.Remove(key);
                    inflight.Error = exc;
                    inflight.Done.Set();
                }
            }
            throw;
        }
    }

    // Must be called with _lock held. Every lease is counted before any caller can give one back, so a retired predictor is
    // not disposed while a joined caller has yet to wake.
    private void Finish(string key, InFlightBuild inflight, Slot slot, bool lease)
    {
        slot.Leases += inflight.Leasers + (lease ? 1 : 0);
        inflight.Result = slot;
        if (_loading.TryGetValue(key, out var current) && ReferenceEquals(current, inflight)) _loading.Remove(key);
        inflight.Done.Set();
    }

    // Must be called with _lock held.
    private void Touch(string key)
    {
        _order.Remove(key);
        _order.Add(key);
    }

    // Must be called with _lock held. Returns what it evicted, for the caller to announce once the lock is released. Evicts down to _maxLoaded; a victim still leased (an
    // in-flight router-driven Predict) is marked retired instead of disposed immediately.
    private List<string> Evict()
    {
        var evicted = new List<string>();
        while (_order.Count > _maxLoaded)
        {
            var victim = _order[0];
            _order.RemoveAt(0);
            if (_slots.Remove(victim, out var slot))
            {
                RetireOrDispose(slot);
                evicted.Add(victim);
            }
        }
        return evicted;
    }

    // Must be called with _lock held.
    private static void RetireOrDispose(Slot slot)
    {
        slot.Retired = true;
        if (slot.Leases == 0 && slot.OwnsDisposal && slot.Predictor is IDisposable disposable) disposable.Dispose();
    }

    /// <summary>
    /// Register an already-built predictor under <paramref name="name"/> instead of loading a
    /// second copy. Useful when the process has a checkpoint loaded for other reasons.
    /// </summary>
    /// <remarks>
    /// The router never disposes an attached predictor — the caller keeps ownership. Raises
    /// <see cref="LayaRouterOptions.MaxLoaded"/> to fit whatever is now resident, so it is not
    /// immediately evicted. A name the router does not know yet is registered on the spot, with no source
    /// (router.py:1238): the predictor serves under that name while it is resident, and loading it again after an
    /// <see cref="Unload"/> needs <see cref="Register(string, CheckpointSource?, string?)"/> first. The name is checked as
    /// <see cref="Register(string, CheckpointSource?, string?)"/> checks it.
    /// </remarks>
    /// <exception cref="ArgumentException">The name is not a valid checkpoint name.</exception>
    [WarnSite, MethodImpl(MethodImplOptions.NoInlining)]
    public ILayaPredictor Attach(string name, ILayaPredictor predictor)
    {
        ArgumentNullException.ThrowIfNull(name);
        ArgumentNullException.ThrowIfNull(predictor);
        lock (_lock)
        {
            ThrowIfDisposed();
            string key;
            try { key = Resolve(name); }
            catch (ArgumentException) { key = AddModel(name, null); }
            if (_slots.TryGetValue(key, out var old)) RetireOrDispose(old);
            _slots[key] = new Slot { Key = key, Predictor = predictor, OwnsDisposal = false };
            Touch(key);
            _maxLoaded = Math.Max(_maxLoaded, _slots.Count);
        }
        return predictor;
    }

    /// <summary>
    /// Download and build checkpoints up front so no request ever pays a model load.
    /// <see cref="LayaRouterOptions.MaxLoaded"/> is raised to fit whatever is preloaded.
    /// Omit <paramref name="names"/> to preload every checkpoint that has a source: the built-in ones and the registered ones
    /// (a name that was attached with no source is skipped, as router.py:1275 skips it).
    /// </summary>
    /// <exception cref="ArgumentException">A name names no checkpoint; nothing is built.</exception>
    public LayaRouter Preload(IEnumerable<string>? names = null)
    {
        string[] keys;
        if (names is null)
        {
            lock (_lock) keys = [.. _modelNames.Where(n => _models[n] is not null)];
        }
        else
            keys = [.. names.Select(Resolve)];
        lock (_lock)
        {
            ThrowIfDisposed();
            _maxLoaded = Math.Max(_maxLoaded, keys.Union(_slots.Keys).Count());
        }
        // One load per checkpoint, as Python's preload calls load(): each announces itself (OnLoad) outside the lock.
        foreach (var key in keys)
        {
            lock (_lock)
            {
                ThrowIfDisposed();
                if (_slots.ContainsKey(key)) continue; // an attached predictor is already built
            }
            // Preload hands nothing out, so it gives its lease straight back: a build replaced meanwhile is then disposed.
            Release(Lease(key));
        }
        return this;
    }

    // Must be called with _lock held. Removes the resident checkpoint; returns what it freed.
    private List<string> Drop(string key)
    {
        var freed = new List<string>();
        if (_slots.Remove(key, out var slot))
        {
            RetireOrDispose(slot);
            freed.Add(key);
        }
        _order.Remove(key);
        return freed;
    }

    // `Unload` for a canonical key; returns what it freed. Waits for a build of that key that is in flight (router.py:1332),
    // so the checkpoint it finishes is freed too, unless the name is replaced meanwhile: that build is then not ours to free.
    private List<string> UnloadKey(string key)
    {
        while (true)
        {
            InFlightBuild? inflight;
            lock (_lock)
            {
                if (!_loading.TryGetValue(key, out inflight) || inflight.Retired) return Drop(key);
            }
            AwaitBuild(inflight.Done);
            if (inflight.Retired) return [];
        }
    }

    /// <summary>Free one checkpoint, or all of them when <paramref name="name"/> is omitted.</summary>
    /// <remarks>
    /// Fires <see cref="ILayaHook.OnEvict"/> for each checkpoint it freed (router.py:1258), after the lock is released. A build of
    /// the checkpoint that is in flight (of every checkpoint, with no name) is waited for first. With a name, a build that a
    /// re-registration or <see cref="Unregister"/> has already replaced is not waited for; with no name it is.
    /// </remarks>
    public void Unload(string? name = null)
    {
        List<string> freed;
        if (name is not null)
        {
            ThrowIfDisposedLocked();
            freed = UnloadKey(Resolve(name));
        }
        else
        {
            while (true)
            {
                List<InFlightBuild> inflights;
                lock (_lock)
                {
                    ThrowIfDisposed();
                    inflights = [.. _loading.Values];
                    if (inflights.Count == 0)
                    {
                        freed = [.. _order];
                        foreach (var slot in _slots.Values) RetireOrDispose(slot);
                        _slots.Clear();
                        _order.Clear();
                        ReleaseHandedOut();
                        break;
                    }
                }
                foreach (var inflight in inflights) AwaitBuild(inflight.Done);
            }
        }
        DispatchLifecycle(HookEvent.Evict, freed);
    }

    private void ThrowIfDisposedLocked()
    {
        lock (_lock) ThrowIfDisposed();
    }

    /// <summary>
    /// The built-in checkpoints currently resident, least-recently-used first. A registered checkpoint is not in this list
    /// (<see cref="LayaCheckpoint"/> has no value for it): read <see cref="LoadedNames"/>.
    /// </summary>
    public IReadOnlyList<LayaCheckpoint> Loaded
    {
        get
        {
            var resident = new List<LayaCheckpoint>();
            lock (_lock)
                foreach (var name in _order)
                    if (TryBuiltIn(name, out var checkpoint)) resident.Add(checkpoint);
            return resident;
        }
    }

    /// <summary>Canonical names of the checkpoints currently resident, built-in and registered, least-recently-used first (Python's <c>loaded</c>).</summary>
    public IReadOnlyList<string> LoadedNames
    {
        get { lock (_lock) return [.. _order]; }
    }

    /// <summary>
    /// The commit each resident built-in checkpoint was downloaded from (Python's <c>loaded_revisions</c>): the
    /// <c>X-Repo-Commit</c> the Hub reported, else the pinned value, else <see langword="null"/>; always
    /// <see langword="null"/> for a local directory (see <see cref="ModelArtifacts.Revision"/>). A registered checkpoint is in
    /// <see cref="LoadedRevisionsByName"/>.
    /// </summary>
    public IReadOnlyDictionary<LayaCheckpoint, string?> LoadedRevisions
    {
        get
        {
            var revisions = new Dictionary<LayaCheckpoint, string?>();
            lock (_lock)
                foreach (var (name, slot) in _slots)
                    if (TryBuiltIn(name, out var checkpoint)) revisions[checkpoint] = (slot.Predictor as IRevisioned)?.Revision;
            return revisions;
        }
    }

    /// <summary>
    /// <see cref="LoadedRevisions"/> for every resident checkpoint, a registered one included, keyed by its canonical name.
    /// </summary>
    public IReadOnlyDictionary<string, string?> LoadedRevisionsByName
    {
        get
        {
            lock (_lock)
                return _slots.ToDictionary(s => s.Key, s => (s.Value.Predictor as IRevisioned)?.Revision, StringComparer.Ordinal);
        }
    }

    // ── running ───────────────────────────────────────────────────────────────

    /// <summary>Route with no explicit override, then answer every question in one forward pass.</summary>
    public LayaResult Predict(object? state, QuestionSet questions) => Predict(state, questions, null, null, null);

    /// <summary>
    /// Route, then answer every question in one forward pass on the chosen checkpoint. The
    /// result is the checkpoint's usual answer set, plus <see cref="LayaResult.Routing"/>
    /// recording the decision.
    /// </summary>
    public LayaResult Predict(
        object? state, QuestionSet questions,
        string? model = null, string? task = null, string? lang = null)
        => Predict(state, questions, model, task, lang, null);

    /// <summary>
    /// <see cref="Predict(object?, QuestionSet, string?, string?, string?)"/> with Python's per-call
    /// <c>lang_guess</c> hint; see <see cref="Route(object?, QuestionSet?, string?, string?, string?, LangGuess?)"/>.
    /// </summary>
    public LayaResult Predict(
        object? state, QuestionSet questions,
        string? model, string? task, string? lang, LangGuess? langGuess)
        => Predict(state, questions, model, task, lang, langGuess, (LayaPredictOptions?)null);

    // router.py:1367-1369: the language the caller gave, else the one routing detected. A hint (lang_guess) or an explicit
    // code leaves the detection empty, so only a state that was actually analysed offers one.
    private static string? EffectiveLang(string? lang, RouteDecision decision) =>
        lang is null && decision.Detection?.Language is { Length: > 0 } detected ? detected : lang;

    // router.py:1383-1396: the language and any token budget go to the agent; an agent that takes none of them is called
    // plainly, and one that cannot take a budget is refused (Python's TypeError for the keyword).
    private static LayaResult CallPredict(
        ILayaPredictor predictor, object? state, QuestionSet questions, string? lang, int? maxLen, int? headMaxLen)
    {
        if (predictor is ILayaCallPredictor engine)
            return engine.Predict(state, questions, new LayaPredictOptions { Lang = lang, MaxLen = maxLen, HeadMaxLen = headMaxLen });
        if (maxLen is not null || headMaxLen is not null)
            throw new NotSupportedException(
                $"{predictor.GetType().Name}.Predict() got an unexpected keyword argument '{(maxLen is not null ? "max_len" : "head_max_len")}'");
        return predictor.Predict(state, questions);
    }

    /// <summary>
    /// Routes as <see cref="Predict(object?, QuestionSet)"/> does (no model, task, language or hint overrides), with
    /// per-call options (a <see langword="null"/> <paramref name="options"/> gates nothing, so a literal <c>Predict(s, q, null)</c> still means what it meant); see <see cref="Predict(object?, QuestionSet, string?, string?, string?, LangGuess?, LayaPredictOptions?)"/>.
    /// </summary>
    public LayaResult Predict(object? state, QuestionSet questions, LayaPredictOptions? options)
        => Predict(state, questions, null, null, null, null, options);

    /// <summary>
    /// <see cref="Predict(object?, QuestionSet, string?, string?, string?, LangGuess?)"/> with per-call options.
    /// Ports the <c>min_confidence</c>, <c>max_len</c> and <c>head_max_len</c> arguments of Python's <c>Router.predict</c>:
    /// the threshold is validated after the state and questions are checked and before anything is routed or loaded, the
    /// gate is applied to the answers whichever checkpoint produced them, and the token budgets reach the checkpoint. The
    /// language is the <paramref name="lang"/> argument, else the one routing detected, and reaches the checkpoint too.
    /// <c>PredictLong</c> takes none of these, as in Python.
    /// </summary>
    /// <exception cref="ArgumentException">The threshold is invalid, with Python's <c>ValueError</c> text; or
    /// <see cref="LayaPredictOptions.Lang"/> is set (use <paramref name="lang"/>).</exception>
    public LayaResult Predict(
        object? state, QuestionSet questions, string? model, string? task, string? lang, LangGuess? langGuess,
        LayaPredictOptions? options)
    {
        // Python's `predict` takes `lang` once, as the routing hint that is also the agent's language; a second spelling
        // would be an ambiguous one.
        if (options?.Lang is not null)
            throw new ArgumentException(
                "LayaPredictOptions.Lang is not accepted by a router; pass the lang argument of Predict, which routes and "
                + "selects the language's temperatures");
        // The state and questions are read from the context, where a start hook may have rewritten them (router.py:1604-1615).
        return PredictRouted(state, questions, model, task, lang, langGuess,
            (predictor, decision, ctx) => CallPredict(
                predictor, StateOf(ctx), ctx.Questions, EffectiveLang(lang, decision), ctx.MaxLen, ctx.HeadMaxLen),
            options?.MinConfidence, options, options?.MaxLen, options?.HeadMaxLen, scan: false);
    }

    [WarnSite, MethodImpl(MethodImplOptions.NoInlining)]
    LayaResult ILayaLongPredictor.PredictLong(
        object state, QuestionSet questions, int? window, int? stride, string aggregate, int? batchSize) =>
        PredictLong(state, questions, window, stride, aggregate, batchSize);

    /// <summary>
    /// Route using the usual model/task/lang hints, then scan the entire state. An attached predictor
    /// must implement ILayaLongPredictor; unsupported predictors are never silently truncated.
    /// </summary>
    [WarnSite, MethodImpl(MethodImplOptions.NoInlining)]
    public LayaResult PredictLong(
        object state, QuestionSet questions, int? window = null, int? stride = null,
        string aggregate = "auto", int? batchSize = null,
        string? model = null, string? task = null, string? lang = null)
        => PredictLong(state, questions, window, stride, aggregate, batchSize, model, task, lang, null);

    /// <summary>
    /// <see cref="PredictLong(object, QuestionSet, int?, int?, string, int?, string?, string?, string?)"/>
    /// with Python's per-call <c>lang_guess</c> hint; see
    /// <see cref="Route(object?, QuestionSet?, string?, string?, string?, LangGuess?)"/>.
    /// </summary>
    [WarnSite, MethodImpl(MethodImplOptions.NoInlining)]
    public LayaResult PredictLong(
        object state, QuestionSet questions, int? window, int? stride,
        string aggregate, int? batchSize,
        string? model, string? task, string? lang, LangGuess? langGuess)
        => PredictLongRouted(state, questions, window, stride, aggregate, batchSize, model, task, lang, langGuess, null);

    /// <summary>
    /// <see cref="PredictLong(object, QuestionSet, int?, int?, string, int?, string?, string?, string?, LangGuess?)"/> with per-call
    /// options: the scan's window, stride, aggregate and batch size, and the hooks of the call (they wrap the whole route and
    /// scan, as they wrap <c>Predict</c>: a start hook that answers with <see cref="PredictContext.Skip"/> or rewrites the state
    /// wins over the scan). Routes with the <paramref name="model"/>, <paramref name="task"/>, <paramref name="lang"/> and
    /// <paramref name="langGuess"/> hints.
    /// </summary>
    /// <exception cref="ArgumentException"><see cref="LayaLongOptions.Lang"/> is set (use <paramref name="lang"/>).</exception>
    [WarnSite, MethodImpl(MethodImplOptions.NoInlining)]
    public LayaResult PredictLong(
        object state, QuestionSet questions, string? model, string? task, string? lang, LangGuess? langGuess,
        LayaLongOptions? options)
    {
        if (options?.Lang is not null)
            throw new ArgumentException(
                "LayaLongOptions.Lang is not accepted by a router; pass the lang argument of PredictLong, which routes and "
                + "selects the language's temperatures");
        return PredictLongRouted(state, questions, options?.Window, options?.Stride, options?.Aggregate ?? "auto",
            options?.BatchSize, model, task, lang, langGuess, options);
    }

    /// <summary><see cref="PredictLong(object, QuestionSet, string?, string?, string?, LangGuess?, LayaLongOptions?)"/> with no routing hints.</summary>
    [WarnSite, MethodImpl(MethodImplOptions.NoInlining)]
    public LayaResult PredictLong(object state, QuestionSet questions, LayaLongOptions? options)
        => PredictLong(state, questions, null, null, null, null, options);

    [WarnSite, MethodImpl(MethodImplOptions.NoInlining)]
    private LayaResult PredictLongRouted(
        object state, QuestionSet questions, int? window, int? stride, string aggregate, int? batchSize,
        string? model, string? task, string? lang, LangGuess? langGuess, LayaHookCallOptions? call)
    {
        StateGuard.NotNull(state, StateGuard.RouterNullStateText);
        // router.py:277: the scan reads the agent, the state, the questions and the decision from the context, where a start
        // hook may have changed them, and runs only when nothing answered.
        return PredictRouted(state, questions, model, task, lang, langGuess, (_, _, ctx) =>
        {
            var agent = ctx.Agent;
            if (agent is not ILayaLongPredictor scanner)
                throw new NotSupportedException(
                    $"{agent?.GetType().Name ?? "NoneType"} has no PredictLong, so a state longer than its window cannot be scanned");
            var scanned = StateOf(ctx)!;
            // router.py:331-333: the caller's language, else the detected one (no truthiness test here, unlike predict).
            var effective = lang ?? ctx.Decision?.Detection?.Language;
            if (scanner is ILayaLongLangPredictor takesLang)
                return takesLang.PredictLong(scanned, ctx.Questions, new LayaLongOptions
                {
                    Window = window, Stride = stride, Aggregate = aggregate, BatchSize = batchSize, Lang = effective,
                });
            if (effective is not null)
                WarnOnce.Warn(
                    $"laya: Router.predict_long: {agent.GetType().Name}.predict_long has no `lang` parameter, so the "
                    + $"{(lang is not null ? "requested" : "detected")} language {ShownLang(effective)} is not reaching it "
                    + "and the scan runs without it");
            return scanner.PredictLong(scanned, ctx.Questions, window, stride, aggregate, batchSize);
        }, null, call, null, null, scan: true);
    }

    // router.py:350-353: bounded to 32 code points before it is rendered, `...` after a longer one.
    private static string ShownLang(string lang)
    {
        var runes = lang.EnumerateRunes().Count();
        return PythonStr.Repr(LanguageDetection.SliceCodePoints(lang, 32)) + (runes > 32 ? "..." : "");
    }

    // router.py:1463-1609. `infer` is what runs on the routed checkpoint, after the start hooks, from the context they may have
    // rewritten; `scan` marks predict_long's, whose result keeps a routing of its own (router.py:1590).
    private LayaResult PredictRouted(
        object? state, QuestionSet questions, string? model, string? task, string? lang, LangGuess? langGuess,
        Func<ILayaPredictor, RouteDecision, PredictContext, LayaResult> infer, MinConfidence? minConfidence,
        LayaHookCallOptions? call, int? maxLen, int? headMaxLen, bool scan)
    {
        StateGuard.NotNull(state, StateGuard.RouterNullStateText);
        ArgumentNullException.ThrowIfNull(questions);
        // router.py:1338: validated after the state and questions, before routing or loading anything.
        var gate = minConfidence?.Check();
        var active = LayaHooks.Compose(_hooks.Snapshot, call);
        var raiseErrors = call?.HooksRaise ?? _hooksRaise;
        var timeout = call?.HooksTimeout is { } perCall ? LayaHooks.ValidateTimeout(perCall) : HooksTimeout;
        var ctx = new PredictContext([state], questions) { Router = this, MaxLen = maxLen, HeadMaxLen = headMaxLen };

        void NotifyError(Exception exc)
        {
            ctx.Error = exc;
            try
            {
                LayaHooks.Dispatch(active, HookEvent.Error, ctx, raiseErrors, _hooksLock, timeout);
            }
            catch (Exception hookExc)
            {
                exc.Data[LayaEngine.HookErrorKey] = hookExc;
            }
        }

        Slot? slot = null;
        Exception? failure = null;
        try
        {
            try
            {
                // Per-call hooks apply to the whole call, including on_route inside route() (router.py:1559).
                var decision = Route(state, questions, model, task, lang, langGuess, call is null ? null : new LayaRouteOptions
                {
                    Hooks = call.Hooks, HooksRaise = call.HooksRaise, HooksTimeout = call.HooksTimeout,
                });
                ctx.Decision = decision;
                ctx.Model = decision.Name;
                // Inference runs outside the lock, exactly as Python's predict() calls agent.system_one after load() has
                // already returned and released the lock, so concurrent predictions on a shared checkpoint are not
                // serialised by the router; the lease keeps the checkpoint from being disposed under the call.
                slot = Lease(decision.Name);
                ctx.Agent = slot.Predictor;
                // elapsed_ms starts here, after route/load and immediately before the start hooks (router.py:1572).
                ctx.StartedAt = Stopwatch.GetTimestamp() / (double)Stopwatch.Frequency;
                LayaHooks.Dispatch(active, HookEvent.PredictStart, ctx, raiseErrors, _hooksLock, timeout);
                if (ctx.Results is null)
                {
                    // The checkpoint's own hooks still run; the process-wide defaults already did (router.py:1577).
                    LayaResult result;
                    using (LayaHooks.SuppressDefaults()) result = infer(slot.Predictor, decision, ctx);
                    // predict_long keeps a routing the scan's own result carries.
                    ctx.Results = [scan && result.Routing is not null ? result : result.WithRouting(decision)];
                }
                else
                {
                    // A cache hit short-circuits inference, but predict still promises a `routing`: add it without
                    // overwriting a routing the cached result has (router.py:1126).
                    ctx.Results = [.. ctx.Results.Select(r => r.Routing is null ? r.WithRouting(decision) : r)];
                }
            }
            catch (Exception exc)
            {
                failure = exc;
                NotifyError(exc);
            }

            ctx.ElapsedMs = (Stopwatch.GetTimestamp() / (double)Stopwatch.Frequency - ctx.StartedAt) * 1000.0;
            try
            {
                if (ctx.Results is not null)
                {
                    ctx.Usage = LayaHooks.AggregateUsage(ctx.Results);
                    if (gate is { } g) ctx.Results = [.. ctx.Results.Select(r => ConfidenceGate.Apply(r, g))];
                }
            }
            catch (Exception exc)
            {
                if (ctx.Error is null)
                {
                    failure = exc;
                    NotifyError(exc);
                }
                // A secondary result error must not replace the prediction failure (router.py:1145).
                else if (!ReferenceEquals(exc, ctx.Error))
                    ctx.Error.Data[LayaEngine.HookErrorKey] = exc;
            }
            try
            {
                LayaHooks.Dispatch(active, HookEvent.PredictEnd, ctx, raiseErrors, _hooksLock, timeout);
            }
            catch (Exception hookExc)
            {
                if (ctx.Error is not null) ctx.Error.Data[LayaEngine.HookErrorKey] = hookExc;
                else throw;
            }
            if (failure is not null) ExceptionDispatchInfo.Capture(failure).Throw();
            return FirstResult(ctx);
        }
        finally
        {
            if (slot is not null) Release(slot);
        }
    }

    // Loads (or finds) the checkpoint and takes a lease, so eviction cannot dispose it mid-call. The lifecycle events of a build
    // fire once the lock is released; a failing hook gives the lease back.
    private Slot Lease(string name)
    {
        var (slot, built, evicted) = Acquire(name, lease: true);
        try
        {
            Announce(slot, built, evicted);
        }
        catch
        {
            Release(slot);
            throw;
        }
        return slot;
    }

    private void Release(Slot slot)
    {
        lock (_lock)
        {
            slot.Leases--;
            if (slot.Retired && slot.Leases == 0 && slot.OwnsDisposal && slot.Predictor is IDisposable disposable)
                disposable.Dispose();
        }
    }

    // ── batching ──────────────────────────────────────────────────────────────

    /// <summary>
    /// Route a heterogeneous request batch without loading any checkpoint. Ports Python
    /// <c>Router.route_batch</c> (router.py:1538): each request is validated and routed exactly as
    /// <see cref="Route(object?, QuestionSet?, string?, string?, string?, LangGuess?)"/> does with its own
    /// <c>Model</c>, <c>Task</c>, <c>Lang</c> and <c>LangGuess</c>, and the decisions keep input order.
    /// </summary>
    /// <exception cref="ArgumentException">A request is null, has a null state or null questions, or names an unknown model or task.</exception>
    public IReadOnlyList<RouteDecision> RouteBatch(IReadOnlyList<LayaBatchRequest> requests)
        => RouteBatch(requests, null, false);

    /// <summary>
    /// <see cref="RouteBatch(IReadOnlyList{LayaBatchRequest})"/> with one batch-wide <paramref name="explain"/>: every request
    /// that uses built-in detection carries its <see cref="LanguageAnalysis.Diagnostic"/> (router.py:1766). The installed
    /// hooks still run.
    /// </summary>
    public IReadOnlyList<RouteDecision> RouteBatch(IReadOnlyList<LayaBatchRequest> requests, bool explain)
        => RouteBatch(requests, null, explain);

    /// <summary>
    /// <see cref="RouteBatch(IReadOnlyList{LayaBatchRequest}, LayaRouteOptions?, bool)"/> without <c>explain</c>.
    /// </summary>
    public IReadOnlyList<RouteDecision> RouteBatch(IReadOnlyList<LayaBatchRequest> requests, LayaRouteOptions? options)
        => RouteBatch(requests, options, false);

    /// <summary>
    /// <see cref="RouteBatch(IReadOnlyList{LayaBatchRequest})"/> with the hooks of one call: each request's decision goes through
    /// the <see cref="ILayaHook.OnRoute"/> hooks (the defaults, the installed ones, then <paramref name="options"/>' own) as
    /// <see cref="Route(object?, QuestionSet?, string?, string?, string?, LangGuess?, LayaRouteOptions?)"/> does, and the
    /// decision a hook leaves is the one returned. The hook list is read once for the whole batch. <paramref name="explain"/> is
    /// batch-wide, as in <see cref="RouteBatch(IReadOnlyList{LayaBatchRequest}, bool)"/>.
    /// </summary>
    /// <exception cref="InvalidOperationException">An <c>OnRoute</c> hook cleared <see cref="PredictContext.Decision"/>.</exception>
    public IReadOnlyList<RouteDecision> RouteBatch(IReadOnlyList<LayaBatchRequest> requests, LayaRouteOptions? options, bool explain)
        => RouteBatchCore(requests, options, explain);

    private List<RouteDecision> RouteBatchCore(IReadOnlyList<LayaBatchRequest> requests, LayaHookCallOptions? call, bool explain = false)
    {
        ArgumentNullException.ThrowIfNull(requests);
        var decisions = new List<RouteDecision>(requests.Count);
        if (requests.Count == 0) return decisions;
        // router.py:1788-1793: composed once for the batch.
        var timeout = call?.HooksTimeout is { } perCall ? LayaHooks.ValidateTimeout(perCall) : HooksTimeout;
        var active = LayaHooks.Compose(_hooks.Snapshot, call);
        var raiseErrors = call?.HooksRaise ?? _hooksRaise;
        var hasOnRoute = HasOnRoute(active);
        for (var i = 0; i < requests.Count; i++)
        {
            var request = requests[i]
                ?? throw new ArgumentException($"request {i} must be a dict, got NoneType");
            if (request.State is null)
                throw new ArgumentNullException(null, $"request {i} 'state' must not be None; pass a string, dict, or list");
            if (request.Questions is null)
                throw new ArgumentException($"request {i} 'questions' must be a dict, got NoneType");
            var decision = RouteCore(request.State, request.Questions, request.Model, request.Task,
                                     request.Lang, request.LangGuess, explain);
            decisions.Add(hasOnRoute
                ? DispatchRoute(active, request.State, request.Questions, decision, raiseErrors, timeout)
                : decision);
        }
        return decisions;
    }

    /// <summary>
    /// Route and answer a heterogeneous request batch with minimal checkpoint churn. Ports Python
    /// <c>Router.predict_batch</c> (router.py:1603): requests are routed first
    /// (<see cref="RouteBatch(IReadOnlyList{LayaBatchRequest})"/>), grouped by routed checkpoint in first-seen order, and within a
    /// checkpoint split again by question schema (order-sensitive, router.py:221) so states sharing
    /// a schema share forward passes via <see cref="ILayaBatchPredictor.PredictBatch"/>. Results are
    /// returned in input order, each carrying its <see cref="LayaResult.Routing"/>.
    /// </summary>
    /// <remarks>
    /// Predict hooks run per request, as <see cref="Predict(object?, QuestionSet)"/> runs them: each request has its own
    /// <see cref="PredictContext"/> (router.py:1858), the start hooks run before the requests are grouped for the forward pass, so a
    /// hook can rewrite a request's state, questions or token budget or <see cref="PredictContext.Skip"/> it, and the end hooks run
    /// in reverse of the order the requests started. If a checkpoint group fails, every request of it whose start hook ran fails with
    /// the exception, a cached one included: each gets <c>OnError</c> and then <c>OnPredictEnd</c> before the exception
    /// propagates. The checkpoint is loaded before any of its start hooks run, and outside that handling.
    /// </remarks>
    /// <param name="requests">The requests; an empty list returns an empty list and loads nothing.</param>
    /// <param name="options">Passed to every checkpoint batch; <see cref="LayaBatchOptions.SortByLength"/>
    /// acts per question group, as in Python. <see cref="LayaBatchOptions.MinConfidence"/> is batch-wide: it is
    /// applied by the router to every result, is not passed to the checkpoints, and is not part of the grouping. Its hooks wrap the
    /// whole call, <c>OnRoute</c> included, and are not passed to the checkpoints.</param>
    /// <exception cref="NotSupportedException">A routed checkpoint (an attached predictor) has no batch support.</exception>
    /// <exception cref="ArgumentException">
    /// <paramref name="options"/> sets <see cref="LayaBatchOptions.Lang"/>, <see cref="LayaBatchOptions.MaxLen"/> or
    /// <see cref="LayaBatchOptions.HeadMaxLen"/>, which Python's <c>Router.predict_batch</c> does not take (it is a
    /// <c>TypeError</c> there): they are per request, on <see cref="LayaBatchRequest"/>.
    /// </exception>
    public IReadOnlyList<LayaResult> PredictBatch(
        IReadOnlyList<LayaBatchRequest> requests, LayaBatchOptions? options = null)
        => PredictBatch(requests, options, null);

    /// <summary>
    /// <see cref="PredictBatch(IReadOnlyList{LayaBatchRequest}, LayaBatchOptions?)"/> that also reports what
    /// <see cref="LayaBatchOptions.SortByLength"/> did, as Python's <c>diagnostics=</c> sink does (router.py:1878).
    /// </summary>
    /// <param name="requests">The requests; an empty list returns an empty list and loads nothing.</param>
    /// <param name="options">See <see cref="PredictBatch(IReadOnlyList{LayaBatchRequest}, LayaBatchOptions?)"/>.</param>
    /// <param name="diagnostics">
    /// Receives <see cref="LayaBatchDiagnostics.SortByLength"/> once every group has answered. Left untouched when
    /// <see cref="LayaBatchOptions.SortByLength"/> is off, when the request list is empty and when the call throws.
    /// </param>
    public IReadOnlyList<LayaResult> PredictBatch(
        IReadOnlyList<LayaBatchRequest> requests, LayaBatchOptions? options, LayaBatchDiagnostics? diagnostics)
    {
        foreach (var (name, set) in new[] { ("lang", options?.Lang is not null), ("max_len", options?.MaxLen is not null),
                                            ("head_max_len", options?.HeadMaxLen is not null) })
            if (set)
                throw new ArgumentException(
                    $"Router.predict_batch() got an unexpected keyword argument '{name}'; set it on each LayaBatchRequest");
        // router.py:1669: validated before any request is looked at.
        var gate = options?.MinConfidence?.Check();
        // router.py:1789 calls the agent without min_confidence and the hooks, which are the router's own.
        var inner = options is { MinConfidence: null, Hooks: null, OnPredictStart: null, OnPredictEnd: null, HooksRaise: null, HooksTimeout: null }
            ? options
            : options is null ? null : new LayaBatchOptions { BatchSize = options.BatchSize, SortByLength = options.SortByLength };
        // router.py:1873: the per-call hooks, not the start/end callables, reach on_route.
        var decisions = RouteBatchCore(requests, options is null ? null : new LayaRouteOptions
        {
            Hooks = options.Hooks, HooksRaise = options.HooksRaise, HooksTimeout = options.HooksTimeout,
        });
        if (decisions.Count == 0) return [];

        // First-seen order, so cache effects stay deterministic and an interleaved workload costs at
        // most one load per routed checkpoint (router.py:1674).
        var checkpoints = new List<string>();
        var byCheckpoint = new Dictionary<string, List<int>>(StringComparer.Ordinal);
        for (var i = 0; i < decisions.Count; i++)
        {
            if (!byCheckpoint.TryGetValue(decisions[i].Name, out var indices))
            {
                byCheckpoint[decisions[i].Name] = indices = [];
                checkpoints.Add(decisions[i].Name);
            }
            indices.Add(i);
        }

        // The composition Predict uses: defaults, installed, then this call's (router.py:1904).
        var active = LayaHooks.Compose(_hooks.Snapshot, options);
        var raiseErrors = options?.HooksRaise ?? _hooksRaise;
        var timeout = options?.HooksTimeout is { } perCall ? LayaHooks.ValidateTimeout(perCall) : HooksTimeout;

        var results = new LayaResult[requests.Count];
        // The per-group sort outcome, kept only for a caller that asked for it (router.py:1954).
        var reportSort = diagnostics is not null && options?.SortByLength == true;
        int groupCount = 0, reordered = 0;
        int? smallest = null, largest = null;
        foreach (var checkpoint in checkpoints)
        {
            var indices = byCheckpoint[checkpoint];
            // Loaded outside the handling below: a load failure ran no start hook, so there is nothing to end (router.py:1922).
            var slot = Lease(checkpoint);
            try
            {
                var started = new List<PredictContext>();
                try
                {
                    // One context per request, built and started the way Predict does it, so a start hook sees, and can
                    // redact, rewrite or skip, each request before it joins a shared forward pass. A request's own budget
                    // seeds the context; this is the only place it can enter (router.py:1927).
                    foreach (var i in indices)
                    {
                        var ctx = new PredictContext([requests[i].State], requests[i].Questions)
                        {
                            Decision = decisions[i], Model = checkpoint, Agent = slot.Predictor, Router = this,
                            MaxLen = requests[i].MaxLen, HeadMaxLen = requests[i].HeadMaxLen,
                        };
                        started.Add(ctx);
                        LayaHooks.Dispatch(active, HookEvent.PredictStart, ctx, raiseErrors, _hooksLock, timeout);
                    }

                    // A cache hit short-circuits inference; the questions that remain are grouped on what the start hooks left.
                    foreach (var (ctx, i) in started.Zip(indices))
                        if (ctx.Results is not null)
                            ctx.Results = [.. ctx.Results.Select(r => r.Routing is null ? r.WithRouting(decisions[i]) : r)];
                    var langAware = slot.Predictor is ILayaLangTemperatures { HasLangTemperatures: true };
                    foreach (var (questions, group, key) in GroupBySchema(
                                 started.Zip(indices).Where(p => p.First.Results is null).Select(p => (p.Second, p.First)).ToList(),
                                 requests, decisions, langAware))
                    {
                        // router.py:1946-1956: passed only when set, and the capability is read when a group needs it.
                        if (slot.Predictor is not ILayaBatchPredictor batcher)
                            throw new NotSupportedException(
                                $"{slot.Predictor.GetType().Name} has no PredictBatch, so requests cannot share forward passes");
                        var groupOptions = key.Lang is null && key.MaxLen is null && key.HeadMaxLen is null
                            ? inner
                            : new LayaBatchOptions
                            {
                                BatchSize = inner?.BatchSize, SortByLength = inner?.SortByLength ?? false,
                                Lang = key.Lang, MaxLen = key.MaxLen, HeadMaxLen = key.HeadMaxLen,
                            };
                        IReadOnlyList<LayaResult> batch;
                        using (LayaHooks.SuppressDefaults())
                            batch = batcher.PredictBatch([.. group.Select(item => StateOf(item.Ctx))], questions, groupOptions);
                        if (batch.Count != group.Count)
                            throw new InvalidOperationException(
                                $"internal error: Agent.predict_batch returned {batch.Count} results for {group.Count} states");
                        if (reportSort)
                        {
                            // The reorder test the engine itself applies to this group (router.py:2165). Only groups that
                            // reached the checkpoint count: a request a start hook answered from a cache is in none.
                            groupCount++;
                            if (BatchPlanning.Plan(group.Count, inner?.BatchSize, true).Reorder) reordered++;
                            if (smallest is null || group.Count < smallest) smallest = group.Count;
                            if (largest is null || group.Count > largest) largest = group.Count;
                        }
                        for (var k = 0; k < batch.Count; k++)
                            group[k].Ctx.Results = [batch[k].WithRouting(decisions[group[k].Index])];
                    }

                    // Usage is summed here, not while ending, so a malformed usage block fails the group like any other
                    // error instead of escaping from the end loop before a single end hook has run (router.py:2000).
                    var usages = started.Select(c => LayaHooks.AggregateUsage(c.Results ?? [])).ToList();
                    for (var k = 0; k < started.Count; k++) started[k].Usage = usages[k];
                }
                catch (Exception exc)
                {
                    // The caller gets this exception and no result, so every started request of the group failed with it,
                    // including a cache hit or one whose question group had already run. Each is still ended, so a hook that
                    // opens something in start always sees the matching end (router.py:2008).
                    GateAll(started, gate);
                    EndContexts(active, started, raiseErrors, timeout, exc);
                    throw;
                }

                GateAll(started, gate);
                EndContexts(active, started, raiseErrors, timeout);
                foreach (var (ctx, i) in started.Zip(indices)) results[i] = FirstResult(ctx);
            }
            finally
            {
                // Dropped before the next load can evict this checkpoint (router.py:2021).
                Release(slot);
            }
        }
        // Written only after every group has answered: never on an error path (router.py:2130).
        if (reportSort) diagnostics!.SortByLength = new SortByLengthReport(groupCount, reordered, smallest, largest);
        return results;
    }

    private static void GateAll(List<PredictContext> contexts, MinConfidence.Resolved? gate)
    {
        if (gate is not { } g) return;
        foreach (var ctx in contexts)
            if (ctx.Results is { Count: > 0 } results) ctx.Results = [.. results.Select(r => ConfidenceGate.Apply(r, g))];
    }

    // What a forward pass shares besides the question schema: the token budgets and, for a checkpoint with per-language
    // temperatures, the language (raw, not normalised: "de" and "de-AT" are separate passes).
    private readonly record struct GroupKey(string? Lang, int? MaxLen, int? HeadMaxLen);

    // Splits one checkpoint's requests by question schema, token budgets and language, first-seen order
    // (router.py:1726-1776), on what the start hooks left in each context.
    private static List<(QuestionSet Questions, List<(int Index, PredictContext Ctx)> Items, GroupKey Key)> GroupBySchema(
        List<(int Index, PredictContext Ctx)> items, IReadOnlyList<LayaBatchRequest> requests,
        IReadOnlyList<RouteDecision> decisions, bool langAware)
    {
        var groups = new List<(string Schema, QuestionSet Questions, List<(int Index, PredictContext Ctx)> Items, GroupKey Key)>();
        QuestionSet? lastQuestions = null;
        string? lastSchema = null;
        foreach (var item in items)
        {
            var (i, ctx) = item;
            var questions = ctx.Questions
                ?? throw new ArgumentNullException(null, "questions must be a dict of question id -> definition, got NoneType");
            string schema;
            if (ReferenceEquals(questions, lastQuestions)) schema = lastSchema!;
            else
            {
                schema = QuestionSchema(questions);
                lastQuestions = questions;
                lastSchema = schema;
            }
            // The request's own language, else the detection's (router.py:1751-1756); none for a checkpoint without any.
            var lang = langAware ? requests[i].Lang ?? decisions[i].Detection?.Language : null;
            var key = new GroupKey(lang, ctx.MaxLen, ctx.HeadMaxLen);
            var at = groups.FindIndex(g => g.Schema == schema && g.Key == key);
            if (at < 0) groups.Add((schema, questions, [item], key));
            else groups[at].Items.Add(item);
        }
        return [.. groups.Select(g => (g.Questions, g.Items, g.Key))];
    }

    /// <summary>
    /// Order-sensitive signature of a question set, for sharing forward passes (router.py:221): ids, types,
    /// instructions, labels and rendered options all count, in declaration order.
    /// </summary>
    internal static string QuestionSchema(QuestionSet questions)
    {
        // json.dumps(questions, sort_keys=False, ensure_ascii=False, default=str): insertion order at
        // every level, ", " / ": " separators, Python float repr (so 1 and 1.0 differ). A question
        // carries no memory of how its dict was spelled, so each is written in canonical key order
        // (type, instructions, criteria) and a noul only lists the wordings it was given.
        var all = new List<KeyValuePair<string, object?>>();
        foreach (var (id, question) in questions)
        {
            var entry = new List<KeyValuePair<string, object?>>
            {
                new("type", SequenceBuilder.TypeName(question.Type)),
                new("instructions", question.Instructions),
            };
            switch (question)
            {
                case ChoiceQuestion choice:
                    entry.Add(new("criteria", choice.Options.ToList()));
                    break;
                case ScoreQuestion score:
                    entry.Add(new("criteria", score.Levels));
                    break;
                case NoulQuestion { IfFalse: null, IfTrue: null }:
                    break;
                case NoulQuestion noul:
                    var wording = new List<KeyValuePair<string, object?>>();
                    if (noul.IfFalse is not null) wording.Add(new("false", noul.IfFalse));
                    if (noul.IfTrue is not null) wording.Add(new("true", noul.IfTrue));
                    entry.Add(new("criteria", wording));
                    break;
            }
            // `labels` is written as the {"false": ..., "true": ...} dict, unstripped, so differently
            // padded labels group apart as they do in Python; it precedes option_order, the order the
            // keys are documented in (agent.py:1907).
            if (question is NoulQuestion { Labels: { } labels })
                entry.Add(new("labels", new List<KeyValuePair<string, object?>> { new("false", labels.False), new("true", labels.True) }));
            // `dict(question, option_order=...)` and the README's spelling both put it after the
            // other keys; json.dumps writes it as a list, so an order is part of the grouping key.
            if (question.OptionOrder is { } order) entry.Add(new("option_order", order.ToList()));
            all.Add(new(id, entry));
        }
        return PythonJson.Dumps(all, escapeNonAscii: false, fallbackToStr: true);
    }

    private void ThrowIfDisposed() => ObjectDisposedException.ThrowIf(_disposed, this);

    /// <summary>Free every checkpoint the router owns.</summary>
    /// <remarks>
    /// Python's <c>with Router(): ...</c> ends in <c>unload()</c>, so disposing fires <see cref="ILayaHook.OnEvict"/> for every
    /// resident checkpoint once they are freed; a failing hook then throws from here under <see cref="HooksRaise"/>.
    /// </remarks>
    public void Dispose()
    {
        List<string> freed;
        lock (_lock)
        {
            if (_disposed) return;
            _disposed = true;
            freed = [.. _order];
            foreach (var slot in _slots.Values)
            {
                if (slot.Leases == 0 && slot.OwnsDisposal && slot.Predictor is IDisposable disposable)
                    disposable.Dispose();
                else
                    slot.Retired = true; // an in-flight Predict disposes it on release
            }
            _slots.Clear();
            _order.Clear();
            ReleaseHandedOut();
        }
        DispatchLifecycle(HookEvent.Evict, freed);
    }

    // Must be called with _lock held.
    private void ReleaseHandedOut()
    {
        foreach (var (_, slot) in _handedOut) RetireOrDispose(slot);
        _handedOut.Clear();
    }
}
