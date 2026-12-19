using System.Diagnostics;

namespace Laya.Tests;

/// <summary>
/// Registered checkpoints, mirroring <c>tests/test_router.py</c>'s registered-checkpoints section (:1850-2311) and the router
/// <c>on_evict</c> of <c>tests/test_hooks.py</c>: the registry, routing by name, the standalone repositories, how a source reaches the
/// engine options, and the concurrency cases (unregister waits for a build in flight; churn while routing). Fake predictors, no model.
/// </summary>
[Collection(WarningStateCollection.Name)]
public sealed class RouterRegistryTests
{
    private const string Claim = "Transparency improved operator performance in 11 of 17 studies.";

    private sealed class Fake(string name) : ILayaPredictor
    {
        public string Name { get; } = name;
        public LayaResult Predict(object? state, QuestionSet questions) =>
            new(Name, [], new Dictionary<string, Answer>(StringComparer.Ordinal), new Usage(0, 0));
    }

    private sealed class Evicts : BaseHook
    {
        public readonly List<string> Names = [];
        public override void OnEvict(PredictContext ctx) { lock (Names) Names.Add(ctx.Model!); }
    }

    private static LayaRouter NewRouter(LayaRouterOptions? options = null) =>
        LayaRouter.WithBuilder(options, (name, _) => new Fake(name));

    private static LayaRouterOptions With(params (string, CheckpointSource?)[] models) =>
        new() { Models = models.Select(m => KeyValuePair.Create(m.Item1, m.Item2)).ToList() };

    [Fact]
    public void RegisteredNamesResolveAndRouteButAreNeverChosenAutomatically()
    {
        using var r = NewRouter(With(("papers", "/tmp/laya-papers"), ("tone", CheckpointSource.Of("acme/laya-tone", null))));
        Assert.Equal("papers", r.Resolve(" PAPERS "));
        Assert.Equal("multilingual", r.Resolve("ml"));
        Assert.Equal("papers", r.Route(Claim, null, model: "papers").Name);
        Assert.Equal("tone", r.Route(Claim, null, task: "tone").Name);
        Assert.Equal("english", r.Route(Claim).Name);
        Assert.Equal(["papers", "english", "tone"], r.RouteBatch([
            new LayaBatchRequest { State = Claim, Questions = new QuestionSet(), Model = "papers" },
            new LayaBatchRequest { State = Claim, Questions = new QuestionSet() },
            new LayaBatchRequest { State = Claim, Questions = new QuestionSet(), Model = "tone" }]).Select(d => d.Name));
        var ex = Assert.Throws<ArgumentException>(() => r.Resolve("nope"));
        Assert.Contains("'papers'", ex.Message);
        Assert.Throws<ArgumentException>(() => LayaRouter.NormaliseName("papers"));
        Assert.Equal("/tmp/laya-papers", r.Registered["papers"].Source);
        Assert.Equal("acme/laya-tone", r.Registered["tone"].Source);
        Assert.Empty(NewRouter().Registered);
    }

    [Fact]
    public void RegisterReturnsTheCanonicalNameAndReplacesTheSource()
    {
        using var r = NewRouter();
        Assert.Equal("tone", r.Register("Tone", "acme/laya-tone", "tone"));
        Assert.Equal("tone", r.Registered["tone"].Description);
        r.Register("tone", "/tmp/tone-v2");
        Assert.Equal("/tmp/tone-v2", r.Registered["tone"].Source);
        Assert.Equal("tone", r.Registered["tone"].Description);
        r.Register("english", "/tmp/my-english");
        Assert.Equal(CheckpointSource.Of("/tmp/my-english"), r.SourceOf("en"));
    }

    [Theory]
    [InlineData("Bad/Name")] [InlineData("")] [InlineData("-dash")] [InlineData("a b")] [InlineData("auto")] [InlineData("vega")]
    public void RegisterRefusesInvalidNamesAndLeavesNothing(string name)
    {
        using var r = NewRouter();
        Assert.Throws<ArgumentException>(() => r.Register(name, "/x", "d"));
        Assert.Empty(r.Registered);
        Assert.Equal(["english", "multilingual", "typed-decisions"], r.ModelNames);
    }

    [Fact]
    public void RegisterRefusesBadSourcesAndKeepsTheOldEntry()
    {
        using var r = NewRouter(new LayaRouterOptions
        {
            Models = [KeyValuePair.Create("a", (CheckpointSource?)"/a")],
            Sha256Digests = new Dictionary<string, IReadOnlyDictionary<string, string>?> { ["a"] = null },
        });
        foreach (var bad in new object[] { 42, new object[0], new object?[] { "a", "b", "c" }, new object?[] { null, null }, new object?[] { "x", 5 } })
            Assert.Contains("'a'", Assert.Throws<ArgumentException>(() => r.Register("a", bad)).Message);
        Assert.Equal("/a", r.Registered["a"].Source);
        Assert.True(r.DigestPins.ContainsKey("a") && r.DigestPins["a"] is null);
    }

    [Fact]
    public void ATildeSourceIsExpandedToTheHomeDirectory()
    {
        using var r = NewRouter();
        r.Register("mine", "~/laya-mine");
        var shown = r.Registered["mine"].Source!;
        Assert.DoesNotContain('~', shown);
        Assert.EndsWith("laya-mine", shown);
    }

    [Fact]
    public void ANearTypoWarnsOncePerCallSiteAndStillRegisters()
    {
        var capture = new List<string>();
        var listener = new CaptureListener(capture);
        WarnOnce.Reset();
        Trace.Listeners.Add(listener);
        try
        {
            using var r = NewRouter();
            for (var i = 0; i < 2; i++) r.Register("englsh", "/tmp/x");
            r.Register("papers", "/tmp/p");
            r.Register("en", "/tmp/e");
        }
        finally { Trace.Listeners.Remove(listener); }
        Assert.Equal(
            ["laya: checkpoint name 'englsh' is one edit from the built-in 'english'; it is registered as a separate checkpoint and 'english' is unchanged."],
            capture.Where(m => m.StartsWith("laya: checkpoint name", StringComparison.Ordinal)));
    }

    private sealed class CaptureListener(List<string> into) : TraceListener
    {
        public override void Write(string? message) { }
        public override void WriteLine(string? message) { }
        public override void TraceEvent(TraceEventCache? eventCache, string source, TraceEventType eventType, int id, string? format, params object?[]? args) =>
            into.Add(args is null ? format ?? "" : string.Format(format ?? "", args));
    }

    [Fact]
    public void RegisteredNamesTakeRevisionsDigestsAndTheDefault()
    {
        using var r = NewRouter(new LayaRouterOptions
        {
            Models = [KeyValuePair.Create("papers", (CheckpointSource?)"/tmp/laya-papers")],
            Revisions = new Dictionary<string, string?> { ["papers"] = "abc123" },
            DefaultName = "papers",
            Sha256Digests = new Dictionary<string, IReadOnlyDictionary<string, string>?>
            {
                ["papers"] = new Dictionary<string, string> { ["model.safetensors"] = new string('a', 64) },
            },
        });
        Assert.Equal("papers", r.DefaultName);
        Assert.Equal("papers", r.Route("Quero cancelar").Name);
        var options = r.OptionsFor("papers");
        Assert.Equal("abc123", options.Revision);
        Assert.Equal(new string('a', 64), options.ExpectedSha256!["model.safetensors"]);
        Assert.Throws<InvalidOperationException>(() => r.Default);
        Assert.Throws<ArgumentException>(() => r.Unregister("papers"));
    }

    [Fact]
    public void AttachUnderANewNameRegistersItWithNoSource()
    {
        using var r = NewRouter();
        r.Attach("adhoc", new Fake("adhoc"));
        Assert.Contains("adhoc", r.LoadedNames);
        Assert.Equal("adhoc", r.Route(Claim, null, model: "adhoc").Name);
        Assert.Null(r.Registered["adhoc"].Source);
        r.Unload("adhoc");
        Assert.Contains("no source", Assert.Throws<ArgumentException>(() => r.Load("adhoc")).Message);
        r.Preload();   // skips the name with no source
        Assert.Equal(["english", "multilingual", "typed-decisions"], r.LoadedNames.OrderBy(n => n, StringComparer.Ordinal));
    }

    [Fact]
    public void LoadPreloadAndUnloadAcceptRegisteredNames()
    {
        using var r = NewRouter(With(("papers", "/p"), ("tone", CheckpointSource.Of("acme/laya-tone", "v2"))));
        r.Load("papers");
        r.Load("tone");
        Assert.Equal(["papers", "tone"], r.LoadedNames);
        Assert.Empty(r.Loaded);   // the built-in view has no value for a registered name
        r.Preload(["papers", "english"]);
        Assert.Contains("english", r.LoadedNames);
        r.Unload("papers");
        Assert.DoesNotContain("papers", r.LoadedNames);
    }

    [Fact]
    public void UnregisterRemovesTheNameEverywhereAndRefusesBuiltInsAndTheUnknown()
    {
        var evicts = new Evicts();
        using var r = NewRouter(new LayaRouterOptions
        {
            Models = [KeyValuePair.Create("a", (CheckpointSource?)"/a"), KeyValuePair.Create("b", (CheckpointSource?)"/b")],
            Revisions = new Dictionary<string, string?> { ["a"] = "main" },
            Hooks = [evicts],
        });
        r.Load("a");
        r.Unregister("A");
        Assert.Equal(["a"], evicts.Names);
        Assert.DoesNotContain("a", r.ModelNames);
        Assert.DoesNotContain("a", r.LoadedNames);
        Assert.False(r.RevisionPins.ContainsKey("a"));
        Assert.Equal(["b"], r.Registered.Keys);
        foreach (var bad in new[] { "english", "ml", "never-registered" })
            Assert.Throws<ArgumentException>(() => r.Unregister(bad));
        r.Register("a", "/a");
        Assert.Contains("a", r.Registered.Keys);
    }

    [Fact]
    public void ANewSourceUnloadsAndEvictsButTheSameSourceKeepsTheAgent()
    {
        var evicts = new Evicts();
        using var r = NewRouter(new LayaRouterOptions { Hooks = [evicts] });
        r.Attach("papers", new Fake("papers"));
        r.Register("papers", "/y");
        Assert.DoesNotContain("papers", r.LoadedNames);
        Assert.Equal(["papers"], evicts.Names);
        r.Attach("papers", new Fake("papers"));
        r.Register("papers", "/y");
        Assert.Contains("papers", r.LoadedNames);
        r.Register("fresh", "/z");
        Assert.Equal(["papers"], evicts.Names);
    }

    [Fact]
    public void StandaloneReposSwapTheBuiltInSources()
    {
        using var bundle = NewRouter();
        Assert.Equal(CheckpointSource.Of("convaiinnovations/laya", "multilingual"), bundle.SourceOf("multilingual"));
        using var own = NewRouter(new LayaRouterOptions { StandaloneRepos = true });
        Assert.Equal(CheckpointSource.Of("convaiinnovations/laya-multilingual"), own.SourceOf("multilingual"));
        var options = own.OptionsFor(LayaCheckpoint.TypedDecisions);
        Assert.Equal("convaiinnovations/laya-typed-decisions", options.HuggingFaceRepo);
        Assert.Equal("", options.HuggingFaceDownloadSubfolder);
        Assert.Empty(own.Registered);
    }

    [Fact]
    public void ASourceReachesTheEngineOptions()
    {
        var dir = Directory.CreateTempSubdirectory("laya-src").FullName;
        try
        {
            using var r = NewRouter(With(("local", dir), ("hub", CheckpointSource.Of("acme/laya-tone", "v2")), ("english", "/tmp/my-english")));
            Assert.Equal(dir, r.OptionsFor("local").ModelDirectory);
            var hub = r.OptionsFor("hub");
            Assert.Equal("acme/laya-tone", hub.HuggingFaceRepo);
            Assert.Equal("v2", hub.HuggingFaceDownloadSubfolder);
            Assert.Equal("sources/acme--laya-tone--v2", hub.CustomSourceFolder);
            Assert.Equal("/tmp/my-english", r.OptionsFor("english").ModelDirectory);
            Assert.Null(r.OptionsFor(LayaCheckpoint.Multilingual).CustomSourceFolder);
        }
        finally { Directory.Delete(dir); }
    }

    // test_router.py:2066: unregister waits for a build already in flight and leaves nothing under the dropped name.
    [Fact]
    public void UnregisterWaitsForABuildInFlightAndLeavesNoZombie()
    {
        using var started = new ManualResetEventSlim();
        using var release = new ManualResetEventSlim();
        using var r = LayaRouter.WithBuilder(With(("tone", "/tone")), (name, _) =>
        {
            started.Set();
            release.Wait(TimeSpan.FromSeconds(5));
            return new Fake(name);
        });
        object? outcome = null;
        var loader = new Thread(() =>
        {
            try { outcome = r.Load("tone"); } catch (ArgumentException e) { outcome = e; }
        });
        loader.Start();
        Assert.True(started.Wait(TimeSpan.FromSeconds(5), TestContext.Current.CancellationToken));
        using var timer = new Timer(_ => release.Set(), null, 300, Timeout.Infinite);
        var clock = Stopwatch.StartNew();
        r.Unregister("tone");
        Assert.True(clock.Elapsed >= TimeSpan.FromMilliseconds(200));
        Assert.True(loader.Join(TimeSpan.FromSeconds(5)));
        Assert.NotNull(outcome);
        Assert.DoesNotContain("tone", r.LoadedNames);
        Assert.DoesNotContain("tone", r.ModelNames);
        Assert.Empty(r.Registered);
    }

    // test_router.py:2116: routing while another thread re-registers and unregisters never fails or answers from a torn state.
    [Fact]
    public void RegisterAndUnregisterWhileRoutingStayConsistent()
    {
        using var r = NewRouter(With(("a", "/a")));
        var bad = new System.Collections.Concurrent.ConcurrentBag<object>();
        var churn = new Thread(() =>
        {
            for (var i = 0; i < 40; i++) { r.Register("a", "/a"); r.Register("c", "/c"); r.Unregister("c"); }
        });
        var routers = Enumerable.Range(0, 3).Select(_ => new Thread(() =>
        {
            for (var i = 0; i < 200; i++)
            {
                try
                {
                    if (r.Route(Claim, null, model: "a").Name != "a") bad.Add("torn");
                    var snapshot = r.Registered; if (snapshot is null) bad.Add("null");
                    try { r.Route(Claim, null, model: "c"); } catch (ArgumentException) { }   // unregistered at that instant
                }
                catch (Exception e) { bad.Add(e); }
            }
        })).ToList();
        churn.Start();
        routers.ForEach(t => t.Start());
        churn.Join();
        routers.ForEach(t => t.Join());
        Assert.Empty(bad);
    }

    [Fact]
    public void ConcurrentLoadersShareOneBuild()
    {
        var builds = 0;
        using var r = LayaRouter.WithBuilder(With(("tone", "/tone")), (name, _) =>
        {
            Interlocked.Increment(ref builds);
            Thread.Sleep(100);
            return new Fake(name);
        });
        var got = new ILayaPredictor[4];
        var threads = Enumerable.Range(0, 4).Select(i => new Thread(() => got[i] = r.Load("tone"))).ToList();
        threads.ForEach(t => t.Start());
        threads.ForEach(t => t.Join());
        Assert.Equal(1, builds);
        Assert.All(got, g => Assert.Same(got[0], g));
    }

    [Fact]
    public void AFailedBuildReachesTheWaitersAndLeavesTheRegistryUsable()
    {
        using var r = LayaRouter.WithBuilder(With(("tone", "/tone")), (_, _) => throw new InvalidOperationException("boom"));
        Assert.Throws<InvalidOperationException>(() => r.Load("tone"));
        Assert.Throws<InvalidOperationException>(() => r.Load("tone"));
        r.Unregister("tone");
    }
}
