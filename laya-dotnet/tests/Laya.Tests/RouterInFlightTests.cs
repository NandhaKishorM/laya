using System.Runtime.CompilerServices;
using System.Runtime.ExceptionServices;

namespace Laya.Tests;

/// <summary>
/// A checkpoint name reused while a build of it is in flight: <c>_test_replace_during_build</c> and
/// <c>_test_queued_replacements</c> of <c>tests/test_router.py</c>, and what .NET adds to them, the lifetime of a retired
/// predictor. Threads are ordered with events and the router's <c>AwaitBuild</c> seam, never with sleeps.
/// </summary>
public sealed class RouterInFlightTests
{
    private static readonly TimeSpan Limit = TimeSpan.FromSeconds(10);
    private static readonly QuestionSet Questions = new() { ["dept"] = Question.Choice("Which team?", "billing", "tech") };

    private sealed class Fake(LayaRouter.BuildSpec spec) : ILayaPredictor, IDisposable
    {
        private int _disposals;

        public string Source { get; } = spec.Source!.ToString();
        public string? Revision { get; } = spec.Revision;
        public IReadOnlyDictionary<string, string>? Digests { get; } = spec.ExpectedSha256;
        public int Disposals => Volatile.Read(ref _disposals);
        public Action? OnPredict { get; set; }
        public bool FailDispose { get; set; }

        public LayaResult Predict(object? state, QuestionSet questions)
        {
            ObjectDisposedException.ThrowIf(Disposals != 0, this);
            OnPredict?.Invoke();
            ObjectDisposedException.ThrowIf(Disposals != 0, this);
            return new($"{Source}|{Revision}", [], new Dictionary<string, Answer>(StringComparer.Ordinal), new Usage(0, 0));
        }

        public void Dispose()
        {
            Interlocked.Increment(ref _disposals);
            if (FailDispose) throw new InvalidOperationException("dispose failed");
        }
    }

    private sealed class Events : BaseHook
    {
        private readonly List<string> _log = [];
        public List<string> Log { get { lock (_log) return [.. _log]; } }
        private void Add(string line) { lock (_log) _log.Add(line); }
        public override void OnLoad(PredictContext ctx) => Add("load " + ((Fake)ctx.Agent!).Source);
        public override void OnEvict(PredictContext ctx) => Add("evict " + ctx.Model);
    }

    // One call on a thread of its own: the pool could queue a call behind the ones blocked here.
    private sealed class Call<T>
    {
        private readonly Thread _thread;
        private T? _value;
        private Exception? _error;

        public Call(Func<T> body)
        {
            _thread = new Thread(() =>
            {
                try { _value = body(); }
                catch (Exception e) { _error = e; }
            }) { IsBackground = true };
            _thread.Start();
        }

        public bool Running => _thread.IsAlive;

        public T Result()
        {
            Assert.True(_thread.Join(Limit), "the call did not finish");
            if (_error is not null) ExceptionDispatchInfo.Capture(_error).Throw();
            return _value!;
        }

        public Exception Error()
        {
            Assert.True(_thread.Join(Limit), "the call did not finish");
            Assert.NotNull(_error);
            return _error;
        }
    }

    private static Call<bool> Run(Action body) => new(() => { body(); return true; });

    private static void Await(ManualResetEventSlim gate) =>
        Assert.True(gate.Wait(Limit, TestContext.Current.CancellationToken), "a gate was never reached");

    // Signalled by the next caller that starts waiting for a build.
    private sealed class Waits
    {
        private ManualResetEventSlim? _next;

        public Waits(LayaRouter router) => router.AwaitBuild = done =>
        {
            Interlocked.Exchange(ref _next, null)?.Set();
            Assert.True(done.Wait(Limit), "the build never finished");
        };

        public ManualResetEventSlim Expect()
        {
            var entered = new ManualResetEventSlim();
            Volatile.Write(ref _next, entered);
            return entered;
        }

        // Starts a call and returns once it is waiting for a build.
        public Call<T> Join<T>(Func<T> body)
        {
            var entered = Expect();
            var call = new Call<T>(body);
            Await(entered);
            return call;
        }

        public Call<bool> Join(Action body) => Join(() => { body(); return true; });
    }

    // Builds are numbered from 0; the first `held` of them wait for their gate.
    private sealed class Builds
    {
        private readonly ManualResetEventSlim[] _started, _release;

        public Builds(int held)
        {
            _started = [.. Enumerable.Range(0, held).Select(_ => new ManualResetEventSlim())];
            _release = [.. Enumerable.Range(0, held).Select(_ => new ManualResetEventSlim())];
        }

        public List<Fake> Built { get; } = [];
        public List<string> Sources { get; } = [];
        public string? FailSource { get; init; }
        public Action<Fake>? OnBuilt { get; set; }
        public bool Keep { get; init; } = true;

        public Fake Build(string name, LayaRouter.BuildSpec spec)
        {
            int n;
            lock (Sources)
            {
                n = Sources.Count;
                Sources.Add(spec.Source!.ToString());
            }
            if (n < _started.Length)
            {
                _started[n].Set();
                Assert.True(_release[n].Wait(Limit), "the build was never released");
            }
            if (spec.Source!.ToString() == FailSource) throw new InvalidOperationException("v1 failed");
            var fake = new Fake(spec);
            OnBuilt?.Invoke(fake);
            if (Keep) lock (Sources) Built.Add(fake);
            return fake;
        }

        public void Started(int n) => Await(_started[n]);
        public void Release(int n) => _release[n].Set();
        public void ReleaseAll()
        {
            foreach (var gate in _release) gate.Set();
        }
    }

    private static LayaRouter Router(Builds builds, Events? events = null, LayaRouterOptions? options = null)
    {
        options ??= new LayaRouterOptions();
        options.Models = new Dictionary<string, CheckpointSource?> { ["tone"] = "acme/v1" };
        options.Hooks = events is null ? null : [events];
        return LayaRouter.WithBuilder(options, builds.Build);
    }

    private static string Ask(LayaRouter router) => router.Predict("hello", Questions, model: "tone").Model;

    // ── test_router.py, _test_replace_during_build ───────────────────────────

    // `revision` is the pin the replacement ends up with: unregister drops the old one, register alone keeps it. Python sets a
    // new pin on the live router, which this API cannot do.
    [Theory]
    [InlineData("acme/v2", false, true, null)]
    [InlineData("acme/v1", false, true, null)]   // same source, new revision
    [InlineData("acme/v2", true, true, null)]
    [InlineData("acme/v2", false, false, "old")]
    public void ReplacingACheckpointDuringItsBuildKeepsTheOldOneOutOfTheCache(
        string source, bool attach, bool unregister, string? revision)
    {
        var builds = new Builds(1);
        var events = new Events();
        using var r = Router(builds, events, new LayaRouterOptions
        {
            Revisions = new Dictionary<string, string?> { ["tone"] = "old" },
        });
        using var waiting = new ManualResetEventSlim();
        using var resume = new ManualResetEventSlim();
        Thread? changer = null;
        r.AwaitBuild = done =>
        {
            // Let the build finish before the thread waiting for it gets to run again.
            var delayed = Thread.CurrentThread == Volatile.Read(ref changer);
            if (delayed) waiting.Set();
            Assert.True(done.Wait(Limit), "the build never finished");
            if (delayed) Assert.True(resume.Wait(Limit), "the change was never resumed");
        };

        var first = new Call<ILayaPredictor>(() => r.Load("tone"));
        Call<bool> change;
        Fake? hot = null;
        string answer;
        ILayaPredictor current;
        try
        {
            builds.Started(0);
            change = Run(() =>
            {
                Volatile.Write(ref changer, Thread.CurrentThread);
                if (unregister) r.Unregister("tone");
                else r.Register("tone", source, "new");
            });
            Await(waiting);
            if (unregister) r.Register("tone", source, "new");
            if (attach)
            {
                hot = new Fake(new LayaRouter.BuildSpec(source, revision, null, false));
                r.Attach("tone", hot);
            }
            builds.Release(0);
            var old = (Fake)first.Result();
            Assert.Equal(("acme/v1", "old", 0), (old.Source, old.Revision, old.Disposals));
            answer = Ask(r);
            current = r.Load("tone");
        }
        finally
        {
            builds.ReleaseAll();
            resume.Set();
        }
        change.Result();

        Assert.Equal($"{source}|{revision}", answer);
        Assert.Equal("new", r.Registered["tone"].Description);
        Assert.Equal(["tone"], r.LoadedNames);
        Assert.Same(attach ? hot : current, r.Load("tone"));
        Assert.Equal(attach ? [] : [$"load {source}"], events.Log);
    }

    // ── test_router.py, _test_queued_replacements ────────────────────────────

    [Fact]
    public void QueuedReplacementsKeepTheirOwnSourcePinsAndFailures()
    {
        var builds = new Builds(1) { FailSource = "acme/v1" };
        var pin = new Dictionary<string, string> { ["model.safetensors"] = new string('a', 64) };
        var callers = new Dictionary<string, string>(pin);
        using var r = Router(builds, options: new LayaRouterOptions
        {
            Revisions = new Dictionary<string, string?> { ["tone"] = "second" },
            Sha256Digests = new Dictionary<string, IReadOnlyDictionary<string, string>?> { ["tone"] = callers },
        });
        var waits = new Waits(r);
        object?[] source = ["acme/v2", null];

        var first = new Call<ILayaPredictor>(() => r.Load("tone"));
        Call<ILayaPredictor> peer, second;
        Call<bool> replace, remove;
        try
        {
            builds.Started(0);
            peer = waits.Join(() => r.Load("tone"));
            replace = waits.Join(() => { r.Register("tone", (object)source); });
            second = waits.Join(() => r.Load("tone"));
            source[0] = "changed";
            callers.Clear();
            remove = waits.Join(() => r.Unregister("tone"));
            r.Register("tone", "acme/v3");
        }
        finally { builds.ReleaseAll(); }

        Assert.Equal("v1 failed", first.Error().Message);
        Assert.Equal("v1 failed", peer.Error().Message);
        replace.Result();
        remove.Result();
        var v2 = (Fake)second.Result();
        Assert.Equal(("acme/v2", "second"), (v2.Source, v2.Revision));
        Assert.Equal(pin, v2.Digests);
        Assert.Empty(r.LoadedNames);
        var v3 = (Fake)r.Load("tone");
        Assert.Equal(("acme/v3", null, null), (v3.Source, v3.Revision, v3.Digests));
        Assert.Equal(["acme/v1", "acme/v2", "acme/v3"], builds.Sources);
    }

    // ── the lifetime of a retired predictor ──────────────────────────────────

    [Theory]
    [InlineData(true)]    // the builder ends its call before the joiner has woken
    [InlineData(false)]   // the joiner ends its call while the builder is still in the predictor
    public void ARetiredPredictorIsDisposedOnlyAfterItsLastLease(bool builderFirst)
    {
        var builds = new Builds(1);
        var events = new Events();
        using var r = Router(builds, events);
        using var woken = new ManualResetEventSlim();
        using var resume = new ManualResetEventSlim();
        using var joined = new ManualResetEventSlim();
        using var changing = new ManualResetEventSlim();
        using var leave = new ManualResetEventSlim();
        Thread? builderThread = null, joinerThread = null, changer = null;
        if (!builderFirst)
            builds.OnBuilt = fake => fake.OnPredict = () =>
            {
                if (Thread.CurrentThread == Volatile.Read(ref builderThread))
                    Assert.True(leave.Wait(Limit), "the builder was never released");
            };
        r.AwaitBuild = done =>
        {
            if (Thread.CurrentThread == Volatile.Read(ref changer)) changing.Set();
            var joiner = Thread.CurrentThread == Volatile.Read(ref joinerThread);
            if (joiner) joined.Set();
            Assert.True(done.Wait(Limit), "the build never finished");
            if (joiner && builderFirst)
            {
                woken.Set();
                Assert.True(resume.Wait(Limit), "the joiner was never resumed");
            }
        };

        var builder = new Call<string>(() =>
        {
            Volatile.Write(ref builderThread, Thread.CurrentThread);
            return Ask(r);
        });
        Call<string> peer;
        try
        {
            builds.Started(0);
            peer = new Call<string>(() =>
            {
                Volatile.Write(ref joinerThread, Thread.CurrentThread);
                return Ask(r);
            });
            Await(joined);
            var change = Run(() =>
            {
                Volatile.Write(ref changer, Thread.CurrentThread);
                r.Register("tone", "acme/v2");
            });
            Await(changing);
            builds.Release(0);
            if (builderFirst)
            {
                Await(woken);
                Assert.Equal("acme/v1|", builder.Result());
                Assert.Equal(0, builds.Built[0].Disposals);   // the joiner's lease is already counted
                resume.Set();
                Assert.Equal("acme/v1|", peer.Result());
            }
            else
            {
                Assert.Equal("acme/v1|", peer.Result());
                Assert.True(builder.Running);
                Assert.Equal(0, builds.Built[0].Disposals);
                leave.Set();
                Assert.Equal("acme/v1|", builder.Result());
            }
            change.Result();
        }
        finally
        {
            builds.ReleaseAll();
            resume.Set();
            leave.Set();
        }

        Assert.Equal(1, builds.Built[0].Disposals);
        Assert.Empty(r.LoadedNames);
        Assert.Empty(events.Log);
    }

    [Fact]
    public void ARetiredPredictorStaysUsableWhileACallIsStillRunningOnIt()
    {
        var builds = new Builds(1);
        using var r = Router(builds);
        var waits = new Waits(r);
        using var inside = new ManualResetEventSlim();
        using var leave = new ManualResetEventSlim();

        var builder = new Call<string>(() => Ask(r));
        Call<string> peer;
        try
        {
            builds.Started(0);
            peer = waits.Join(() => Ask(r));
            var change = waits.Join(() => { r.Register("tone", "acme/v2"); });
            var blocked = 0;
            r.AwaitBuild = done => done.Wait(Limit);
            // The first of the two calls to reach the predictor stays in it while the other finishes.
            void Block()
            {
                if (Interlocked.Exchange(ref blocked, 1) != 0) return;
                inside.Set();
                Assert.True(leave.Wait(Limit), "the call was never released");
            }
            builds.OnBuilt = fake => fake.OnPredict = Block;
            builds.Release(0);
            Await(inside);
            change.Result();
            // One call has returned its lease; the other still holds one.
            Assert.True(SpinWait.SpinUntil(() => !builder.Running || !peer.Running, Limit));
            Assert.Equal(0, builds.Built[0].Disposals);
            leave.Set();
            Assert.Equal("acme/v1|", builder.Result());
            Assert.Equal("acme/v1|", peer.Result());
        }
        finally
        {
            builds.ReleaseAll();
            leave.Set();
        }
        Assert.Equal(1, builds.Built[0].Disposals);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ARetiredPredictorHandedOutByLoadLivesUntilTheRouterIsUnloadedOrDisposed(bool dispose)
    {
        var builds = new Builds(1);
        using var r = Router(builds);
        var waits = new Waits(r);

        var first = new Call<ILayaPredictor>(() => r.Load("tone"));
        Call<ILayaPredictor> peer;
        try
        {
            builds.Started(0);
            peer = waits.Join(() => r.Load("tone"));
            var change = waits.Join(() => r.Unregister("tone"));
            builds.Release(0);
            change.Result();
        }
        finally { builds.ReleaseAll(); }

        var old = (Fake)first.Result();
        Assert.Same(old, peer.Result());
        Assert.Equal(0, old.Disposals);
        if (dispose) r.Dispose();
        else r.Unload();
        Assert.Equal(1, old.Disposals);
        r.Dispose();
        Assert.Equal(1, old.Disposals);
    }

    // A method of its own, so no local of the caller keeps the predictor reachable.
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static WeakReference LoadReplacedAndDrop(LayaRouter router, Builds builds)
    {
        var waits = new Waits(router);
        var first = new Call<ILayaPredictor>(() => router.Load("tone"));
        try
        {
            builds.Started(0);
            var change = waits.Join(() => { router.Register("tone", "acme/v2"); });
            builds.Release(0);
            change.Result();
        }
        finally { builds.ReleaseAll(); }
        return new WeakReference(first.Result());
    }

    [Fact]
    public void ARetiredPredictorTheLoadCallerDroppedIsNotHeld()
    {
        var builds = new Builds(1) { Keep = false };
        using var r = Router(builds);

        var dropped = LoadReplacedAndDrop(r, builds);
        GC.Collect();
        GC.WaitForPendingFinalizers();
        GC.Collect();

        Assert.False(dropped.IsAlive);
    }

    [Fact]
    public void AVictimThatFailsToDisposeFailsTheBuilderAloneAndLeaksNoLease()
    {
        var builds = new Builds(2);
        using var r = Router(builds, options: new LayaRouterOptions { MaxLoaded = 1 });
        var waits = new Waits(r);
        builds.OnBuilt = fake => fake.FailDispose = fake.Source != "acme/v1";

        builds.Release(0);
        r.Load("english");

        var builder = new Call<string>(() => Ask(r));
        Call<string> peer;
        try
        {
            builds.Started(1);
            peer = waits.Join(() => Ask(r));
        }
        finally { builds.ReleaseAll(); }

        Assert.Equal("dispose failed", builder.Error().Message);
        Assert.Equal("acme/v1|", peer.Result());
        Assert.Equal(["tone"], r.LoadedNames);
        r.Unload();
        Assert.Equal(1, builds.Built[1].Disposals);   // no lease outlived its call
    }

    [Fact]
    public void APreloadThatWasReplacedDisposesWhatItBuilt()
    {
        var builds = new Builds(1);
        var events = new Events();
        using var r = Router(builds, events);
        var waits = new Waits(r);

        var preload = Run(() => r.Preload(["tone"]));
        try
        {
            builds.Started(0);
            var change = waits.Join(() => { r.Register("tone", "acme/v2"); });
            builds.Release(0);
            change.Result();
        }
        finally { builds.ReleaseAll(); }

        preload.Result();
        Assert.Equal(1, builds.Built[0].Disposals);
        Assert.Empty(r.LoadedNames);
        Assert.Empty(events.Log);
    }

    // ── unload and dispose ───────────────────────────────────────────────────

    [Fact]
    public void UnloadWaitsForTheWholeChainOfBuilds()
    {
        var builds = new Builds(2);
        var events = new Events();
        using var r = Router(builds, events);
        var waits = new Waits(r);

        var first = new Call<ILayaPredictor>(() => r.Load("tone"));
        Call<ILayaPredictor> second;
        Call<bool> replace, unload;
        try
        {
            builds.Started(0);
            replace = waits.Join(() => { r.Register("tone", "acme/v2"); });
            second = waits.Join(() => r.Load("tone"));
            unload = waits.Join(() => r.Unload());
            builds.Release(0);
            builds.Started(1);
            replace.Result();
            Assert.True(unload.Running);
            builds.Release(1);
            unload.Result();
        }
        finally { builds.ReleaseAll(); }

        Assert.Equal("acme/v1", ((Fake)first.Result()).Source);
        Assert.Equal("acme/v2", ((Fake)second.Result()).Source);
        Assert.Empty(r.LoadedNames);
        Assert.All(builds.Built, fake => Assert.Equal(1, fake.Disposals));
        // The retired build announced nothing. The order of the two is not fixed: they come from different threads.
        Assert.Equal(["evict tone", "load acme/v2"], events.Log.Order(StringComparer.Ordinal));
    }

    [Fact]
    public void UnloadingANameDoesNotWaitForItsRetiredBuild()
    {
        var builds = new Builds(1);
        using var r = Router(builds);
        var waits = new Waits(r);

        var first = new Call<ILayaPredictor>(() => r.Load("tone"));
        Call<bool> replace;
        try
        {
            builds.Started(0);
            replace = waits.Join(() => { r.Register("tone", "acme/v2"); });
            Run(() => r.Unload("tone")).Result();   // the build is still held
            Assert.True(first.Running);
        }
        finally { builds.ReleaseAll(); }
        replace.Result();
        first.Result();
    }

    [Fact]
    public void AnUnloadThatWasWaitingWhenTheNameWasReplacedFreesNothing()
    {
        var builds = new Builds(1);
        var events = new Events();
        using var r = Router(builds, events);
        var waits = new Waits(r);
        using var woken = new ManualResetEventSlim();
        using var resume = new ManualResetEventSlim();
        Thread? unloader = null;

        var first = new Call<ILayaPredictor>(() => r.Load("tone"));
        Call<bool> unload;
        ILayaPredictor current;
        try
        {
            builds.Started(0);
            using var unloading = new ManualResetEventSlim();
            r.AwaitBuild = done =>
            {
                var delayed = Thread.CurrentThread == Volatile.Read(ref unloader);
                if (delayed) unloading.Set();
                Assert.True(done.Wait(Limit), "the build never finished");
                if (delayed)
                {
                    woken.Set();
                    Assert.True(resume.Wait(Limit), "the unload was never resumed");
                }
            };
            unload = Run(() =>
            {
                Volatile.Write(ref unloader, Thread.CurrentThread);
                r.Unload("tone");
            });
            Await(unloading);
            var replace = Run(() => r.Register("tone", "acme/v2"));
            // The registry changes before the register waits.
            Assert.True(SpinWait.SpinUntil(() => r.Registered["tone"].Source == "acme/v2", Limit));
            builds.Release(0);
            replace.Result();
            Await(woken);
            current = r.Load("tone");
            resume.Set();
            unload.Result();
        }
        finally
        {
            builds.ReleaseAll();
            resume.Set();
        }

        Assert.Same(current, r.Load("tone"));
        Assert.Equal(["load acme/v2"], events.Log);
    }

    [Fact]
    public void DisposingDuringAReplacedBuildFailsItsCallersAndLeaksNothing()
    {
        var builds = new Builds(1);
        var r = Router(builds);
        var waits = new Waits(r);

        var first = new Call<ILayaPredictor>(() => r.Load("tone"));
        Call<ILayaPredictor> peer, second;
        try
        {
            builds.Started(0);
            peer = waits.Join(() => r.Load("tone"));
            var replace = waits.Join(() => { r.Register("tone", "acme/v2"); });
            second = waits.Join(() => r.Load("tone"));
            r.Dispose();
            builds.Release(0);
            replace.Result();
        }
        finally { builds.ReleaseAll(); }

        Assert.IsType<ObjectDisposedException>(first.Error());
        Assert.IsType<ObjectDisposedException>(peer.Error());
        Assert.IsType<ObjectDisposedException>(second.Error());
        Assert.Equal(1, Assert.Single(builds.Built).Disposals);   // the queued build never ran
    }

    [Fact]
    public void RegisteringTheSameSourceDuringABuildRetiresNothing()
    {
        var builds = new Builds(1);
        using var r = Router(builds);

        var first = new Call<ILayaPredictor>(() => r.Load("tone"));
        try
        {
            builds.Started(0);
            r.Register("tone", "acme/v1", "again");
        }
        finally { builds.ReleaseAll(); }

        Assert.Same(first.Result(), r.Load("tone"));
        Assert.Single(builds.Sources);
    }
}
