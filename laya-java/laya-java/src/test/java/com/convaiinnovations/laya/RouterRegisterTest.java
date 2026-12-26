package com.convaiinnovations.laya;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotSame;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.convaiinnovations.laya.Router.Checkpoint;
import com.convaiinnovations.laya.Router.ModelSpec;
import com.convaiinnovations.laya.Router.RegisteredCheckpoint;
import com.convaiinnovations.laya.hooks.Hook;
import com.convaiinnovations.laya.hooks.PredictContext;
import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.FutureTask;
import java.util.concurrent.TimeUnit;
import java.util.function.Supplier;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;
import org.junit.jupiter.api.io.TempDir;

/**
 * {@code register}, {@code unregister} and {@code registered}, with the in-flight isolation of the
 * reference: the scenarios of {@code tests/test_router.py}, model-free.
 */
@Timeout(60)
final class RouterRegisterTest {

    private static Path checkpointRoot;

    @BeforeAll
    static void writeCheckpoint(@TempDir Path root) throws IOException {
        checkpointRoot = root;
        TinyCheckpoint.write(root, 64, 32);
    }

    /** One build the stub made, or is making. */
    private static final class Build {

        private final String source;
        private final CountDownLatch entered = new CountDownLatch(1);
        private final CountDownLatch release = new CountDownLatch(1);
        private final TinyCheckpoint.RecordingSession session =
                new TinyCheckpoint.RecordingSession();
        private volatile Agent agent;

        private Build(String source) {
            this.source = source;
        }
    }

    /** Both factories. A source in {@code gates} waits there; one in {@code failing} then throws. */
    private static final class Stub implements Router.AgentFactory, Router.RegisteredAgentFactory {

        private final Map<String, Build> gates = new ConcurrentHashMap<>();
        private final List<String> failing = Collections.synchronizedList(new ArrayList<>());
        private final List<String> built = Collections.synchronizedList(new ArrayList<>());
        private final Map<Agent, Build> builds = Collections.synchronizedMap(new LinkedHashMap<>());

        @Override
        public Agent create(Checkpoint checkpoint) throws IOException {
            return make("stock " + checkpoint.wireName());
        }

        @Override
        public Agent create(String name, ModelSpec source) throws IOException {
            return make(source.repoString());
        }

        Build gate(String source) {
            Build build = new Build(source);
            gates.put(source, build);
            return build;
        }

        private Agent make(String source) throws IOException {
            built.add(source);
            Build build = gates.remove(source);
            if (build == null) {
                build = new Build(source);
            } else {
                build.entered.countDown();
                await(build.release);
            }
            if (failing.contains(source)) {
                throw new IOException(source + " failed");
            }
            build.agent = TinyCheckpoint.agent(checkpointRoot, build.session);
            builds.put(build.agent, build);
            return build.agent;
        }

        boolean closed(Agent agent) {
            return builds.get(agent).session.closed;
        }

        String sourceOf(Agent agent) {
            return builds.get(agent).source;
        }
    }

    private static final class Events implements Hook {

        private final List<String> seen = Collections.synchronizedList(new ArrayList<>());

        @Override
        public void onLoad(PredictContext ctx) {
            seen.add("load " + ctx.model());
        }

        @Override
        public void onEvict(PredictContext ctx) {
            seen.add("evict " + ctx.model());
        }
    }

    /** A call on its own thread. */
    private static final class Call<T> {

        private final FutureTask<T> task;
        private final Thread thread;

        private Call(Supplier<T> body) {
            task = new FutureTask<>(body::get);
            thread = new Thread(task);
            thread.setDaemon(true);
            thread.start();
        }

        /** Returns once the call is parked behind a build, which is the only wait it can make. */
        Call<T> parked() {
            while (thread.getState() != Thread.State.WAITING) {
                assertTrue(thread.isAlive(), "the call finished instead of waiting");
                Thread.onSpinWait();
            }
            return this;
        }

        T get() {
            try {
                return task.get(10, TimeUnit.SECONDS);
            } catch (ExecutionException failure) {
                throw (RuntimeException) failure.getCause();
            } catch (Exception other) {
                throw new AssertionError(other);
            }
        }
    }

    private static <T> Call<T> call(Supplier<T> body) {
        return new Call<>(body);
    }

    private static Call<Void> run(Runnable body) {
        return call(() -> {
            body.run();
            return null;
        });
    }

    private static void await(CountDownLatch latch) {
        try {
            assertTrue(latch.await(10, TimeUnit.SECONDS), "the gate never opened");
        } catch (InterruptedException interrupted) {
            throw new AssertionError(interrupted);
        }
    }

    private static Router.Builder builder(Stub stub) {
        return Router.builder().agents(stub).registeredAgents(stub);
    }

    private static String message(Runnable body) {
        return assertThrows(IllegalArgumentException.class, body::run).getMessage();
    }

    // ------------------------------------------------------------------ the registry

    @Test
    @DisplayName("a registered name is accepted by model=, task= and as the default")
    void registeredNamesRoute() {
        try (Router router = builder(new Stub()).register("papers", "/tmp/laya-papers")
                .register("tone", new ModelSpec("acme/laya-tone", "v2")).defaultModel("PAPERS")
                .build()) {
            assertEquals("papers", router.resolve(" PAPERS "));
            assertEquals("multilingual", router.resolve("ml"));
            Router.RouteDecision named = router.route("hello", null,
                    Router.RouteOptions.none().model("Papers"));
            assertEquals("papers", named.modelName());
            assertNull(named.model());
            assertEquals("/tmp/laya-papers", named.repo());
            assertEquals("explicit model='Papers'", named.reason());
            Router.RouteDecision tasked = router.route("hello", null,
                    Router.RouteOptions.none().task("tone"));
            assertEquals("acme/laya-tone/v2", tasked.repo());
            assertEquals("explicit task='tone'", tasked.reason());
            Router.RouteDecision undecided = router.route("12345");
            assertEquals("papers", undecided.modelName());
            assertEquals("no letters detected in state; using default (papers)", undecided.reason());
            assertNull(router.defaultCheckpoint());
            assertEquals("papers", router.defaultModel());
            assertEquals("english", new Router.RouteDecision(Checkpoint.ENGLISH, "r", "why", null,
                    null).modelName());
            assertEquals("unknown model 'nope'; choose one of ['english', 'multilingual', 'papers',"
                    + " 'tone', 'typed-decisions'] (or an alias: ['decisions', 'default', 'en',"
                    + " 'laya', 'laya-multilingual', 'laya-typed-decisions', 'ml', 'multi', 'typed',"
                    + " 'typed_decisions'])", message(() -> router.resolve("nope")));
            assertThrows(IllegalArgumentException.class, () -> Router.normaliseName("papers"));
        }
    }

    @Test
    @DisplayName("registered() lists what was added, with source and description")
    void registeredReportsSourceAndDescription() {
        try (Router router = builder(new Stub()).build()) {
            assertEquals(Map.of(), router.registered());
            assertEquals("tone", router.register("Tone", "acme/laya-tone", "tone"));
            assertEquals(Map.of("tone", new RegisteredCheckpoint("acme/laya-tone", "tone")),
                    router.registered());
            router.register("tone", "/tmp/tone-v2");
            assertEquals(new RegisteredCheckpoint("/tmp/tone-v2", "tone"),
                    router.registered().get("tone"));
            router.register("en", "/tmp/mine");
            assertEquals("/tmp/mine", router.models().get(Checkpoint.ENGLISH).repo());
            assertFalse(router.registered().containsKey("english"));
            router.register("home", "~/laya-mine");
            assertFalse(router.registered().get("home").source().startsWith("~"));
            router.register("multilingua", "/x");          // a near typo is its own checkpoint
            assertEquals(Router.BUNDLE_REPO,
                    router.models().get(Checkpoint.MULTILINGUAL).repo());
        }
    }

    @Test
    @DisplayName("refusals carry the reference's texts and leave the router as it was")
    void refusals() {
        try (Router router = builder(new Stub()).register("papers", "/x").defaultModel("papers")
                .build()) {
            for (String bad : Arrays.asList("Bad/Name", "", "-dash", "a b", null)) {
                assertEquals("invalid checkpoint name " + com.convaiinnovations.laya.json.PythonJson
                        .repr(bad) + ": use lowercase letters, digits, '.', '_' or '-', starting"
                        + " with a letter or digit", message(() -> router.register(bad, "/x", "d")));
            }
            assertEquals("invalid checkpoint name 'Auto': 'auto' means automatic routing in every"
                    + " model= argument", message(() -> router.register("Auto", "/x")));
            assertEquals("invalid checkpoint name 'vega': it names the vega lane; pass"
                    + " Router(vega=...) to configure it",
                    message(() -> router.register("vega", "/x")));
            assertEquals("checkpoint source for 'papers' must be a repo id, a local path or a"
                    + " (repo, subfolder) pair of strings, got (None, None)",
                    message(() -> router.register("papers", new ModelSpec(null, null), "d")));
            assertEquals("'english' is a built-in checkpoint and cannot be unregistered",
                    message(() -> router.unregister("EN")));
            assertEquals("'papers' is this Router's default checkpoint; set another default before"
                    + " unregistering it", message(() -> router.unregister("papers")));
            assertTrue(message(() -> router.unregister("never"))
                    .startsWith("unknown model 'never'; choose one of "));
            assertEquals(Map.of("papers", new RegisteredCheckpoint("/x", null)),
                    router.registered());
        }
    }

    @Test
    @DisplayName("a changed source unloads the resident agent; the same source keeps it")
    void replacingASource() {
        Stub stub = new Stub();
        Events events = new Events();
        try (Router router = builder(stub).register("papers", "/x").build()) {
            router.hooks().addHook(events);
            Agent first = router.load("papers");
            router.register("papers", "/x");
            assertSame(first, router.load("papers"));
            router.register("papers", "/y");
            assertTrue(stub.closed(first));
            assertEquals(List.of(), router.loadedNames());
            assertEquals("/y", stub.sourceOf(router.load("papers")));
            router.register("fresh", "/z");
            assertEquals(List.of("load papers", "evict papers", "load papers"), events.seen);
            router.unregister("papers");
            assertEquals("evict papers", events.seen.get(events.seen.size() - 1));
            assertFalse(router.registered().containsKey("papers"));
        }
    }

    @Test
    @DisplayName("a built-in goes to the stock factory until it is re-pointed")
    void repointedBuiltIn() {
        Stub stub = new Stub();
        try (Router router = builder(stub).build()) {
            router.register("english", new ModelSpec(Router.BUNDLE_REPO, null));
            router.load("english");
            router.register("english", "/tmp/mine");
            try (Router.Lease lease = router.lease(Checkpoint.ENGLISH)) {
                assertEquals(Checkpoint.ENGLISH, lease.checkpoint());
                assertEquals("english", lease.modelName());
            }
            assertEquals(List.of("stock english", "/tmp/mine"), stub.built);
            assertEquals(List.of(Checkpoint.ENGLISH), router.loaded());
        }
    }

    @Test
    @DisplayName("registered checkpoints are preloaded, evicted, predicted on and unloaded")
    void lifecycleLikeABuiltIn() {
        Stub stub = new Stub();
        Events events = new Events();
        Map<String, Question> questions = Map.of("urgent", Question.noul("Is this urgent?"));
        try (Router router = builder(stub).register("papers", "/p").register("tone", "/t")
                .maxLoaded(1).build()) {
            router.hooks().addHook(events);
            router.predict("hello", questions, Router.RouteOptions.none().model("papers"));
            assertEquals(1, router.predictBatch(List.of("hello"), questions,
                    Router.RouteOptions.none().model("tone")).size());
            assertEquals(List.of("load papers", "evict papers", "load tone"), events.seen);
            assertEquals(List.of("tone"), router.loadedNames());
            assertEquals(List.of(), router.loaded());
            assertEquals(List.of(), router.unload("tone"));
            assertEquals(List.of(), router.loadedNames());
            router.preload(List.of("papers", "tone"));
            assertEquals(List.of("papers", "tone"), router.loadedNames());
        }
    }

    @Test
    @DisplayName("attach under a new name registers it with no source")
    void attachNewName() throws IOException {
        TinyCheckpoint.RecordingSession session = new TinyCheckpoint.RecordingSession();
        Agent mine = TinyCheckpoint.agent(checkpointRoot, session);
        try (Router router = builder(new Stub()).build()) {
            router.attach("Adhoc", mine);
            assertSame(mine, router.load("adhoc"));
            assertEquals(new RegisteredCheckpoint(null, null), router.registered().get("adhoc"));
            assertNull(router.route("x", null, Router.RouteOptions.none().model("adhoc")).repo());
            router.preload();
            router.unload("adhoc");
            assertEquals("checkpoint 'adhoc' has no source to load from: it was attached as a built"
                    + " Agent and is no longer resident; attach it again, or register a path or"
                    + " repo", message(() -> router.load("adhoc")));
        }
        assertFalse(session.closed);
        mine.close();
    }

    @Test
    @DisplayName("the default factory opens only a local directory")
    void defaultFactoryNeedsADirectory() {
        try (Router router = Router.builder().register("papers", "acme/laya-papers").build()) {
            Exception failure = assertThrows(java.io.UncheckedIOException.class,
                    () -> router.load("papers"));
            assertTrue(failure.getCause().getMessage().contains("registeredAgents"));
        }
    }

    // ------------------------------------------------------------------ in-flight isolation

    @Test
    @DisplayName("replaced during a build: old waiters get the old agent, new callers the new one")
    void replaceDuringBuild() {
        for (String replacement : List.of("/v2", "unregister")) {
            Stub stub = new Stub();
            Events events = new Events();
            try (Router router = builder(stub).register("tone", "/v1").build()) {
                router.hooks().addHook(events);
                Build old = stub.gate("/v1");
                Call<Router.Lease> first = call(() -> router.lease("tone"));
                await(old.entered);
                Call<Router.Lease> joined = call(() -> router.lease("tone")).parked();
                Call<Void> change = run(() -> {
                    if ("/v2".equals(replacement)) {
                        router.register("tone", "/v2", "new");
                    } else {
                        router.unregister("tone");
                    }
                }).parked();
                if ("unregister".equals(replacement)) {
                    assertThrows(IllegalArgumentException.class, () -> router.lease("tone"));
                    router.register("tone", "/v2", "new");
                }
                assertEquals("/v2", router.route("x", null,
                        Router.RouteOptions.none().model("tone")).repo());
                Call<Router.Lease> queued = call(() -> router.lease("tone")).parked();
                assertEquals(List.of("/v1"), stub.built, "one build at a time, in order");
                old.release.countDown();
                change.get();
                Router.Lease a = first.get();
                Router.Lease b = joined.get();
                Router.Lease c = queued.get();
                assertSame(old.agent, a.agent());
                assertSame(old.agent, b.agent());
                assertEquals("/v2", stub.sourceOf(c.agent()));
                assertSame(c.agent(), router.load("tone"), "the retired build is not cached");
                assertEquals(List.of("load tone"), events.seen, "only the cached build");
                assertFalse(old.session.closed, "two leases are still open");
                a.close();
                assertFalse(old.session.closed, "one lease is still open");
                b.close();
                assertTrue(old.session.closed, "closed after its last user");
                assertFalse(stub.closed(c.agent()));
                c.close();
                assertEquals(List.of("tone"), router.loadedNames());
            }
        }
    }

    @Test
    @DisplayName("queued loads keep the source they were queued with, and only v1 sees v1 fail")
    void queuedReplacements() {
        Stub stub = new Stub();
        stub.failing.add("/v1");
        try (Router router = builder(stub).register("tone", "/v1").build()) {
            Build v1 = stub.gate("/v1");
            Call<Agent> first = call(() -> router.load("tone"));
            await(v1.entered);
            Call<Agent> joined = call(() -> router.load("tone")).parked();
            Call<String> toV2 = call(() -> router.register("tone", "/v2")).parked();
            Call<Agent> second = call(() -> router.load("tone")).parked();
            Call<String> toV3 = call(() -> router.register("tone", "/v3")).parked();
            Call<Agent> third = call(() -> router.load("tone")).parked();
            v1.release.countDown();
            assertThrows(java.io.UncheckedIOException.class, first::get);
            assertThrows(IllegalStateException.class, joined::get);
            assertEquals("tone", toV2.get());
            assertEquals("tone", toV3.get());
            Agent two = second.get();
            Agent three = third.get();
            assertEquals("/v2", stub.sourceOf(two));
            assertEquals("/v3", stub.sourceOf(three));
            assertEquals(List.of("/v1", "/v2", "/v3"), stub.built);
            assertSame(three, router.load("tone"));
            assertFalse(stub.closed(two), "load() handed it out");
            router.unloadAll();
            assertTrue(stub.closed(two));
            assertTrue(stub.closed(three));
        }
    }

    @Test
    @DisplayName("load() of a replaced build returns an open agent, closed with the router")
    void loadOfARetiredBuild() {
        Stub stub = new Stub();
        Router router = builder(stub).register("tone", "/v1").build();
        Build v1 = stub.gate("/v1");
        Call<Agent> first = call(() -> router.load("tone"));
        await(v1.entered);
        Call<Agent> joined = call(() -> router.load("tone")).parked();
        Call<String> change = call(() -> router.register("tone", "/v2")).parked();
        v1.release.countDown();
        change.get();
        assertSame(first.get(), joined.get());
        assertFalse(v1.session.closed);
        assertEquals(List.of(), router.loadedNames());
        router.close();
        assertTrue(v1.session.closed);
    }

    @Test
    @DisplayName("an agent attached during a replaced build is kept, and the old waiters keep theirs")
    void attachDuringARetiredBuild() throws IOException {
        Stub stub = new Stub();
        Events events = new Events();
        TinyCheckpoint.RecordingSession session = new TinyCheckpoint.RecordingSession();
        Agent hot = TinyCheckpoint.agent(checkpointRoot, session);
        try (Router router = builder(stub).register("tone", "/v1").build()) {
            router.hooks().addHook(events);
            Build v1 = stub.gate("/v1");
            Call<Router.Lease> first = call(() -> router.lease("tone"));
            await(v1.entered);
            Call<String> change = call(() -> router.register("tone", "/v2")).parked();
            router.attach("tone", hot);
            v1.release.countDown();
            change.get();
            try (Router.Lease old = first.get()) {
                assertNotSame(hot, old.agent());
                assertFalse(v1.session.closed);
            }
            assertTrue(v1.session.closed);
            assertSame(hot, router.load("tone"));
            assertEquals(List.of(), events.seen);
        }
        hot.close();
    }

    @Test
    @DisplayName("unload waits for the whole chain of builds")
    void unloadWaitsForTheChain() {
        Stub stub = new Stub();
        try (Router router = builder(stub).register("tone", "/v1").build()) {
            Build v1 = stub.gate("/v1");
            Build v2 = stub.gate("/v2");
            Call<Router.Lease> first = call(() -> router.lease("tone"));
            await(v1.entered);
            Call<String> change = call(() -> router.register("tone", "/v2")).parked();
            Call<Router.Lease> second = call(() -> router.lease("tone")).parked();
            Call<List<Checkpoint>> unload = call(() -> router.unload("tone")).parked();
            v1.release.countDown();
            await(v2.entered);
            change.get();
            unload.parked();
            v2.release.countDown();
            unload.get();
            assertEquals(List.of(), router.loadedNames());
            first.get().close();
            second.get().close();
            assertTrue(v1.session.closed);
            assertTrue(v2.session.closed);
        }
    }
}
