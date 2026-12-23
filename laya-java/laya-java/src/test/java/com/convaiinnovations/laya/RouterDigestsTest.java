package com.convaiinnovations.laya;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.convaiinnovations.laya.Router.Checkpoint;
import com.convaiinnovations.laya.Router.ModelSpec;
import java.io.FileNotFoundException;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.file.Files;
import java.nio.file.NoSuchFileException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicReference;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DynamicTest;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.TestFactory;
import org.junit.jupiter.api.io.TempDir;

/**
 * Per-checkpoint digests on {@link Router}. What each build is handed is recorded from Python's
 * {@code Router} in {@code fixtures/router_digests.json}; no checkpoint is needed.
 */
class RouterDigestsTest {

    private static final String ZERO = "0".repeat(64);
    // SHA-256 of the five bytes "graph".
    private static final String GRAPH_SHA =
            "eef93e1d14482804277fca0172464032d1a4fdbcc338524059fa1e861454ad4d";

    @TempDir
    Path root;

    @BeforeEach
    void writeCheckpoint() throws IOException {
        TinyCheckpoint.write(root, 64, 32);
    }

    /** Both factories, recording the map each build was handed. */
    private final class Recording implements Router.AgentFactory, Router.RegisteredAgentFactory {

        private final List<Map<String, String>> built = new ArrayList<>();

        @Override
        public Agent create(Checkpoint checkpoint) throws IOException {
            throw new AssertionError("the router passes the digests");
        }

        @Override
        public Agent create(String name, ModelSpec source) throws IOException {
            throw new AssertionError("the router passes the digests");
        }

        @Override
        public Agent create(Checkpoint checkpoint, Map<String, String> expected)
                throws IOException {
            return make(expected);
        }

        @Override
        public Agent create(String name, ModelSpec source, Map<String, String> expected)
                throws IOException {
            return make(expected);
        }

        private Agent make(Map<String, String> expected) throws IOException {
            built.add(expected);
            return TinyCheckpoint.agent(root, new TinyCheckpoint.RecordingSession());
        }
    }

    @TestFactory
    @SuppressWarnings("unchecked")
    List<DynamicTest> matchesPython() throws IOException {
        List<Object> cases = (List<Object>) Fixtures.load("router_digests.json").get("cases");
        return cases.stream().map(item -> {
            Map<String, Object> c = (Map<String, Object>) item;
            return DynamicTest.dynamicTest((String) c.get("name"), () -> replay(c));
        }).toList();
    }

    @SuppressWarnings("unchecked")
    private void replay(Map<String, Object> c) {
        AtomicReference<String> env = new AtomicReference<>((String) c.get("env"));
        Recording factory = new Recording();
        Router.Builder builder = Router.builder().agents(factory).registeredAgents(factory)
                .environment(name -> env.get()).maxLoaded(8);
        ((Map<String, String>) c.get("models")).forEach(builder::register);
        if (c.get("digests") != null) {
            builder.sha256Digests((Map<String, Map<String, String>>) c.get("digests"));
        }
        if (c.get("message") != null) {
            assertEquals(c.get("message"),
                    assertThrows(IllegalArgumentException.class, builder::build).getMessage());
            return;
        }
        try (Router router = builder.build()) {
            for (Object item : (List<Object>) c.get("steps")) {
                Map<String, Object> record = (Map<String, Object>) item;
                List<String> step = (List<String>) record.get("step");
                Runnable action = switch (step.get(0)) {
                    case "env" -> () -> env.set(step.get(1));
                    case "register" -> () -> router.register(step.get(1), step.get(2));
                    case "unregister" -> () -> router.unregister(step.get(1));
                    default -> () -> router.load(step.get(1));
                };
                factory.built.clear();
                if (record.get("message") != null) {
                    assertEquals(record.get("message"), assertThrows(
                            IllegalArgumentException.class, action::run).getMessage(),
                            step.toString());
                    continue;
                }
                action.run();
                if (record.containsKey("expected")) {
                    assertEquals(1, factory.built.size(), step.toString());
                    assertEquals(record.get("expected"), factory.built.get(0), step.toString());
                }
            }
        }
    }

    @Test
    void checkpointsRootChecksTheCheckpointsOwnFiles() throws IOException {
        Path models = root.resolve("models");
        Path graphs = root.resolve("graphs");
        write(models.resolve("english/a.bin"), "graph");
        write(models.resolve("multilingual/a.bin"), "other");
        write(graphs.resolve("english/laya.onnx"), "graph");
        Router.Builder builder = Router.builder().checkpointsRoot(models, graphs);

        try (Router router = builder.sha256Digests(Map.of("en", Map.of("a.bin", ZERO))).build()) {
            assertTrue(refused(router, "english").startsWith("laya: SHA-256 mismatch for a.bin"));
        }
        // The graph directory's file matches, so the load gets past the checks to the tokenizer.
        try (Router router = builder.sha256Digests(
                Map.of("english", Map.of("a.bin", GRAPH_SHA, "onnx", GRAPH_SHA),
                        "multilingual", Map.of("a.bin", GRAPH_SHA))).build()) {
            assertInstanceOf(NoSuchFileException.class, assertThrows(UncheckedIOException.class,
                    () -> router.load("english")).getCause());
            assertTrue(refused(router, "multilingual").startsWith("laya: SHA-256 mismatch"));
        }
        try (Router router = builder.sha256Digests(
                Map.of("english", Map.of("gone.bin", ZERO))).build()) {
            assertInstanceOf(FileNotFoundException.class, assertThrows(UncheckedIOException.class,
                    () -> router.load("english")).getCause());
        }
    }

    @Test
    void theDefaultRegisteredFactoryChecksDigests() throws IOException {
        write(root.resolve("papers/a.bin"), "graph");

        try (Router router = Router.builder()
                .register("papers", root.resolve("papers").toString())
                .sha256Digests(Map.of("papers", Map.of("a.bin", ZERO))).build()) {
            assertTrue(refused(router, "papers").startsWith("laya: SHA-256 mismatch for a.bin"));
        }
    }

    @Test
    void aFactoryThatCannotCheckDigestsIsNotCalledForThem() throws IOException {
        List<String> built = new ArrayList<>();
        Router.AgentFactory plain = checkpoint -> {
            built.add(checkpoint.wireName());
            return TinyCheckpoint.agent(root, new TinyCheckpoint.RecordingSession());
        };
        Router.RegisteredAgentFactory registered = (name, source) -> {
            built.add(name);
            return TinyCheckpoint.agent(root, new TinyCheckpoint.RecordingSession());
        };

        try (Router router = Router.builder().agents(plain).registeredAgents(registered)
                .register("papers", "/p").environment(name -> null)
                .sha256Digests(Map.of("english", Map.of("a.bin", ZERO), "multilingual", Map.of(),
                        "papers", Map.of("a.bin", ZERO)))
                .build()) {
            for (String name : List.of("english", "papers")) {
                assertEquals("the agent factory for " + name + " does not check SHA-256 digests;"
                        + " override create(..., expectedSha256) to pass them to Agent.open, or"
                        + " remove this checkpoint's digests", assertThrows(
                        IllegalStateException.class, () -> router.load(name)).getMessage());
            }
            router.load("multilingual");
            router.load("typed-decisions");
        }
        assertEquals(List.of("multilingual", "typed-decisions"), built);
    }

    @Test
    void aQueuedLoadKeepsTheDigestsItWasQueuedWith() throws Exception {
        CountDownLatch entered = new CountDownLatch(1);
        CountDownLatch release = new CountDownLatch(1);
        Recording factory = new Recording();
        Router.AgentFactory blocking = new Router.AgentFactory() {
            @Override
            public Agent create(Checkpoint checkpoint) throws IOException {
                throw new AssertionError("the router passes the digests");
            }

            @Override
            public Agent create(Checkpoint checkpoint, Map<String, String> expected)
                    throws IOException {
                entered.countDown();
                try {
                    assertTrue(release.await(10, TimeUnit.SECONDS));
                } catch (InterruptedException interrupted) {
                    throw new AssertionError(interrupted);
                }
                return factory.create(checkpoint, expected);
            }
        };
        Map<String, String> files = new LinkedHashMap<>(Map.of("a.bin", ZERO));

        try (Router router = Router.builder().agents(blocking).registeredAgents(factory)
                .register("papers", "/p").sha256Digests(Map.of("papers", files)).build()) {
            files.clear();      // the builder copied it
            Thread first = start(() -> router.load("english"));
            assertTrue(entered.await(10, TimeUnit.SECONDS));
            Thread queued = start(() -> router.load("papers"));
            parked(queued);
            Thread change = start(() -> router.unregister("papers"));
            parked(change);
            release.countDown();
            for (Thread thread : List.of(first, queued, change)) {
                thread.join(10_000);
            }
            assertEquals(2, factory.built.size());
            assertEquals(Map.of("a.bin", ZERO), factory.built.get(1));

            router.register("papers", "/p");
            router.load("papers");
            assertNull(factory.built.get(2), "unregister dropped the entry");
        }
    }

    private static String refused(Router router, String name) {
        return assertThrows(IllegalArgumentException.class, () -> router.load(name)).getMessage();
    }

    private static Thread start(Runnable body) {
        Thread thread = new Thread(body);
        thread.setDaemon(true);
        thread.start();
        return thread;
    }

    private static void parked(Thread thread) {
        while (thread.getState() != Thread.State.WAITING) {
            assertTrue(thread.isAlive(), "the call finished instead of waiting");
            Thread.onSpinWait();
        }
    }

    private static void write(Path file, String content) throws IOException {
        Files.createDirectories(file.getParent());
        Files.writeString(file, content);
    }
}
