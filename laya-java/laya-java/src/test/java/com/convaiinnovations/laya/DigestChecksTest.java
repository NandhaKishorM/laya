package com.convaiinnovations.laya;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.io.FileNotFoundException;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.NoSuchFileException;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Function;
import org.junit.jupiter.api.DynamicTest;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.TestFactory;
import org.junit.jupiter.api.io.TempDir;

/**
 * SHA-256 checks on {@link Agent#open}. The cases and texts are recorded from Python's
 * {@code verify_digests} in {@code fixtures/digests.json}. No checkpoint is needed: the model
 * directories hold a few bytes, so an open that gets past the checks fails on the missing
 * tokenizer.
 */
class DigestChecksTest {

    private static final String ZERO = "0".repeat(64);
    // SHA-256 of the five bytes "graph".
    private static final String GRAPH_SHA =
            "eef93e1d14482804277fca0172464032d1a4fdbcc338524059fa1e861454ad4d";
    private static final Function<String, String> UNSET = name -> null;

    @TempDir
    Path root;

    @TestFactory
    @SuppressWarnings("unchecked")
    List<DynamicTest> matchesPython() throws IOException {
        Map<String, Object> fixture = Fixtures.load("digests.json");
        Path model = write(root.resolve("model"), (Map<String, Object>) fixture.get("files"));
        Path graph = write(root.resolve("graph"), (Map<String, Object>) fixture.get("graph"));
        List<Object> cases = (List<Object>) fixture.get("cases");
        return cases.stream().map(item -> {
            Map<String, Object> c = (Map<String, Object>) item;
            return DynamicTest.dynamicTest((String) c.get("name"), () -> check(c, model, graph));
        }).toList();
    }

    @SuppressWarnings("unchecked")
    private static void check(Map<String, Object> c, Path model, Path graph) throws IOException {
        String raw = (String) c.get("env");
        Number repeat = (Number) c.get("env_repeat");
        String value = raw == null || repeat == null ? raw : raw.repeat(repeat.intValue());
        Function<String, String> environment =
                name -> name.equals("LAYA_SHA256_DIGESTS") ? value : null;
        Map<String, Object> expected = (Map<String, Object>) c.get("expected");
        String error = (String) c.get("error");
        if (error == null) {
            Digests.verify(model, expected, graph, environment);
            return;
        }
        Class<? extends Exception> type = error.equals("FileNotFoundError")
                ? FileNotFoundException.class : IllegalArgumentException.class;
        Exception thrown = assertThrows(type,
                () -> Digests.verify(model, expected, graph, environment));
        assertEquals(((String) c.get("message")).replace("{model_dir}", model.toString()),
                thrown.getMessage());
    }

    @Test
    void openRefusesAMismatchBeforeReadingTheCheckpoint() throws IOException {
        Path model = emptyModel();
        Files.writeString(model.resolve("rl_agent_config.json"), "not json");
        Files.createDirectory(model.resolve("tokenizer"));
        Files.writeString(model.resolve("tokenizer/tokenizer.json"), "not json");
        for (String file : List.of("rl_agent_config.json", "tokenizer/tokenizer.json")) {
            IllegalArgumentException thrown = assertThrows(IllegalArgumentException.class,
                    () -> Agent.open(model, root, 0, Map.of(file, ZERO)));
            assertEquals("laya: SHA-256 mismatch for " + file,
                    thrown.getMessage().substring(0, thrown.getMessage().indexOf(": expected")));
        }
    }

    @Test
    void openRefusesAMissingFile() throws IOException {
        Path model = emptyModel();
        FileNotFoundException thrown = assertThrows(FileNotFoundException.class,
                () -> Agent.open(model, root, 0, Map.of("gone.bin", ZERO)));
        assertEquals("laya: cannot verify 'gone.bin': no such file under " + model,
                thrown.getMessage());
    }

    @Test
    void openReadsTheEnvironmentWhenNoMapIsGiven() throws IOException {
        Path model = emptyModel();
        Files.writeString(model.resolve("a.bin"), "weights");
        Function<String, String> environment =
                name -> name.equals("LAYA_SHA256_DIGESTS") ? "{\"a.bin\": \"00\"}" : null;
        assertThrows(IllegalArgumentException.class,
                () -> Agent.open(model, root, 0, null, environment));
        // An empty map masks the variable: the open moves on to the tokenizer it does not have.
        IOException past = assertThrows(IOException.class,
                () -> Agent.open(model, root, 0, Map.of(), environment));
        assertPastTheChecks(past);
    }

    @Test
    void openGoesOnWhenTheDigestsMatchOrNoneAreAsked() throws IOException {
        Path model = emptyModel();
        Files.writeString(root.resolve("laya.onnx"), "graph");
        assertPastTheChecks(assertThrows(IOException.class,
                () -> Agent.open(model, root, 0, Map.of("onnx", GRAPH_SHA))));
        assertPastTheChecks(assertThrows(IOException.class,
                () -> Agent.open(model, root, 0, null, UNSET)));
    }

    @Test
    void theOnnxKeyNeedsTheFusedGraph() throws IOException {
        Path model = emptyModel();
        Path graph = Files.createDirectory(root.resolve("graph"));
        for (String key : List.of("onnx", "onnx_path")) {
            FileNotFoundException absent = assertThrows(FileNotFoundException.class,
                    () -> Agent.open(model, graph, 0, Map.of(key, ZERO)));
            assertEquals("laya: cannot verify '" + key + "': no such file under " + model,
                    absent.getMessage());
        }
        Files.writeString(graph.resolve("encoder.onnx"), "graph");
        Files.writeString(graph.resolve("head.onnx"), "graph");
        for (String key : List.of("onnx", "onnx_path")) {
            IllegalArgumentException split = assertThrows(IllegalArgumentException.class,
                    () -> Agent.open(model, graph, 0, Map.of(key, GRAPH_SHA)));
            assertEquals("laya: the 'onnx' / 'onnx_path' digest key names the fused laya.onnx, "
                    + "but this checkpoint is the split layout (encoder.onnx + head.onnx); list "
                    + "encoder.onnx and head.onnx by path relative to the model directory instead",
                    split.getMessage());
        }
        // With both forms present the session loads the fused graph, so the key names it.
        Files.writeString(graph.resolve("laya.onnx"), "graph");
        assertPastTheChecks(assertThrows(IOException.class,
                () -> Agent.open(model, graph, 0, Map.of("onnx", GRAPH_SHA))));
    }

    @Test
    void splitGraphsInTheModelDirectoryAreListedByPath() throws IOException {
        Path model = emptyModel();
        Files.writeString(model.resolve("encoder.onnx"), "graph");
        Files.writeString(model.resolve("head.onnx"), "changed");
        Map<String, String> expected = new LinkedHashMap<>();
        expected.put("encoder.onnx", GRAPH_SHA);
        expected.put("head.onnx", GRAPH_SHA);
        IllegalArgumentException thrown = assertThrows(IllegalArgumentException.class,
                () -> Agent.open(model, model, 0, expected));
        assertFalse(thrown.getMessage().contains("encoder.onnx"));
        assertEquals("laya: SHA-256 mismatch for head.onnx",
                thrown.getMessage().substring(0, thrown.getMessage().indexOf(": expected")));
    }

    private static void assertPastTheChecks(IOException thrown) {
        assertEquals(NoSuchFileException.class, thrown.getClass(), thrown.toString());
    }

    private Path emptyModel() throws IOException {
        return Files.createDirectory(root.resolve("model"));
    }

    @SuppressWarnings("unchecked")
    private static Path write(Path directory, Map<String, Object> files) throws IOException {
        for (Map.Entry<String, Object> file : files.entrySet()) {
            List<Object> spec = (List<Object>) file.getValue();
            Path path = directory.resolve(file.getKey());
            Files.createDirectories(path.getParent());
            String unit = (String) spec.get(0);
            Files.write(path, unit.repeat(((Number) spec.get(1)).intValue())
                    .getBytes(StandardCharsets.UTF_8));
        }
        return directory;
    }
}
