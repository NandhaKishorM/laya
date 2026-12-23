package com.convaiinnovations.laya;

import com.convaiinnovations.laya.json.Json;
import com.convaiinnovations.laya.json.PythonJson;
import com.convaiinnovations.laya.lang.UnicodeTables;
import java.io.FileNotFoundException;
import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.InvalidPathException;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collection;
import java.util.Collections;
import java.util.HexFormat;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.function.Function;
import java.util.function.UnaryOperator;

/**
 * SHA-256 checks of a checkpoint's files, ported from {@code verify_digests} in
 * {@code laya/revisions.py}. The refusal texts are Python's; its {@code ValueError} is an
 * {@link IllegalArgumentException} here and its {@code FileNotFoundError} a
 * {@link FileNotFoundException}.
 */
final class Digests {

    static final String ENV = "LAYA_SHA256_DIGESTS";

    private Digests() {
    }

    /**
     * Verifies {@code expected}, a map of path (relative to {@code modelDirectory}) to hex digest.
     * Null reads {@value #ENV} through {@code environment}; an empty map verifies nothing.
     *
     * <p>The keys {@code onnx} and {@code onnx_path} name the graph, which here lives in
     * {@code graphDirectory}: the fused {@code laya.onnx}. A split export has no single graph
     * file, so the key is refused there, as the .NET and Rust SDKs do.
     */
    static void verify(Path modelDirectory, Map<String, ?> expected, Path graphDirectory,
                       Function<String, String> environment) throws IOException {
        if (expected == null) {
            String value = environment.apply(ENV);
            String raw = value == null ? "" : UnicodeTables.strip(value);
            if (raw.isEmpty()) {
                return;
            }
            expected = parse(raw);
        }
        for (Map.Entry<String, ?> entry : expected.entrySet()) {
            String rel = entry.getKey();
            Object want = entry.getValue();
            Path path;
            if (rel.equals("onnx") || rel.equals("onnx_path")) {
                path = graph(graphDirectory);
            } else {
                path = relative(modelDirectory, rel);
            }
            if (path == null || !Files.isRegularFile(path)) {
                throw new FileNotFoundException("laya: cannot verify " + PythonJson.repr(rel)
                        + ": no such file under " + modelDirectory);
            }
            String got = sha256(path);
            String text = text(want);
            if (!got.equals(UnicodeTables.strip(text).toLowerCase(Locale.ROOT))) {
                throw new IllegalArgumentException("laya: SHA-256 mismatch for " + rel
                        + ": expected " + text + ", got " + got + ". The artifact does not match "
                        + "the reviewed digest; refusing to load it.");
            }
        }
    }

    /**
     * Python's {@code Router._digests_from_env}: the per-checkpoint maps a nested
     * {@value #ENV} ({@code {model: {path: digest}}}) names, plus an empty map for every other
     * name in {@code models}, which keeps {@link #verify} from reading the nested object as a map
     * of files. Empty for the flat form, which {@code verify} applies itself, and for a value
     * that is unset or no JSON object, which {@code verify} reports.
     *
     * @throws IllegalArgumentException for a value mixing the two forms, or an unknown name
     */
    static Map<String, Map<String, String>> perModel(Function<String, String> environment,
            Collection<String> models, UnaryOperator<String> resolve) {
        Map<String, Map<String, String>> out = new LinkedHashMap<>();
        String value = environment.apply(ENV);
        String raw = value == null ? "" : UnicodeTables.strip(value);
        if (raw.isEmpty()) {
            return out;
        }
        Object data;
        try {
            data = Json.parsePython(raw);
        } catch (Json.JsonException unreadable) {
            return out;
        }
        if (!(data instanceof Map<?, ?> object) || object.isEmpty()
                || object.values().stream().allMatch(v -> v instanceof String)) {
            return out;
        }
        if (!object.values().stream().allMatch(v -> v instanceof Map)) {
            List<String> keys = new ArrayList<>();
            object.keySet().forEach(k -> keys.add((String) k));
            // Python sorts strings by code point, not by UTF-16 unit.
            keys.sort((a, b) -> Arrays.compare(a.codePoints().toArray(),
                    b.codePoints().toArray()));
            throw new IllegalArgumentException(ENV + " must be either {artifact: digest} for every"
                    + " checkpoint or {model: {artifact: digest}} per checkpoint; "
                    + PythonJson.repr((Object) keys)
                    + " mixes the two or holds a value that is neither");
        }
        object.forEach((model, files) -> {
            Map<String, String> entry = new LinkedHashMap<>();
            ((Map<?, ?>) files).forEach((path, want) -> entry.put((String) path, text(want)));
            out.put(resolve.apply((String) model), Collections.unmodifiableMap(entry));
        });
        for (String model : models) {
            out.putIfAbsent(resolve.apply(model), Map.of());
        }
        return out;
    }

    /** Python's {@code str(want)}: a string as itself, any other JSON value as its repr. */
    private static String text(Object want) {
        return want instanceof String s ? s : PythonJson.repr(want);
    }

    @SuppressWarnings("unchecked")
    private static Map<String, Object> parse(String raw) {
        Object data;
        try {
            data = Json.parsePython(raw);
        } catch (Json.JsonException unreadable) {
            throw new IllegalArgumentException(
                    ENV + " must be a JSON object of artifact->sha256", unreadable);
        }
        if (!(data instanceof Map)) {
            throw new IllegalArgumentException(
                    "expected_sha256 must be a mapping of artifact paths to digests");
        }
        return (Map<String, Object>) data;
    }

    private static Path graph(Path graphDirectory) {
        Path fused = graphDirectory.resolve("laya.onnx");
        if (!Files.isRegularFile(fused)
                && Files.isRegularFile(graphDirectory.resolve("encoder.onnx"))
                && Files.isRegularFile(graphDirectory.resolve("head.onnx"))) {
            throw new IllegalArgumentException("laya: the 'onnx' / 'onnx_path' digest key names "
                    + "the fused laya.onnx, but this checkpoint is the split layout (encoder.onnx "
                    + "+ head.onnx); list encoder.onnx and head.onnx by path relative to the "
                    + "model directory instead");
        }
        return fused;
    }

    /** The file {@code rel} names, or null when this file system cannot spell it. */
    private static Path relative(Path modelDirectory, String rel) {
        String raw = rel.replace('\\', '/');
        // posixpath.isabs and ntpath.isabs, on every platform: a leading slash, or any one
        // character followed by ":/".
        if (raw.startsWith("/")
                || (!raw.isEmpty() && raw.startsWith(":/", raw.offsetByCodePoints(0, 1)))) {
            throw new IllegalArgumentException(
                    "laya: unsafe absolute path in expected digests: " + PythonJson.repr(rel));
        }
        if (raw.isEmpty() || raw.equals("..") || raw.startsWith("../") || raw.contains("/../")) {
            throw new IllegalArgumentException(
                    "laya: unsafe path in expected digests: " + PythonJson.repr(rel));
        }
        for (String part : raw.split("/")) {
            // ntpath.splitdrive(part) finds a drive when the second character is a colon.
            if (!part.isEmpty() && part.startsWith(":", part.offsetByCodePoints(0, 1))) {
                throw new IllegalArgumentException(
                        "laya: unsafe drive-anchored path in expected digests: "
                        + PythonJson.repr(rel));
            }
        }
        // Path.resolve drops a trailing slash; Python keeps it, and finds no file there.
        if (raw.endsWith("/")) {
            return null;
        }
        try {
            return modelDirectory.resolve(raw);
        } catch (InvalidPathException unspellable) {
            return null;
        }
    }

    private static String sha256(Path path) throws IOException {
        MessageDigest digest;
        try {
            digest = MessageDigest.getInstance("SHA-256");
        } catch (NoSuchAlgorithmException impossible) {
            throw new IllegalStateException("every JDK provides SHA-256", impossible);
        }
        byte[] chunk = new byte[1 << 20];
        try (InputStream in = Files.newInputStream(path)) {
            for (int read = in.read(chunk); read != -1; read = in.read(chunk)) {
                digest.update(chunk, 0, read);
            }
        }
        return HexFormat.of().formatHex(digest.digest());
    }
}
