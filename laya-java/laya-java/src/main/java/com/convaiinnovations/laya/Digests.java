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
import java.util.HexFormat;
import java.util.Locale;
import java.util.Map;
import java.util.function.Function;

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
            // Python's str(want): a string as itself, any other JSON value as its repr.
            String text = want instanceof String s ? s : PythonJson.repr(want);
            if (!got.equals(UnicodeTables.strip(text).toLowerCase(Locale.ROOT))) {
                throw new IllegalArgumentException("laya: SHA-256 mismatch for " + rel
                        + ": expected " + text + ", got " + got + ". The artifact does not match "
                        + "the reviewed digest; refusing to load it.");
            }
        }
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
