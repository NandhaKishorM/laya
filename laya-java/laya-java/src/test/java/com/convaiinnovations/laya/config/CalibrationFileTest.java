package com.convaiinnovations.laya.config;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.DynamicTest.dynamicTest;

import com.convaiinnovations.laya.Agent;
import com.convaiinnovations.laya.Answer;
import com.convaiinnovations.laya.ConfidenceGate;
import com.convaiinnovations.laya.Fixtures;
import com.convaiinnovations.laya.Prediction;
import com.convaiinnovations.laya.Question;
import com.convaiinnovations.laya.TinyCheckpoint;
import com.convaiinnovations.laya.decode.Decoder;
import com.convaiinnovations.laya.decode.Rounding;
import com.convaiinnovations.laya.infer.InferenceSession;
import com.convaiinnovations.laya.json.Json;
import com.convaiinnovations.laya.sequence.Collator;
import com.convaiinnovations.laya.tokenizer.Tokenizer;
import java.io.IOException;
import java.io.StringReader;
import java.nio.charset.MalformedInputException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.NoSuchFileException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.DynamicTest;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.TestFactory;
import org.junit.jupiter.api.io.TempDir;

/**
 * Model-free parity tests for {@link CalibrationFile} and histogram-binning decode, replaying
 * every case in {@code fixtures/calibration_file.json} (recorded from Python's
 * {@code laya.calibrate.apply_calibration_payload} and {@code apply_binning_map}).
 */
final class CalibrationFileTest {

    private static final String IDENTITY_WARNING_PREFIX =
            "calibration was fitted for model_id_or_path=";

    private static final Map<String, Object> FIXTURE = Fixtures.load("calibration_file.json");

    @SuppressWarnings("unchecked")
    private static List<Map<String, Object>> payloads() {
        return (List<Map<String, Object>>) FIXTURE.get("payloads");
    }

    @SuppressWarnings("unchecked")
    private static List<Map<String, Object>> lookups() {
        return (List<Map<String, Object>>) FIXTURE.get("lookups");
    }

    @SuppressWarnings("unchecked")
    private static Map<String, CalibrationFile.BinningEntry> fixtureMap(String name) {
        Map<String, Object> maps = (Map<String, Object>) FIXTURE.get("maps");
        Map<String, Object> rawMap = (Map<String, Object>) maps.get(name);
        Map<String, CalibrationFile.BinningEntry> out = new LinkedHashMap<>();
        for (Map.Entry<String, Object> entry : rawMap.entrySet()) {
            Map<String, Object> body = (Map<String, Object>) entry.getValue();
            int bins = ((Number) body.get("bins")).intValue();
            List<?> rawValues = (List<?>) body.get("values");
            List<Double> values = new ArrayList<>(rawValues.size());
            for (Object v : rawValues) {
                values.add(toDouble(v));
            }
            out.put(entry.getKey(), new CalibrationFile.BinningEntry(bins, values));
        }
        return out;
    }

    private static double toDouble(Object value) {
        if (value instanceof Number n) {
            return n.doubleValue();
        }
        if (value instanceof String s) {
            return switch (s) {
                case "nan" -> Double.NaN;
                case "inf" -> Double.POSITIVE_INFINITY;
                case "-inf" -> Double.NEGATIVE_INFINITY;
                default -> throw new IllegalArgumentException("unexpected number token: " + s);
            };
        }
        throw new IllegalArgumentException("not a number: " + value);
    }

    // ------------------------------------------------------------------ fixture guards

    @Test
    @DisplayName("fixture covers accepted payloads, refusals, warnings, edges and misses")
    @SuppressWarnings("unchecked")
    void fixtureCoverageGuards() {
        List<Map<String, Object>> payloadCases = payloads();
        assertTrue(payloadCases.size() > 140,
                "expected > 140 payload cases, got " + payloadCases.size());
        assertTrue(payloadCases.stream().anyMatch(c -> !c.containsKey("error_message")),
                "fixture must cover accepted payloads");
        assertTrue(payloadCases.stream().anyMatch(c -> c.containsKey("error_message")),
                "fixture must cover refused payloads");
        assertTrue(payloadCases.stream().anyMatch(c -> {
            List<Map<String, Object>> ws = (List<Map<String, Object>>) c.get("warnings");
            return ws.stream().anyMatch(w -> !((String) w.get("message"))
                    .startsWith(IDENTITY_WARNING_PREFIX));
        }), "fixture must cover non-identity warnings");

        assertEquals(CalibrationFile.VERSION, ((Number) FIXTURE.get("version")).intValue());
        assertEquals(AgentConfig.TEMP_MIN, toDouble(FIXTURE.get("temp_min")), 0.0);
        assertEquals(AgentConfig.TEMP_MAX, toDouble(FIXTURE.get("temp_max")), 0.0);

        List<Map<String, Object>> lookupCases = lookups();
        assertTrue(lookupCases.size() > 60,
                "expected > 60 lookup cases, got " + lookupCases.size());
        assertTrue(lookupCases.stream().anyMatch(c -> "choice:3-5 at 0.0".equals(c.get("label"))));
        assertTrue(lookupCases.stream().anyMatch(c -> "choice:3-5 at 1.0".equals(c.get("label"))));
        assertTrue(lookupCases.stream()
                .anyMatch(c -> ((String) c.get("label")).startsWith("miss at")));
        assertTrue(lookupCases.stream().anyMatch(c -> c.containsKey("error_message")));
    }

    // ------------------------------------------------------------------ payload parity

    @TestFactory
    @DisplayName("every recorded payload matches Python apply_calibration_payload")
    @SuppressWarnings("unchecked")
    List<DynamicTest> payloadCases() {
        List<DynamicTest> tests = new ArrayList<>();
        for (Map<String, Object> expected : payloads()) {
            String label = (String) expected.get("label");
            String json = (String) expected.get("json");
            tests.add(dynamicTest(label, () -> {
                List<String> expectedWarnings = new ArrayList<>();
                for (Map<String, Object> w : (List<Map<String, Object>>) expected.get("warnings")) {
                    String msg = (String) w.get("message");
                    // laya-java has no equivalent of Python's model_id_or_path string, so the
                    // version-2 checkpoint-identity warning is not emitted.
                    if (!msg.startsWith(IDENTITY_WARNING_PREFIX)) {
                        expectedWarnings.add(msg);
                    }
                }

                if (expected.containsKey("error_message")) {
                    IllegalArgumentException refused = assertThrows(
                            IllegalArgumentException.class,
                            () -> CalibrationFile.fromJson(json),
                            label + ": expected refusal");
                    assertEquals(expected.get("error_message"), refused.getMessage(), label);
                    return;
                }

                CalibrationFile.Payload got = CalibrationFile.fromJson(json);
                assertEquals(expectedWarnings, got.warnings(), label + " warnings");

                Map<String, Object> result = (Map<String, Object>) expected.get("result");
                List<?> rawTemp = (List<?>) result.get("temperature");
                double[] expectedTemp = new double[rawTemp.size()];
                for (int i = 0; i < rawTemp.size(); i++) {
                    expectedTemp[i] = toDouble(rawTemp.get(i));
                }
                assertArrayEquals(expectedTemp, got.temperature(), 0.0, label + " temperature");

                Map<String, Object> rawByOptions =
                        (Map<String, Object>) result.get("temperature_by_options");
                assertEquals(new ArrayList<>(rawByOptions.keySet()),
                        new ArrayList<>(got.temperatureByOptions().keySet()),
                        label + " temperature_by_options keys");
                for (Map.Entry<String, Object> kv : rawByOptions.entrySet()) {
                    assertEquals(0,
                            Double.compare(toDouble(kv.getValue()),
                                    got.temperatureByOptions().get(kv.getKey())),
                            label + " temperature_by_options[" + kv.getKey() + "]");
                }

                Object rawBinning = result.get("binning_map");
                if (rawBinning == null) {
                    assertNull(got.binningMap(), label + " binning_map");
                    return;
                }
                Map<String, Object> expectedBinning = (Map<String, Object>) rawBinning;
                assertNotNull(got.binningMap(), label + " binning_map");
                assertEquals(new ArrayList<>(expectedBinning.keySet()),
                        new ArrayList<>(got.binningMap().keySet()),
                        label + " binning_map keys");
                for (Map.Entry<String, Object> kv : expectedBinning.entrySet()) {
                    Map<String, Object> entry = (Map<String, Object>) kv.getValue();
                    CalibrationFile.BinningEntry gotEntry = got.binningMap().get(kv.getKey());
                    assertEquals(((Number) entry.get("bins")).intValue(), gotEntry.bins(),
                            label + " binning_map[" + kv.getKey() + "].bins");
                    List<?> rawVals = (List<?>) entry.get("values");
                    assertEquals(rawVals.size(), gotEntry.values().size());
                    for (int i = 0; i < rawVals.size(); i++) {
                        assertEquals(0,
                                Double.compare(toDouble(rawVals.get(i)), gotEntry.values().get(i)),
                                label + " binning_map[" + kv.getKey() + "].values[" + i + "]");
                    }
                }
            }));
        }
        return tests;
    }

    // ------------------------------------------------------------------ lookup parity

    @TestFactory
    @DisplayName("every recorded lookup matches Python apply_binning_map bit-for-bit")
    List<DynamicTest> lookupCases() {
        List<DynamicTest> tests = new ArrayList<>();
        for (Map<String, Object> expected : lookups()) {
            String label = (String) expected.get("label");
            Map<String, CalibrationFile.BinningEntry> map =
                    fixtureMap((String) expected.get("map"));
            String bucket = (String) expected.get("bucket");
            double confidence = toDouble(expected.get("confidence"));

            tests.add(dynamicTest(label, () -> {
                if (expected.containsKey("error_message")) {
                    IllegalArgumentException refused = assertThrows(
                            IllegalArgumentException.class,
                            () -> CalibrationFile.applyBinning(confidence, bucket, map),
                            label + ": expected refusal");
                    assertEquals(expected.get("error_message"), refused.getMessage(), label);
                    return;
                }
                double want = toDouble(expected.get("result"));
                double got = CalibrationFile.applyBinning(confidence, bucket, map);
                assertEquals(0, Double.compare(want, got),
                        () -> label + ": expected " + want + " but got " + got);
            }));
        }
        return tests;
    }

    @Test
    @DisplayName("null binning map passes confidence through unchanged")
    void nullMapIsNoBinning() {
        assertEquals(0.37, CalibrationFile.applyBinning(0.37, "choice:3-5", null), 0.0);
    }

    // ------------------------------------------------------------------ file / reader / BOM

    @Test
    @DisplayName("UTF-8 with BOM is accepted by load, fromReader and fromJson")
    void utf8WithBomAccepted(@TempDir Path tempDir) throws IOException {
        String body = "{\"temperature\": [1.5, 2.0, 1.25],"
                + " \"binning_map\": {\"noul:2\": {\"bins\": 2, \"values\": [0.25, 0.75]}}}";
        byte[] bom = {(byte) 0xEF, (byte) 0xBB, (byte) 0xBF};
        byte[] content = body.getBytes(StandardCharsets.UTF_8);
        byte[] withBom = new byte[bom.length + content.length];
        System.arraycopy(bom, 0, withBom, 0, bom.length);
        System.arraycopy(content, 0, withBom, bom.length, content.length);

        Path path = tempDir.resolve("calibration.json");
        Files.write(path, withBom);

        CalibrationFile.Payload fromFile = CalibrationFile.load(path);
        assertArrayEquals(new double[] {1.5, 2.0, 1.25}, fromFile.temperature(), 0.0);
        assertEquals(List.of(0.25, 0.75), fromFile.binningMap().get("noul:2").values());

        CalibrationFile.Payload fromReader =
                CalibrationFile.fromReader(new StringReader("\uFEFF" + body));
        assertArrayEquals(new double[] {1.5, 2.0, 1.25}, fromReader.temperature(), 0.0);

        CalibrationFile.Payload fromString = CalibrationFile.fromJson("\uFEFF" + body);
        assertArrayEquals(new double[] {1.5, 2.0, 1.25}, fromString.temperature(), 0.0);
    }

    @Test
    @DisplayName("missing file, invalid UTF-8 and broken JSON fail loudly")
    void malformedFilesRefused(@TempDir Path tempDir) throws IOException {
        assertThrows(NoSuchFileException.class,
                () -> CalibrationFile.load(tempDir.resolve("absent.json")));

        Path badUtf8 = tempDir.resolve("bad-utf8.json");
        Files.write(badUtf8, new byte[] {0x7B, (byte) 0xFF, 0x7D});
        assertThrows(MalformedInputException.class, () -> CalibrationFile.load(badUtf8));

        Path badJson = tempDir.resolve("bad.json");
        Files.writeString(badJson, "{\"temperature\": [1, 2, 3],}", StandardCharsets.UTF_8);
        assertThrows(Json.JsonException.class, () -> CalibrationFile.load(badJson));
    }

    @Test
    @DisplayName("a payload without binning_map clears a previously installed binning map")
    void missingBinningMapClearsPrevious() {
        AgentConfig base = AgentConfig.fromJson("{\"temperature\": [1.0, 1.0, 1.0]}");
        CalibrationFile.Payload withBinning = CalibrationFile.fromJson(
                "{\"temperature\": [1.5, 2.0, 1.25],"
                + " \"temperature_by_options\": {\"choice:3-5\": 2.5},"
                + " \"binning_map\": {\"noul:2\": {\"bins\": 2, \"values\": [0.2, 0.8]}}}");
        AgentConfig calibrated = base.withCalibration(withBinning);
        assertNotNull(calibrated.binningMap());
        assertEquals(2.5, calibrated.temperatureFor(Question.Type.CHOICE, 4, null), 0.0);

        CalibrationFile.Payload withoutBinning = CalibrationFile.fromJson(
                "{\"temperature\": [1.0, 1.0, 1.0]}");
        AgentConfig cleared = calibrated.withCalibration(withoutBinning);
        assertNull(cleared.binningMap());
        assertTrue(cleared.temperatureByOptions().isEmpty());
        assertEquals(1.0, cleared.temperatureFor(Question.Type.CHOICE, 4, null), 0.0);
    }

    // ------------------------------------------------------------------ decode & Agent

    private static float[] noulLogits(double pTrue) {
        return new float[] {0.0f, (float) Math.log(pTrue / (1.0 - pTrue))};
    }

    @Test
    @DisplayName("Decoder bins answerConfidence on the unrounded value and skips under language override")
    void decoderAppliesBinningAndSkipsOnLanguageOverride(@TempDir Path tempDir)
            throws IOException {
        AgentConfig base = TinyCheckpoint.config(tempDir, "{\"temperature\": [1.0, 1.0, 1.0]}",
                Map.of("de", Map.of("temperature", List.of(2.0, 2.0, 2.0))));
        CalibrationFile.Payload cal = CalibrationFile.fromJson(
                "{\"temperature\": [1.0, 1.0, 1.0],"
                + " \"binning_map\": {"
                + "   \"noul:2\": {\"bins\": 4, \"values\": [0.1, 0.4, 0.6, 0.9]},"
                + "   \"choice:3-5\": {\"bins\": 2, \"values\": [0.25, 0.75]}"
                + " }}");
        AgentConfig binnedConfig = base.withCalibration(cal);
        float[] act = {0.5f, 0.5f};

        // Noul: pTrue = 0.8 -> bin 3 of 4 -> 0.9; probability, confidence, action unchanged.
        Question noul = Question.noul("Is it?");
        Answer.Noul plainNoul = (Answer.Noul) Decoder.decode(
                noul, noulLogits(0.8), 2, act, null, null, base);
        Answer.Noul binnedNoul = (Answer.Noul) Decoder.decode(
                noul, noulLogits(0.8), 2, act, null, null, binnedConfig);
        assertEquals(0.8, plainNoul.answerConfidence(), 1e-4);
        assertEquals(0.9, binnedNoul.answerConfidence(), 0.0);
        assertEquals(plainNoul.noul(), binnedNoul.noul(), 0.0);
        assertEquals(plainNoul.confidence(), binnedNoul.confidence(), 0.0);
        assertEquals(plainNoul.actProbability(), binnedNoul.actProbability(), 0.0);

        // Unrounded before binning: 0.74996 lands in bin 2 (0.6), whereas round4(0.74996) = 0.75
        // would land in bin 3 (0.9).
        Answer.Noul edge = (Answer.Noul) Decoder.decode(
                noul, noulLogits(0.74996), 2, act, null, null, binnedConfig);
        assertEquals(0.6, edge.answerConfidence(), 0.0);
        assertEquals(0.75, Rounding.round4(0.74996), 0.0);

        // Binned value itself is rounded to 4 decimals: 1/3 -> 0.3333.
        AgentConfig thirdsConfig = base.withCalibration(CalibrationFile.fromJson(
                "{\"temperature\": [1.0, 1.0, 1.0],"
                + " \"binning_map\": {\"noul:2\": {\"bins\": 1, \"values\": [0.3333333333333333]}}}"));
        Answer.Noul thirds = (Answer.Noul) Decoder.decode(
                noul, noulLogits(0.8), 2, act, null, null, thirdsConfig);
        assertEquals(0.3333, thirds.answerConfidence(), 0.0);

        // Language override ("de" / "de-AT") replaces temperature and skips binning.
        Answer.Noul dePlain = (Answer.Noul) Decoder.decode(
                noul, noulLogits(0.8), 2, act, null, "de-AT", base);
        Answer.Noul deBinned = (Answer.Noul) Decoder.decode(
                noul, noulLogits(0.8), 2, act, null, "de-AT", binnedConfig);
        assertEquals(dePlain.answerConfidence(), deBinned.answerConfidence(), 0.0);
        assertNotEquals(0.9, deBinned.answerConfidence(), 0.0);

        // Choice: binned; Score: bucket score:3-5 missing from map, passes through.
        float[] logits3 = {2.0f, 0.5f, 0.0f};
        Question choice = Question.choice("Which?", TinyCheckpoint.ordered("a", "A", "b", "B", "c", "C"));
        Answer.Choice plainChoice = (Answer.Choice) Decoder.decode(
                choice, logits3, 3, act, null, null, base);
        Answer.Choice binnedChoice = (Answer.Choice) Decoder.decode(
                choice, logits3, 3, act, null, null, binnedConfig);
        assertEquals(0.75, binnedChoice.answerConfidence(), 0.0);
        assertNotEquals(plainChoice.answerConfidence(), binnedChoice.answerConfidence(), 0.0);
        assertEquals(plainChoice.probabilities(), binnedChoice.probabilities());
        assertEquals(plainChoice.confidence(), binnedChoice.confidence(), 0.0);
        assertEquals(plainChoice.choice(), binnedChoice.choice());

        Question score = Question.score("How much?", List.of("low", "mid", "high"));
        Answer.Score plainScore = (Answer.Score) Decoder.decode(
                score, logits3, 3, act, null, null, base);
        Answer.Score binnedScore = (Answer.Score) Decoder.decode(
                score, logits3, 3, act, null, null, binnedConfig);
        assertEquals(plainScore.answerConfidence(), binnedScore.answerConfidence(), 0.0);

        // ConfidenceGate reads the binned answerConfidence.
        AgentConfig lowBin = base.withCalibration(CalibrationFile.fromJson(
                "{\"temperature\": [1.0, 1.0, 1.0],"
                + " \"binning_map\": {\"noul:2\": {\"bins\": 1, \"values\": [0.4]}}}"));
        Answer unbinnedAns = Decoder.decode(noul, noulLogits(0.8), 2, act, null, null, base);
        Answer binnedAns = Decoder.decode(noul, noulLogits(0.8), 2, act, null, null, lowBin);
        assertEquals(ConfidenceGate.Abstention.PASSED,
                ConfidenceGate.apply(Map.of("q", unbinnedAns), 0.5).get().get("q").abstention());
        assertEquals(ConfidenceGate.Abstention.ABSTAINED,
                ConfidenceGate.apply(Map.of("q", binnedAns), 0.5).get().get("q").abstention());
    }

    @Test
    @DisplayName("Agent.loadCalibration updates answerConfidence and skips binning under language override")
    void agentLoadCalibrationEndToEnd(@TempDir Path tempDir) throws IOException {
        TinyCheckpoint.write(tempDir, 256, 128);
        // Add a language override for German to rl_agent_config.json.
        Files.writeString(tempDir.resolve("rl_agent_config.json"),
                "{\"max_len\": 256, \"head_max_len\": 128,"
                + " \"temperature\": [1.0, 1.0, 1.0],"
                + " \"temperature_by_options\": {}}",
                StandardCharsets.UTF_8);

        InferenceSession fixedLogits = new InferenceSession() {
            @Override
            public Output run(Collator.Batch batch) {
                float[][] logits = new float[batch.rows()][Math.max(2, batch.markers())];
                float[][] act = new float[batch.rows()][2];
                float[] pair = noulLogits(0.8);
                for (int r = 0; r < batch.rows(); r++) {
                    logits[r][0] = pair[0];
                    logits[r][1] = pair[1];
                    act[r][0] = 0.0f;
                    act[r][1] = 0.0f;
                }
                return new Output(logits, act);
            }

            @Override
            public void close() {
            }
        };

        Path calWithBinning = tempDir.resolve("cal_binned.json");
        Files.writeString(calWithBinning,
                "{\"version\": 2, \"temperature\": [1.0, 1.0, 1.0],"
                + " \"binning_map\": {\"noul:2\": {\"bins\": 4, \"values\": [0.1, 0.4, 0.6, 0.9]}}}",
                StandardCharsets.UTF_8);

        Path calNoBinning = tempDir.resolve("cal_plain.json");
        Files.writeString(calNoBinning,
                "{\"version\": 2, \"temperature\": [1.0, 1.0, 1.0]}",
                StandardCharsets.UTF_8);

        Map<String, Question> questions = Map.of("urgent", Question.noul("Is it urgent?"));
        try (Agent agent = Agent.using(Tokenizer.fromModelDirectory(tempDir),
                AgentConfig.fromModelDirectory(tempDir,
                        Map.of("de", Map.of("temperature", List.of(2.0, 2.0, 2.0)))),
                fixedLogits)) {
            Prediction before = agent.predict("hello", questions);
            assertEquals(0.8, before.answer("urgent").answerConfidence(), 1e-4);

            CalibrationFile.Payload loaded = agent.loadCalibration(calWithBinning);
            assertTrue(loaded.warnings().isEmpty());

            Prediction after = agent.predict("hello", questions);
            assertEquals(0.9, after.answer("urgent").answerConfidence(), 0.0);

            // Language override skips binning and uses German's temperature (2.0).
            Prediction german = agent.predict("hallo", questions, "de");
            assertNotEquals(0.9, german.answer("urgent").answerConfidence(), 0.0);
            assertTrue(german.answer("urgent").answerConfidence() < 0.8);

            // Reloading a file without binning_map clears it.
            agent.loadCalibration(calNoBinning);
            assertNull(agent.config().binningMap());
            Prediction cleared = agent.predict("hello", questions);
            assertEquals(0.8, cleared.answer("urgent").answerConfidence(), 1e-4);
        }
    }

    // ------------------------------------------------------------------ boxed number types (#1771)

    private static void assertPayloadsEqual(CalibrationFile.Payload expected,
                                            CalibrationFile.Payload actual, String label) {
        assertArrayEquals(expected.temperature(), actual.temperature(), 0.0, label + " temperature");
        assertEquals(expected.temperatureByOptions(), actual.temperatureByOptions(),
                label + " temperatureByOptions");
        assertEquals(expected.binningMap(), actual.binningMap(), label + " binningMap");
        assertEquals(expected.warnings(), actual.warnings(), label + " warnings");
    }

    @Test
    @DisplayName("apply accepts Integer, Short, Byte and Float identically to Long and Double")
    void boxedNumbersMatchLongAndDoublePayloads() {
        CalibrationFile.Payload expectedIntPayload = CalibrationFile.apply(Map.of(
                "version", 2L,
                "temperature", List.of(1L, 2L, 3L),
                "temperature_by_options", Map.of("choice:2", 2L),
                "binning_map", Map.of("choice:2", Map.of("bins", 2L, "values", List.of(0L, 1L)))));

        CalibrationFile.Payload fromInteger = CalibrationFile.apply(Map.of(
                "version", Integer.valueOf(2),
                "temperature", List.of(Integer.valueOf(1), Integer.valueOf(2), Integer.valueOf(3)),
                "temperature_by_options", Map.of("choice:2", Integer.valueOf(2)),
                "binning_map", Map.of("choice:2", Map.of(
                        "bins", Integer.valueOf(2),
                        "values", List.of(Integer.valueOf(0), Integer.valueOf(1))))));
        assertPayloadsEqual(expectedIntPayload, fromInteger, "Integer");

        CalibrationFile.Payload fromShort = CalibrationFile.apply(Map.of(
                "version", Short.valueOf((short) 2),
                "temperature", List.of(
                        Short.valueOf((short) 1), Short.valueOf((short) 2), Short.valueOf((short) 3)),
                "temperature_by_options", Map.of("choice:2", Short.valueOf((short) 2)),
                "binning_map", Map.of("choice:2", Map.of(
                        "bins", Short.valueOf((short) 2),
                        "values", List.of(Short.valueOf((short) 0), Short.valueOf((short) 1))))));
        assertPayloadsEqual(expectedIntPayload, fromShort, "Short");

        CalibrationFile.Payload fromByte = CalibrationFile.apply(Map.of(
                "version", Byte.valueOf((byte) 2),
                "temperature", List.of(
                        Byte.valueOf((byte) 1), Byte.valueOf((byte) 2), Byte.valueOf((byte) 3)),
                "temperature_by_options", Map.of("choice:2", Byte.valueOf((byte) 2)),
                "binning_map", Map.of("choice:2", Map.of(
                        "bins", Byte.valueOf((byte) 2),
                        "values", List.of(Byte.valueOf((byte) 0), Byte.valueOf((byte) 1))))));
        assertPayloadsEqual(expectedIntPayload, fromByte, "Byte");

        // Float widens via (double) f, matching Python's float(np.float32(x)).
        CalibrationFile.Payload expectedFloatPayload = CalibrationFile.apply(Map.of(
                "version", 2.0,
                "temperature", List.of((double) 1.5f, (double) 2.25f, (double) 0.3f),
                "temperature_by_options", Map.of("choice:2", (double) 1.75f),
                "binning_map", Map.of("choice:2", Map.of(
                        "bins", 2L,
                        "values", List.of((double) 0.3f, (double) 0.75f)))));
        CalibrationFile.Payload fromFloat = CalibrationFile.apply(Map.of(
                "version", Float.valueOf(2.0f),
                "temperature", List.of(Float.valueOf(1.5f), Float.valueOf(2.25f), Float.valueOf(0.3f)),
                "temperature_by_options", Map.of("choice:2", Float.valueOf(1.75f)),
                "binning_map", Map.of("choice:2", Map.of(
                        "bins", Integer.valueOf(2),
                        "values", List.of(Float.valueOf(0.3f), Float.valueOf(0.75f))))));
        assertPayloadsEqual(expectedFloatPayload, fromFloat, "Float");
        assertEquals(
                List.of("laya: calibration temperatures are invalid or outside [0.5, 5]; "
                        + "using temperature[2]=0.30000001192092896 -> 0.5. "
                        + "Treat confidence from the affected entries as uncalibrated."),
                fromFloat.warnings());

        // Out-of-range Integer temperatures produce the same clamped values and warning as Long.
        CalibrationFile.Payload expectedOos = CalibrationFile.apply(Map.of(
                "version", 1L,
                "temperature", List.of(0L, 1L, 2L),
                "temperature_by_options", Map.of("choice:2", 10L)));
        CalibrationFile.Payload fromIntOos = CalibrationFile.apply(Map.of(
                "version", 1,
                "temperature", List.of(0, 1, 2),
                "temperature_by_options", Map.of("choice:2", 10)));
        assertPayloadsEqual(expectedOos, fromIntOos, "Integer out-of-range temperature");
        assertEquals(
                List.of("laya: calibration temperatures are invalid or outside [0.5, 5]; "
                        + "using temperature[0]=0 -> 0.5, choice:2=10 -> 5. "
                        + "Treat confidence from the affected entries as uncalibrated."),
                fromIntOos.warnings());
    }

    @Test
    @DisplayName("Boolean remains refused and invalid Integer/Short/Float match Python messages")
    void boxedBooleansAndInvalidNumbersMatchPython() {
        // Boolean refused in version, bins, binning values; clamped+warned in temperature.
        IllegalArgumentException boolVersion = assertThrows(IllegalArgumentException.class,
                () -> CalibrationFile.apply(Map.of(
                        "version", Boolean.TRUE,
                        "temperature", List.of(1.0, 1.0, 1.0))));
        assertEquals("calibration JSON version must be an integer, got True",
                boolVersion.getMessage());

        IllegalArgumentException boolBins = assertThrows(IllegalArgumentException.class,
                () -> CalibrationFile.apply(Map.of(
                        "version", 2,
                        "temperature", List.of(1.0, 1.0, 1.0),
                        "binning_map", Map.of("choice:2", Map.of(
                                "bins", Boolean.TRUE,
                                "values", List.of(0.5))))));
        assertEquals(
                "calibration JSON binning_map['choice:2'] must have an integer \"bins\" >= 1, got True",
                boolBins.getMessage());

        IllegalArgumentException boolValues = assertThrows(IllegalArgumentException.class,
                () -> CalibrationFile.apply(Map.of(
                        "version", 2,
                        "temperature", List.of(1.0, 1.0, 1.0),
                        "binning_map", Map.of("choice:2", Map.of(
                                "bins", 1,
                                "values", List.of(Boolean.TRUE))))));
        assertEquals(
                "calibration JSON binning_map['choice:2'] values must be numbers, got [True]",
                boolValues.getMessage());

        CalibrationFile.Payload boolTemp = CalibrationFile.apply(Map.of(
                "version", 1,
                "temperature", List.of(Boolean.TRUE, 1.0, 1.0)));
        assertArrayEquals(new double[] {1.0, 1.0, 1.0}, boolTemp.temperature(), 0.0);
        assertEquals(
                List.of("laya: calibration temperatures are invalid or outside [0.5, 5]; "
                        + "using temperature[0]=True -> 1. "
                        + "Treat confidence from the affected entries as uncalibrated."),
                boolTemp.warnings());

        // Invalid Integer / Short / Float match Python's apply_calibration_payload messages.
        IllegalArgumentException zeroBins = assertThrows(IllegalArgumentException.class,
                () -> CalibrationFile.apply(Map.of(
                        "version", 2,
                        "temperature", List.of(1.0, 1.0, 1.0),
                        "binning_map", Map.of("choice:2", Map.of(
                                "bins", Integer.valueOf(0),
                                "values", List.of())))));
        assertEquals(
                "calibration JSON binning_map['choice:2'] must have an integer \"bins\" >= 1, got 0",
                zeroBins.getMessage());

        IllegalArgumentException negShortBins = assertThrows(IllegalArgumentException.class,
                () -> CalibrationFile.apply(Map.of(
                        "version", 2,
                        "temperature", List.of(1.0, 1.0, 1.0),
                        "binning_map", Map.of("choice:2", Map.of(
                                "bins", Short.valueOf((short) -1),
                                "values", List.of())))));
        assertEquals(
                "calibration JSON binning_map['choice:2'] must have an integer \"bins\" >= 1, got -1",
                negShortBins.getMessage());

        IllegalArgumentException floatBins = assertThrows(IllegalArgumentException.class,
                () -> CalibrationFile.apply(Map.of(
                        "version", 2,
                        "temperature", List.of(1.0, 1.0, 1.0),
                        "binning_map", Map.of("choice:2", Map.of(
                                "bins", Float.valueOf(2.0f),
                                "values", List.of(0.5, 0.8))))));
        assertEquals(
                "calibration JSON binning_map['choice:2'] must have an integer \"bins\" >= 1, got 2.0",
                floatBins.getMessage());

        IllegalArgumentException nonIntFloatVersion = assertThrows(IllegalArgumentException.class,
                () -> CalibrationFile.apply(Map.of(
                        "version", Float.valueOf(1.5f),
                        "temperature", List.of(1.0, 1.0, 1.0))));
        assertEquals("calibration JSON version must be an integer, got 1.5",
                nonIntFloatVersion.getMessage());

        IllegalArgumentException outOfRangeIntValue = assertThrows(IllegalArgumentException.class,
                () -> CalibrationFile.apply(Map.of(
                        "version", 2,
                        "temperature", List.of(1.0, 1.0, 1.0),
                        "binning_map", Map.of("choice:2", Map.of(
                                "bins", 1,
                                "values", List.of(Integer.valueOf(2)))))));
        assertEquals(
                "calibration JSON binning_map['choice:2'] values must be in [0, 1], got [2]",
                outOfRangeIntValue.getMessage());

        // typeName reports "int" / "float" for boxed Integer/Short/Byte/Float.
        assertEquals("calibration JSON must be an object, got int",
                assertThrows(IllegalArgumentException.class,
                        () -> CalibrationFile.apply(Integer.valueOf(1))).getMessage());
        assertEquals("calibration JSON must be an object, got float",
                assertThrows(IllegalArgumentException.class,
                        () -> CalibrationFile.apply(Float.valueOf(1.5f))).getMessage());
        assertEquals(
                "calibration JSON temperature_by_options must be an object of bucket -> float, got int",
                assertThrows(IllegalArgumentException.class,
                        () -> CalibrationFile.apply(Map.of(
                                "version", 2,
                                "temperature", List.of(1.0, 1.0, 1.0),
                                "temperature_by_options", Integer.valueOf(1)))).getMessage());
        assertEquals(
                "calibration JSON binning_map must be an object of bucket -> {bins, values}, got float",
                assertThrows(IllegalArgumentException.class,
                        () -> CalibrationFile.apply(Map.of(
                                "version", 2,
                                "temperature", List.of(1.0, 1.0, 1.0),
                                "binning_map", Float.valueOf(1.5f)))).getMessage());
    }
}
