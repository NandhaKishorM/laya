package com.convaiinnovations.laya.config;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.logging.Handler;
import java.util.logging.LogRecord;
import java.util.logging.Logger;
import org.junit.jupiter.api.io.TempDir;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.convaiinnovations.laya.Fixtures;
import com.convaiinnovations.laya.Question;
import com.convaiinnovations.laya.TinyCheckpoint;
import com.convaiinnovations.laya.json.PythonJson;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.math.BigDecimal;
import java.math.BigInteger;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.DynamicTest;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.TestFactory;

/** Budgets, temperature clamping, bucket selection and the language override. */
final class AgentConfigTest {

    @TempDir
    Path checkpoint;

    @Test
    @DisplayName("budgets come from the checkpoint, never from a library default")
    void budgetsAreRead() {
        AgentConfig config = AgentConfig.fromJson(
                "{\"max_len\": 1024, \"head_max_len\": 256, \"temperature\": [1, 1, 1]}");
        assertEquals(1024, config.maxLen());
        assertEquals(256, config.headMaxLen());
    }

    @Test
    @DisplayName("a sharpening temperature is clamped: the shipped choice:11+ is 0.1006")
    void sharpeningIsClamped() {
        // Applied raw, 0.1006 multiplies logits ~10x and publishes a 0.24 top probability as 0.99.
        AgentConfig config = AgentConfig.fromJson(
                "{\"temperature\": [1.0, 1.0, 1.0],"
                + " \"temperature_by_options\": {\"choice:11+\": 0.100583}}");
        assertEquals(AgentConfig.TEMP_MIN,
                config.temperatureFor(Question.Type.CHOICE, 20, null), 0.0);
    }

    @Test
    @DisplayName("clampTemperature falls back exactly where the reference falls back")
    void nonNumbersFallBack() {
        // A bool used to float to 1.0/0.0 and read as a fitted or sharpening temperature.
        assertEquals(1.0, AgentConfig.clampTemperature(Boolean.TRUE), 0.0);
        assertEquals(1.0, AgentConfig.clampTemperature(Boolean.FALSE), 0.0);
        assertEquals(1.0, AgentConfig.clampTemperature(null), 0.0);
        assertEquals(1.0, AgentConfig.clampTemperature(Double.NaN), 0.0);
        assertEquals(1.0, AgentConfig.clampTemperature(Double.POSITIVE_INFINITY), 0.0);
        assertEquals(AgentConfig.TEMP_MAX, AgentConfig.clampTemperature(99.0), 0.0);

        // A NUMERIC STRING IS PARSED. The reference does `float(t)` in a try/except, so "2.0"
        // is 2.0 -- this assertion previously demanded 1.0, which is what the port did and the
        // reference does not. Discarding it defaulted the temperature silently and overstated
        // the published answer_confidence while the class's stated purpose is that these are
        // never defaulted.
        assertEquals(2.0, AgentConfig.clampTemperature("2.0"), 0.0);
        assertEquals(2.5, AgentConfig.clampTemperature("2.5"), 0.0);
        assertEquals(2.5, AgentConfig.clampTemperature(" 2.5 "), 0.0);
        // and a string that is not a number still falls back, as the except branch does
        assertEquals(1.0, AgentConfig.clampTemperature("abc"), 0.0);
        assertEquals(1.0, AgentConfig.clampTemperature(""), 0.0);
        // the clamp still applies to a parsed string
        assertEquals(AgentConfig.TEMP_MIN, AgentConfig.clampTemperature("0.1"), 0.0);
        assertEquals(AgentConfig.TEMP_MAX, AgentConfig.clampTemperature("99.0"), 0.0);
    }

    @Test
    @DisplayName("a malformed temperature refuses the checkpoint instead of defaulting it")
    void malformedTemperatureIsRefused() {
        // The reference raises "Incompatible model" for a non-list temperature. Defaulting it to
        // 1.0 let a corrupt or hand-edited checkpoint load and then answer with an uncalibrated
        // temperature while reporting confidence as though it were fitted.
        for (String document : new String[] {
            "{\"temperature\": 2.0}",
            "{\"temperature\": \"2.0\"}",
            "{\"temperature\": {\"0\": 2.0, \"1\": 2.0, \"2\": 2.0}}",
        }) {
            org.junit.jupiter.api.Assertions.assertThrows(
                    com.convaiinnovations.laya.json.Json.JsonException.class,
                    () -> AgentConfig.fromReader(new java.io.StringReader(document)),
                    "a non-list temperature must refuse the checkpoint: " + document);
        }
        org.junit.jupiter.api.Assertions.assertThrows(
                com.convaiinnovations.laya.json.Json.JsonException.class,
                () -> AgentConfig.fromReader(new java.io.StringReader(
                        "{\"temperature\": [2.0, 2.0, 2.0], \"temperature_by_options\": [1, 2]}")),
                "a non-mapping temperature_by_options must refuse the checkpoint too");
    }

    @Test
    @DisplayName("bucket boundaries are at 2, 5 and 10 options")
    void bucketBoundaries() {
        assertEquals("choice:2", AgentConfig.temperatureBucket(Question.Type.CHOICE, 1));
        assertEquals("choice:2", AgentConfig.temperatureBucket(Question.Type.CHOICE, 2));
        assertEquals("choice:3-5", AgentConfig.temperatureBucket(Question.Type.CHOICE, 3));
        assertEquals("choice:3-5", AgentConfig.temperatureBucket(Question.Type.CHOICE, 5));
        assertEquals("choice:6-10", AgentConfig.temperatureBucket(Question.Type.CHOICE, 6));
        assertEquals("choice:6-10", AgentConfig.temperatureBucket(Question.Type.CHOICE, 10));
        assertEquals("choice:11+", AgentConfig.temperatureBucket(Question.Type.CHOICE, 11));
        assertEquals("score:3-5", AgentConfig.temperatureBucket(Question.Type.SCORE, 4));
        assertEquals("noul:2", AgentConfig.temperatureBucket(Question.Type.NOUL, 2));
    }

    @Test
    @DisplayName("a bucket beats the per-type default, and a language beats both")
    void overridePrecedence() throws IOException {
        AgentConfig config = TinyCheckpoint.config(checkpoint,
                "{\"temperature\": [1.5, 2.0, 2.5],"
                + " \"temperature_by_options\": {\"choice:2\": 1.75}}",
                Map.of("zh", Map.of("temperature", List.of(3.0, 3.0, 3.0),
                        "temperature_by_options", Map.of("choice:2", 4.0))));
        assertEquals(1.75, config.temperatureFor(Question.Type.CHOICE, 2, null), 0.0);
        assertEquals(1.5, config.temperatureFor(Question.Type.CHOICE, 7, null), 0.0);
        assertEquals(4.0, config.temperatureFor(Question.Type.CHOICE, 2, "zh"), 0.0);
        assertEquals(3.0, config.temperatureFor(Question.Type.CHOICE, 7, "zh"), 0.0);
    }

    @Test
    @DisplayName("a language tag matches on its prefix, case-insensitively")
    void languagePrefixMatching() throws IOException {
        AgentConfig config = TinyCheckpoint.config(checkpoint,
                "{\"temperature\": [1.0, 1.0, 1.0]}",
                Map.of("zh-Hans", Map.of("temperature", List.of(3.0, 3.0, 3.0))));
        assertTrue(config.hasLanguageOverride("zh"));
        assertTrue(config.hasLanguageOverride("ZH-Hant"));
        assertTrue(config.hasLanguageOverride("zh-Hans"));
        assertFalse(config.hasLanguageOverride("zho"));
        assertFalse(config.hasLanguageOverride(""));
        assertFalse(config.hasLanguageOverride(null));
        assertEquals(3.0, config.temperatureFor(Question.Type.CHOICE, 2, "ZH"), 0.0);
    }

    @Test
    @DisplayName("a null language entry inherits the checkpoint's own temperatures")
    void nullEntryInherits() throws IOException {
        AgentConfig config = TinyCheckpoint.config(checkpoint,
                "{\"temperature\": [2.5, 1.0, 1.0]}", Collections.singletonMap("de", null));
        assertTrue(config.hasLanguageOverride("de"));
        assertEquals(2.5, config.temperatureFor(Question.Type.CHOICE, 2, "de"), 0.0);
    }

    @Test
    @DisplayName("a malformed language override is refused at load, not at the first request")
    void malformedOverrideRefused() {
        for (Object table : new Object[] {
                Map.of("temperature", 2), "nope", Map.of("temperature_by_options", 5)}) {
            assertThrows(IllegalArgumentException.class, () -> TinyCheckpoint.config(checkpoint,
                    "{\"temperature\": [1,1,1]}", Map.of("de", table)));
        }
    }

    @Test
    @DisplayName("a lang_temperatures key in the config is ignored, malformed or not")
    void configKeyIsIgnored() throws IOException {
        for (String table : new String[] {
                "{\"de\": {\"temperature\": [3.0, 3.0, 3.0]}}",
                "{\"de\": {\"temperature\": 2}}",
                "{\"de\": \"nope\"}"}) {
            String json = "{\"temperature\": [1.5, 1.5, 1.5], \"lang_temperatures\": " + table + "}";
            for (AgentConfig config : new AgentConfig[] {
                    AgentConfig.fromJson(json),
                    AgentConfig.fromReader(new java.io.StringReader(json)),
                    TinyCheckpoint.config(checkpoint, json, null)}) {
                assertTrue(config.langTemperatures().isEmpty(), table);
                assertEquals(1.5, config.temperatureFor(Question.Type.CHOICE, 7, "de"), 0.0);
            }
        }
    }

    @Test
    @DisplayName("the temperature array must have one entry per question type")
    void temperatureArityChecked() {
        assertThrows(RuntimeException.class,
                () -> AgentConfig.fromJson("{\"temperature\": [1.0, 2.0]}"));
    }

    @Test
    @DisplayName("the temperature array is copied, so a caller cannot mutate the config")
    void temperatureIsCopied() {
        AgentConfig config = AgentConfig.fromJson("{\"temperature\": [1.5, 1.5, 1.5]}");
        config.temperature()[0] = 99.0;
        assertEquals(1.5, config.temperatureFor(Question.Type.CHOICE, 7, null), 0.0);
    }

    @TestFactory
    @DisplayName("lang_temperatures resolution matches Python for falsy and non-mapping tbo")
    @SuppressWarnings("unchecked")
    List<DynamicTest> langTemperaturesMatchesPython() {
        Map<String, Object> fixture = Fixtures.load("lang_temperatures.json");
        List<Object> cases = (List<Object>) fixture.get("cases");
        assertTrue(cases != null && cases.size() >= 10,
                "expected lang_temperatures fixture cases, got " + (cases == null ? 0 : cases.size()));
        List<DynamicTest> tests = new ArrayList<>();
        for (Object item : cases) {
            Map<String, Object> c = (Map<String, Object>) item;
            String id = (String) c.get("id");
            tests.add(DynamicTest.dynamicTest(id, () -> checkLangTemperaturesCase(c)));
        }
        return tests;
    }

    @SuppressWarnings("unchecked")
    private void checkLangTemperaturesCase(Map<String, Object> c) {
        List<Object> baseList = (List<Object>) c.get("base_temperature");
        double[] base = new double[baseList.size()];
        for (int i = 0; i < base.length; i++) {
            base[i] = ((Number) baseList.get(i)).doubleValue();
        }
        Object raw = c.get("raw");
        boolean accepted = Boolean.TRUE.equals(c.get("accepted"));

        String json = PythonJson.dumps(Map.of("temperature", baseList));

        if (!accepted) {
            assertEquals(c.get("error"), assertThrows(IllegalArgumentException.class,
                    () -> AgentConfig.resolveLangTemperatures(raw, base)).getMessage());
            // Only a mapping can be passed at open; the type rules out any other shape.
            if (raw instanceof Map) {
                assertEquals(c.get("error"), assertThrows(IllegalArgumentException.class,
                        () -> TinyCheckpoint.config(checkpoint, json,
                                (Map<String, Object>) raw)).getMessage());
            }
            return;
        }

        Map<String, AgentConfig.LangTemperatures> got =
                AgentConfig.resolveLangTemperatures(raw, base);
        Map<String, Object> want = (Map<String, Object>) c.get("resolved");
        assertEquals(want.keySet(), got.keySet(), "resolved language keys");
        for (Map.Entry<String, Object> entry : want.entrySet()) {
            Map<String, Object> expectedLang = (Map<String, Object>) entry.getValue();
            AgentConfig.LangTemperatures actualLang = got.get(entry.getKey());
            List<Object> expectedTemps = (List<Object>) expectedLang.get("temperature");
            double[] expectedArray = new double[expectedTemps.size()];
            for (int i = 0; i < expectedArray.length; i++) {
                expectedArray[i] = ((Number) expectedTemps.get(i)).doubleValue();
            }
            assertArrayEquals(expectedArray, actualLang.temperature(), 0.0, "temperature");
            Map<String, Object> expectedTbo =
                    (Map<String, Object>) expectedLang.get("temperature_by_options");
            assertEquals(expectedTbo.keySet(), actualLang.byOptions().keySet(),
                    "temperature_by_options keys");
            for (Map.Entry<String, Object> opt : expectedTbo.entrySet()) {
                assertEquals(((Number) opt.getValue()).doubleValue(),
                        actualLang.byOptions().get(opt.getKey()), 0.0, opt.getKey());
            }
        }
        // Also verify that loading a checkpoint with the same argument accepts it.
        AgentConfig config;
        try {
            config = TinyCheckpoint.config(checkpoint, json,
                    raw instanceof Map ? (Map<String, Object>) raw : null);
        } catch (IOException failed) {
            throw new UncheckedIOException(failed);
        }
        for (String lang : want.keySet()) {
            assertTrue(config.hasLanguageOverride(lang), "override loaded for " + lang);
        }
    }

    @Test
    @DisplayName("resolveLangTemperatures handles BigInteger, BigDecimal, and NaN truthiness")
    void langTemperaturesNumericTruthiness() {
        double[] base = {1.5, 2.0, 2.5};
        for (Object falsy : new Object[] {
                BigInteger.ZERO, BigDecimal.ZERO, new BigDecimal("0.00"), -0.0d, -0.0f}) {
            Map<String, Object> raw = Map.of("de", Map.of("temperature_by_options", falsy));
            Map<String, AgentConfig.LangTemperatures> resolved =
                    AgentConfig.resolveLangTemperatures(raw, base);
            assertTrue(resolved.get("de").byOptions().isEmpty(),
                    "expected empty map for falsy " + falsy + " (" + falsy.getClass().getSimpleName() + ")");
        }
        for (Object truthy : new Object[] {
                BigInteger.ONE, new BigDecimal("1e-400"), Double.NaN, Float.NaN}) {
            Map<String, Object> raw = Map.of("de", Map.of("temperature_by_options", truthy));
            assertThrows(IllegalArgumentException.class,
                    () -> AgentConfig.resolveLangTemperatures(raw, base),
                    "expected refusal for truthy " + truthy);
        }
    }

    @TestFactory
    @DisplayName("a refused or replaced override is reported in the reference's words")
    @SuppressWarnings("unchecked")
    List<DynamicTest> langTemperatureWarningsMatchPython() {
        List<DynamicTest> tests = new ArrayList<>();
        for (Object item : (List<Object>) Fixtures.load("lang_temperatures.json").get("cases")) {
            Map<String, Object> c = (Map<String, Object>) item;
            double[] base = ((List<Object>) c.get("base_temperature")).stream()
                    .mapToDouble(value -> ((Number) value).doubleValue()).toArray();
            tests.add(DynamicTest.dynamicTest((String) c.get("id"), () -> {
                List<String> logged = new ArrayList<>();
                Logger logger = Logger.getLogger(AgentConfig.class.getName());
                Handler handler = new Handler() {
                    @Override
                    public void publish(LogRecord record) {
                        logged.add(record.getMessage());
                    }

                    @Override
                    public void flush() {
                    }

                    @Override
                    public void close() {
                    }
                };
                logger.addHandler(handler);
                try {
                    AgentConfig.resolveLangTemperatures(c.get("raw"), base);
                    assertEquals(null, c.get("error"), "the reference refuses this override");
                } catch (IllegalArgumentException refused) {
                    assertEquals(c.get("error"), refused.getMessage());
                } finally {
                    logger.removeHandler(handler);
                }
                assertEquals(c.get("warnings"), logged);
            }));
        }
        return tests;
    }

    @TestFactory
    @DisplayName("only the argument at open sets overrides, as ONNXAgent's")
    @SuppressWarnings("unchecked")
    List<DynamicTest> overrideAtOpenMatchesPython(@TempDir Path root) {
        List<DynamicTest> tests = new ArrayList<>();
        for (Object item : (List<Object>) Fixtures.load("lang_temperatures.json")
                .get("at_open")) {
            Map<String, Object> c = (Map<String, Object>) item;
            tests.add(DynamicTest.dynamicTest((String) c.get("id"), () -> {
                Files.writeString(root.resolve("rl_agent_config.json"), (String) c.get("config"));
                Map<String, Object> argument = (Map<String, Object>) c.get("argument");
                if (c.containsKey("error")) {
                    assertEquals(c.get("error"), assertThrows(IllegalArgumentException.class,
                            () -> AgentConfig.fromModelDirectory(root, argument)).getMessage());
                    return;
                }
                Map<String, AgentConfig.LangTemperatures> got =
                        AgentConfig.fromModelDirectory(root, argument).langTemperatures();
                Map<String, Object> expected = (Map<String, Object>) c.get("resolved");
                assertEquals(expected.keySet(), got.keySet());
                expected.forEach((language, value) -> {
                    Map<String, Object> table = (Map<String, Object>) value;
                    assertArrayEquals(((List<Object>) table.get("temperature")).stream()
                            .mapToDouble(t -> ((Number) t).doubleValue()).toArray(),
                            got.get(language).temperature(), 0.0);
                    assertEquals(((Map<String, Object>) table.get("temperature_by_options"))
                            .keySet(), got.get(language).byOptions().keySet());
                });
            }));
        }
        return tests;
    }

    @TestFactory
    @DisplayName("clampTemperature follows Python's float() grammar on strings and wide integers")
    List<DynamicTest> clampTemperatureMatchesPythonFloatGrammar() {
        // Expectations recorded from Python via:
        // PYTHONPATH="$PWD" .venv/bin/python -c 'from laya.common import clamp_temperature; ...'
        record Case(String label, Object input, double expected) {}
        List<Case> cases = List.of(
                // Java Double.parseDouble accepts these; Python float() rejects them (-> 1.0)
                new Case("float suffix f", "2.0f", 1.0),
                new Case("float suffix d", "2.0d", 1.0),
                new Case("float suffix D", "3.5D", 1.0),
                new Case("hex float", "0x1.8p+0", 1.0),
                // Python float() accepts these; Java Double.parseDouble rejects them
                new Case("underscore int clamped", "1_2", 5.0),
                new Case("underscore fraction", "2.5_0", 2.5),
                new Case("underscore exponent", "2.5e0_1", 5.0),
                new Case("NBSP padded", "\u00a02.5\u00a0", 2.5),
                new Case("figure space padded", "\u20072.5", 2.5),
                new Case("ideographic space padded", "\u3000 2.5", 2.5),
                new Case("Arabic-Indic digits", "\u0662.\u0665", 2.5),
                // Special floats, overflow, underflow
                new Case("inf", "inf", 1.0),
                new Case("-inf", "-inf", 1.0),
                new Case("nan", "nan", 1.0),
                new Case("Infinity", "Infinity", 1.0),
                new Case("1e999 overflow", "1e999", 1.0),
                new Case("1e-999 underflow", "1e-999", 0.5),
                // Whitespace, signs, leading/trailing dot
                new Case("ASCII spaces", " 2.5 ", 2.5),
                new Case("tab and newline", "\t2.5\n", 2.5),
                new Case("leading plus", "+2.5", 2.5),
                new Case("leading dot", ".5", 0.5),
                new Case("trailing dot", "5.", 5.0),
                // Malformed strings rejected by Python float()
                new Case("double underscore", "1__2", 1.0),
                new Case("leading underscore", "_12", 1.0),
                new Case("trailing underscore", "12_", 1.0),
                new Case("empty", "", 1.0),
                new Case("spaces only", "   ", 1.0),
                new Case("Arabic decimal separator", "\u0661\u066b\u0665", 1.0),
                new Case("ASCII FS control char", "\u001c2.5", 1.0),
                // Numeric non-String inputs (BigInteger overflow -> OverflowError -> 1.0)
                new Case("BigInteger in double range", BigInteger.TEN.pow(308), 5.0),
                new Case("BigInteger overflow", BigInteger.TEN.pow(400), 1.0),
                new Case("negative BigInteger overflow", BigInteger.TEN.pow(400).negate(), 1.0));
        List<DynamicTest> tests = new ArrayList<>(cases.size());
        for (Case c : cases) {
            tests.add(DynamicTest.dynamicTest(c.label(), () ->
                    assertEquals(c.expected(), AgentConfig.clampTemperature(c.input()), 0.0)));
        }
        return tests;
    }
}
