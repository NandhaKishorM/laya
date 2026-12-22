package com.convaiinnovations.laya;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.convaiinnovations.laya.config.AgentConfig;
import com.convaiinnovations.laya.hooks.Hook;
import com.convaiinnovations.laya.hooks.HookCall;
import com.convaiinnovations.laya.hooks.Hooks;
import com.convaiinnovations.laya.hooks.OptionStabilityHook;
import com.convaiinnovations.laya.hooks.OptionStabilityReport;
import com.convaiinnovations.laya.hooks.PredictContext;
import com.convaiinnovations.laya.infer.InferenceSession;
import com.convaiinnovations.laya.sequence.Collator;
import com.convaiinnovations.laya.tokenizer.Tokenizer;
import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.Callable;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/**
 * Full parity replay of {@code fixtures/option_stability.json} (recorded from Python
 * {@code laya.hooks.OptionStabilityHook}) plus coverage guards and integration tests.
 */
final class OptionStabilityParityTest {

    @Test
    @DisplayName("fixture schema matches expected version")
    void schemaMatches() {
        Map<String, Object> fixture = Fixtures.load("option_stability.json");
        assertEquals("laya-option-stability/1", fixture.get("schema"));
    }

    @Test
    @DisplayName("makeVariants matches Python CRC32 / MT19937 shuffles, filtering and dedup on every fixture case")
    @SuppressWarnings("unchecked")
    void makeVariantsParity() {
        Map<String, Object> fixture = Fixtures.load("option_stability.json");
        List<Map<String, Object>> cases = (List<Map<String, Object>>) fixture.get("variant_cases");
        assertFalse(cases.isEmpty(), "variant_cases must not be empty");

        for (Map<String, Object> c : cases) {
            String name = (String) c.get("name");
            List<String> labels = new ArrayList<>((List<String>) c.get("labels"));
            List<String> originalLabels = List.copyOf(labels);
            String seedKey = (String) c.get("seed_key");
            Map<String, Object> opts = (Map<String, Object>) c.get("options");

            int nShuffles = opts.containsKey("nShuffles")
                    ? ((Number) opts.get("nShuffles")).intValue() : 3;
            boolean relabel = opts.containsKey("relabel")
                    ? (Boolean) opts.get("relabel") : true;
            List<String> include = opts.containsKey("include")
                    ? (List<String>) opts.get("include") : null;
            boolean reorder = opts.containsKey("reorder")
                    ? (Boolean) opts.get("reorder") : true;

            List<OptionStabilityHook.Variant> actual = OptionStabilityHook.makeVariants(
                    labels, seedKey, nShuffles, relabel, include, reorder);
            // Caller list must not be mutated, and repeated calls must be identical.
            assertEquals(originalLabels, labels, name + ": mutated labels");
            assertEquals(actual, OptionStabilityHook.makeVariants(
                    labels, seedKey, nShuffles, relabel, include, reorder), name + ": non-deterministic");

            List<Map<String, Object>> expectedRaw = (List<Map<String, Object>>) c.get("expected");
            List<OptionStabilityHook.Variant> expected = new ArrayList<>(expectedRaw.size());
            for (Map<String, Object> v : expectedRaw) {
                expected.add(new OptionStabilityHook.Variant(
                        (String) v.get("name"),
                        (List<String>) v.get("order"),
                        (Boolean) v.get("relabel")));
            }
            assertEquals(expected, actual, "variant case " + name);
        }
    }

    @Test
    @DisplayName("OptionStabilityHook replays every fixture case with exact numeric equality and coverage guards")
    @SuppressWarnings("unchecked")
    void hookCasesParity(@TempDir Path tempDir) throws IOException {
        TinyCheckpoint.write(tempDir, 512, 192);
        Tokenizer tokenizer = Tokenizer.fromModelDirectory(tempDir);
        InferenceSession noopSession = new InferenceSession() {
            @Override
            public Output run(Collator.Batch batch) {
                throw new AssertionError("fixture replay does not invoke inference");
            }

            @Override
            public void close() {
            }
        };

        Map<String, Object> fixture = Fixtures.load("option_stability.json");
        List<Map<String, Object>> cases = (List<Map<String, Object>>) fixture.get("hook_cases");
        assertFalse(cases.isEmpty(), "hook_cases must not be empty");

        Set<String> seenDecisions = new HashSet<>();
        boolean sawNullDecision = false;
        Set<String> seenLayouts = new HashSet<>();
        boolean sawNoProbe = false;
        boolean sawAlreadyLettered = false;
        boolean sawCompensatedSum = false;
        Set<String> seenNonStringStateCases = new HashSet<>();

        for (Map<String, Object> c : cases) {
            String name = (String) c.get("name");
            if (name.startsWith("already-lettered")) {
                sawAlreadyLettered = true;
            }
            if (name.startsWith("compensated-sum")) {
                sawCompensatedSum = true;
            }
            if (name.startsWith("state-")) {
                seenNonStringStateCases.add(name);
            }
            String layout = (String) c.get("layout");
            seenLayouts.add(layout);

            List<Prediction> actualResults = replayHookCase(c, tokenizer, noopSession);
            List<Map<String, Object>> expectedResults =
                    (List<Map<String, Object>>) c.get("expected_results");
            assertEquals(expectedResults.size(), actualResults.size(), name + ": result count");

            Map<String, Object> opts = (Map<String, Object>) c.get("options");
            Double accept = toNullableDouble(opts.get("accept"));
            Double escalate = toNullableDouble(opts.get("escalate"));

            for (int i = 0; i < actualResults.size(); i++) {
                Prediction actual = actualResults.get(i);
                Map<String, Object> expRes = expectedResults.get(i);
                Map<String, Object> expAnswers = (Map<String, Object>) expRes.get("answers");
                assertEquals(new ArrayList<>(expAnswers.keySet()),
                        new ArrayList<>(actual.answers().keySet()),
                        name + "[" + i + "]: cleaned answer keys");

                Map<String, Object> expQ = (Map<String, Object>) expAnswers.get("q");
                Map<String, Object> expRel = (Map<String, Object>) expQ.get("reliability");
                OptionStabilityReport report = actual.reliability("q");
                assertNotNull(report, name + "[" + i + "]: missing reliability report");

                assertReportEquals(expRel, report, name + "[" + i + "]");

                if (report.decision() == null) {
                    sawNullDecision = true;
                } else {
                    seenDecisions.add(report.decision());
                }
                if (report.probes().isEmpty()) {
                    sawNoProbe = true;
                    assertNull(report.softStability(), name + ": unprobed must have null softStability");
                    assertNull(report.decision(), name + ": unprobed must have null decision");
                } else {
                    assertNotNull(report.softStability(), name + ": probed must have softStability");
                    assertEquals(report.decision(),
                            OptionStabilityHook.decideReliability(report.softStability(), accept, escalate),
                            name + ": decideReliability replay");
                }

                // Usage cleanup: internal ::rel variant keys must be removed.
                Map<String, Object> expUsage = (Map<String, Object>) expRes.get("usage");
                List<String> expTruncated = (List<String>) expUsage.get("truncated_questions");
                Map<String, Object> expOptions = (Map<String, Object>) expUsage.get("options");
                assertEquals(expTruncated, actual.usage().truncatedQuestions(),
                        name + "[" + i + "]: truncatedQuestions");
                assertEquals(new ArrayList<>(expOptions.keySet()),
                        new ArrayList<>(actual.usage().collapsedOptions().keySet()),
                        name + "[" + i + "]: collapsedOptions keys");
            }
        }

        // Guard assertions on coverage.
        assertTrue(seenDecisions.contains("ACCEPT"), "fixture must cover ACCEPT");
        assertTrue(seenDecisions.contains("VERIFY"), "fixture must cover VERIFY");
        assertTrue(seenDecisions.contains("ESCALATE"), "fixture must cover ESCALATE");
        assertTrue(sawNullDecision, "fixture must cover null decision");
        assertTrue(seenLayouts.contains("sequential"), "fixture must cover sequential layout");
        assertTrue(seenLayouts.contains("parallel"), "fixture must cover parallel layout");
        assertTrue(sawNoProbe, "fixture must cover no-probe case");
        assertTrue(sawAlreadyLettered, "fixture must cover #1493 already-lettered suppression");
        assertTrue(sawCompensatedSum, "fixture must cover #1736 compensated float sum");
        assertTrue(seenNonStringStateCases.containsAll(
                        List.of("state-dict", "state-list", "state-true", "state-none", "state-int", "state-nested")),
                "fixture must cover #1738 non-string state repr seeding, saw " + seenNonStringStateCases);
    }

    @Test
    @DisplayName("calibrateReliability matches every fixture case with exact equality (no delta)")
    @SuppressWarnings("unchecked")
    void calibrationParity() {
        Map<String, Object> fixture = Fixtures.load("option_stability.json");
        List<Map<String, Object>> cases =
                (List<Map<String, Object>>) fixture.get("calibration_cases");
        assertFalse(cases.isEmpty(), "calibration_cases must not be empty");

        for (Map<String, Object> c : cases) {
            String name = (String) c.get("name");
            List<Number> scoresRaw = (List<Number>) c.get("scores");
            List<Boolean> correct = (List<Boolean>) c.get("correct");
            Map<String, Object> opts = (Map<String, Object>) c.get("options");

            List<Double> scores = new ArrayList<>(scoresRaw.size());
            double[] scoreArr = new double[scoresRaw.size()];
            boolean[] correctArr = new boolean[correct.size()];
            for (int i = 0; i < scoresRaw.size(); i++) {
                double s = scoresRaw.get(i).doubleValue();
                scores.add(s);
                scoreArr[i] = s;
                correctArr[i] = correct.get(i);
            }

            double targetAccuracy = opts.containsKey("targetAccuracy")
                    ? ((Number) opts.get("targetAccuracy")).doubleValue() : 0.90;
            double maxEscalateAccuracy = opts.containsKey("maxEscalateAccuracy")
                    ? ((Number) opts.get("maxEscalateAccuracy")).doubleValue() : 1.0 / 3.0;

            OptionStabilityHook.Thresholds fromList = OptionStabilityHook.calibrateReliability(
                    scores, correct, targetAccuracy, maxEscalateAccuracy);
            OptionStabilityHook.Thresholds fromArr = OptionStabilityHook.calibrateReliability(
                    scoreArr, correctArr, targetAccuracy, maxEscalateAccuracy);
            assertEquals(fromList, fromArr, name + ": list vs array overload");

            List<Number> expThresholds = (List<Number>) c.get("thresholds");
            assertEquals(expThresholds.get(0).doubleValue(), fromList.accept(),
                    name + ": accept exact equality");
            assertEquals(expThresholds.get(1).doubleValue(), fromList.escalate(),
                    name + ": escalate exact equality");

            List<String> expDecisions = (List<String>) c.get("decisions");
            List<String> actualDecisions = new ArrayList<>(scores.size());
            for (double s : scores) {
                actualDecisions.add(OptionStabilityHook.decideReliability(
                        s, fromList.accept(), fromList.escalate()));
            }
            assertEquals(expDecisions, actualDecisions, name + ": decisions");
        }
    }

    @Test
    @DisplayName("decideReliability matches all boundary cases including nextafter neighbours")
    @SuppressWarnings("unchecked")
    void decisionBoundariesParity() {
        Map<String, Object> fixture = Fixtures.load("option_stability.json");
        List<Map<String, Object>> cases =
                (List<Map<String, Object>>) fixture.get("decision_cases");
        assertFalse(cases.isEmpty(), "decision_cases must not be empty");

        for (Map<String, Object> c : cases) {
            double score = ((Number) c.get("score")).doubleValue();
            Double accept = toNullableDouble(c.get("accept"));
            Double escalate = toNullableDouble(c.get("escalate"));
            String expected = (String) c.get("expected");
            assertEquals(expected, OptionStabilityHook.decideReliability(score, accept, escalate),
                    "score=" + score + " accept=" + accept + " escalate=" + escalate);
        }
    }

    @Test
    @DisplayName("fit/replay pipeline retains distinct raw softStability cuts that share 4 decimal digits")
    @SuppressWarnings("unchecked")
    void pipelineParity(@TempDir Path tempDir) throws IOException {
        TinyCheckpoint.write(tempDir, 512, 192);
        Tokenizer tokenizer = Tokenizer.fromModelDirectory(tempDir);
        InferenceSession noopSession = new InferenceSession() {
            @Override
            public Output run(Collator.Batch batch) {
                throw new AssertionError("fixture replay does not invoke inference");
            }

            @Override
            public void close() {
            }
        };

        Map<String, Object> fixture = Fixtures.load("option_stability.json");
        List<Map<String, Object>> hookCases = (List<Map<String, Object>>) fixture.get("hook_cases");
        Map<String, Object> pipeline = (Map<String, Object>) fixture.get("pipeline");
        List<String> caseNames = (List<String>) pipeline.get("cases");
        List<Boolean> correct = (List<Boolean>) pipeline.get("correct");
        Map<String, Object> opts = (Map<String, Object>) pipeline.get("options");
        double targetAccuracy = ((Number) opts.get("targetAccuracy")).doubleValue();

        List<Double> scores = new ArrayList<>();
        for (String name : caseNames) {
            Map<String, Object> c = hookCases.stream()
                    .filter(item -> name.equals(item.get("name")))
                    .findFirst()
                    .orElseThrow();
            List<Prediction> results = replayHookCase(c, tokenizer, noopSession);
            scores.add(results.get(0).reliability("q").softStability());
        }
        assertEquals(3, new HashSet<>(scores).size(), "all 3 raw soft_stability scores must be distinct");

        OptionStabilityHook.Thresholds thresholds = OptionStabilityHook.calibrateReliability(
                scores, correct, targetAccuracy, 1.0 / 3.0);
        List<Number> expThresholds = (List<Number>) pipeline.get("thresholds");
        assertEquals(expThresholds.get(0).doubleValue(), thresholds.accept());
        assertEquals(expThresholds.get(1).doubleValue(), thresholds.escalate());

        List<String> actualDecisions = new ArrayList<>();
        for (double s : scores) {
            actualDecisions.add(OptionStabilityHook.decideReliability(
                    s, thresholds.accept(), thresholds.escalate()));
        }
        assertEquals(pipeline.get("decisions"), actualDecisions);
    }

    @Test
    @DisplayName("onError cleans up pending plans and allows subsequent calls to succeed")
    void onErrorCleansUpPlans() {
        OptionStabilityHook hook = OptionStabilityHook.builder(0.8, 0.6)
                .variants("fast")
                .seed("err-seed")
                .build();

        Map<String, Question> questions = new LinkedHashMap<>();
        questions.put("q", Question.choice("Pick one", TinyCheckpoint.ordered("yes", "allow", "no", "deny")));

        PredictContext failingCtx = new PredictContext(List.of("state"), questions, "test", null);
        assertThrows(IllegalStateException.class, () -> Hooks.around(
                List.of(hook),
                failingCtx,
                Hooks.Policy.raising(),
                (states, qs, maxLen, headMaxLen) -> {
                    assertTrue(qs.size() > 1, "start hook must have expanded variants");
                    throw new IllegalStateException("simulated inference failure");
                }));

        // Calling onPredictEnd again on the failed context with synthetic results must NOT attach
        // reliability because onError already popped the plan.
        Map<String, Answer> answers = new LinkedHashMap<>();
        for (Map.Entry<String, Question> e : failingCtx.questions().entrySet()) {
            String firstLabel = e.getValue().labels().get(0);
            answers.put(e.getKey(), new Answer.Choice(
                    firstLabel, Map.of(firstLabel, 1.0), 1.0, 1.0, 0.0));
        }
        failingCtx.results(List.of(new Prediction(Prediction.MODEL, answers,
                new Usage(10, 0, 5, 0, false, List.of(), Map.of()))));
        hook.onPredictEnd(failingCtx);
        assertNull(failingCtx.results().get(0).reliability("q"),
                "onError must have evicted the failed run's plan");

        // A subsequent call on the same hook instance still works cleanly.
        PredictContext okCtx = new PredictContext(List.of("state"), questions, "test", null);
        List<Prediction> okResults = Hooks.around(
                List.of(hook),
                okCtx,
                Hooks.Policy.raising(),
                (states, qs, maxLen, headMaxLen) -> {
                    Map<String, Answer> out = new LinkedHashMap<>();
                    for (Map.Entry<String, Question> e : qs.entrySet()) {
                        List<String> labels = e.getValue().labels();
                        // Pick whichever option renders "allow"
                        List<String> rendered = e.getValue().renderOptions();
                        int idx = rendered.get(0).contains("allow") ? 0 : 1;
                        String chosen = labels.get(idx);
                        String other = labels.get(1 - idx);
                        Map<String, Double> probs = new LinkedHashMap<>();
                        probs.put(chosen, 0.9);
                        probs.put(other, 0.1);
                        out.put(e.getKey(), new Answer.Choice(chosen, probs, 0.9, 0.9, 0.0));
                    }
                    return List.of(new Prediction(Prediction.MODEL, out,
                            new Usage(10, 0, 5, 0, false, List.of(), Map.of())));
                });
        assertEquals(List.of("q"), new ArrayList<>(okResults.get(0).answers().keySet()));
        OptionStabilityReport report = okResults.get(0).reliability("q");
        assertNotNull(report);
        assertEquals("ACCEPT", report.decision());
        assertEquals(1.0, report.stability());
    }

    @Test
    @DisplayName("validation rejects invalid thresholds, probes, variants, shuffles, renameMaxOptions, and ::rel qids")
    void validationRefusals() {
        assertThrows(IllegalArgumentException.class, () -> new OptionStabilityHook(Double.NaN, 0.0));
        assertThrows(IllegalArgumentException.class, () -> new OptionStabilityHook(-0.1, null));
        assertThrows(IllegalArgumentException.class, () -> new OptionStabilityHook(1.02, null));
        assertThrows(IllegalArgumentException.class, () -> new OptionStabilityHook(null, 1.01));
        assertThrows(IllegalArgumentException.class, () -> new OptionStabilityHook(0.5, 0.6));
        assertThrows(IllegalArgumentException.class, () -> OptionStabilityHook.builder(0.8, 0.6).probes("bogus").build());
        assertThrows(IllegalArgumentException.class, () -> OptionStabilityHook.builder(0.8, 0.6).probes(List.of()).build());
        assertThrows(IllegalArgumentException.class, () -> OptionStabilityHook.builder(0.8, 0.6).probes(List.of("nope")).build());
        assertThrows(IllegalArgumentException.class, () -> OptionStabilityHook.builder(0.8, 0.6).variants("bogus").build());
        assertThrows(IllegalArgumentException.class, () -> OptionStabilityHook.builder(0.8, 0.6).variants(List.of()).build());
        assertThrows(IllegalArgumentException.class, () -> OptionStabilityHook.builder(0.8, 0.6).variants(List.of("nope")).build());
        assertThrows(IllegalArgumentException.class, () -> OptionStabilityHook.builder(0.8, 0.6).nShuffles(-1).build());
        assertThrows(IllegalArgumentException.class, () -> OptionStabilityHook.builder(0.8, 0.6).renameMaxOptions(1).build());

        OptionStabilityHook hook = new OptionStabilityHook(null, null);
        Map<String, Question> badQs = Map.of("q::rel1",
                Question.choice("Pick", TinyCheckpoint.ordered("a", "A", "b", "B")));
        PredictContext ctx = new PredictContext(List.of("s"), badQs, null, null);
        assertThrows(IllegalArgumentException.class, () -> hook.onPredictStart(ctx));

        // decideReliability validation
        assertThrows(IllegalArgumentException.class, () -> OptionStabilityHook.decideReliability(Double.NaN, 0.8, 0.6));
        assertThrows(IllegalArgumentException.class, () -> OptionStabilityHook.decideReliability(-0.01, 0.8, 0.6));
        assertThrows(IllegalArgumentException.class, () -> OptionStabilityHook.decideReliability(1.01, 0.8, 0.6));
        assertNull(OptionStabilityHook.decideReliability(0.9, null, null));
        assertEquals("VERIFY", OptionStabilityHook.decideReliability(0.5, 0.8, null));

        // calibrateReliability validation
        assertThrows(IllegalArgumentException.class,
                () -> OptionStabilityHook.calibrateReliability(new double[] {0.8, 0.9}, new boolean[] {true}));
        assertThrows(IllegalArgumentException.class,
                () -> OptionStabilityHook.calibrateReliability(new double[] {}, new boolean[] {}));
        assertThrows(IllegalArgumentException.class,
                () -> OptionStabilityHook.calibrateReliability(new double[] {Double.NaN}, new boolean[] {true}));
        assertThrows(IllegalArgumentException.class,
                () -> OptionStabilityHook.calibrateReliability(new double[] {1.1}, new boolean[] {true}));
        assertThrows(IllegalArgumentException.class,
                () -> OptionStabilityHook.calibrateReliability(new double[] {0.8}, new boolean[] {true}, Double.NaN, 0.3));
        assertThrows(IllegalArgumentException.class,
                () -> OptionStabilityHook.calibrateReliability(new double[] {0.8}, new boolean[] {true}, 0.9, 1.1));
    }

    @Test
    @DisplayName("end-to-end Agent.predict and predictBatch attach reliability only to choice questions and handle layout defaults")
    void endToEndWithAgent(@TempDir Path tempDir) throws Exception {
        TinyCheckpoint.write(tempDir, 512, 192);
        Tokenizer tokenizer = Tokenizer.fromModelDirectory(tempDir);
        // Config without option_layout -> defaults to "sequential"
        AgentConfig defaultConfig = AgentConfig.fromJson("{\"max_len\": 512, \"head_max_len\": 192}");
        assertNull(defaultConfig.optionLayout());

        // Synthetic session: always prefers option 0 slightly (logits [2.0, 0.0, ...])
        InferenceSession session = new InferenceSession() {
            @Override
            public Output run(Collator.Batch batch) {
                int rows = batch.markerPos().length;
                int slots = batch.markerPos()[0].length;
                float[][] logits = new float[rows][slots];
                float[][] act = new float[rows][2];
                for (int r = 0; r < rows; r++) {
                    logits[r][0] = 2.0f;
                    act[r][0] = 1.0f;
                }
                return new Output(logits, act);
            }

            @Override
            public void close() {
            }
        };

        try (Agent agent = Agent.using(tokenizer, defaultConfig, session)) {
            OptionStabilityHook hook = OptionStabilityHook.builder(0.8, 0.6)
                    .variants("fast")
                    .seed("e2e")
                    .build();
            agent.hooks().addHook(hook);

            Map<String, Question> questions = new LinkedHashMap<>();
            questions.put("action", Question.choice("Pick action",
                    TinyCheckpoint.ordered("approve", "Approve", "reject", "Reject")));
            questions.put("severity", Question.score("Rate severity", List.of("low", "high")));
            questions.put("urgent", Question.noul("Is urgent?"));

            Prediction pred = agent.predict("some state", questions);
            assertEquals(List.of("action", "severity", "urgent"),
                    new ArrayList<>(pred.answers().keySet()));
            assertNotNull(pred.reliability("action"));
            assertNull(pred.reliability("severity"));
            assertNull(pred.reliability("urgent"));
            assertEquals("sequential", pred.reliability("action").optionLayout());
            assertEquals(List.of("reorder", "rename"), pred.reliability("action").probes());

            // Cached primary-only answer via skip must not manufacture reliability.
            Prediction cached = new Prediction(Prediction.MODEL,
                    Map.of("action", pred.answer("action")), pred.usage());
            Prediction skipped = agent.predictBatch(List.of("cached"),
                    Map.of("action", questions.get("action")), null, 0, false,
                    HookCall.of(Hooks.onPredictStart(ctx -> ctx.skip(List.of(cached))))).get(0);
            assertNull(skipped.reliability("action"));

            // Concurrent calls sharing the same hook stay isolated.
            ExecutorService pool = Executors.newFixedThreadPool(2);
            try {
                Callable<Prediction> task1 = () -> agent.predict("one", questions);
                Callable<List<Prediction>> task2 = () -> agent.predictBatch(List.of("two", "three"), questions);
                Future<Prediction> f1 = pool.submit(task1);
                Future<List<Prediction>> f2 = pool.submit(task2);
                assertNotNull(f1.get().reliability("action"));
                for (Prediction p : f2.get()) {
                    assertNotNull(p.reliability("action"));
                    assertEquals(List.of("action", "severity", "urgent"),
                            new ArrayList<>(p.answers().keySet()));
                }
            } finally {
                pool.shutdownNow();
            }
        }

        // Unknown option_layout falls back to "sequential" without throwing.
        AgentConfig unknownLayout = AgentConfig.fromJson("{\"option_layout\": \"weird\"}");
        try (Agent agent = Agent.using(tokenizer, unknownLayout, session)) {
            OptionStabilityHook hook = OptionStabilityHook.builder(null, null)
                    .variants("fast")
                    .seed("u")
                    .build();
            Prediction p = agent.predictBatch(List.of("s"),
                    Map.of("q", Question.choice("Pick", TinyCheckpoint.ordered("a", "A", "b", "B"))),
                    null, 0, false, HookCall.of(hook)).get(0);
            assertEquals("sequential", p.reliability("q").optionLayout());
        }
    }

    @Test
    @DisplayName("incomplete or malformed probe answers strip variant keys without manufacturing reliability")
    void malformedProbeAnswersAreCleaned() {
        List<Answer> badVariants = List.of(
                new Answer.Noul(0.5, 0.5, 0.5, 0.0),
                new Answer.Choice("A", Map.of("A", Double.NaN), 0.0, 0.0, 0.0),
                new Answer.Choice("A", Map.of("A", 1.1), 0.0, 0.0, 0.0));

        Map<String, Question> questions = Map.of("action",
                Question.choice("Pick", TinyCheckpoint.ordered("approve", null, "reject", null)));
        Answer.Choice primary = new Answer.Choice("approve", Map.of("approve", 1.0), 1.0, 1.0, 0.0);

        for (Answer bad : badVariants) {
            OptionStabilityHook hook = OptionStabilityHook.builder(0.8, 0.6)
                    .variants("fast")
                    .seed("malformed")
                    .build();
            PredictContext ctx = new PredictContext(List.of("s"), questions, null, null);
            hook.onPredictStart(ctx);

            Map<String, Answer> answers = new LinkedHashMap<>();
            answers.put("action", primary);
            for (String key : ctx.questions().keySet()) {
                if (!"action".equals(key)) {
                    answers.put(key, bad);
                }
            }
            Map<String, Usage.CollapsedOptions> collapsed = new LinkedHashMap<>();
            for (String key : ctx.questions().keySet()) {
                collapsed.put(key, new Usage.CollapsedOptions(2, 2, null));
            }
            Usage usage = new Usage(10, 0, 5, 0, true, new ArrayList<>(ctx.questions().keySet()), collapsed);
            ctx.results(List.of(new Prediction(Prediction.MODEL, answers, usage)));

            hook.onPredictEnd(ctx);
            Prediction cleaned = ctx.results().get(0);
            assertEquals(List.of("action"), new ArrayList<>(cleaned.answers().keySet()));
            assertNull(cleaned.reliability("action"));
            assertEquals(List.of("action"), cleaned.usage().truncatedQuestions());
            assertEquals(List.of("action"), new ArrayList<>(cleaned.usage().collapsedOptions().keySet()));
        }
    }

    @SuppressWarnings("unchecked")
    private static List<Prediction> replayHookCase(Map<String, Object> c, Tokenizer tokenizer,
                                                   InferenceSession noopSession) {
        String name = (String) c.get("name");
        String layout = (String) c.get("layout");
        List<Object> states = (List<Object>) c.get("states");
        Map<String, Object> rawQuestions = (Map<String, Object>) c.get("questions");
        Map<String, Object> rawQ = (Map<String, Object>) rawQuestions.get("q");
        List<Number> optionOrder = (List<Number>) rawQ.get("option_order");

        Question q = buildChoiceQuestion(rawQ);
        Map<String, Question> questions = new LinkedHashMap<>();
        questions.put("q", q);
        Map<String, Question> snapshot = new LinkedHashMap<>(questions);

        OptionStabilityHook hook = buildHook((Map<String, Object>) c.get("options"));
        AgentConfig cfg = AgentConfig.fromJson("{\"option_layout\": \"" + layout + "\"}");
        Agent agent = Agent.using(tokenizer, cfg, noopSession);

        PredictContext ctx = new PredictContext(states, questions, "fixture", agent);
        hook.onPredictStart(ctx);
        assertEquals(snapshot, questions, name + ": mutated caller questions");

        List<Map<String, Object>> expExpanded = (List<Map<String, Object>>) c.get("expanded");
        List<Map<String, Object>> actualExpanded = new ArrayList<>();
        for (Map.Entry<String, Question> e : ctx.questions().entrySet()) {
            List<String> rendered = e.getValue().renderOptions();
            if (optionOrder != null) {
                List<String> reordered = new ArrayList<>(rendered.size());
                for (Number idx : optionOrder) {
                    reordered.add(rendered.get(idx.intValue()));
                }
                rendered = reordered;
            }
            Map<String, Object> row = new LinkedHashMap<>();
            row.put("key", e.getKey());
            row.put("rendered", rendered);
            actualExpanded.add(row);
        }
        assertEquals(expExpanded, actualExpanded, name + ": expanded rendered options");

        List<Map<String, Object>> rawModelResults =
                (List<Map<String, Object>>) c.get("model_results");
        List<Prediction> modelResults = buildPredictions(rawModelResults);
        ctx.results(modelResults);

        hook.onPredictEnd(ctx);
        List<Prediction> afterFirstEnd = List.copyOf(ctx.results());
        // Consumed plan: a second onPredictEnd must be a no-op.
        hook.onPredictEnd(ctx);
        assertEquals(afterFirstEnd, ctx.results(), name + ": repeated onPredictEnd changed results");
        return ctx.results();
    }

    @SuppressWarnings("unchecked")
    private static Question buildChoiceQuestion(Map<String, Object> rawQ) {
        String instructions = (String) rawQ.get("instructions");
        Object rawCriteria = rawQ.get("criteria");
        Map<String, Object> criteria = new LinkedHashMap<>();
        if (rawCriteria instanceof List<?> list) {
            for (Object item : list) {
                criteria.put(String.valueOf(item), null);
            }
        } else {
            criteria.putAll((Map<String, Object>) rawCriteria);
        }
        return Question.choice(instructions, criteria);
    }

    @SuppressWarnings("unchecked")
    private static OptionStabilityHook buildHook(Map<String, Object> opts) {
        OptionStabilityHook.Builder b = OptionStabilityHook.builder(
                toNullableDouble(opts.get("accept")),
                toNullableDouble(opts.get("escalate")));
        if (opts.containsKey("probes")) {
            Object p = opts.get("probes");
            if (p instanceof String s) {
                b.probes(s);
            } else if (p instanceof List<?> list) {
                b.probes((List<String>) list);
            }
        }
        if (opts.containsKey("nShuffles")) {
            b.nShuffles(((Number) opts.get("nShuffles")).intValue());
        }
        if (opts.containsKey("relabel")) {
            b.relabel((Boolean) opts.get("relabel"));
        }
        if (opts.containsKey("renameMaxOptions")) {
            b.renameMaxOptions(((Number) opts.get("renameMaxOptions")).intValue());
        }
        if (opts.containsKey("variants")) {
            Object v = opts.get("variants");
            if (v instanceof String s) {
                b.variants(s);
            } else if (v instanceof List<?> list) {
                b.variants((List<String>) list);
            }
        }
        if (opts.containsKey("seed")) {
            Object s = opts.get("seed");
            b.seed(s == null ? null : String.valueOf(s));
        }
        return b.build();
    }

    @SuppressWarnings("unchecked")
    private static List<Prediction> buildPredictions(List<Map<String, Object>> rawResults) {
        List<Prediction> out = new ArrayList<>(rawResults.size());
        for (Map<String, Object> r : rawResults) {
            Map<String, Object> rawAnswers = (Map<String, Object>) r.get("answers");
            Map<String, Answer> answers = new LinkedHashMap<>();
            for (Map.Entry<String, Object> e : rawAnswers.entrySet()) {
                Map<String, Object> a = (Map<String, Object>) e.getValue();
                String choice = (String) a.get("choice");
                Map<String, Object> rawProbs = (Map<String, Object>) a.get("probabilities");
                Map<String, Double> probs = new LinkedHashMap<>();
                for (Map.Entry<String, Object> pe : rawProbs.entrySet()) {
                    probs.put(pe.getKey(), ((Number) pe.getValue()).doubleValue());
                }
                answers.put(e.getKey(), new Answer.Choice(
                        choice, Collections.unmodifiableMap(probs), 0.0, 0.0, 0.0));
            }
            Map<String, Object> rawUsage = (Map<String, Object>) r.get("usage");
            int inTok = ((Number) rawUsage.get("input_tokens")).intValue();
            int outTok = ((Number) rawUsage.get("output_tokens")).intValue();
            List<String> trunc = (List<String>) rawUsage.get("truncated_questions");
            Map<String, Object> rawOpts = (Map<String, Object>) rawUsage.get("options");
            Map<String, Usage.CollapsedOptions> collapsed = new LinkedHashMap<>();
            for (Map.Entry<String, Object> oe : rawOpts.entrySet()) {
                Map<String, Object> co = (Map<String, Object>) oe.getValue();
                collapsed.put(oe.getKey(), new Usage.CollapsedOptions(
                        ((Number) co.get("total")).intValue(),
                        ((Number) co.get("distinct")).intValue(),
                        null));
            }
            Usage usage = new Usage(inTok, outTok, 0, 0, !trunc.isEmpty(), trunc, collapsed);
            out.add(new Prediction(Prediction.MODEL, Collections.unmodifiableMap(answers), usage));
        }
        return out;
    }

    @SuppressWarnings("unchecked")
    private static void assertReportEquals(Map<String, Object> expected,
                                           OptionStabilityReport actual, String label) {
        assertEquals(expected.get("probes"), actual.probes(), label + ".probes");
        assertEquals(expected.get("option_layout"), actual.optionLayout(), label + ".option_layout");
        assertEquals(expected.get("decision"), actual.decision(), label + ".decision");
        assertEquals(toNullableDouble(expected.get("soft_stability")), actual.softStability(),
                label + ".soft_stability");
        assertEquals(toNullableDouble(expected.get("stability")), actual.stability(),
                label + ".stability");
        assertEquals(toNullableDouble(expected.get("rename_stability")), actual.renameStability(),
                label + ".rename_stability");
        assertEquals(toNullableDouble(expected.get("reorder_stability")), actual.reorderStability(),
                label + ".reorder_stability");
        assertEquals(((Number) expected.get("n_variants")).intValue(), actual.nVariants(),
                label + ".n_variants");
        assertEquals(expected.get("distinct_choices"), actual.distinctChoices(),
                label + ".distinct_choices");
        assertEquals(expected.get("variant_choices"), actual.variantChoices(),
                label + ".variant_choices");

        Map<String, Object> expSupportRaw = (Map<String, Object>) expected.get("variant_support");
        Map<String, Double> expSupport = new LinkedHashMap<>();
        for (Map.Entry<String, Object> e : expSupportRaw.entrySet()) {
            expSupport.put(e.getKey(), ((Number) e.getValue()).doubleValue());
        }
        assertEquals(expSupport, actual.variantSupport(), label + ".variant_support");
        assertEquals(new ArrayList<>(expSupport.keySet()),
                new ArrayList<>(actual.variantSupport().keySet()),
                label + ".variant_support order");
    }

    private static Double toNullableDouble(Object value) {
        return value == null ? null : ((Number) value).doubleValue();
    }
}
