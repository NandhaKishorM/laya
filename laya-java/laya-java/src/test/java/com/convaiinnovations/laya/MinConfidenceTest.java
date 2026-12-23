package com.convaiinnovations.laya;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.convaiinnovations.laya.Router.Checkpoint;
import com.convaiinnovations.laya.Router.Request;
import com.convaiinnovations.laya.Router.RouteOptions;
import com.convaiinnovations.laya.hooks.Hook;
import com.convaiinnovations.laya.hooks.HookCall;
import com.convaiinnovations.laya.hooks.Hooks;
import com.convaiinnovations.laya.hooks.OptionStabilityHook;
import com.convaiinnovations.laya.hooks.PredictContext;
import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Consumer;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/**
 * {@code min_confidence} on {@code predict} and {@code predictBatch}. The verdicts themselves are
 * pinned by {@link ConfidenceGateTest}; this covers where the calls apply them.
 */
class MinConfidenceTest {

    private static final RouteOptions ENGLISH = RouteOptions.none().model("english");
    private static final MinConfidence ALL = MinConfidence.of(1.0);

    @TempDir
    Path root;

    private final TinyCheckpoint.RecordingSession session = new TinyCheckpoint.RecordingSession();

    @BeforeEach
    void writeCheckpoint() throws IOException {
        TinyCheckpoint.write(root, 128, 48);
    }

    private Agent agent() throws IOException {
        return TinyCheckpoint.agent(root, session);
    }

    private Router router() throws IOException {
        Router router = Router.builder().build();
        Agent agent = agent();
        for (Checkpoint checkpoint : Checkpoint.values()) {
            router.attach(checkpoint.wireName(), agent);
        }
        return router;
    }

    private static Map<String, Question> questions() {
        Map<String, Question> questions = new LinkedHashMap<>();
        questions.put("urgent", Question.noul("Needs a human."));
        questions.put("topic", Question.choice("Topic.", TinyCheckpoint.ordered(
                "billing", "money", "login", "access", "other", "anything else")));
        return questions;
    }

    private static void assertGated(Prediction prediction, ConfidenceGate.Abstention state,
                                    double threshold) {
        Map<String, ConfidenceGate.Gated> gate = prediction.gate().orElseThrow();
        assertEquals(List.of("urgent", "topic"), List.copyOf(gate.keySet()));
        gate.forEach((id, verdict) -> {
            assertSame(prediction.answer(id), verdict.answer());
            assertEquals(state, verdict.abstention(), id);
            assertEquals(state == ConfidenceGate.Abstention.ABSTAINED, verdict.lowConfidence());
            assertEquals(threshold, verdict.threshold());
        });
    }

    @Test
    @DisplayName("every entry point gates, and an ungated call has no gate")
    void everyEntryPoint() throws IOException {
        try (Agent agent = agent()) {
            assertTrue(agent.predict("a", questions()).gate().isEmpty());
            assertTrue(agent.predict("a", questions(), null, (MinConfidence) null).gate()
                    .isEmpty());
            assertGated(agent.predict("a", questions(), null, ALL),
                    ConfidenceGate.Abstention.ABSTAINED, 1.0);
            agent.predictBatch(List.of("a", "b"), questions(), null, 0, false, HookCall.none(),
                    ALL).forEach(p -> assertGated(p, ConfidenceGate.Abstention.ABSTAINED, 1.0));
        }
        try (Router router = router()) {
            Router.RouteDecision decision = router.route("a", questions(), ENGLISH);
            assertTrue(router.predict("a", questions(), ENGLISH).gate().isEmpty());
            assertTrue(router.predictBatch(List.of("a"), questions(), ENGLISH).get(0).gate()
                    .isEmpty());
            List<Prediction> gated = new ArrayList<>();
            gated.add(router.predict("a", questions(), ENGLISH, ALL));
            gated.add(router.predict(decision, "a", questions(), ALL));
            gated.addAll(router.predictBatch(List.of("a", "b"), questions(), ENGLISH, ALL));
            gated.addAll(router.predictBatch(
                    List.of(Request.of("a", questions()).options(ENGLISH)), 0, false, ALL));
            gated.forEach(p -> assertGated(p, ConfidenceGate.Abstention.ABSTAINED, 1.0));
        }
    }

    @Test
    @DisplayName("0.0 reports every answer as passed")
    void zeroStillReports() throws IOException {
        try (Agent agent = agent()) {
            assertGated(agent.predict("a", questions(), null, MinConfidence.of(0.0)),
                    ConfidenceGate.Abstention.PASSED, 0.0);
        }
    }

    @Test
    @DisplayName("a map gates each answer at its own bucket")
    void perBucket() throws IOException {
        MinConfidence map = MinConfidence.of(Map.of("noul:2", 1.0, "default", 0.0));
        try (Agent agent = agent(); Router router = router()) {
            for (Prediction p : List.of(agent.predict("a", questions(), null, map),
                    router.predict("a", questions(), ENGLISH, map),
                    router.predictBatch(List.of("a"), questions(), ENGLISH, map).get(0))) {
                Map<String, ConfidenceGate.Gated> gate = p.gate().orElseThrow();
                assertEquals(ConfidenceGate.Abstention.ABSTAINED, gate.get("urgent").abstention());
                assertEquals(1.0, gate.get("urgent").threshold());
                assertEquals(ConfidenceGate.Abstention.PASSED, gate.get("topic").abstention());
                assertEquals(0.0, gate.get("topic").threshold());
            }
        }
    }

    @Test
    @DisplayName("a refused value reaches neither a hook nor the model")
    void refusedFirst() throws IOException {
        List<String> events = new ArrayList<>();
        Hook start = Hooks.onPredictStart(ctx -> events.add("start"));
        Hook error = onError(ctx -> events.add("error"));
        Map<MinConfidence, String> bad = new LinkedHashMap<>();
        String range = "min_confidence must be a float in [0.0, 1.0], got ";
        bad.put(MinConfidence.of(1.5), range + "1.5");
        bad.put(MinConfidence.of(Double.NaN), range + "nan");
        bad.put(MinConfidence.of(Double.NEGATIVE_INFINITY), range + "-inf");
        bad.put(MinConfidence.of(-0.00001), range + "-1e-05");
        bad.put(MinConfidence.of(Map.of("choice:99", 0.5)),
                "min_confidence map keys must be a bucket like 'choice:3-5' or 'default', got "
                + "'choice:99'");
        bad.put(MinConfidence.of(Map.of()),
                "a min_confidence map must be a non-empty map of bucket -> float, got {}");
        Map<String, Double> none = new LinkedHashMap<>();
        none.put("default", null);
        bad.put(MinConfidence.of(none), range + "None");

        try (Agent agent = agent(); Router router = router()) {
            agent.hooks().addHook(start).addHook(error);
            router.hooks().addHook(start).addHook(error);
            bad.forEach((value, message) -> {
                List<Runnable> calls = List.of(
                        () -> agent.predict("a", questions(), null, value),
                        () -> agent.predictBatch(List.of(), questions(), null, 0, false,
                                HookCall.none(), value),
                        () -> router.predict("a", questions(), ENGLISH, value),
                        () -> router.predictBatch(List.of("a"), questions(), ENGLISH, value),
                        () -> router.predictBatch(List.<Request>of(), 0, false, value));
                for (Runnable call : calls) {
                    assertEquals(message, assertThrows(IllegalArgumentException.class,
                            call::run).getMessage());
                }
            });
        }
        assertEquals(List.of(), events);
        assertTrue(session.batches.isEmpty());
    }

    @Test
    @DisplayName("end hooks see gated results, including ones a start hook supplied")
    void endHooksSeeTheGate() throws IOException {
        Prediction cached;
        try (Agent agent = agent()) {
            cached = agent.predict("cached", questions());
        }
        List<Prediction> seen = new ArrayList<>();
        Hook end = Hooks.onPredictEnd(ctx -> seen.addAll(ctx.results()));
        Hook skip = Hooks.onPredictStart(ctx -> ctx.skip(List.of(cached)));
        for (boolean skipped : new boolean[] {false, true}) {
            seen.clear();
            try (Agent agent = agent(); Router router = router()) {
                if (skipped) {
                    agent.hooks().addHook(skip);
                    router.hooks().addHook(skip);
                }
                agent.hooks().addHook(end);
                Prediction fromAgent = agent.predict("a", questions(), null, ALL);
                agent.hooks().removeHook(end);
                router.hooks().addHook(end);
                Prediction single = router.predict("a", questions(), ENGLISH, ALL);
                Prediction batched = router.predictBatch(List.of("a"), questions(), ENGLISH, ALL)
                        .get(0);
                assertEquals(List.of(fromAgent, single, batched), seen);
                seen.forEach(p -> assertGated(p, ConfidenceGate.Abstention.ABSTAINED, 1.0));
            }
        }
    }

    @Test
    @DisplayName("on_error sees ungated results from predict and gated ones from a batch")
    void errorPathOrder() throws IOException {
        Prediction cached;
        try (Agent agent = agent()) {
            cached = agent.predict("cached", questions());
        }
        List<Boolean> atError = new ArrayList<>();
        List<Boolean> atEnd = new ArrayList<>();
        Hook skipThenFail = Hooks.onPredictStart(ctx -> {
            ctx.skip(List.of(cached));
            throw new IllegalStateException("boom");
        });
        try (Router router = router()) {
            router.hooks().raiseErrors(true).addHook(skipThenFail)
                    .addHook(onError(ctx -> atError.add(gated(ctx))))
                    .addHook(Hooks.onPredictEnd(ctx -> atEnd.add(gated(ctx))));
            assertThrows(RuntimeException.class,
                    () -> router.predict("a", questions(), ENGLISH, ALL));
            assertThrows(RuntimeException.class,
                    () -> router.predictBatch(List.of("a"), questions(), ENGLISH, ALL));
        }
        assertEquals(List.of(false, true), atError);
        assertEquals(List.of(true, true), atEnd);
    }

    private static Hook onError(Consumer<PredictContext> callback) {
        return new Hook() {
            @Override
            public void onError(PredictContext ctx) {
                callback.accept(ctx);
            }
        };
    }

    private static boolean gated(PredictContext ctx) {
        return ctx.results().get(0).gate().isPresent();
    }

    @Test
    @DisplayName("a replaced answer loses its verdict; a rebuilt prediction keeps the others")
    void replacedAnswer() throws IOException {
        Answer replacement = new Answer.Noul(0.5, 0.5, 0.5, 0.0);
        Hook replace = Hooks.onPredictEnd(ctx -> {
            Prediction p = ctx.results().get(0);
            Map<String, Answer> answers = new LinkedHashMap<>(p.answers());
            answers.put("urgent", replacement);
            ctx.results(List.of(new Prediction(p.model(), answers, p.usage(), p.reliability(),
                    p.gate())));
        });
        try (Agent agent = agent()) {
            agent.hooks().addHook(replace);
            assertEquals(List.of("topic"), List.copyOf(agent
                    .predict("a", questions(), null, ALL).gate().orElseThrow().keySet()));
        }
    }

    @Test
    @DisplayName("the option stability hook keeps the gate and drops its variants' verdicts")
    void optionStability() throws IOException {
        try (Agent agent = agent()) {
            agent.hooks().addHook(new OptionStabilityHook(null, null));
            assertGated(agent.predict("a", questions(), null, ALL),
                    ConfidenceGate.Abstention.ABSTAINED, 1.0);
        }
    }

    @Test
    @DisplayName("decide hands the threshold to predict, decideBatch does not")
    void decide() throws IOException {
        List<Boolean> seen = new ArrayList<>();
        Hook end = Hooks.onPredictEnd(ctx -> seen.add(gated(ctx)));
        try (Agent agent = agent(); Router router = router()) {
            agent.hooks().addHook(end);
            Decisions.decide(agent, "a", null, questions(), 1.0);
            Decisions.decide(agent, "a", null, questions(), Map.of("default", 1.0));
            Decisions.decideBatch(agent, List.of("a"), null, questions(), 1.0);
            agent.hooks().removeHook(end);
            router.hooks().addHook(end);
            Decisions.decide(router, "a", null, questions(), 1.0);
        }
        assertEquals(List.of(true, true, false, true), seen);
    }
}
