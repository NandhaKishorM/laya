package com.convaiinnovations.laya;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.convaiinnovations.laya.hooks.Hook;
import com.convaiinnovations.laya.hooks.HookCall;
import com.convaiinnovations.laya.hooks.PredictContext;
import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/** A registered name through predict, predictLong, predictBatch and route with per-call hooks. */
class RouterRegisteredPredictTest {

    private static final String STATE = "the invoice was billed twice this month. ".repeat(8);

    @TempDir
    Path root;

    private final TinyCheckpoint.RecordingSession session = new TinyCheckpoint.RecordingSession();
    private final List<String> events = new ArrayList<>();

    private final Hook trace = new Hook() {
        @Override
        public void onRoute(PredictContext ctx) {
            events.add("route " + ctx.decision().modelName());
        }

        @Override
        public void onPredictStart(PredictContext ctx) {
            events.add("start " + ctx.model());
        }

        @Override
        public void onPredictEnd(PredictContext ctx) {
            events.add("end " + ctx.model());
        }
    };

    private final Router.RouteOptions papers = Router.RouteOptions.none().model("papers");

    @BeforeEach
    void checkpoint() throws IOException {
        TinyCheckpoint.write(root, 64, 32);
    }

    /** No stock factory, so anything but the registered checkpoint cannot load. */
    private Router router() {
        return Router.builder()
                .registeredAgents((name, source) -> TinyCheckpoint.agent(root, session))
                .register("papers", "acme/papers")
                .defaultModel("papers")
                .build();
    }

    private static Map<String, Question> questions() {
        Map<String, Question> asked = new LinkedHashMap<>();
        asked.put("urgent", Question.noul("Urgent?"));
        return asked;
    }

    @Test
    @DisplayName("route and predict with a per-call hook and a threshold serve a registered name")
    void predicts() {
        try (Router router = router()) {
            HookCall call = HookCall.of(trace);
            Router.RouteDecision decision = router.route(STATE, questions(), papers, call);
            assertNull(decision.model());
            assertEquals(List.of("route papers"), events);

            events.clear();
            Prediction answered = router.predict(STATE, questions(), papers,
                    MinConfidence.of(1.0), call);
            assertTrue(answered.gate().isPresent());
            assertEquals(List.of("route papers", "start papers", "end papers"), events);

            events.clear();
            assertEquals(answered, router.predict(decision, STATE, questions(),
                    MinConfidence.of(1.0), call));
            assertEquals(List.of("start papers", "end papers"), events);

            // No hook anywhere: the other path through predict.
            assertEquals(answered, router.predict(STATE, questions(), papers,
                    MinConfidence.of(1.0)));
            assertFalse(router.predict(STATE, questions(), papers).gate().isPresent());
        }
    }

    @Test
    @DisplayName("predictLong scans a registered checkpoint, with and without a per-call hook")
    void predictsLong() {
        try (Router router = router()) {
            LongPrediction plain = router.predictLong(STATE, questions(), papers);
            assertTrue(plain.usage().windows() > 1, plain.usage().toString());
            assertEquals(plain, router.predictLong(STATE, questions(), papers, null, null,
                    "auto", 0, HookCall.of(trace)));
            assertEquals(List.of("route papers", "start papers", "end papers"), events);

            events.clear();
            Router.RouteDecision decision = router.route(STATE, questions(), papers);
            assertEquals(plain, router.predictLong(decision, STATE, questions(), null, null,
                    "auto", 0, HookCall.of(trace)));
            assertEquals(List.of("start papers", "end papers"), events);
        }
    }

    @Test
    @DisplayName("both predictBatch forms serve a registered name, gated, with a per-call hook")
    void predictsBatch() {
        try (Router router = router()) {
            List<String> states = List.of("billed twice", "billed once");
            List<Prediction> plain = router.predictBatch(states, questions(), papers,
                    MinConfidence.of(1.0));
            assertTrue(plain.stream().allMatch(one -> one.gate().isPresent()));

            HookCall call = HookCall.of(trace);
            assertEquals(plain, router.predictBatch(states, questions(), papers,
                    MinConfidence.of(1.0), call));
            assertEquals(List.of("route papers", "route papers", "start papers", "start papers",
                    "end papers", "end papers"), events);

            events.clear();
            List<Router.Request> requests = states.stream()
                    .map(state -> new Router.Request(state, questions(), papers, null, null))
                    .toList();
            assertEquals(plain, router.predictBatch(requests, 1, true, MinConfidence.of(1.0),
                    call));
            assertEquals(6, events.size());
            assertTrue(events.stream().allMatch(one -> one.endsWith(" papers")),
                    events.toString());
        }
    }
}
