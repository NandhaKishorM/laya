package com.convaiinnovations.laya;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.convaiinnovations.laya.Router.Checkpoint;
import com.convaiinnovations.laya.Router.Request;
import com.convaiinnovations.laya.Router.RouteDecision;
import com.convaiinnovations.laya.Router.RouteOptions;
import com.convaiinnovations.laya.hooks.Hook;
import com.convaiinnovations.laya.hooks.HookCall;
import com.convaiinnovations.laya.hooks.HookRegistry;
import com.convaiinnovations.laya.hooks.Hooks;
import com.convaiinnovations.laya.hooks.PredictContext;
import java.io.IOException;
import java.nio.file.Path;
import java.time.Duration;
import java.util.ArrayList;
import java.util.EnumMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/** {@link Router} hooks as the reference runs them. */
class RouterHookParityTest {

    private static final String STATE = "refund my card ".repeat(20);

    @TempDir
    Path root;

    private final Map<Checkpoint, TinyCheckpoint.RecordingSession> sessions =
            new EnumMap<>(Checkpoint.class);

    @BeforeEach
    void checkpoint() throws IOException {
        TinyCheckpoint.write(root, 64, 32);
    }

    private Router router() throws IOException {
        Router router = Router.builder().maxLoaded(3).build();
        for (Checkpoint checkpoint : Checkpoint.values()) {
            TinyCheckpoint.RecordingSession session = new TinyCheckpoint.RecordingSession();
            sessions.put(checkpoint, session);
            router.attach(checkpoint.wireName(), TinyCheckpoint.agent(root, session));
        }
        return router;
    }

    private int calls(Checkpoint checkpoint) {
        return sessions.get(checkpoint).batches.size();
    }

    private static Map<String, Question> questions() {
        Map<String, Question> asked = new LinkedHashMap<>();
        asked.put("urgent", Question.noul("Does this need a human to look at it today?"));
        return asked;
    }

    private static final RouteOptions ENGLISH = RouteOptions.none().model("english");

    /** A replacement naming the checkpoint by an alias, as a hook may. */
    private static final RouteDecision PINNED =
            new RouteDecision(null, null, "pinned by a hook", null, null, "ml");

    private static final class Pin implements Hook {

        final List<String> seen = new ArrayList<>();

        @Override
        public void onRoute(PredictContext ctx) {
            seen.add("route " + ctx.states() + " " + ctx.questions().keySet() + " " + ctx.model()
                    + " " + ctx.decision().modelName() + " " + (ctx.router() != null));
            ctx.decision(PINNED);
        }

        @Override
        public void onPredictStart(PredictContext ctx) {
            seen.add("start " + ctx.model() + " " + ctx.decision().reason());
        }

        @Override
        public void onPredictEnd(PredictContext ctx) {
            seen.add("end " + ctx.model() + " " + ctx.decision().reason());
        }
    }

    @Test
    @DisplayName("on_route sees the call and its replacement is what route and routeBatch return")
    void routeReplaced() {
        Router router = Router.withDefaults();
        Pin pin = new Pin();
        assertSame(PINNED, router.route("hi", questions(), ENGLISH, HookCall.of(pin)));
        assertSame(PINNED, router.routeBatch(
                List.of(Request.of("yo", questions()).options(ENGLISH)), HookCall.of(pin)).get(0));
        assertEquals(List.of("route [hi] [urgent] null english true",
                "route [yo] [urgent] null english true"), pin.seen);
    }

    @Test
    @DisplayName("on_route gets a state and questions even when route was given none")
    void routeWithoutQuestions() {
        List<String> seen = new ArrayList<>();
        Router.withDefaults().route(null, null, ENGLISH, HookCall.of(new Hook() {
            @Override
            public void onRoute(PredictContext ctx) {
                seen.add(ctx.states().size() + " " + ctx.states().get(0) + " " + ctx.questions());
            }
        }));
        assertEquals(List.of("1 null {}"), seen);
    }

    @Test
    @DisplayName("predict and predictLong run on the replaced decision's checkpoint")
    void predictUsesReplacement() throws IOException {
        try (Router router = router()) {
            Pin pin = new Pin();
            router.predict(STATE, questions(), ENGLISH, null, HookCall.of(pin));
            assertEquals(0, calls(Checkpoint.ENGLISH));
            assertEquals(1, calls(Checkpoint.MULTILINGUAL));
            // As the reference, predict's context names the checkpoint as the hook did.
            assertEquals(List.of("start ml pinned by a hook", "end ml pinned by a hook"),
                    pin.seen.subList(1, 3));

            router.predictLong(STATE, questions(), ENGLISH, null, null, "auto", 0,
                    HookCall.of(pin));
            assertEquals(0, calls(Checkpoint.ENGLISH));
            assertTrue(calls(Checkpoint.MULTILINGUAL) > 1);
        }
    }

    @Test
    @DisplayName("predictBatch groups on the replaced decision, resolved")
    void predictBatchUsesReplacement() throws IOException {
        try (Router router = router()) {
            Pin pin = new Pin();
            router.predictBatch(List.of(
                    Request.of("a", questions()).options(ENGLISH),
                    Request.of("b", questions()).options(RouteOptions.none().model("ml"))),
                    0, false, null, HookCall.of(pin));
            assertEquals(0, calls(Checkpoint.ENGLISH));
            assertEquals(1, calls(Checkpoint.MULTILINGUAL));
            assertEquals("start multilingual pinned by a hook", pin.seen.get(2));
        }
    }

    private Prediction predictWith(Router router, Integer maxLen, Integer headMaxLen) {
        return router.predict(STATE, questions(), ENGLISH, null,
                HookCall.of(Hooks.onPredictStart(ctx -> {
                    ctx.maxLen(maxLen);
                    ctx.headMaxLen(headMaxLen);
                })));
    }

    @Test
    @DisplayName("predict applies a start hook's maxLen and headMaxLen, as predictBatch does")
    void predictAppliesBudgets() throws IOException {
        try (Router router = router()) {
            Prediction full = router.predict(STATE, questions(), ENGLISH);
            Request request = Request.of(STATE, questions()).options(ENGLISH);
            for (Request budgeted : List.of(request.maxLen(40), request.headMaxLen(8))) {
                Prediction expected = router.predictBatch(List.of(budgeted)).get(0);
                assertNotEquals(full.usage(), expected.usage());
                assertEquals(expected,
                        predictWith(router, budgeted.maxLen(), budgeted.headMaxLen()));
            }
        }
    }

    /** The reference's refusal of a value, from the recorded fixture. */
    private static String refusal(String input) {
        for (Object raw : (List<?>) Fixtures.load("hooks.json").get("timeouts")) {
            Map<?, ?> one = (Map<?, ?>) raw;
            if (input.equals(one.get("input"))) {
                assertNotNull(one.get("error"));
                return (String) one.get("error");
            }
        }
        throw new AssertionError("no recorded timeout " + input);
    }

    @Test
    @DisplayName("a bad hooks_timeout has the reference's text")
    void timeoutText() {
        assertEquals(refusal("0.0"), assertThrows(IllegalArgumentException.class,
                () -> Hooks.validateTimeout(Duration.ZERO)).getMessage());
        assertEquals(refusal("-0.5"), assertThrows(IllegalArgumentException.class,
                () -> new HookRegistry().timeout(Duration.ofMillis(-500))).getMessage());
    }

    @Test
    @DisplayName("a bad per-call timeout is refused by the call, where the reference refuses it")
    void timeoutRefusedByTheCall() throws IOException {
        HookCall zero = HookCall.none().timeout(Duration.ZERO);
        String text = refusal("0.0");
        RouteOptions unknown = RouteOptions.none().model("nope");
        try (Router router = router()) {
            // route routes first, so a routing error is the one reported.
            assertTrue(assertThrows(IllegalArgumentException.class,
                    () -> router.route("a", questions(), unknown, zero))
                    .getMessage().startsWith("unknown model"));
            // predict refuses it before routing.
            assertEquals(text, assertThrows(IllegalArgumentException.class,
                    () -> router.predict("a", questions(), unknown, null, zero)).getMessage());
            // An empty batch returns before looking at it.
            assertEquals(List.of(), router.routeBatch(List.of(), zero));
            assertEquals(List.of(), router.predictBatch(List.of(), 0, false, null, zero));
            for (Runnable call : List.<Runnable>of(
                    () -> router.route("a", questions(), ENGLISH, zero),
                    () -> router.routeBatch(List.of(Request.of("a", questions())), zero),
                    () -> router.predict("a", questions(), ENGLISH, null, zero),
                    () -> router.predictLong("a", questions(), ENGLISH, null, null, "auto", 0,
                            zero),
                    () -> router.predictBatch(List.of(Request.of("a", questions())), 0, false,
                            null, zero))) {
                assertEquals(text, assertThrows(IllegalArgumentException.class, call::run)
                        .getMessage());
            }
            assertEquals(0, calls(Checkpoint.ENGLISH));
        }
    }

    private static final class Failures implements Hook {

        final List<String> events = new ArrayList<>();

        @Override
        public void onError(PredictContext ctx) {
            events.add("error");
        }

        @Override
        public void onPredictEnd(PredictContext ctx) {
            events.add("end");
        }
    }

    @Test
    @DisplayName("predictBatch reports neither a routing nor a load failure to the predict hooks")
    void batchFailuresReachNoPredictHook() {
        Failures failures = new Failures();
        try (Router router = Router.builder().agents(which -> {
            throw new IOException("no weights");
        }).build()) {
            router.hooks().addHook(failures);
            assertThrows(RuntimeException.class, () -> router.predictBatch(
                    List.of(Request.of("a", questions()).options(ENGLISH))));
            assertThrows(IllegalArgumentException.class, () -> router.predictBatch(List.of(
                    Request.of("a", questions())
                            .options(RouteOptions.none().model("nope")))));
            assertEquals(List.of(), failures.events);
        }
    }

    @Test
    @DisplayName("a load failure in predict shows the decision to the error and end hooks")
    void predictLoadFailureKeepsTheDecision() {
        List<String> seen = new ArrayList<>();
        try (Router router = Router.builder().agents(which -> {
            throw new IOException("no weights");
        }).build()) {
            router.hooks().addHook(new Hook() {
                @Override
                public void onError(PredictContext ctx) {
                    seen.add("error " + ctx.decision().modelName());
                }

                @Override
                public void onPredictEnd(PredictContext ctx) {
                    seen.add("end " + ctx.decision().modelName());
                }
            });
            assertThrows(RuntimeException.class,
                    () -> router.predict("a", questions(), ENGLISH));
            assertEquals(List.of("error english", "end english"), seen);
        }
    }

    @Test
    @DisplayName("predictBatch composes the predict hooks after every request is routed")
    void batchComposesAfterRouting() throws IOException {
        Failures late = new Failures();
        try (Router router = router()) {
            router.hooks().addHook(new Hook() {
                @Override
                public void onRoute(PredictContext ctx) {
                    router.hooks().addHook(late);
                }
            });
            router.predictBatch(List.of(Request.of("a", questions()).options(ENGLISH)));
            assertEquals(List.of("end"), late.events);
        }
    }

    @Test
    @DisplayName("an on_route hook that leaves no decision fails predict and predictBatch")
    void noDecisionLeft() throws IOException {
        Hook clear = new Hook() {
            @Override
            public void onRoute(PredictContext ctx) {
                ctx.decision(null);
            }
        };
        try (Router router = router()) {
            assertNull(router.route("a", questions(), ENGLISH, HookCall.of(clear)));
            router.hooks().addHook(clear);
            assertThrows(RuntimeException.class,
                    () -> router.predict("a", questions(), ENGLISH));
            assertThrows(IllegalStateException.class, () -> router.predictBatch(
                    List.of(Request.of("a", questions()).options(ENGLISH))));
        }
    }
}
