package com.convaiinnovations.laya;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.convaiinnovations.laya.hooks.Hook;
import com.convaiinnovations.laya.hooks.HookCall;
import com.convaiinnovations.laya.hooks.Hooks;
import com.convaiinnovations.laya.hooks.PredictContext;
import java.io.IOException;
import java.nio.file.Path;
import java.time.Duration;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CountDownLatch;
import java.util.function.Consumer;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/** The per-call {@link HookCall} on {@link Router}'s routing and predicting methods. */
class RouterCallHooksTest {

    private static final String TEXT = "the invoice was billed twice this month";

    @TempDir
    Path root;

    private final List<String> events = new ArrayList<>();
    private final List<TinyCheckpoint.RecordingSession> sessions = new ArrayList<>();

    @BeforeEach
    void checkpoint() throws IOException {
        TinyCheckpoint.write(root, 64, 32);
    }

    private Router router() {
        return Router.builder().maxLoaded(2).agents(which -> {
            TinyCheckpoint.RecordingSession session = new TinyCheckpoint.RecordingSession();
            sessions.add(session);
            return TinyCheckpoint.agent(root, session);
        }).build();
    }

    private static Map<String, Question> questions() {
        Map<String, Question> asked = new LinkedHashMap<>();
        asked.put("urgent", Question.noul("Urgent?"));
        return asked;
    }

    private Hook trace(String name) {
        return new Hook() {
            @Override
            public void onRoute(PredictContext ctx) {
                events.add(name + ":route");
            }

            @Override
            public void onLoad(PredictContext ctx) {
                events.add(name + ":load");
            }

            @Override
            public void onPredictStart(PredictContext ctx) {
                events.add(name + ":start");
            }

            @Override
            public void onPredictEnd(PredictContext ctx) {
                events.add(name + ":end");
            }

            @Override
            public void onError(PredictContext ctx) {
                events.add(name + ":error");
            }
        };
    }

    private HookCall traced() {
        return HookCall.of(trace("call"))
                .onStart(ctx -> events.add("callback:start"))
                .onEnd(ctx -> events.add("callback:end"));
    }

    private static final List<String> PAIR = List.of("global:start", "installed:start",
            "call:start", "callback:start", "global:end", "installed:end", "call:end",
            "callback:end");

    private static final List<String> ROUTE =
            List.of("global:route", "installed:route", "call:route");

    private static List<String> join(List<String> first, List<String> second) {
        List<String> all = new ArrayList<>(first);
        all.addAll(second);
        return all;
    }

    /** The events of one call, loads aside: those depend on what is already resident. */
    private List<String> during(Runnable call) {
        events.clear();
        call.run();
        return events.stream().filter(one -> !one.endsWith(":load")).toList();
    }

    @Test
    @DisplayName("per-call hooks run after the defaults and installed ones, on every entry point")
    void composedOnEveryEntryPoint() {
        Hooks.setDefaultHooks(List.of(trace("global")));
        try (Router router = router()) {
            router.hooks().addHook(trace("installed"));
            Router.RouteOptions options = Router.RouteOptions.none();
            Router.RouteDecision decision = router.route(TEXT, questions());
            List<Router.Request> requests = List.of(Router.Request.of(TEXT, questions()));
            List<String> routed = join(ROUTE, PAIR);

            assertEquals(ROUTE,
                    during(() -> router.route(TEXT, questions(), options, traced())));
            assertEquals(routed, during(() -> router.predict(TEXT, questions(), options, null,
                    traced())));
            assertEquals(PAIR, during(() -> router.predict(decision, TEXT, questions(), null,
                    traced())));
            assertEquals(routed, during(() -> router.predictLong(TEXT, questions(), options,
                    null, null, "auto", 0, traced())));
            assertEquals(PAIR, during(() -> router.predictLong(decision, TEXT, questions(), null,
                    null, "auto", 0, traced())));
            assertEquals(routed, during(() -> router.predictBatch(List.of(TEXT), questions(),
                    options, null, traced())));
            assertEquals(routed, during(() -> router.predictBatch(requests, 0, false, null,
                    traced())));

            // Nothing of the call stays behind.
            assertEquals(List.of("global:route", "installed:route", "global:start",
                    "installed:start", "global:end", "installed:end"),
                    during(() -> router.predict(TEXT, questions())));
            assertEquals(1, router.hooks().hooks().size());
        } finally {
            Hooks.clearDefaultHooks();
        }
    }

    @Test
    @DisplayName("on_route inside predict is the call's too; on_load is the router's alone")
    void routeInsidePredict() {
        List<String> seen = new ArrayList<>();
        try (Router router = router()) {
            router.hooks().addHook(trace("installed"));
            router.predict(TEXT, questions(), Router.RouteOptions.none(), null,
                    HookCall.of(trace("call")).andThen(new Hook() {
                        @Override
                        public void onRoute(PredictContext ctx) {
                            seen.add(ctx.decision().modelName());
                        }
                    }));
            assertEquals(List.of("installed:route", "call:route", "installed:load",
                    "installed:start", "call:start", "installed:end", "call:end"), events);
            assertEquals(List.of(router.route(TEXT, questions()).model().wireName()), seen);
        }
    }

    private static Hook throwing(Consumer<PredictContext> at, boolean onRoute) {
        return new Hook() {
            @Override
            public void onRoute(PredictContext ctx) {
                if (onRoute) {
                    at.accept(ctx);
                }
            }

            @Override
            public void onPredictStart(PredictContext ctx) {
                if (!onRoute) {
                    at.accept(ctx);
                }
            }
        };
    }

    private static final Consumer<PredictContext> BOOM = ctx -> {
        throw new UnsupportedOperationException("boom");
    };

    @Test
    @DisplayName("a per-call raiseErrors overrides the router's for that call only")
    void raiseErrorsOverride() {
        try (Router router = router()) {
            Router.RouteOptions options = Router.RouteOptions.none();
            HookCall lenient = HookCall.none().raiseErrors(false);
            router.hooks().addHook(throwing(BOOM, true)).addHook(throwing(BOOM, false));
            router.route(TEXT, questions(), options, lenient);
            router.predict(TEXT, questions(), options, null, lenient);
            router.predictLong(TEXT, questions(), options, null, null, "auto", 0, lenient);
            router.predictBatch(List.of(TEXT), questions(), options, null, lenient);
            assertTrue(router.hooks().raiseErrors());
            assertThrows(UnsupportedOperationException.class,
                    () -> router.predict(TEXT, questions()));

            router.hooks().raiseErrors(false);
            HookCall strict = HookCall.none().raiseErrors(true);
            assertThrows(UnsupportedOperationException.class,
                    () -> router.route(TEXT, questions(), options, strict));
            assertThrows(UnsupportedOperationException.class,
                    () -> router.predictBatch(List.of(TEXT), questions(), options, null, strict));
            router.predict(TEXT, questions());
            assertTrue(!router.hooks().raiseErrors());
        }
    }

    @Test
    @DisplayName("a per-call timeout bounds on_route and the pair, and is not kept")
    void timeoutOverride() {
        CountDownLatch release = new CountDownLatch(1);
        Consumer<PredictContext> stuck = ctx -> {
            try {
                release.await();
            } catch (InterruptedException interrupted) {
                Thread.currentThread().interrupt();
            }
        };
        Duration installed = Duration.ofMinutes(5);
        HookCall hurried = HookCall.none().timeout(Duration.ofMillis(20));
        Router.RouteOptions options = Router.RouteOptions.none();
        try (Router router = router()) {
            router.hooks().timeout(installed);
            for (boolean onRoute : new boolean[] {true, false}) {
                Hook slow = throwing(stuck, onRoute);
                RuntimeException late = assertThrows(RuntimeException.class,
                        () -> router.predict(TEXT, questions(), options, null,
                                hurried.andThen(slow)));
                assertTrue(late.getMessage().contains("exceeded 0.02s"), late.getMessage());
            }
            assertEquals(installed, router.hooks().timeout());
        } finally {
            release.countDown();
        }
    }

    @Test
    @DisplayName("a bad per-call timeout is refused by the call, before any hook or load")
    void badTimeout() {
        try (Router router = router()) {
            router.hooks().addHook(trace("installed"));
            IllegalArgumentException refused = assertThrows(IllegalArgumentException.class,
                    () -> router.route(TEXT, questions(), Router.RouteOptions.none(),
                            HookCall.none().timeout(Duration.ZERO)));
            assertEquals("hooks_timeout must be a positive finite number or None; got 0.0",
                    refused.getMessage());
            assertTrue(events.isEmpty());
            assertTrue(sessions.isEmpty());
        }
    }

    @Test
    @DisplayName("a routing failure reaches the call's hooks from predict and not from predictBatch")
    void routingFailure() {
        Router.RouteOptions unknown = Router.RouteOptions.none().model("nope");
        List<String> expected = List.of("call:error", "call:end", "callback:end");
        try (Router router = router()) {
            assertEquals(expected, during(() -> assertThrows(IllegalArgumentException.class,
                    () -> router.predict(TEXT, questions(), unknown, null, traced()))));
            assertEquals(List.of(), during(() -> assertThrows(IllegalArgumentException.class,
                    () -> router.predictBatch(List.of(TEXT), questions(), unknown, null,
                            traced()))));
            assertTrue(sessions.isEmpty());
        }
    }

    @Test
    @DisplayName("a per-call start hook rewrites or answers its batch's requests")
    void batchStartHooks() {
        try (Router router = router()) {
            Prediction cached = router.predict("cached", questions());
            int runs = sessions.get(0).batches.size();
            List<Prediction> out = router.predictBatch(List.of(TEXT, TEXT), questions(),
                    Router.RouteOptions.none(), null,
                    HookCall.of(Hooks.onPredictStart(ctx -> ctx.skip(List.of(cached)))));
            assertSame(cached, out.get(0));
            assertSame(cached, out.get(1));
            assertEquals(runs, sessions.get(0).batches.size());
        }
    }

    @Test
    @DisplayName("HookCall.none(), null and the old forms give the same answers")
    void noneIsUnchanged() {
        Router.RouteOptions options = Router.RouteOptions.none();
        try (Router router = router()) {
            Prediction plain = router.predict(TEXT, questions());
            assertEquals(plain, router.predict(TEXT, questions(), options, null,
                    HookCall.none()));
            assertEquals(plain, router.predict(TEXT, questions(), options, null, null));
            assertEquals(router.route(TEXT, questions()),
                    router.route(TEXT, questions(), options, null));
            assertNull(plain.gate().orElse(null));
            MinConfidence threshold = MinConfidence.of(0.99);
            assertEquals(router.predict(TEXT, questions(), options, threshold),
                    router.predict(TEXT, questions(), options, threshold, traced()));
            assertEquals(router.predictBatch(List.of(TEXT), questions(), options, threshold),
                    router.predictBatch(List.of(TEXT), questions(), options, threshold,
                            traced()));
        }
    }
}
