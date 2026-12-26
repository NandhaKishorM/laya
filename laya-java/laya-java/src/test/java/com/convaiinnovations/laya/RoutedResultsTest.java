package com.convaiinnovations.laya;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.convaiinnovations.laya.hooks.Hook;
import com.convaiinnovations.laya.hooks.HookCall;
import com.convaiinnovations.laya.hooks.PredictContext;
import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/** The {@code routing} block on {@link Router} results, against {@code routed_results.json}. */
@SuppressWarnings("unchecked")
final class RoutedResultsTest {

    /** A routing block a hook put there itself, which some paths keep and others replace. */
    private static final Router.RouteDecision OWN =
            new Router.RouteDecision(null, null, "own", null, null, "own");

    private static final Router.RouteOptions PINNED = Router.RouteOptions.none().model("english");

    private final Map<String, Question> questions =
            Map.of("urgent", Question.noul("Is this urgent?"));

    @TempDir
    Path root;

    private Agent agent;
    private Router router;

    @BeforeEach
    void open() throws IOException {
        TinyCheckpoint.write(root, 512, 192);
        agent = TinyCheckpoint.agent(root, new TinyCheckpoint.RecordingSession());
        router = Router.builder().build();
        router.attach("english", agent);
    }

    @Test
    @DisplayName("predict, predictLong and predictBatch carry the routing the reference does")
    void scenarios() {
        Map<String, Object> expected =
                (Map<String, Object>) Fixtures.load("routed_results.json").get("scenarios");
        List<String> checked = new ArrayList<>();
        for (boolean own : new boolean[] {false, true}) {
            String suffix = own ? "-own" : "";
            Hook ownResult = new Hook() {
                @Override
                public void onPredictEnd(PredictContext ctx) {
                    ctx.results(ctx.results().stream().map(r -> routed(r, OWN)).toList());
                }
            };
            if (own) {
                agent.hooks().addHook(ownResult);
            }
            List<Object> seen = new ArrayList<>();
            check(expected, checked, "predict" + suffix, router.predict("hello", questions,
                    PINNED, null, HookCall.none().onEnd(
                            ctx -> seen.add(kept(ctx.results().get(0).routing())))).routing());
            assertEquals(expected.get("predict-end-hook" + suffix), seen.get(0));
            checked.add("predict-end-hook" + suffix);
            // Without a hook at all: the path that composes none.
            assertEquals(expected.get("predict"),
                    own ? expected.get("predict")
                            : kept(router.predict("hello", questions, PINNED).routing()));
            check(expected, checked, "long" + suffix,
                    router.predictLong("hello", questions, PINNED).routing());
            check(expected, checked, "batch" + suffix,
                    router.predictBatch(List.of(request())).get(0).routing());
            if (own) {
                agent.hooks().removeHook(ownResult);
            }
            HookCall skip = HookCall.none().onStart(ctx -> {
                Prediction answer = new Prediction(Prediction.MODEL, Map.of(),
                        new Usage(1, 0, 0, 0, false, List.of(), Map.of()));
                ctx.skip(List.of(own ? routed(answer, OWN) : answer));
            });
            check(expected, checked, "skip" + suffix,
                    router.predict("hello", questions, PINNED, null, skip).routing());
            check(expected, checked, "long-skip" + suffix, router.predictLong("hello",
                    questions, PINNED, null, null, "auto", 0, skip).routing());
            check(expected, checked, "batch-skip" + suffix, router.predictBatch(
                    List.of(request()), 0, false, null, skip).get(0).routing());
        }
        assertEquals(expected.keySet(), java.util.Set.copyOf(checked));
    }

    @Test
    @DisplayName("a scan of several windows carries the routing, and the gate keeps it")
    void splitScanAndGate() {
        Object expected = ((Map<String, Object>) Fixtures.load("routed_results.json")
                .get("scenarios")).get("long");
        LongPrediction scan = router.predictLong("word ".repeat(400), questions, PINNED);
        assertTrue(scan.usage().windows() > 1);
        assertEquals(expected, kept(scan.routing()));
        Prediction gated = router.predict("hello", questions, PINNED, MinConfidence.of(0.5));
        assertTrue(gated.gate().isPresent());
        assertEquals(expected, kept(gated.routing()));
        assertTrue(agent.predict("hello", questions).routing().isEmpty());
    }

    @Test
    @DisplayName("Router.decide and decideBatch forward the routing arguments and budgets")
    void decide() {
        Map<String, Object> fixture = Fixtures.load("routed_results.json");
        Map<String, Object> schema = Map.of("type", "object",
                "properties", Map.of("urgent", Map.of("type", "boolean")));
        List<String> budgets = new ArrayList<>();
        agent.hooks().addHook(new Hook() {
            @Override
            public void onPredictStart(PredictContext ctx) {
                budgets.add(ctx.states().size() + " " + ctx.maxLen() + " " + ctx.headMaxLen());
            }
        });

        Map<String, Object> single = (Map<String, Object>) fixture.get("decide");
        Decisions.Decision decision = router.decide("hello", schema, null, null, PINNED, null,
                300, 100);
        assertEquals(received(single), budgets);
        assertEquals(single.get("routing"), kept(decision.routing()));

        budgets.clear();
        Map<String, Object> batch = (Map<String, Object>) fixture.get("decide_batch");
        List<Decisions.Decision> decisions = router.decideBatch(List.of("one", "two"), schema,
                null, null, PINNED, 0, false, null, 300, 100);
        assertEquals(received(batch), budgets);
        assertEquals(batch.get("routing"),
                decisions.stream().map(d -> kept(d.routing())).toList());
    }

    private static List<String> received(Map<String, Object> recorded) {
        return ((List<Map<String, Object>>) recorded.get("received")).stream()
                .map(call -> call.getOrDefault("states", 1) + " " + call.get("max_len") + " "
                        + call.get("head_max_len"))
                .toList();
    }

    private Router.Request request() {
        return Router.Request.of("hello", questions).options(PINNED);
    }

    private static Prediction routed(Prediction result, Router.RouteDecision routing) {
        return new Prediction(result.model(), result.answers(), result.usage(),
                result.reliability(), result.gate(), Optional.of(routing));
    }

    private static void check(Map<String, Object> expected, List<String> checked, String name,
            Optional<Router.RouteDecision> routing) {
        assertEquals(expected.get(name), kept(routing), name);
        checked.add(name);
    }

    private static Object kept(Optional<Router.RouteDecision> routing) {
        Router.RouteDecision decision = routing.orElseThrow();
        if (decision == OWN) {
            return "own";
        }
        return Map.of("model", decision.modelName(), "repo", decision.repo(),
                "reason", decision.reason());
    }
}
