package com.convaiinnovations.laya;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;

import com.convaiinnovations.laya.hooks.Hook;
import com.convaiinnovations.laya.hooks.HookCall;
import com.convaiinnovations.laya.hooks.PredictContext;
import com.convaiinnovations.laya.lang.LanguageDetection;
import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.DynamicTest;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.TestFactory;
import org.junit.jupiter.api.io.TempDir;

/**
 * {@link Router#routeBatch}, {@code explain} and {@link Router.BatchDiagnostics} against
 * {@code laya.router}, recorded in {@code route_batch.json}.
 */
class RouterRouteBatchTest {

    @TempDir
    Path root;

    private static Map<String, Object> fixture() {
        return Fixtures.load("route_batch.json");
    }

    @SuppressWarnings("unchecked")
    private static Map<String, Object> map(Object value) {
        return (Map<String, Object>) value;
    }

    @SuppressWarnings("unchecked")
    private static List<Object> list(Object value) {
        return (List<Object>) value;
    }

    private static int number(Object value) {
        return ((Number) value).intValue();
    }

    private static byte[] bytes(Object values) {
        List<Object> list = list(values);
        byte[] out = new byte[list.size()];
        for (int i = 0; i < out.length; i++) {
            out[i] = (byte) number(list.get(i));
        }
        return out;
    }

    /** The recorded state: bytes leaves and non-string keys are tagged, as JSON has neither. */
    private static Object state(Map<String, Object> encoded) {
        if ("pairs".equals(encoded.get("kind"))) {
            Map<Object, Object> out = new LinkedHashMap<>();
            for (Object entry : list(encoded.get("value"))) {
                List<Object> pair = list(entry);
                String text = (String) pair.get(1);
                Object key = switch ((String) pair.get(0)) {
                    case "bool" -> Boolean.valueOf("True".equals(text));
                    case "int" -> integer(text);
                    default -> text;
                };
                out.put(key, pair.get(2));
            }
            return out;
        }
        Object value = encoded.get("value");
        if (value instanceof Map && map(value).get("raw") instanceof Map) {
            Map<String, Object> out = new LinkedHashMap<>(map(value));
            out.put("raw", bytes(map(out.get("raw")).get("bytes")));
            return out;
        }
        return value;
    }

    private static Object integer(String text) {
        java.math.BigInteger value = new java.math.BigInteger(text);
        return value.bitLength() < 64 ? (Object) value.longValue() : value;
    }

    private static void assertDetection(Object recorded, LanguageDetection.Analysis actual,
            String label) {
        if (recorded == null) {
            assertNull(actual, label);
            return;
        }
        Map<String, Object> expected = map(recorded);
        assertEquals(expected.get("script"), actual.script(), label);
        assertEquals(expected.get("language"), actual.language(), label);
        assertEquals(expected.get("is_english"), actual.english(), label);
        assertEquals(expected.get("language_undecided"), actual.languageUndecided(), label);
        assertEquals(expected.get("mixed_segment"), actual.mixedSegment(), label);
        assertEquals(((Number) expected.get("diacritic_rate")).doubleValue(),
                actual.diacriticRate(), label);
        assertEquals(((Number) expected.get("non_latin_fraction")).doubleValue(),
                actual.nonLatinFraction(), label);
        if (!expected.containsKey("diagnostic")) {
            assertNull(actual.diagnostic(), label);
            return;
        }
        Map<String, Object> diagnostic = map(expected.get("diagnostic"));
        assertEquals(diagnostic.get("stage"), actual.diagnostic().stage(), label);
        assertEquals(diagnostic.get("reason"), actual.diagnostic().reason(), label);
        LanguageDetection.DiagnosticSource source = actual.diagnostic().source();
        if (diagnostic.get("source") == null) {
            assertNull(source, label);
            return;
        }
        Map<String, Object> from = map(diagnostic.get("source"));
        assertEquals(number(from.get("leaf_index")), source.leafIndex(), label);
        assertEquals(number(from.get("line")), source.line(), label);
        List<Object> path = from.get("path") == null ? null : list(from.get("path")).stream()
                .map(step -> step instanceof Number n ? (Object) n.longValue() : step)
                .toList();
        assertEquals(path, source.path(), label);
    }

    @TestFactory
    @DisplayName("route with explain reports the reference's detection and diagnostic")
    List<DynamicTest> explain() {
        Router router = Router.withDefaults();
        List<DynamicTest> tests = new ArrayList<>();
        for (Object item : list(fixture().get("explain"))) {
            Map<String, Object> recorded = map(item);
            String name = (String) recorded.get("name");
            tests.add(DynamicTest.dynamicTest(name, () -> {
                Object state = state(map(recorded.get("state")));
                Router.RouteDecision decision = router.route(state, null, null, null, true);
                assertEquals(recorded.get("model"), decision.modelName());
                assertEquals(recorded.get("reason"), decision.reason());
                assertDetection(recorded.get("detection"), decision.detection(), name);

                Router.RouteDecision plain = router.route(state);
                assertNull(plain.detection().diagnostic(), "explain is off by default");
                assertEquals(decision.reason(), plain.reason());
            }));
        }
        return tests;
    }

    private static Router.Request request(Map<String, Object> recorded) {
        Map<String, Question> questions = new LinkedHashMap<>();
        map(recorded.get("questions")).keySet().forEach(
                id -> questions.put(id, Question.noul("Is `message` about " + id + "?")));
        Router.RouteOptions options = Router.RouteOptions.none()
                .model((String) recorded.get("model"))
                .task((String) recorded.get("task"))
                .lang((String) recorded.get("lang"));
        if (recorded.get("lang_guess") != null) {
            options = options.langGuess(
                    Router.LanguageHint.of((String) recorded.get("lang_guess")));
        }
        return Router.Request.of(recorded.get("state"), questions).options(options);
    }

    @TestFactory
    @DisplayName("routeBatch decides, orders and announces as route_batch, loading nothing")
    List<DynamicTest> batches() {
        List<DynamicTest> tests = new ArrayList<>();
        for (Object item : list(fixture().get("batches"))) {
            Map<String, Object> recorded = map(item);
            tests.add(DynamicTest.dynamicTest((String) recorded.get("name"), () -> {
                Map<String, Object> settings = map(recorded.get("options"));
                Router.Builder builder = Router.builder().agents(which -> {
                    throw new AssertionError("routeBatch loaded " + which);
                });
                if (settings.get("auto_task_detection") != null) {
                    builder.autoTaskDetection((Boolean) settings.get("auto_task_detection"));
                }
                if (settings.get("default") != null) {
                    builder.defaultModel((String) settings.get("default"));
                }
                if (settings.get("lang_guess") != null) {
                    builder.langGuess(
                            Router.LanguageHint.of((String) settings.get("lang_guess")));
                }
                Router router = builder.build();
                List<String> events = new ArrayList<>();
                router.hooks().addHook(new Hook() {
                    @Override
                    public void onRoute(PredictContext ctx) {
                        events.add(ctx.decision().modelName());
                    }
                });
                List<Router.Request> requests = list(recorded.get("requests")).stream()
                        .map(one -> request(map(one))).toList();

                List<Router.RouteDecision> decisions = router.routeBatch(requests,
                        HookCall.none(), (Boolean) recorded.get("explain"));

                assertEquals(list(recorded.get("on_route")), events);
                List<Object> expected = list(recorded.get("decisions"));
                assertEquals(expected.size(), decisions.size());
                for (int i = 0; i < expected.size(); i++) {
                    Map<String, Object> want = map(expected.get(i));
                    Router.RouteDecision got = decisions.get(i);
                    String label = "request " + i;
                    assertEquals(want.get("model"), got.modelName(), label);
                    assertEquals(want.get("repo"), got.repo(), label);
                    assertEquals(want.get("reason"), got.reason(), label);
                    assertEquals(want.get("workflow"), got.workflow(), label);
                    assertDetection(want.get("detection"), got.detection(), label);
                }
            }));
        }
        return tests;
    }

    private Router attached() throws IOException {
        TinyCheckpoint.write(root, 64, 32);
        Router router = Router.builder().maxLoaded(3).build();
        for (String name : List.of("english", "multilingual")) {
            router.attach(name, TinyCheckpoint.agent(root, new TinyCheckpoint.RecordingSession()));
        }
        return router;
    }

    private static Router.Request named(String model, String id, int index) {
        return Router.Request.of("state " + index, Map.of(id, Question.noul("Is it " + id + "?")))
                .options(Router.RouteOptions.none().model(model));
    }

    @TestFactory
    @DisplayName("predictBatch reports the sort_by_length outcome the reference reports")
    List<DynamicTest> diagnostics() {
        List<DynamicTest> tests = new ArrayList<>();
        for (Object item : list(fixture().get("diagnostics"))) {
            Map<String, Object> recorded = map(item);
            tests.add(DynamicTest.dynamicTest((String) recorded.get("name"), () -> {
                List<Router.Request> requests = new ArrayList<>();
                List<Object> skipped = new ArrayList<>();
                for (Object entry : list(recorded.get("groups"))) {
                    List<Object> group = list(entry);
                    for (int n = 0; n < number(group.get(2)); n++) {
                        Router.Request request = named((String) group.get(0),
                                (String) group.get(1), requests.size());
                        if (n < number(group.get(3))) {
                            skipped.add(request.state());
                        }
                        requests.add(request);
                    }
                }
                Prediction stub = new Prediction("stub", Map.of(),
                        new Usage(1, 0, 1, 0, false, List.of(), Map.of()));
                HookCall call = HookCall.none().onStart(ctx -> {
                    if (skipped.contains(ctx.states().get(0))) {
                        ctx.skip(List.of(stub));
                    }
                });
                Integer batchSize = recorded.get("batch_size") == null
                        ? null : number(recorded.get("batch_size"));
                Router.BatchDiagnostics diagnostics = new Router.BatchDiagnostics();
                try (Router router = attached()) {
                    router.predictBatch(requests, batchSize == null ? 0 : batchSize,
                            (Boolean) recorded.get("sort_by_length"), null, call, diagnostics);
                }

                Router.SortByLengthReport expected = null;
                if (recorded.get("report") != null) {
                    Map<String, Object> report = map(recorded.get("report"));
                    expected = new Router.SortByLengthReport(number(report.get("groups")),
                            number(report.get("reordered")),
                            report.get("smallest") == null ? null : number(report.get("smallest")),
                            report.get("largest") == null ? null : number(report.get("largest")));
                }
                assertEquals(expected, diagnostics.sortByLength());
            }));
        }
        return tests;
    }

    @Test
    @DisplayName("a call that writes no report leaves the earlier one in place")
    void diagnosticsAreLeftUntouched() throws IOException {
        Router.BatchDiagnostics diagnostics = new Router.BatchDiagnostics();
        List<Router.Request> requests = List.of(named("english", "a", 0));
        try (Router router = attached()) {
            router.predictBatch(requests, 0, true, null, null, diagnostics);
            Router.SortByLengthReport first = diagnostics.sortByLength();
            assertEquals(new Router.SortByLengthReport(1, 0, 1, 1), first);

            router.predictBatch(requests, 0, false, null, null, diagnostics);
            router.predictBatch(List.of(), 0, true, null, null, diagnostics);
            // The first checkpoint answers, the second one's end hook then fails the call.
            HookCall failing = HookCall.none().raiseErrors(true).onEnd(ctx -> {
                if ("multilingual".equals(ctx.model())) {
                    throw new IllegalStateException("end");
                }
            });
            assertThrows(IllegalStateException.class, () -> router.predictBatch(
                    List.of(named("english", "a", 0), named("english", "a", 1),
                            named("multilingual", "a", 2)), 0, true, null, failing,
                    diagnostics));

            assertEquals(first, diagnostics.sortByLength());
        }
    }

    @Test
    @DisplayName("a null request fails after the ones before it were routed")
    void nullRequest() {
        Router router = Router.withDefaults();
        List<String> events = new ArrayList<>();
        HookCall call = HookCall.of(new Hook() {
            @Override
            public void onRoute(PredictContext ctx) {
                events.add(ctx.decision().modelName());
            }
        });

        IllegalArgumentException refused = assertThrows(IllegalArgumentException.class,
                () -> router.routeBatch(Arrays.asList(named("ml", "a", 0), null), call));

        assertEquals("request 1 is null", refused.getMessage());
        assertEquals(List.of("multilingual"), events);
    }

    @Test
    @DisplayName("a registered name is routed, and every request sees the call's starting hooks")
    void registeredNamesAndOneHookSnapshot() {
        Router router = Router.builder().register("papers", "org/papers").build();
        List<String> late = new ArrayList<>();
        router.hooks().addHook(new Hook() {
            @Override
            public void onRoute(PredictContext ctx) {
                router.hooks().addHook(new Hook() {
                    @Override
                    public void onRoute(PredictContext inner) {
                        late.add(inner.decision().modelName());
                    }
                });
            }
        });

        List<Router.RouteDecision> decisions = router.routeBatch(
                List.of(named("papers", "a", 0), named("papers", "a", 1)));

        assertEquals(List.of("papers", "papers"),
                decisions.stream().map(Router.RouteDecision::modelName).toList());
        assertEquals("org/papers", decisions.get(0).repo());
        assertEquals(List.of(), late);
    }
}
