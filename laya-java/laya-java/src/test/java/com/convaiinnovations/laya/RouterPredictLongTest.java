package com.convaiinnovations.laya;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.convaiinnovations.laya.Router.Checkpoint;
import com.convaiinnovations.laya.hooks.Hook;
import com.convaiinnovations.laya.hooks.Hooks;
import com.convaiinnovations.laya.hooks.OptionStabilityHook;
import com.convaiinnovations.laya.hooks.OptionStabilityReport;
import com.convaiinnovations.laya.hooks.PredictContext;
import com.convaiinnovations.laya.sequence.Collator;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.EnumMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.function.Consumer;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/** {@link Router}'s {@code predictLong}: routed as {@code predict}, hooked around the scan. */
class RouterPredictLongTest {

    private static final String LONG = "the invoice was billed twice this month. ".repeat(8);
    private static final String FRENCH =
            "Bonjour, nous avons été facturés deux fois et je voudrais un remboursement. "
                    .repeat(3);

    @TempDir
    Path root;

    private final Map<Checkpoint, TinyCheckpoint.RecordingSession> sessions =
            new EnumMap<>(Checkpoint.class);
    private Consumer<Checkpoint> duringRun = checkpoint -> { };

    private static final Map<String, Object> FRENCH_OVERRIDES =
            Map.of("fr", Map.of("temperature", List.of(3.0, 3.0, 3.0)));

    @BeforeEach
    void checkpoint() throws IOException {
        TinyCheckpoint.write(root, 64, 32);
        // French has its own temperatures, so the language reaching the agent changes answers.
        Files.writeString(root.resolve("rl_agent_config.json"),
                "{\"max_len\": 64, \"head_max_len\": 32, \"temperature\": [1.0, 1.0, 1.0],"
                + " \"temperature_by_options\": {}}",
                StandardCharsets.UTF_8);
    }

    private Router router() {
        return Router.builder().maxLoaded(2).agents(which -> {
            TinyCheckpoint.RecordingSession session = new TinyCheckpoint.RecordingSession() {
                @Override
                public Output run(Collator.Batch batch) {
                    duringRun.accept(which);
                    return super.run(batch);
                }
            };
            sessions.put(which, session);
            return TinyCheckpoint.agent(root, session, FRENCH_OVERRIDES);
        }).build();
    }

    private Agent reference() throws IOException {
        return TinyCheckpoint.agent(root, new TinyCheckpoint.RecordingSession(), FRENCH_OVERRIDES);
    }

    private static Map<String, Question> questions() {
        Map<String, Question> asked = new LinkedHashMap<>();
        asked.put("urgent", Question.noul("Urgent?"));
        asked.put("angry", Question.noul("Angry?"));
        return asked;
    }

    private static final class Trace implements Hook {

        final List<String> events = new ArrayList<>();
        PredictContext last;

        private void note(String event, PredictContext ctx) {
            events.add(event);
            last = ctx;
        }

        @Override
        public void onRoute(PredictContext ctx) {
            note("route", ctx);
        }

        @Override
        public void onLoad(PredictContext ctx) {
            note("load", ctx);
        }

        @Override
        public void onPredictStart(PredictContext ctx) {
            note("start", ctx);
        }

        @Override
        public void onPredictEnd(PredictContext ctx) {
            note("end", ctx);
        }

        @Override
        public void onError(PredictContext ctx) {
            note("error", ctx);
        }
    }

    @Test
    @DisplayName("every window is scored and aggregated as the routed agent's predictLong does")
    void aggregatesLikeTheAgent() throws IOException {
        try (Router router = router(); Agent agent = reference()) {
            LongPrediction scan = router.predictLong(LONG, questions());
            Router.RouteDecision decision = router.route(LONG, questions());
            String language = decision.detection().language();
            assertEquals(agent.predictLong(LONG, questions(), null, null, language, 0),
                    bare(scan));
            assertEquals(Optional.of(decision), scan.routing());
            assertTrue(scan.usage().windows() > 1, scan.usage().toString());
            assertEquals(scan.usage().windows(), scan.window("urgent").orElseThrow().count());
            assertTrue(sessions.containsKey(decision.model()), "scanned where predict routes");
            assertEquals(scan, router.predictLong(decision, LONG, questions()));
        }
    }

    @Test
    @DisplayName("window, stride and batch size reach the scan")
    void forwardsSizing() throws IOException {
        try (Router router = router(); Agent agent = reference()) {
            LongPrediction scan = router.predictLong(LONG, questions(),
                    Router.RouteOptions.none().model("english"), 20, 10, "auto", 2);
            assertEquals(agent.predictLong(LONG, questions(), 20, 10, null, 2), bare(scan));
            assertTrue(sessions.get(Checkpoint.ENGLISH).batches.stream()
                    .allMatch(batch -> batch.rows() <= 2 * questions().size()));
            assertEquals(scan, router.predictLong(router.route(LONG, questions(),
                    Router.RouteOptions.none().model("english")), LONG, questions(), 20, 10,
                    "auto", 2));
        }
    }

    @Test
    @DisplayName("the detected language, or the caller's, selects the temperatures")
    void passesTheLanguage() throws IOException {
        try (Router router = router(); Agent agent = reference()) {
            LongPrediction detected = router.predictLong(FRENCH, questions());
            assertEquals("fr", router.route(FRENCH, questions()).detection().language());
            assertEquals(agent.predictLong(FRENCH, questions(), null, null, "fr", 0),
                    bare(detected));
            assertNotEquals(agent.predictLong(FRENCH, questions()), bare(detected));
            assertEquals(agent.predictLong(FRENCH, questions()), bare(router.predictLong(FRENCH,
                    questions(), Router.RouteOptions.none().lang("en")
                            .model("multilingual"))));
        }
    }

    @Test
    @DisplayName("one hook pair wraps the whole scan, after on_route and on_load")
    void hooksFireOnce() {
        Trace installed = new Trace();
        Trace global = new Trace();
        Hooks.setDefaultHooks(List.of(global));
        try (Router router = router()) {
            router.hooks().addHook(installed);
            LongPrediction scan = router.predictLong(LONG, questions());
            assertEquals(List.of("route", "load", "start", "end"), installed.events);
            assertEquals(1, global.events.stream().filter("start"::equals).count());
            assertEquals(1, global.events.stream().filter("end"::equals).count());
            Prediction seen = installed.last.results().get(0);
            assertSame(scan.answer("urgent"), seen.answer("urgent"));
            assertEquals(List.of("urgent", "angry"), List.copyOf(seen.answers().keySet()));
            assertEquals(scan.usage().inputTokens(), seen.usage().inputTokens());
            assertEquals(scan.usage().inputTokens(), installed.last.usage().inputTokens());
            assertEquals(scan.usage().truncatedWindows() > 0, seen.usage().truncated());
            assertTrue(installed.last.elapsedMs() != null);
            installed.events.clear();
            router.predictLong(LONG, questions());
            assertEquals(List.of("route", "start", "end"), installed.events);
        } finally {
            Hooks.clearDefaultHooks();
        }
    }

    @Test
    @DisplayName("a start hook that answers wins: nothing is scanned and no window is claimed")
    void skipWins() throws IOException {
        try (Router router = router(); Agent agent = reference()) {
            Prediction cached = agent.predict("cached", questions());
            router.hooks().addHook(Hooks.onPredictStart(ctx -> ctx.skip(List.of(cached))));
            // Not even the aggregate is checked: that is the agent's refusal, and it never runs.
            LongPrediction scan = router.predictLong(LONG, questions(),
                    Router.RouteOptions.none(), 0, 0, "max", 0);
            assertTrue(sessions.values().stream().allMatch(one -> one.batches.isEmpty()));
            assertSame(cached.answer("urgent"), scan.answer("urgent"));
            assertTrue(scan.window("urgent").isEmpty());
            assertEquals(0, scan.usage().windows());
            assertEquals(cached.usage().inputTokens(), scan.usage().inputTokens());
        }
    }

    @Test
    @DisplayName("a start hook's rewritten state and questions are what gets scanned")
    void rewriteWins() throws IOException {
        String rewritten = "please cancel the order today. ".repeat(6);
        Map<String, Question> other = Map.of("refund", Question.noul("Refund?"));
        try (Router router = router(); Agent agent = reference()) {
            router.hooks().addHook(Hooks.onPredictStart(ctx -> {
                ctx.states(List.of(rewritten));
                ctx.questions(other);
                ctx.maxLen(8);
            }));
            assertEquals(agent.predictLong(rewritten, other, null, null, "en", 0),
                    bare(router.predictLong(LONG, questions(),
                            Router.RouteOptions.none().lang("en"))));
        }
    }

    @Test
    @DisplayName("an end hook's edits are returned, and only untouched answers keep a window")
    void endHookEdits() {
        Answer replacement = new Answer.Noul(0.5, 0.5, 0.5, 0.5);
        try (Router router = router()) {
            LongPrediction plain = router.predictLong(LONG, questions());
            router.hooks().addHook(Hooks.onPredictEnd(ctx -> {
                Prediction seen = ctx.results().get(0);
                Map<String, Answer> answers = new LinkedHashMap<>(seen.answers());
                answers.put("angry", replacement);
                ctx.results(List.of(new Prediction(seen.model(), answers, seen.usage())));
            }));
            LongPrediction edited = router.predictLong(LONG, questions());
            assertSame(replacement, edited.answer("angry"));
            assertTrue(edited.window("angry").isEmpty());
            assertEquals(plain.window("urgent"), edited.window("urgent"));
            assertEquals(plain.usage(), edited.usage());
        }
    }

    /** A routed scan without its routing block, as an agent returns one. */
    private static LongPrediction bare(LongPrediction scan) {
        return new LongPrediction(scan.model(), scan.answers(), scan.usage(),
                scan.reliability());
    }

    private static Usage copy(Usage usage, boolean truncated) {
        return new Usage(usage.inputTokens(), usage.outputTokens(), usage.stateTokens(),
                usage.stateTokensDropped(), truncated, usage.truncatedQuestions(),
                usage.collapsedOptions());
    }

    private static Hook rebuildUsage(boolean flip) {
        return Hooks.onPredictEnd(ctx -> {
            Prediction seen = ctx.results().get(0);
            ctx.results(List.of(new Prediction(seen.model(), seen.answers(),
                    copy(seen.usage(), flip != seen.usage().truncated()), Map.of(),
                    Optional.empty(), seen.routing())));
        });
    }

    @Test
    @DisplayName("an end hook that copies Usage keeps the scan's windows and truncation count")
    void copiedUsageKeepsTheScanCounts() {
        try (Router router = router()) {
            LongPrediction plain = router.predictLong(LONG, questions());
            router.hooks().addHook(rebuildUsage(false));
            assertEquals(plain, router.predictLong(LONG, questions()));
        }
    }

    @Test
    @DisplayName("an end hook that changes truncated is followed, and the windows stay")
    void changedTruncatedIsFollowed() {
        try (Router router = router()) {
            LongPrediction plain = router.predictLong(LONG, questions());
            router.hooks().addHook(rebuildUsage(true));
            LongPrediction edited = router.predictLong(LONG, questions());
            assertEquals(plain.usage().truncatedWindows() > 0 ? 0 : 1,
                    edited.usage().truncatedWindows());
            assertEquals(plain.usage().windows(), edited.usage().windows());
        }
    }

    @Test
    @DisplayName("OptionStabilityHook's report is carried, with the counts of the probed scan")
    void optionStability() throws IOException {
        Map<String, Question> asked = new LinkedHashMap<>();
        asked.put("intent", Question.choice("Intent?",
                TinyCheckpoint.ordered("pay", "p", "cut", "c", "ask", "a")));
        Router.RouteOptions english = Router.RouteOptions.none().model("english").lang("en");
        Map<String, Question> probed = new LinkedHashMap<>();
        try (Router router = router(); Agent agent = reference()) {
            router.hooks().addHook(new OptionStabilityHook(null, null))
                    .addHook(Hooks.onPredictStart(ctx -> probed.putAll(ctx.questions())));
            LongPrediction scan = router.predictLong(LONG, asked, english);
            assertTrue(probed.size() > 1, probed.keySet().toString());
            LongPrediction expected = agent.predictLong(LONG, probed, null, null, "en", 0);
            assertTrue(expected.usage().windows() > 1);
            assertEquals(expected.usage().windows(), scan.usage().windows());
            assertEquals(expected.usage().truncatedWindows(), scan.usage().truncatedWindows());
            assertEquals(expected.usage().inputTokens(), scan.usage().inputTokens());
            assertEquals(expected.usage().stateTokens(), scan.usage().stateTokens());
            assertEquals(List.of("intent"), List.copyOf(scan.answers().keySet()));
            assertEquals(expected.window("intent"), scan.window("intent"));

            OptionStabilityReport report = scan.reliability("intent");
            OptionStabilityReport single =
                    router.predict(LONG, asked, english).reliability("intent");
            assertTrue(report != null, "the report the scan paid for");
            assertEquals(single.probes(), report.probes());
            assertEquals(single.optionLayout(), report.optionLayout());
            assertEquals(single.nVariants(), report.nVariants());
            assertEquals(single.variantChoices().keySet(), report.variantChoices().keySet());
            assertEquals(single.variantSupport().keySet(), report.variantSupport().keySet());
        }
    }

    @Test
    @DisplayName("a scan error propagates under raiseErrors(false) and releases the lease")
    void scanErrorPropagates() {
        Trace trace = new Trace();
        try (Router router = router()) {
            router.hooks().addHook(trace).raiseErrors(false);
            IllegalArgumentException thrown = assertThrows(IllegalArgumentException.class,
                    () -> router.predictLong(LONG, questions(), Router.RouteOptions.none(),
                            10, 1000, "auto", 0));
            assertEquals(List.of("route", "load", "start", "error", "end"), trace.events);
            assertSame(thrown, trace.last.error());
            assertNull(trace.last.results());
            router.unloadAll();
            assertTrue(sessions.values().stream().allMatch(one -> one.closed));
        }
    }

    @Test
    @DisplayName("an aggregate other than auto is refused by the scan, after routing")
    void refusesAggregate() {
        Trace trace = new Trace();
        try (Router router = router()) {
            router.hooks().addHook(trace);
            assertThrows(IllegalArgumentException.class, () -> router.predictLong(LONG,
                    questions(), Router.RouteOptions.none(), null, null, "max", 0));
            assertEquals(List.of("route", "load", "start", "error", "end"), trace.events);
        }
    }

    @Test
    @DisplayName("a null state or questions is refused before anything is routed or loaded")
    void refusesNullsFirst() {
        Trace trace = new Trace();
        try (Router router = router()) {
            router.hooks().addHook(trace);
            assertThrows(IllegalArgumentException.class,
                    () -> router.predictLong(null, questions()));
            assertThrows(IllegalArgumentException.class, () -> router.predictLong(LONG, null));
            assertTrue(trace.events.isEmpty(), trace.events.toString());
            assertTrue(sessions.isEmpty());
        }
    }

    @Test
    @DisplayName("unloading during a scan does not close the agent under it")
    void evictionDuringScan() {
        try (Router router = router()) {
            List<Boolean> closedMidScan = new ArrayList<>();
            duringRun = checkpoint -> {
                router.unloadAll();
                closedMidScan.add(sessions.get(checkpoint).closed);
            };
            LongPrediction scan = router.predictLong(LONG, questions(),
                    Router.RouteOptions.none(), 20, 10, "auto", 1);
            assertTrue(scan.usage().windows() > 1);
            assertTrue(closedMidScan.size() > 1);
            assertFalse(closedMidScan.contains(true));
            assertTrue(sessions.values().stream().allMatch(one -> one.closed));
        }
    }

    @Test
    @DisplayName("a failing forward pass releases the lease with no hook installed")
    void failureWithoutHooksReleases() {
        try (Router router = router()) {
            duringRun = checkpoint -> {
                throw new IllegalStateException("graph");
            };
            assertThrows(IllegalStateException.class,
                    () -> router.predictLong(LONG, questions()));
            router.unloadAll();
            assertTrue(sessions.values().stream().allMatch(one -> one.closed));
        }
    }
}
