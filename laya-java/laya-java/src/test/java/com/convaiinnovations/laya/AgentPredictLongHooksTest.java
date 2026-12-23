package com.convaiinnovations.laya;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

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
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/**
 * What hooks can change on a scan, as the reference's {@code predict_long} treats it: the start
 * probe, the budget check after the chain, a hook that answers, rewritten states and edited
 * answers.
 */
final class AgentPredictLongHooksTest {

    private static final String LONG = "the invoice was billed twice this month. ".repeat(12);

    @TempDir
    Path root;

    private TinyCheckpoint.RecordingSession session;
    private Agent agent;

    @BeforeEach
    void open() throws IOException {
        TinyCheckpoint.write(root, 128, 48);
        session = new TinyCheckpoint.RecordingSession();
        agent = TinyCheckpoint.agent(root, session);
    }

    @AfterEach
    void close() {
        Hooks.clearDefaultHooks();
        agent.close();
    }

    private static Map<String, Question> questions() {
        Map<String, Question> asked = new LinkedHashMap<>();
        asked.put("urgent", Question.noul("Urgent?"));
        asked.put("angry", Question.noul("Angry?"));
        return asked;
    }

    private LongPrediction scan(String state, HookCall call) {
        return agent.predictLong(state, questions(), null, null, null, 0, call);
    }

    private static HookCall atEnd(Consumer<PredictContext> callback) {
        return HookCall.none().onEnd(callback);
    }

    private static Prediction with(Prediction from, Map<String, Answer> answers) {
        return new Prediction(from.model(), answers, from.usage());
    }

    private static Prediction without(Prediction from, String id) {
        Map<String, Answer> answers = new LinkedHashMap<>(from.answers());
        answers.remove(id);
        return with(from, answers);
    }

    @Test
    @DisplayName("a call with hooks that change nothing answers as one without")
    void observersChangeNothing() {
        LongPrediction plain = agent.predictLong(LONG, questions());
        assertTrue(plain.usage().windows() > 1);
        assertEquals(plain, scan(LONG, atEnd(ctx -> { })));
    }

    @Test
    @DisplayName("ctx.skip answers the document: no forward pass, no window, windows 0")
    void skipAnswersTheDocument() {
        Prediction cached = agent.predict("cached", questions());
        session.batches.clear();
        LongPrediction scan = scan(LONG,
                HookCall.none().onStart(ctx -> ctx.skip(List.of(cached))));
        assertTrue(session.batches.isEmpty());
        assertEquals(0, scan.usage().windows());
        assertSame(cached.answer("urgent"), scan.answer("urgent"));
        assertTrue(scan.window("urgent").isEmpty());
        assertEquals(cached.usage().inputTokens(), scan.usage().inputTokens());

        LongPrediction single = scan("short",
                HookCall.none().onStart(ctx -> ctx.skip(List.of(cached))));
        assertEquals(0, single.usage().windows());
    }

    @Test
    @DisplayName("one skipped result per window is refused")
    void skipPerWindowIsRefused() {
        Prediction cached = agent.predict("cached", questions());
        IllegalArgumentException refused = assertThrows(IllegalArgumentException.class,
                () -> scan(LONG, HookCall.none().onStart(ctx ->
                        ctx.skip(ctx.states().stream().map(one -> cached).toList()))));
        assertTrue(refused.getMessage().contains("takes one result for the document"),
                refused.getMessage());
    }

    @Test
    @DisplayName("rewritten states are aggregated, and no answer names a window")
    void rewrittenStatesDropAttribution() {
        LongPrediction scan = scan(LONG,
                HookCall.none().onStart(ctx -> ctx.states(List.of("one", "two"))));
        assertEquals(2, scan.usage().windows());
        assertTrue(scan.window("urgent").isEmpty());
        assertTrue(scan.window("angry").isEmpty());

        LongPrediction none = scan(LONG,
                HookCall.none().onStart(ctx -> ctx.states(List.of())));
        assertEquals(Map.of(), none.answers());
        assertEquals(0, none.usage().windows());
        assertEquals(0, none.usage().inputTokens());
    }

    @Test
    @DisplayName("a budget with less room than a window is refused, after the hooks saw success")
    void budgetIsCheckedAfterTheChain() {
        List<Throwable> ends = new ArrayList<>();
        HookCall shrinking = HookCall.none().raiseErrors(false)
                .onStart(ctx -> ctx.maxLen(40))
                .onEnd(ctx -> ends.add(ctx.error()));
        IllegalArgumentException refused = assertThrows(IllegalArgumentException.class,
                () -> scan(LONG, shrinking));
        assertTrue(refused.getMessage().startsWith(
                "predict_long: after the start hooks ran, the questions and token budget"
                + " (max_len=40 head_max_len=48) leave "), refused.getMessage());
        assertTrue(refused.getMessage().contains("(max_len=128 head_max_len=48)"));
        assertEquals(1, ends.size());
        assertEquals(null, ends.get(0));
        // A state answered in one call is held to the same check.
        assertThrows(IllegalArgumentException.class,
                () -> scan("y".repeat(60), shrinking));
        assertEquals(1, scan("short", HookCall.none().onStart(ctx -> ctx.maxLen(200)))
                .usage().windows());
    }

    @Test
    @DisplayName("questions a start hook lengthens are refused too; a shorter budget skip is not")
    void rewrittenQuestionsAreChecked() {
        Map<String, Question> small = Map.of("urgent",
                Question.choice("Urgent?", TinyCheckpoint.ordered("y", "y", "n", "n")));
        Map<String, Question> wider = Map.of("urgent",
                Question.choice("Urgent?", TinyCheckpoint.ordered(
                        "today", "needs an answer before the end of today",
                        "week", "can wait until some time later this week")));
        HookCall widen = HookCall.none().onStart(ctx -> ctx.questions(wider));
        // window=200 is cut to the room the short question leaves, which the longer one halves.
        IllegalArgumentException refused = assertThrows(IllegalArgumentException.class,
                () -> agent.predictLong(LONG, small, 200, null, null, 0, widen));
        assertTrue(refused.getMessage().contains("after the start hooks ran"),
                refused.getMessage());
        Prediction cached = agent.predict("cached", questions());
        assertEquals(0, scan(LONG, HookCall.none().onStart(ctx -> {
            ctx.maxLen(40);
            ctx.skip(List.of(cached));
        })).usage().windows());
    }

    @Test
    @DisplayName("a replaced answer names no window; an untouched one keeps its own")
    void editedAnswersLoseAttribution() {
        LongPrediction plain = agent.predictLong(LONG, questions());
        Answer replacement = new Answer.Noul(1.0, 1.0, 1.0, 1.0);
        LongPrediction edited = scan(LONG, atEnd(ctx -> {
            List<Prediction> results = new ArrayList<>(ctx.results());
            Map<String, Answer> answers = new LinkedHashMap<>(results.get(0).answers());
            answers.put("angry", replacement);
            results.set(0, with(results.get(0), answers));
            ctx.results(results);
        }));
        assertSame(replacement, edited.answer("angry"));
        assertTrue(edited.window("angry").isEmpty());
        assertEquals(plain.window("urgent"), edited.window("urgent"));
    }

    @Test
    @DisplayName("a NaN first window keeps the question, as Python's max() does")
    void nanFirstWindowWins() {
        Answer unscored = new Answer.Noul(Double.NaN, Double.NaN, Double.NaN, 1.0);
        LongPrediction edited = scan(LONG, atEnd(ctx -> {
            List<Prediction> results = new ArrayList<>(ctx.results());
            Map<String, Answer> answers = new LinkedHashMap<>(results.get(0).answers());
            answers.put("angry", unscored);
            results.set(0, with(results.get(0), answers));
            ctx.results(results);
        }));
        assertSame(unscored, edited.answer("angry"));
    }

    @Test
    @DisplayName("answers come back in question order")
    void answersKeepQuestionOrder() {
        Map<String, Question> asked = new LinkedHashMap<>();
        for (int i = 0; i < 6; i++) {
            asked.put("q" + i, Question.noul("Urgent?"));
        }
        assertEquals(List.copyOf(asked.keySet()),
                List.copyOf(agent.predictLong(LONG, asked).answers().keySet()));
    }

    @Test
    @DisplayName("an answer moved to another window keeps the window that produced it")
    void reorderedResultsKeepTheirOrigin() {
        LongPrediction plain = agent.predictLong(LONG, questions());
        LongPrediction reversed = scan(LONG, atEnd(ctx -> {
            List<Prediction> results = new ArrayList<>(ctx.results());
            java.util.Collections.reverse(results);
            ctx.results(results);
        }));
        // This checkpoint ties every window on P(true), so the first result decides both times:
        // window 0 before, and the last window's answer, still named as such, once reversed.
        int count = plain.usage().windows();
        assertEquals(0, plain.window("urgent").orElseThrow().index());
        assertEquals(count - 1, reversed.window("urgent").orElseThrow().index());
    }

    @Test
    @DisplayName("windows missing from the results, or an asked answer missing, are refused")
    void incompleteResultsAreRefused() {
        IllegalArgumentException count = assertThrows(IllegalArgumentException.class,
                () -> scan(LONG, atEnd(ctx -> ctx.results(ctx.results().subList(0, 1)))));
        assertTrue(count.getMessage().contains("and the call returned 1 results"),
                count.getMessage());

        IllegalArgumentException missing = assertThrows(IllegalArgumentException.class,
                () -> scan(LONG, atEnd(ctx -> ctx.results(
                        ctx.results().stream().map(one -> without(one, "angry")).toList()))));
        assertTrue(missing.getMessage().startsWith("predict_long: answer 'angry' is missing from "),
                missing.getMessage());
    }

    @Test
    @DisplayName("a question a start hook added may be taken out again by an end hook")
    void startAddedQuestionsMayBeRemoved() {
        HookCall adds = HookCall.none()
                .onStart(ctx -> ctx.questions().put("extra", Question.noul("Extra?")));
        assertTrue(scan(LONG, adds).answers().containsKey("extra"));
        LongPrediction scan = scan(LONG, adds.onEnd(ctx -> ctx.results(
                ctx.results().stream().map(one -> without(one, "extra")).toList())));
        assertEquals(java.util.Set.of("urgent", "angry"), scan.answers().keySet());
    }

    @Test
    @DisplayName("OptionStabilityHook on the agent reports the deciding window's probes")
    void reliabilityIsTheDecidingWindows() {
        Map<String, Question> asked = Map.of("intent", Question.choice("Intent?",
                TinyCheckpoint.ordered("pay", "p", "cut", "c", "ask", "a")));
        List<Prediction> seen = new ArrayList<>();
        agent.hooks().addHook(new OptionStabilityHook(null, null));
        LongPrediction scan = agent.predictLong(LONG, asked, null, null, null, 0,
                atEnd(ctx -> seen.addAll(ctx.results())));
        assertEquals(java.util.Set.of("intent"), scan.answers().keySet());
        int decided = scan.window("intent").orElseThrow().index();
        assertEquals(seen.get(decided).reliability("intent"), scan.reliability("intent"));
    }

    @Test
    @DisplayName("a state that fits the questions' room is answered in one call")
    void theRoomDecidesWhatFits() {
        // Past the 72-token default window, inside what one short question leaves of 128.
        Map<String, Question> asked = Map.of("urgent", Question.noul("Urgent?"));
        LongPrediction fits = agent.predictLong("y".repeat(74), asked);
        assertEquals(1, fits.usage().windows());
        assertEquals(0, fits.usage().truncatedWindows());
        assertTrue(agent.predictLong("y".repeat(74), asked, 72, null, null, 0)
                .usage().windows() > 1);
    }

    @Test
    @DisplayName("under a Router the agent's hooks run inside the scan, defaults only once")
    void routerRunsTheAgentsHooks() throws IOException {
        List<String> events = new ArrayList<>();
        List<Object> windows = new ArrayList<>();
        Hooks.setDefaultHooks(List.of(Hooks.onPredictStart(ctx -> events.add("default"))));
        agent.hooks().addHook(Hooks.onPredictStart(ctx -> {
            events.add("agent");
            windows.addAll(ctx.states());
        }));
        try (Router router = Router.builder().agents(which -> agent).build()) {
            router.hooks().addHook(Hooks.onPredictStart(ctx -> events.add("router")));
            LongPrediction scan = router.predictLong(LONG, questions(),
                    Router.RouteOptions.none().model("english"));
            assertEquals(List.of("default", "router", "agent"), events);
            assertEquals(scan.usage().windows(), windows.size());
        }
    }

    @Test
    @DisplayName("under a Router an agent's skip claims no window, and its refusal reaches on_error")
    void routerSeesWhatTheAgentDid() {
        Prediction cached = agent.predict("cached", questions());
        List<Throwable> errors = new ArrayList<>();
        Hook skipping = Hooks.onPredictStart(ctx -> ctx.skip(List.of(cached)));
        Router.RouteOptions english = Router.RouteOptions.none().model("english");
        try (Router router = Router.builder().agents(which -> agent).build()) {
            router.hooks().addHook(new Hook() {
                @Override
                public void onError(PredictContext ctx) {
                    errors.add(ctx.error());
                }
            });
            agent.hooks().addHook(skipping);
            LongPrediction skipped = router.predictLong(LONG, questions(), english);
            assertEquals(0, skipped.usage().windows());
            assertTrue(skipped.window("urgent").isEmpty());

            agent.hooks().removeHook(skipping);
            agent.hooks().addHook(Hooks.onPredictStart(ctx -> ctx.maxLen(40)));
            IllegalArgumentException refused = assertThrows(IllegalArgumentException.class,
                    () -> router.predictLong(LONG, questions(), english));
            assertEquals(List.of(refused), errors);
        }
    }
}
