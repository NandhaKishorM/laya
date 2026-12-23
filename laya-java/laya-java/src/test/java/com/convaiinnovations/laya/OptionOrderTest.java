package com.convaiinnovations.laya;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.DynamicTest.dynamicTest;

import com.convaiinnovations.laya.hooks.OptionStabilityHook;
import com.convaiinnovations.laya.hooks.PredictContext;
import com.convaiinnovations.laya.infer.InferenceSession;
import com.convaiinnovations.laya.sequence.Collator;
import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.logging.Handler;
import java.util.logging.LogRecord;
import java.util.logging.Logger;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.DynamicTest;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.TestFactory;
import org.junit.jupiter.api.io.TempDir;

/**
 * Question-level {@code option_order} against {@code fixtures/option_order.json}, recorded from
 * {@code laya.agent}. No checkpoint: {@link TinyCheckpoint}'s tokenizer is the one the generator
 * reproduces, and the logits the reference decoded are handed back by the session.
 */
final class OptionOrderTest {

    /** Answers every row with the same slot-ordered logits and keeps what it was fed. */
    private static final class FixedSession implements InferenceSession {
        private final float[] slots;
        private final float[] act;
        private final List<int[]> ids = new ArrayList<>();
        private final List<int[]> markers = new ArrayList<>();

        FixedSession(float[] slots, float[] act) {
            this.slots = slots;
            this.act = act;
        }

        @Override
        public Output run(Collator.Batch batch) {
            float[][] logits = new float[batch.rows()][];
            float[][] actions = new float[batch.rows()][];
            for (int r = 0; r < batch.rows(); r++) {
                ids.add(live(batch.inputIds()[r], count(batch.attentionMask()[r])));
                int options = 0;
                for (boolean marker : batch.markerMask()[r]) {
                    options += marker ? 1 : 0;
                }
                markers.add(live(batch.markerPos()[r], options));
                logits[r] = Arrays.copyOf(slots, batch.markers());
                actions[r] = act.clone();
            }
            return new Output(logits, actions);
        }

        private static int count(long[] mask) {
            int n = 0;
            for (long bit : mask) {
                n += (int) bit;
            }
            return n;
        }

        private static int[] live(long[] row, int n) {
            int[] out = new int[n];
            for (int i = 0; i < n; i++) {
                out[i] = (int) row[i];
            }
            return out;
        }

        @Override
        public void close() {
        }
    }

    @SuppressWarnings("unchecked")
    private static List<Map<String, Object>> fixture(String section) {
        return (List<Map<String, Object>>) Fixtures.load("option_order.json").get(section);
    }

    @SuppressWarnings("unchecked")
    private static Question question(Map<String, Object> definition) {
        String instructions = (String) definition.get("instructions");
        Object criteria = definition.get("criteria");
        switch ((String) definition.get("type")) {
            case "choice":
                Map<String, Object> options = new LinkedHashMap<>();
                if (criteria instanceof List) {
                    ((List<Object>) criteria).forEach(label -> options.put((String) label, null));
                } else {
                    options.putAll((Map<String, Object>) criteria);
                }
                return Question.choice(instructions, options);
            case "score":
                return Question.score(instructions, (List<Object>) criteria);
            default:
                return Question.noul(instructions);
        }
    }

    private static float[] floats(Object value) {
        List<?> list = (List<?>) value;
        float[] out = new float[list.size()];
        for (int i = 0; i < out.length; i++) {
            out[i] = ((Number) list.get(i)).floatValue();
        }
        return out;
    }

    private static double number(Object value) {
        return ((Number) value).doubleValue();
    }

    @SuppressWarnings("unchecked")
    private static void assertAnswer(Map<String, Object> expected, Answer answer) {
        assertEquals(expected.get("type"), answer.type());
        assertEquals(number(expected.get("confidence")), answer.confidence(), 0.0);
        assertEquals(number(expected.get("answer_confidence")), answer.answerConfidence(), 0.0);
        assertEquals(number(((Map<String, Object>) expected.get("action")).get("act_probability")),
                answer.actProbability(), 0.0);
        if (answer instanceof Answer.Noul noul) {
            assertEquals(number(expected.get("noul")), noul.noul(), 0.0);
            return;
        }
        Map<String, Double> probabilities;
        if (answer instanceof Answer.Choice choice) {
            assertEquals(expected.get("choice"), choice.choice());
            probabilities = choice.probabilities();
        } else {
            Answer.Score score = (Answer.Score) answer;
            assertEquals(number(expected.get("score")), score.score(), 0.0);
            assertEquals(expected.get("legend"), score.legend());
            probabilities = score.probabilities();
        }
        Map<String, Object> recorded = (Map<String, Object>) expected.get("probabilities");
        // Keys in the order the question was defined, not the order the model was shown.
        assertEquals(List.copyOf(recorded.keySet()), List.copyOf(probabilities.keySet()));
        recorded.forEach((label, p) -> assertEquals(number(p), probabilities.get(label), 0.0, label));
    }

    @TestFactory
    @DisplayName("sequences, markers and answers under an order match the reference")
    @SuppressWarnings("unchecked")
    List<DynamicTest> matchesTheReference(@TempDir Path root) {
        List<DynamicTest> tests = new ArrayList<>();
        for (Map<String, Object> c : fixture("cases")) {
            String id = (String) c.get("id");
            tests.add(dynamicTest(id, () -> {
                Path model = root.resolve(id);
                TinyCheckpoint.write(model, (int) number(c.get("max_len")),
                        (int) number(c.get("head_max_len")));
                String qid = (String) c.get("qid");
                Object state = c.get("state");
                Map<String, Question> questions = Map.of(qid,
                        question((Map<String, Object>) c.get("question"))
                                .withOptionOrder(Fixtures.ints(c.get("option_order"))));
                Map<String, Object> expected = (Map<String, Object>) c.get("answer");
                FixedSession session = new FixedSession(floats(c.get("logits")),
                        floats(c.get("act_logits")));
                try (Agent agent = TinyCheckpoint.agent(model, session)) {
                    assertAnswer(expected, agent.predict(state, questions).answer(qid));
                    for (Prediction row : agent.predictBatch(List.of(state, state), questions)) {
                        assertAnswer(expected, row.answer(qid));
                    }
                    LongPrediction scanned = agent.predictLong(state, questions);
                    assertAnswer(expected, scanned.answers().get(qid).answer());
                }
                assertEquals(4, session.ids.size(), "one row per predict, batch state and scan");
                for (int row = 0; row < session.ids.size(); row++) {
                    assertArrayEquals(Fixtures.ints(c.get("ids")), session.ids.get(row), "ids");
                    assertArrayEquals(Fixtures.ints(c.get("markers")), session.markers.get(row),
                            "markers");
                }
            }));
        }
        return tests;
    }

    @TestFactory
    @DisplayName("an order that is not a permutation is refused with the reference's message")
    @SuppressWarnings("unchecked")
    List<DynamicTest> refusals(@TempDir Path root) throws IOException {
        TinyCheckpoint.write(root, 128, 48);
        List<DynamicTest> tests = new ArrayList<>();
        for (Map<String, Object> c : fixture("refusals")) {
            tests.add(dynamicTest((String) c.get("id"), () -> {
                Map<String, Question> questions = Map.of("q",
                        question((Map<String, Object>) c.get("question"))
                                .withOptionOrder(Fixtures.ints(c.get("option_order"))));
                String error = (String) c.get("error");
                FixedSession session = new FixedSession(new float[2], new float[2]);
                try (Agent agent = TinyCheckpoint.agent(root, session)) {
                    assertEquals(error, assertThrows(IllegalArgumentException.class,
                            () -> agent.predict("s", questions)).getMessage());
                    assertEquals(error, assertThrows(IllegalArgumentException.class,
                            () -> agent.predictBatch(List.of("s", "t"), questions)).getMessage());
                    assertEquals(error, assertThrows(IllegalArgumentException.class,
                            () -> agent.predictLong("s", questions)).getMessage());
                }
                assertTrue(session.ids.isEmpty(), "refused before any forward pass");
            }));
        }
        return tests;
    }

    private static Question abc() {
        return Question.choiceOf("Pick.", Map.entry("a", "x"), Map.entry("b", "y"),
                Map.entry("c", "z"));
    }

    @Test
    @DisplayName("every window of a long scan is laid out in the order")
    void everyWindowOfALongScan(@TempDir Path root) throws IOException {
        TinyCheckpoint.write(root, 128, 48);
        FixedSession session = new FixedSession(new float[] {2.0f, 0.5f, -1.0f},
                new float[] {0.25f, -0.5f});
        try (Agent agent = TinyCheckpoint.agent(root, session)) {
            LongPrediction scanned = agent.predictLong("word ".repeat(100),
                    Map.of("q", abc().withOptionOrder(2, 0, 1)));
            assertTrue(session.ids.size() > 1, "the state must need several windows");
            // Slot 0 (the winner) showed option 2.
            assertEquals("c",
                    ((Answer.Choice) scanned.answers().get("q").answer()).choice());
        }
        int[] head = session.markers.get(0);
        session.markers.forEach(markers -> assertArrayEquals(head, markers));
    }

    @Test
    @DisplayName("the order is a copy, is optional, and separates two schemas")
    void builderAndSchema() {
        Question plain = abc();
        int[] order = {2, 0, 1};
        Question ordered = plain.withOptionOrder(order);
        order[0] = 0;
        assertNull(plain.optionOrder());
        assertEquals(List.of(2, 0, 1), ordered.optionOrder());
        assertNull(ordered.withOptionOrder((int[]) null).optionOrder());
        assertEquals(plain.labels(), ordered.labels());
        assertEquals(plain.renderOptions(), ordered.renderOptions());
        assertEquals(List.of(2, 0, 1), ordered.spec().get("option_order"));
        assertNotEquals(Router.questionSchema(Map.of("q", plain)),
                Router.questionSchema(Map.of("q", ordered)));
    }

    @Test
    @DisplayName("option stability variants keep the question's order, as the reference's copy does")
    void stabilityVariantsKeepTheOrder() {
        PredictContext ctx = new PredictContext(List.of("s"),
                Map.of("q", abc().withOptionOrder(2, 0, 1)), null, null);
        OptionStabilityHook.builder(0.9, 0.5).build().onPredictStart(ctx);
        assertTrue(ctx.questions().size() > 1, "the hook must have added variants");
        ctx.questions().values()
                .forEach(q -> assertEquals(List.of(2, 0, 1), q.optionOrder()));
    }

    /** Records what it was asked and picks each choice's first label. */
    private static Predictor recording(List<Map<String, Question>> asked) {
        return (state, questions) -> {
            asked.add(questions);
            Map<String, Answer> answers = new LinkedHashMap<>();
            questions.forEach((id, q) -> answers.put(id, new Answer.Choice(q.labels().get(0),
                    Map.of(), 1.0, 1.0, 0.0)));
            return new Prediction(Prediction.MODEL, answers,
                    new Usage(0, 0, 0, 0, false, List.of(), Map.of()));
        };
    }

    private static List<String> warningsOf(Runnable call) {
        List<String> messages = Collections.synchronizedList(new ArrayList<>());
        Handler handler = new Handler() {
            @Override
            public void publish(LogRecord record) {
                messages.add(record.getMessage());
            }

            @Override
            public void flush() {
            }

            @Override
            public void close() {
            }
        };
        Logger log = Logger.getLogger(Shortlist.class.getName());
        log.addHandler(handler);
        try {
            call.run();
        } finally {
            log.removeHandler(handler);
        }
        return messages;
    }

    private static final String DROPPED = "laya.shortlist: question 'q': 'option_order' (3 slots) "
            + "was dropped because the label set was narrowed to 2; the order no longer fits the "
            + "kept options and remapping it onto them would move options between slots.";

    @Test
    @DisplayName("a shortlisted choice loses its order with one warning; a passthrough keeps it")
    void shortlistDropsAStaleOrder() {
        Map<String, Question> questions = Map.of("q", abc().withOptionOrder(2, 0, 1));
        Shortlist.Embedder embedder = texts -> {
            double[][] rows = new double[texts.size()][];
            Arrays.setAll(rows, i -> new double[] {1.0, i});
            return rows;
        };
        List<Map<String, Question>> asked = new ArrayList<>();
        List<String> warnings = warningsOf(
                () -> Shortlist.predict(recording(asked), "s", questions, embedder, 2));
        assertNull(asked.get(0).get("q").optionOrder());
        assertEquals(List.of(DROPPED), warnings);

        asked.clear();
        assertEquals(List.of(), warningsOf(
                () -> Shortlist.predict(recording(asked), "s", questions, embedder, 3)));
        assertEquals(List.of(2, 0, 1), asked.get(0).get("q").optionOrder());
    }

    @Test
    @DisplayName("a tournament drops the order of a choice that played a round, warning once")
    void tournamentDropsAStaleOrder() {
        Map<String, Question> questions = Map.of("q", abc().withOptionOrder(2, 0, 1));
        List<Map<String, Question>> asked = new ArrayList<>();
        List<String> warnings = warningsOf(
                () -> Shortlist.predictTournament(recording(asked), "s", questions, 2));
        asked.forEach(call -> call.values().forEach(q -> assertNull(q.optionOrder())));
        assertEquals(1, warnings.size(), warnings.toString());

        asked.clear();
        Shortlist.predictTournament(recording(asked), "s", questions, 3);
        assertEquals(List.of(2, 0, 1), asked.get(0).get("q").optionOrder());
    }
}
