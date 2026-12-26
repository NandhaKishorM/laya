package com.convaiinnovations.laya;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import com.convaiinnovations.laya.hooks.HookCall;
import com.convaiinnovations.laya.sequence.Collator;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.function.BiFunction;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.DynamicTest;
import org.junit.jupiter.api.TestFactory;
import org.junit.jupiter.api.io.TempDir;

/** Per-call {@code max_len} and {@code head_max_len}, against {@code token_budgets.json}. */
@SuppressWarnings("unchecked")
final class TokenBudgetsTest {

    @TempDir
    Path root;

    @TestFactory
    @DisplayName("per-call budgets build the rows, usage and refusals the reference does")
    List<DynamicTest> budgetsMatchPython() throws IOException {
        Map<String, Object> fixture = Fixtures.load("token_budgets.json");
        Map<String, Object> config = (Map<String, Object>) fixture.get("config");
        TinyCheckpoint.write(root, number(config, "max_len"), number(config, "head_max_len"));
        Map<String, Question> questions = questions((Map<String, Object>) fixture.get("questions"));
        Map<String, Object> states = (Map<String, Object>) fixture.get("states");
        List<DynamicTest> tests = new ArrayList<>();
        for (Object item : (List<Object>) fixture.get("cases")) {
            Map<String, Object> expected = (Map<String, Object>) item;
            Object state = states.get((String) expected.get("state"));
            Integer maxLen = optional(expected.get("max_len"));
            Integer headMaxLen = optional(expected.get("head_max_len"));
            String id = expected.get("state") + " " + maxLen + "/" + headMaxLen;
            tests.add(DynamicTest.dynamicTest("agent predict " + id, () -> check(expected,
                    (agent, router) -> agent.predict(state, questions, null, null, null, maxLen,
                            headMaxLen))));
            tests.add(DynamicTest.dynamicTest("agent predictBatch " + id, () -> check(expected,
                    (agent, router) -> agent.predictBatch(Collections.singletonList(state),
                            questions, null, 0, false, null, null, maxLen, headMaxLen).get(0))));
            tests.add(DynamicTest.dynamicTest("router predict " + id, () -> check(expected,
                    (agent, router) -> router.predict(state, questions,
                            Router.RouteOptions.none().model("english"), null, null, maxLen,
                            headMaxLen))));
            tests.add(DynamicTest.dynamicTest("router predict with hooks " + id, () -> check(
                    expected, (agent, router) -> router.predict(state, questions,
                            Router.RouteOptions.none().model("english"), null,
                            HookCall.none().onStart(ctx -> {
                            }), maxLen, headMaxLen))));
        }
        return tests;
    }

    private void check(Map<String, Object> expected,
            BiFunction<Agent, Router, Prediction> call) throws IOException {
        TinyCheckpoint.RecordingSession session = new TinyCheckpoint.RecordingSession();
        try (Agent agent = TinyCheckpoint.agent(root, session);
                Router router = Router.builder().build()) {
            router.attach("english", agent);
            String error = (String) expected.get("error");
            if (error != null) {
                assertEquals(error, assertThrows(IllegalArgumentException.class,
                        () -> call.apply(agent, router)).getMessage());
                return;
            }
            Usage usage = call.apply(agent, router).usage();
            List<Map<String, List<Integer>>> rows = new ArrayList<>();
            for (Collator.Batch batch : session.batches) {
                for (int r = 0; r < batch.rows(); r++) {
                    List<Integer> ids = new ArrayList<>();
                    for (int i = 0; i < batch.length(); i++) {
                        if (batch.attentionMask()[r][i] != 0L) {
                            ids.add((int) batch.inputIds()[r][i]);
                        }
                    }
                    List<Integer> markers = new ArrayList<>();
                    for (int i = 0; i < batch.markers(); i++) {
                        if (batch.markerMask()[r][i]) {
                            markers.add((int) batch.markerPos()[r][i]);
                        }
                    }
                    rows.add(Map.of("ids", ids, "markers", markers));
                }
            }
            assertEquals(ints(expected.get("rows")), rows);
            Map<String, Object> recorded = (Map<String, Object>) expected.get("usage");
            assertEquals(number(recorded, "input_tokens"), usage.inputTokens());
            assertEquals(number(recorded, "state_tokens"), usage.stateTokens());
            assertEquals(number(recorded, "state_tokens_dropped"), usage.stateTokensDropped());
            assertEquals(recorded.get("truncated"), usage.truncated());
            assertEquals(recorded.get("truncated_questions"), usage.truncatedQuestions());
            Map<String, Object> options = (Map<String, Object>) recorded.get("options");
            assertEquals(options == null ? java.util.Set.of() : options.keySet(),
                    usage.collapsedOptions().keySet());
        }
    }

    private static List<Map<String, List<Integer>>> ints(Object rows) {
        List<Map<String, List<Integer>>> out = new ArrayList<>();
        for (Object row : (List<Object>) rows) {
            Map<String, List<Integer>> converted = new LinkedHashMap<>();
            ((Map<String, List<Object>>) row).forEach((key, values) -> converted.put(key,
                    values.stream().map(value -> ((Number) value).intValue()).toList()));
            out.add(converted);
        }
        return out;
    }

    private static Map<String, Question> questions(Map<String, Object> definitions) {
        Map<String, Question> out = new LinkedHashMap<>();
        definitions.forEach((id, value) -> {
            Map<String, Object> q = (Map<String, Object>) value;
            String instructions = (String) q.get("instructions");
            out.put(id, "noul".equals(q.get("type")) ? Question.noul(instructions)
                    : Question.choice(instructions, (Map<String, Object>) q.get("criteria")));
        });
        return out;
    }

    private static int number(Map<String, Object> map, String key) {
        return ((Number) map.get(key)).intValue();
    }

    private static Integer optional(Object value) {
        return value == null ? null : ((Number) value).intValue();
    }
}
