package com.convaiinnovations.laya;

import com.convaiinnovations.laya.hooks.OptionStabilityReport;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * One state's answers, with what they cost and any attached reliability reports.
 *
 * @param model       the runtime that produced this, matching what Python's ONNX backend reports
 * @param answers     the answers, keyed by question id, in the order the questions were asked
 * @param usage       token cost and what the budgets dropped; see {@link Usage}
 * @param reliability optional per-question option-stability reports, keyed by question id
 */
public record Prediction(String model, Map<String, Answer> answers, Usage usage,
                         Map<String, OptionStabilityReport> reliability) {

    /** The identifier the Python ONNX backend reports, so a consumer cannot tell them apart. */
    public static final String MODEL = "laya-rl-agent-onnx";

    public Prediction {
        reliability = reliability == null || reliability.isEmpty()
                ? Map.of()
                : Collections.unmodifiableMap(new LinkedHashMap<>(reliability));
    }

    /** Backwards-compatible constructor with no reliability reports. */
    public Prediction(String model, Map<String, Answer> answers, Usage usage) {
        this(model, answers, usage, Map.of());
    }

    /** Shorthand for one answer, or null when no question had that id. */
    public Answer answer(String questionId) {
        return answers.get(questionId);
    }

    /** Shorthand for one reliability report, or null when none was attached for that id. */
    public OptionStabilityReport reliability(String questionId) {
        return reliability.get(questionId);
    }
}
