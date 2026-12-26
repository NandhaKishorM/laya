package com.convaiinnovations.laya;

import com.convaiinnovations.laya.hooks.OptionStabilityReport;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Optional;

/**
 * One state's answers, with what they cost and any attached reliability reports.
 *
 * @param model       the runtime that produced this, matching what Python's ONNX backend reports
 * @param answers     the answers, keyed by question id, in the order the questions were asked
 * @param usage       token cost and what the budgets dropped; see {@link Usage}
 * @param reliability optional per-question option-stability reports, keyed by question id
 * @param gate        the {@link ConfidenceGate} verdicts of a call given a {@link MinConfidence},
 *                    keyed by question id, or empty when no gate ran. A verdict belongs to the
 *                    answer instance it judged: one whose answer is no longer in {@code answers}
 *                    is dropped, as the reference's fields leave with a replaced answer dict. An
 *                    end hook that rebuilds a prediction passes {@code gate()} on to keep the rest
 * @param routing     the {@link Router}'s decision, the reference's {@code routing} block; empty
 *                    for an agent's own result. An end hook that rebuilds a prediction passes
 *                    {@code routing()} on to keep it
 */
public record Prediction(String model, Map<String, Answer> answers, Usage usage,
                         Map<String, OptionStabilityReport> reliability,
                         Optional<Map<String, ConfidenceGate.Gated>> gate,
                         Optional<Router.RouteDecision> routing) {

    /** The identifier the Python ONNX backend reports, so a consumer cannot tell them apart. */
    public static final String MODEL = "laya-rl-agent-onnx";

    public Prediction {
        reliability = reliability == null || reliability.isEmpty()
                ? Map.of()
                : Collections.unmodifiableMap(new LinkedHashMap<>(reliability));
        gate = gate == null ? Optional.empty() : gate.map(verdicts -> current(verdicts, answers));
        routing = routing == null ? Optional.empty() : routing;
    }

    /** A prediction with no routing block. */
    public Prediction(String model, Map<String, Answer> answers, Usage usage,
                      Map<String, OptionStabilityReport> reliability,
                      Optional<Map<String, ConfidenceGate.Gated>> gate) {
        this(model, answers, usage, reliability, gate, Optional.empty());
    }

    /** This prediction with {@code decision} as its routing block. */
    Prediction withRouting(Router.RouteDecision decision) {
        return new Prediction(model, answers, usage, reliability, gate,
                Optional.ofNullable(decision));
    }

    /** The verdicts whose answer is still this prediction's, in the order of the answers. */
    private static Map<String, ConfidenceGate.Gated> current(
            Map<String, ConfidenceGate.Gated> verdicts, Map<String, Answer> answers) {
        Map<String, ConfidenceGate.Gated> kept = new LinkedHashMap<>();
        if (answers != null) {
            answers.forEach((id, answer) -> {
                ConfidenceGate.Gated verdict = verdicts.get(id);
                if (verdict != null && verdict.answer() == answer) {
                    kept.put(id, verdict);
                }
            });
        }
        return Collections.unmodifiableMap(kept);
    }

    /** An ungated prediction. */
    public Prediction(String model, Map<String, Answer> answers, Usage usage,
                      Map<String, OptionStabilityReport> reliability) {
        this(model, answers, usage, reliability, Optional.empty());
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
