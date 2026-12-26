package com.convaiinnovations.laya;

import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.function.Function;
import java.util.function.UnaryOperator;

/**
 * The reference's {@code min_confidence} argument: one abstention threshold, or one per
 * option-count bucket. Pass it to {@code predict} or {@code predictBatch} on an {@link Agent} or a
 * {@link Router}, and read the verdicts from {@link Prediction#gate()}. A null
 * {@code MinConfidence} is an ungated call.
 *
 * <p>The value is checked by the call it is passed to, not here, so that it is refused where the
 * reference refuses it: before any hook or forward pass. See {@link ConfidenceGate} for what is
 * accepted and what a verdict means.
 */
public final class MinConfidence {

    private final double threshold;
    private final Map<String, Number> thresholds;

    private MinConfidence(double threshold, Map<String, Number> thresholds) {
        this.threshold = threshold;
        this.thresholds = thresholds;
    }

    /** One threshold for every answer, in [0.0, 1.0]. */
    public static MinConfidence of(double threshold) {
        return new MinConfidence(threshold, null);
    }

    /**
     * A threshold per bucket ({@code "choice:3-5"}, {@code "noul:2"}, ..., {@code "default"}).
     * The map is copied.
     */
    public static MinConfidence of(Map<String, ? extends Number> thresholds) {
        Objects.requireNonNull(thresholds, "thresholds");
        return new MinConfidence(0.0, new LinkedHashMap<>(thresholds));
    }

    /**
     * Checks the value and returns the step that gates a call's results with it. For a null
     * {@code minConfidence} the step returns the results as they are.
     *
     * @throws IllegalArgumentException with the reference's message, for a value it refuses
     */
    static UnaryOperator<List<Prediction>> gating(MinConfidence minConfidence) {
        if (minConfidence == null) {
            return UnaryOperator.identity();
        }
        Function<Map<String, Answer>, Optional<Map<String, ConfidenceGate.Gated>>> gate;
        if (minConfidence.thresholds == null) {
            double checked = ConfidenceGate.checkMinConfidence(minConfidence.threshold);
            gate = answers -> ConfidenceGate.applyValidated(answers, checked);
        } else {
            Map<String, Double> checked =
                    ConfidenceGate.checkMinConfidenceMap(minConfidence.thresholds);
            gate = answers -> ConfidenceGate.applyValidated(answers, checked);
        }
        return results -> {
            List<Prediction> gated = new ArrayList<>(results.size());
            for (Prediction result : results) {
                gated.add(gated(result, gate));
            }
            // Not List.copyOf: a hook may have left a null result, which stays one.
            return Collections.unmodifiableList(gated);
        };
    }

    /** A hook may leave a null result or answer; the reference's gate skips both. */
    private static Prediction gated(Prediction result,
            Function<Map<String, Answer>, Optional<Map<String, ConfidenceGate.Gated>>> gate) {
        if (result == null || result.answers() == null) {
            return result;
        }
        Map<String, Answer> present = new LinkedHashMap<>(result.answers());
        present.values().removeIf(Objects::isNull);
        return new Prediction(result.model(), result.answers(), result.usage(),
                result.reliability(), gate.apply(present), result.routing());
    }
}
