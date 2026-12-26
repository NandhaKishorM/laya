package com.convaiinnovations.laya;

import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.Map;

/** The calibration figures and constants {@code laya} exports at its top level. */
public final class Metrics {

    /** Python's {@code QTYPES}: the integer the head receives for each question type. */
    public static final Map<String, Integer> QTYPES = qtypes();

    private Metrics() {
    }

    private static Map<String, Integer> qtypes() {
        Map<String, Integer> codes = new LinkedHashMap<>();
        for (Question.Type type : Question.Type.values()) {
            codes.put(type.wireName(), type.code());
        }
        return Collections.unmodifiableMap(codes);
    }

    /** {@link #eceScore(double[], double[], int)} over 15 bins. */
    public static double eceScore(double[] confidence, double[] correct) {
        return eceScore(confidence, correct, 15);
    }

    /**
     * Expected Calibration Error across {@code bins} equal confidence bins, the reference's
     * {@code ece_score}.
     *
     * @param confidence the reported confidence of each answer
     * @param correct    1 for each answer that was right and 0 for each that was not
     * @return the error, or NaN for no answers
     * @throws IllegalArgumentException for {@code bins} below 1, or a {@code correct} of another
     *     length than {@code confidence}
     */
    public static double eceScore(double[] confidence, double[] correct, int bins) {
        if (bins < 1) {
            throw new IllegalArgumentException(
                    "bins must be an integer of at least 1, got " + bins);
        }
        if (confidence.length == 0) {
            return Double.NaN;
        }
        double step = 1.0 / bins;
        double error = 0.0;
        double[] held = new double[confidence.length];
        double[] right = new double[confidence.length];
        for (int bin = 0; bin < bins; bin++) {
            double low = bin * step;
            double high = bin == bins - 1 ? 1.0 : (bin + 1) * step;
            int selected = 0;
            for (int i = 0; i < confidence.length; i++) {
                double value = confidence[i];
                if ((bin == 0 ? value >= low : value > low) && value <= high) {
                    if (correct.length != confidence.length) {
                        throw new IllegalArgumentException(
                                "boolean index did not match indexed array along axis 0; size of "
                                + "axis is " + correct.length + " but size of corresponding "
                                + "boolean axis is " + confidence.length);
                    }
                    held[selected] = value;
                    right[selected] = correct[i];
                    selected++;
                }
            }
            if (selected > 0) {
                double share = (double) selected / confidence.length;
                error += share * Math.abs(sum(held, 0, selected) / selected
                        - sum(right, 0, selected) / selected);
            }
        }
        return error;
    }

    /**
     * Normalised Shannon entropy, {@code 1 - H(p) / log(k)} clipped to {@code [0, 1]}: the
     * reference's {@code confidence_from_probs}. Fewer than two options have no entropy scale,
     * and return 1 whatever {@code p} holds.
     *
     * @param p the probabilities; only the first {@code k} are read
     * @param k the number of options
     */
    public static double confidenceFromProbs(double[] p, int k) {
        if (k < 2) {
            return 1.0;
        }
        double[] terms = new double[Math.min(k, p.length)];
        for (int i = 0; i < terms.length; i++) {
            terms[i] = p[i] * Math.log(Math.min(1.0, Math.max(1e-12, p[i])));
        }
        double score = 1.0 - -sum(terms, 0, terms.length) / Math.log(k);
        return score < 0.0 ? 0.0 : score > 1.0 ? 1.0 : score;
    }

    /** NumPy's pairwise summation, so the last bits agree with the reference's. */
    private static double sum(double[] values, int from, int count) {
        if (count < 8) {
            double total = 0.0;
            for (int i = from; i < from + count; i++) {
                total += values[i];
            }
            return total;
        }
        if (count > 128) {
            int half = count / 2;
            half -= half % 8;
            return sum(values, from, half) + sum(values, from + half, count - half);
        }
        double[] lanes = new double[8];
        System.arraycopy(values, from, lanes, 0, 8);
        int i = 8;
        for (; i < count - count % 8; i += 8) {
            for (int lane = 0; lane < 8; lane++) {
                lanes[lane] += values[from + i + lane];
            }
        }
        double total = ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3]))
                + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]));
        for (; i < count; i++) {
            total += values[from + i];
        }
        return total;
    }
}
