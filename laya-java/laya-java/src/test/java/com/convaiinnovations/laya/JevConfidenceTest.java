package com.convaiinnovations.laya;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.DynamicTest.dynamicTest;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.OptionalDouble;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.DynamicTest;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.TestFactory;

/**
 * {@link ConfidenceGate#jevConfidence(Answer)} against {@code fixtures/jev_confidence.json},
 * recorded from {@code laya.confidence.jev_confidence}.
 *
 * <p>Every typed case is compared bit for bit (no delta), including the {@code sum-differs-*}
 * cases where CPython 3.12's Neumaier compensated {@code sum()} diverges from a plain
 * left-to-right addition in the last bits.
 */
final class JevConfidenceTest {

    @SuppressWarnings("unchecked")
    private static Map<String, Object> family() {
        return Fixtures.load("jev_confidence.json");
    }

    private static double decodeNumber(Object value) {
        if ("nan".equals(value)) {
            return Double.NaN;
        }
        if ("inf".equals(value)) {
            return Double.POSITIVE_INFINITY;
        }
        if ("-inf".equals(value)) {
            return Double.NEGATIVE_INFINITY;
        }
        return ((Number) value).doubleValue();
    }

    @SuppressWarnings("unchecked")
    private static Answer answerOf(Map<String, Object> recorded) {
        String type = (String) recorded.get("type");
        if ("noul".equals(type)) {
            double p = decodeNumber(recorded.get("noul"));
            return new Answer.Noul(p, Double.NaN, Double.NaN, 0.0);
        }
        Map<String, Double> probabilities = new LinkedHashMap<>();
        Map<String, Object> rawProbs = (Map<String, Object>) recorded.get("probabilities");
        rawProbs.forEach((k, v) -> probabilities.put(k, decodeNumber(v)));
        if ("score".equals(type)) {
            return new Answer.Score(0.0, Map.of(), probabilities, Double.NaN, Double.NaN, 0.0);
        }
        String choice = probabilities.isEmpty() ? "" : probabilities.keySet().iterator().next();
        return new Answer.Choice(choice, probabilities, Double.NaN, Double.NaN, 0.0);
    }

    @TestFactory
    @DisplayName("every typed jev_confidence fixture case matches Python bit for bit")
    @SuppressWarnings("unchecked")
    List<DynamicTest> recordedCasesMatchBitForBit() {
        List<DynamicTest> tests = new ArrayList<>();
        int sumDiffersCount = 0;
        boolean sawChoiceTenths = false;
        boolean sawScoreTenths = false;
        for (Object raw : (List<Object>) family().get("cases")) {
            Map<String, Object> entry = (Map<String, Object>) raw;
            if (!Boolean.TRUE.equals(entry.get("typed"))) {
                continue;
            }
            String name = (String) entry.get("name");
            if (name.startsWith("sum-differs-")) {
                sumDiffersCount++;
                if ("sum-differs-choice-tenths".equals(name)) {
                    sawChoiceTenths = true;
                }
                if ("sum-differs-score-tenths".equals(name)) {
                    sawScoreTenths = true;
                }
            }
            Map<String, Object> rawAnswer = (Map<String, Object>) entry.get("answer");
            Object expectedRaw = entry.get("expected");
            tests.add(dynamicTest(name, () -> {
                Answer answer = answerOf(rawAnswer);
                OptionalDouble actual = ConfidenceGate.jevConfidence(answer);
                if (expectedRaw == null) {
                    assertTrue(actual.isEmpty(),
                            () -> name + ": expected empty, got " + actual);
                } else {
                    double expected = ((Number) expectedRaw).doubleValue();
                    assertTrue(actual.isPresent(),
                            () -> name + ": expected " + expected + ", got empty");
                    assertEquals(expected, actual.getAsDouble(),
                            name + ": must match Python bit for bit");
                }
            }));
        }
        final int sumDiffers = sumDiffersCount;
        assertTrue(sumDiffers >= 9,
                () -> "fixture must retain the sum-differs-* Neumaier cases, found " + sumDiffers);
        assertTrue(sawChoiceTenths, "fixture must contain sum-differs-choice-tenths");
        assertTrue(sawScoreTenths, "fixture must contain sum-differs-score-tenths");
        return tests;
    }

    @Test
    @DisplayName("score level keys are ordered numerically regardless of map iteration order")
    void scoreLevelsOrderedByIntegerKey() {
        Map<String, Double> outOfOrder = new LinkedHashMap<>();
        outOfOrder.put("10", 0.9);
        outOfOrder.put("2", 0.05);
        outOfOrder.put("0", 0.05);

        Map<String, Double> inOrder = new LinkedHashMap<>();
        inOrder.put("0", 0.05);
        inOrder.put("2", 0.05);
        inOrder.put("10", 0.9);

        OptionalDouble fromOutOfOrder = ConfidenceGate.jevConfidence(
                new Answer.Score(0.0, Map.of(), outOfOrder, 0.0, 0.0, 0.0));
        OptionalDouble fromInOrder = ConfidenceGate.jevConfidence(
                new Answer.Score(0.0, Map.of(), inOrder, 0.0, 0.0, 0.0));

        assertTrue(fromOutOfOrder.isPresent());
        assertEquals(fromInOrder.orElseThrow(), fromOutOfOrder.getAsDouble());
    }

    @Test
    @DisplayName("null answer, null probability maps/values, and non-integer score keys return empty")
    void malformedJavaInputsReturnEmpty() {
        assertTrue(ConfidenceGate.jevConfidence(null).isEmpty());
        assertTrue(ConfidenceGate.jevConfidence(
                new Answer.Choice("a", null, 0.0, 0.0, 0.0)).isEmpty());
        assertTrue(ConfidenceGate.jevConfidence(
                new Answer.Score(0.0, Map.of(), null, 0.0, 0.0, 0.0)).isEmpty());

        Map<String, Double> withNullValue = new HashMap<>();
        withNullValue.put("a", 0.5);
        withNullValue.put("b", null);
        assertTrue(ConfidenceGate.jevConfidence(
                new Answer.Choice("a", withNullValue, 0.0, 0.0, 0.0)).isEmpty());

        Map<String, Double> nonIntegerLevels = new LinkedHashMap<>();
        nonIntegerLevels.put("low", 0.5);
        nonIntegerLevels.put("high", 0.5);
        assertTrue(ConfidenceGate.jevConfidence(
                new Answer.Score(0.0, Map.of(), nonIntegerLevels, 0.0, 0.0, 0.0)).isEmpty());
    }
}
