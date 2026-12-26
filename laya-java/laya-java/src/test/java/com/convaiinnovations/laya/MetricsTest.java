package com.convaiinnovations.laya;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

/** {@link Metrics}, against {@code metrics.json}. */
@SuppressWarnings("unchecked")
final class MetricsTest {

    private final Map<String, Object> fixture = Fixtures.load("metrics.json");

    @Test
    @DisplayName("eceScore is ece_score, its edge cases and refusals included")
    void eceScore() {
        for (Object item : (List<Object>) fixture.get("ece")) {
            Map<String, Object> c = (Map<String, Object>) item;
            double[] confidence = doubles(c.get("confidence"));
            double[] correct = doubles(c.get("correct"));
            int bins = ((Number) c.get("bins")).intValue();
            if (c.containsKey("error")) {
                assertEquals(c.get("error"), assertThrows(IllegalArgumentException.class,
                        () -> Metrics.eceScore(confidence, correct, bins)).getMessage());
            } else {
                assertEquals(number(c.get("value")),
                        Metrics.eceScore(confidence, correct, bins), 0.0);
            }
        }
    }

    @Test
    @DisplayName("confidenceFromProbs is confidence_from_probs")
    void confidenceFromProbs() {
        for (Object item : (List<Object>) fixture.get("confidence_from_probs")) {
            Map<String, Object> c = (Map<String, Object>) item;
            // NumPy's log may differ from Java's in the last bit.
            assertEquals(number(c.get("value")), Metrics.confidenceFromProbs(
                    doubles(c.get("p")), ((Number) c.get("k")).intValue()), 1e-14);
        }
    }

    @Test
    @DisplayName("QTYPES is the reference's")
    void qtypes() {
        List<String> expected = new ArrayList<>();
        ((Map<String, Object>) fixture.get("qtypes")).forEach(
                (name, code) -> expected.add(name + "=" + ((Number) code).intValue()));
        assertEquals(expected, Metrics.QTYPES.entrySet().stream().map(String::valueOf).toList());
        assertThrows(UnsupportedOperationException.class, () -> Metrics.QTYPES.put("x", 3));
    }

    private static double number(Object value) {
        return "nan".equals(value) ? Double.NaN : ((Number) value).doubleValue();
    }

    private static double[] doubles(Object values) {
        return ((List<Object>) values).stream().mapToDouble(MetricsTest::number).toArray();
    }
}
