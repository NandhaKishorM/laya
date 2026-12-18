package com.convaiinnovations.laya.json;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.convaiinnovations.laya.Fixtures;
import java.math.BigInteger;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

/**
 * {@link Json#parse(String)} must accept and refuse number literals identically to CPython's
 * {@code json.loads}, including the JSON number grammar and the 4,300-digit integer cap (which
 * counts digits only, excluding a leading minus sign).
 */
final class JsonNumbersTest {

    @Test
    @DisplayName("number literal accept/refuse and parsed values match CPython's json.loads")
    @SuppressWarnings("unchecked")
    void numberLiteralsMatchCPython() {
        List<Object> cases = (List<Object>) Fixtures.load("json_numbers.json").get("cases");
        int accepted = 0;
        int refused = 0;
        for (Object entry : cases) {
            Map<String, Object> row = (Map<String, Object>) entry;
            String input = (String) row.get("input");
            boolean shouldAccept = (Boolean) row.get("accepted");
            String label = abbreviate(input);
            if (shouldAccept) {
                Object actual = Json.parse(input);
                assertMatches((Map<String, Object>) row.get("parsed"), actual, label);
                accepted++;
            } else {
                assertThrows(Json.JsonException.class, () -> Json.parse(input),
                        "expected refusal for " + label);
                refused++;
            }
        }
        assertTrue(accepted >= 10, "expected substantial accepted cases, found " + accepted);
        assertTrue(refused >= 12, "expected substantial refused cases, found " + refused);
    }

    @SuppressWarnings("unchecked")
    private static void assertMatches(Map<String, Object> expected, Object actual, String label) {
        String type = (String) expected.get("type");
        switch (type) {
            case "int": {
                BigInteger expectedBig = new BigInteger((String) expected.get("value"));
                if (expectedBig.compareTo(BigInteger.valueOf(Long.MIN_VALUE)) >= 0
                        && expectedBig.compareTo(BigInteger.valueOf(Long.MAX_VALUE)) <= 0) {
                    Long actualLong = assertInstanceOf(Long.class, actual,
                            "expected Long for " + label);
                    assertEquals(expectedBig.longValue(), actualLong, "value for " + label);
                } else {
                    BigInteger actualBig = assertInstanceOf(BigInteger.class, actual,
                            "expected BigInteger for " + label);
                    assertEquals(expectedBig, actualBig, "value for " + label);
                }
                break;
            }
            case "float": {
                Double actualDouble = assertInstanceOf(Double.class, actual,
                        "expected Double for " + label);
                long expectedBits = ((Number) expected.get("bits")).longValue();
                assertEquals(expectedBits, Double.doubleToRawLongBits(actualDouble),
                        "IEEE bits for " + label);
                break;
            }
            case "list": {
                List<Object> expectedItems = (List<Object>) expected.get("items");
                List<?> actualList = assertInstanceOf(List.class, actual,
                        "expected List for " + label);
                assertEquals(expectedItems.size(), actualList.size(), "size for " + label);
                for (int i = 0; i < expectedItems.size(); i++) {
                    assertMatches((Map<String, Object>) expectedItems.get(i), actualList.get(i),
                            label + "[" + i + "]");
                }
                break;
            }
            default:
                throw new AssertionError("unknown recorded type: " + type);
        }
    }

    private static String abbreviate(String input) {
        if (input.length() <= 32) {
            return "'" + input + "'";
        }
        return "'" + input.substring(0, 16) + "...' (" + input.length() + " chars)";
    }
}
