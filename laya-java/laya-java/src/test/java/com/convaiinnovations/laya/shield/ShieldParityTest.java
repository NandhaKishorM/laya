package com.convaiinnovations.laya.shield;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.convaiinnovations.laya.Fixtures;
import com.convaiinnovations.laya.json.Json;
import java.io.IOException;
import java.math.BigInteger;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.function.UnaryOperator;
import java.util.stream.Stream;
import org.junit.jupiter.api.DynamicTest;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.TestFactory;
import org.junit.jupiter.api.io.TempDir;

/**
 * Replays {@code fixtures/shield.json}, what Python's {@code laya.shield} answered and saved. The format is in
 * {@code scripts/shield_cases.py}. No model.
 */
class ShieldParityTest {

    private static final Map<String, Object> DOC = Fixtures.load("shield.json");
    private static final double T = 1_800_000_000.0;

    @TempDir
    Path folder;

    private static byte[] key() {
        String hex = (String) DOC.get("key");
        byte[] key = new byte[hex.length() / 2];
        for (int i = 0; i < key.length; i++) {
            key[i] = (byte) Integer.parseInt(hex.substring(2 * i, 2 * i + 2), 16);
        }
        return key;
    }

    @TestFactory
    Stream<DynamicTest> aRecordedStoryIsAnsweredAndSavedAsPythonDoes() {
        List<Map<String, Object>> scenarios = maps(DOC.get("scenarios"));
        assertFalse(scenarios.isEmpty());
        return scenarios.stream().map(scenario -> {
            String name = (String) scenario.get("name");
            return DynamicTest.dynamicTest(name,
                    () -> replay(scenario, Files.createDirectory(folder.resolve(name)).resolve("state.json")));
        });
    }

    @Test
    void fingerprintsArePythons() {
        Shield shield = Shield.builder().build();
        shield.useKey(key());
        for (List<Object> row : rows("ids")) {
            assertEquals(row.get(2), shield.id((String) row.get(0), (String) row.get(1)), row.toString());
        }
    }

    @Test
    void textsThatLookForHolesArePythons() {
        for (List<Object> row : rows("holes")) {
            Answer answer = Shield.builder().build()
                    .check(Event.of("other").text((String) row.get(0)).build(), T);
            assertEquals(row.get(1), answer.reasons().contains("looks_for_holes"), (String) row.get(0));
        }
    }

    @Test
    void recordNumbersAndNeighbourhoodsArePythons() {
        for (List<Object> row : rows("records")) {
            assertEquals(row.get(1), ShieldText.record((String) row.get(0)), row.toString());
        }
        for (List<Object> row : rows("nets")) {
            assertEquals(row.get(1), Shield.net((String) row.get(0)), row.toString());
        }
    }

    @Test
    void eventsFromOutsideAreReadAndRefusedAsPythonDoes() {
        List<Map<String, Object>> rows = maps(DOC.get("from_json"));
        assertFalse(rows.isEmpty());
        for (Map<String, Object> row : rows) {
            Object data = Json.parsePython((String) row.get("json"));
            if (row.containsKey("event")) {
                assertEquals(event(row.get("event"), v -> v), Event.fromJson(data), (String) row.get("json"));
            } else {
                var refused = assertThrows(IllegalArgumentException.class, () -> Event.fromJson(data),
                        (String) row.get("json"));
                assertEquals(row.get("error"), refused.getMessage(), (String) row.get("json"));
            }
        }
    }

    private static void replay(Map<String, Object> scenario, Path path) throws IOException {
        Map<String, Object> options = scenario;
        Shield shield = open(options, null);
        Map<Integer, List<String>> ids = new HashMap<>();
        List<Map<String, Object>> steps = maps(scenario.get("steps"));
        assertFalse(steps.isEmpty());

        for (int index = 0; index < steps.size(); index++) {
            Map<String, Object> step = steps.get(index);
            String op = (String) step.get("op");
            String where = "#" + index + " " + op;
            switch (op) {
                case "check" -> {
                    try {
                        Answer answer = shield.check(event(step.get("event"), v -> v), real(step.get("now")));
                        ids.put(index, List.of(answer.checkId()));
                        assertEquals(expected(list(step.get("out")), 0), out(answer), where);
                    } catch (IllegalArgumentException refused) {
                        assertEquals(step.get("error"), refused.getMessage(), where);
                    }
                }
                case "bulk" -> {
                    List<String> made = new ArrayList<>();
                    ids.put(index, made);
                    List<String> outs = new ArrayList<>();
                    List<Integer> lengths = new ArrayList<>();
                    long confirmed = 0;
                    long offset = (Long) step.get("offset");
                    long mod = (Long) step.get("mod");
                    long count = (Long) step.get("count");
                    for (long i = 0; i < count; i++) {
                        double now = real(step.get("start")) + i * real(step.get("step"));
                        long n = i;
                        Answer answer = shield.check(event(step.get("event"), v -> v.replace("{i}", "" + n)
                                .replace("{n}", "" + (n + offset)).replace("{m}", "" + (n % mod))), now);
                        made.add(answer.checkId());
                        String out = out(answer);
                        int last = outs.size() - 1;
                        if (last >= 0 && outs.get(last).equals(out)) {
                            lengths.set(last, lengths.get(last) + 1);
                        } else {
                            outs.add(out);
                            lengths.add(1);
                        }
                        if ((Boolean) step.get("confirm") && answer.verdict().equals("require_approval")
                                && shield.confirm(answer.checkId(), now + real(step.get("after")))) {
                            confirmed++;
                        }
                    }
                    List<String> runs = new ArrayList<>();
                    for (int i = 0; i < outs.size(); i++) {
                        runs.add(lengths.get(i) + "x" + outs.get(i));
                    }
                    List<String> recorded = new ArrayList<>();
                    for (Object run : list(step.get("out"))) {
                        recorded.add(list(run).get(0) + "x" + expected(list(run), 1));
                    }
                    assertEquals(recorded, runs, where);
                    assertEquals(step.get("confirmed"), confirmed, where);
                }
                case "confirm" -> assertEquals(step.get("out"),
                        shield.confirm((String) target(step, ids), real(step.get("now"))), where);
                case "report" -> {
                    try {
                        Object target = target(step, ids);
                        String label = (String) step.get("label");
                        boolean reported = target instanceof Event e
                                ? shield.report(e, label, real(step.get("now")))
                                : shield.report((String) target, label, real(step.get("now")));
                        assertEquals(step.get("out"), reported, where);
                    } catch (IllegalArgumentException refused) {
                        assertEquals(step.get("error"), refused.getMessage(), where);
                    }
                }
                case "forget" -> shield.forgetChecks();
                case "save" -> {
                    shield.save(path);
                    String text = Files.readString(path, StandardCharsets.US_ASCII);
                    if (step.containsKey("numeric")) {
                        assertEquals(numeric(Json.parsePython((String) step.get("state"))),
                                numeric(Json.parsePython(text)), where);
                    } else {
                        if (step.containsKey("state")) {
                            assertEquals(step.get("state"), text, where);
                        }
                        assertEquals(step.get("length"), (long) text.length(), where);
                        assertEquals(step.get("sha256"), sha256(text), where);
                    }
                }
                case "restart" -> {
                    options = step;
                    shield = open(step, path);
                    ids.clear();
                }
                case "load" -> {
                    Files.writeString(path, (String) step.get("state"));
                    Files.writeString(path.resolveSibling(path.getFileName() + ".key"), (String) DOC.get("key"));
                    shield = open(options, path);
                    ids.clear();
                }
                default -> throw new AssertionError(where + ": unknown step");
            }
        }
    }

    private static Shield open(Map<String, Object> options, Path statePath) {
        Shield shield = Shield.builder()
                .traps(list(options.get("traps")).stream().map(String.class::cast).toList())
                .statePath(statePath)
                .maxAccounts(((Long) options.get("max_accounts")).intValue())
                .askNewDevice((Boolean) options.get("ask_new_device"))
                .build();
        if (statePath == null) {
            shield.useKey(key());
        }
        return shield;
    }

    private static Object target(Map<String, Object> step, Map<Integer, List<String>> ids) {
        if (step.containsKey("event")) {
            return event(step.get("event"), v -> v);
        }
        if (step.containsKey("id")) {
            return step.get("id");
        }
        int index = step.containsKey("index") ? ((Long) step.get("index")).intValue() : 0;
        return ids.get(((Long) step.get("ref")).intValue()).get(index);
    }

    private static Event event(Object json, UnaryOperator<String> fill) {
        Map<?, ?> map = (Map<?, ?>) json;
        Event.Builder event = Event.of(map.containsKey("action") ? fill.apply((String) map.get("action")) : "other");
        map.forEach((name, value) -> {
            String field = (String) name;
            switch (field) {
                case "action" -> { }
                case "account" -> event.account(fill.apply((String) value));
                case "role" -> event.role(fill.apply((String) value));
                case "session" -> event.session(fill.apply((String) value));
                case "ip" -> event.ip(fill.apply((String) value));
                case "device" -> event.device(fill.apply((String) value));
                case "ok" -> event.ok((Boolean) value);
                case "resource" -> event.resource(fill.apply((String) value));
                case "owner" -> event.owner(fill.apply((String) value));
                case "amount" -> event.amount(real(value));
                case "to" -> event.to(fill.apply((String) value));
                case "balance" -> event.balance(value == null ? null : real(value));
                case "text" -> event.text(fill.apply((String) value));
                default -> throw new AssertionError("unknown field " + field);
            }
        });
        return event.build();
    }

    private static double real(Object value) {
        if (value instanceof Number n) {
            return n.doubleValue();
        }
        return switch ((String) value) {
            case "nan" -> Double.NaN;
            case "inf" -> Double.POSITIVE_INFINITY;
            case "-inf" -> Double.NEGATIVE_INFINITY;
            default -> throw new AssertionError("not a number: " + value);
        };
    }

    private static String out(Answer a) {
        return a.verdict() + "|" + a.reasons() + "|" + a.score() + "|" + a.useOldContact() + "|" + a.allow();
    }

    private static String expected(List<?> out, int from) {
        return out.get(from) + "|" + out.get(from + 1) + "|" + real(out.get(from + 2)) + "|" + out.get(from + 3)
                + "|" + out.get(from).equals("allow_now");
    }

    // JSON values with every number as a double, so that 2 equals 2.0.
    private static Object numeric(Object value) {
        if (value instanceof Long || value instanceof Double || value instanceof BigInteger) {
            return ((Number) value).doubleValue();
        }
        if (value instanceof List<?> list) {
            return list.stream().map(ShieldParityTest::numeric).toList();
        }
        if (value instanceof Map<?, ?> map) {
            List<Object> entries = new ArrayList<>();
            map.forEach((k, v) -> entries.add(List.of(k, numeric(v))));
            return entries;
        }
        return value;
    }

    private static String sha256(String text) {
        try {
            byte[] digest = MessageDigest.getInstance("SHA-256").digest(text.getBytes(StandardCharsets.US_ASCII));
            return Shield.hex(digest, digest.length);
        } catch (NoSuchAlgorithmException impossible) {
            throw new IllegalStateException(impossible);
        }
    }

    private static List<?> list(Object value) {
        return (List<?>) value;
    }

    @SuppressWarnings("unchecked")
    private static List<Map<String, Object>> maps(Object value) {
        return (List<Map<String, Object>>) value;
    }

    @SuppressWarnings("unchecked")
    private static List<List<Object>> rows(String section) {
        List<List<Object>> rows = (List<List<Object>>) DOC.get(section);
        assertFalse(rows.isEmpty());
        return rows;
    }
}
