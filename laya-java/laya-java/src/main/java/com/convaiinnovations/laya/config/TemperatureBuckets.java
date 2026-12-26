package com.convaiinnovations.laya.config;

import com.convaiinnovations.laya.Question;
import com.convaiinnovations.laya.json.PythonJson;
import java.util.Arrays;
import java.util.Collection;
import java.util.HashSet;
import java.util.Set;
import java.util.TreeSet;
import java.util.stream.Collectors;

/** The bucket names a question can ask for, and Python's warning for a key outside them. */
final class TemperatureBuckets {

    private static final Set<String> TEMP_BUCKETS = buildTempBuckets();

    private TemperatureBuckets() {
    }

    /**
     * Ports the message of {@code warn_unreachable_temperature_buckets}: null when every key of
     * the {@code temperature_by_options} table {@code where} holds can apply.
     */
    static String unreachableWarning(Collection<String> keys, String where) {
        // Python sorts strings by code point, which is not String's UTF-16 order.
        TreeSet<String> unknown = new TreeSet<>((a, b) ->
                Arrays.compare(a.codePoints().toArray(), b.codePoints().toArray()));
        for (String key : keys) {
            if (!TEMP_BUCKETS.contains(key)) {
                unknown.add(key);
            }
        }
        if (unknown.isEmpty()) {
            return null;
        }
        return "laya: " + where + " has temperature_by_options key(s) no question can ask for: "
                + unknown.stream().map(PythonJson::repr).collect(Collectors.joining(", "))
                + "; these entries never apply. A bucket is '<choice|score|noul>:<2|3-5|6-10|11+>' "
                + "(see common.temp_bucket).";
    }

    private static Set<String> buildTempBuckets() {
        Set<String> buckets = new HashSet<>();
        int[] counts = {2, 3, 6, 11};
        for (Question.Type type : Question.Type.values()) {
            for (int count : counts) {
                buckets.add(AgentConfig.temperatureBucket(type, count));
            }
        }
        return Set.copyOf(buckets);
    }
}
