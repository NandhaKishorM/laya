package com.convaiinnovations.laya.config;

import com.convaiinnovations.laya.Question;
import com.convaiinnovations.laya.json.Json;
import com.convaiinnovations.laya.json.PythonJson;
import com.convaiinnovations.laya.lang.UnicodeTables;
import java.io.IOException;
import java.io.Reader;
import java.math.BigDecimal;
import java.math.BigInteger;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import java.util.TreeSet;
import java.util.regex.Pattern;

/**
 * Reads and validates a calibration JSON file written by Python's {@code Agent.save_calibration},
 * and applies its optional histogram-binning map.
 *
 * <p>Ports {@code apply_calibration_payload}, {@code _install_temperatures} and
 * {@code apply_binning_map} from {@code laya/calibrate.py}, together with {@code clamp_temperature},
 * {@code temperature_rejected} and {@code warn_unreachable_temperature_buckets} from
 * {@code laya/common.py}. Only the loading and applying side is ported; the fitters and
 * {@code save_calibration} are not.
 *
 * <p><b>Warnings.</b> Like {@link com.convaiinnovations.laya.sequence.WindowPlan.Budget},
 * {@link Payload#warnings()} carries the reference's warning text as data <em>and</em> logs each
 * warning through {@link System.Logger} at {@code WARNING}. Python's version-2 checkpoint-identity
 * warning ({@code _warn_if_identity_mismatch}) is not emitted because {@code laya-java} has no
 * equivalent of Python's {@code model_id_or_path}/{@code subfolder} string; the {@code version}
 * field is still validated identically.
 */
public final class CalibrationFile {

    /** Current calibration schema version written by Python's {@code save_calibration}. */
    public static final int VERSION = 2;

    /** CPython's integer-string digit limit ({@code sys.int_info.default_max_str_digits}). */
    private static final int MAX_INT_DIGITS = 4300;

    private static final Pattern INT_SHAPE = Pattern.compile("^[+-]?[0-9]+(?:_[0-9]+)*$");
    private static final Pattern FLOAT_SHAPE = Pattern.compile(
            "^[+-]?(?:(?:[0-9]+(?:_[0-9]+)*)(?:\\.(?:[0-9]+(?:_[0-9]+)*)?)?"
            + "|\\.[0-9]+(?:_[0-9]+)*)(?:[eE][+-]?[0-9]+(?:_[0-9]+)*)?$");

    private static final Set<String> TEMP_BUCKETS = buildTempBuckets();

    private CalibrationFile() {
    }

    /**
     * One bucket of a histogram-binning map: {@code bins} equal-width bins over {@code [0, 1]} and
     * one recalibrated confidence per bin.
     */
    public record BinningEntry(int bins, List<Double> values) {
        public BinningEntry {
            values = List.copyOf(values);
        }
    }

    /**
     * The validated calibration state to install on an {@link AgentConfig}: clamped temperatures,
     * clamped per-bucket temperatures, optional binning map ({@code null} when absent or null in
     * the file, which clears any existing map), and any warnings emitted during loading.
     */
    public record Payload(
            double[] temperature,
            Map<String, Double> temperatureByOptions,
            Map<String, BinningEntry> binningMap,
            List<String> warnings) {

        public Payload {
            temperature = temperature.clone();
            temperatureByOptions = Collections.unmodifiableMap(
                    new LinkedHashMap<>(temperatureByOptions));
            binningMap = binningMap == null ? null
                    : Collections.unmodifiableMap(new LinkedHashMap<>(binningMap));
            warnings = List.copyOf(warnings);
        }

        /** A defensive copy of the three per-type temperatures. */
        @Override
        public double[] temperature() {
            return temperature.clone();
        }
    }

    /**
     * Reads a calibration JSON file from disk (UTF-8, accepting a leading BOM like Python's
     * {@code utf-8-sig}) and validates it.
     */
    public static Payload load(Path path) throws IOException {
        Objects.requireNonNull(path, "path must not be null");
        String text = Files.readString(path, StandardCharsets.UTF_8);
        return fromJson(text);
    }

    /** Reads a calibration JSON document from {@code reader} (accepting a leading UTF-8 BOM). */
    public static Payload fromReader(Reader reader) throws IOException {
        Objects.requireNonNull(reader, "reader must not be null");
        StringBuilder sb = new StringBuilder();
        char[] buf = new char[4096];
        int n;
        while ((n = reader.read(buf)) != -1) {
            sb.append(buf, 0, n);
        }
        return fromJson(sb.toString());
    }

    /** Parses and validates a calibration JSON string (accepting a leading UTF-8 BOM). */
    public static Payload fromJson(String json) {
        Objects.requireNonNull(json, "json must not be null");
        String stripped = !json.isEmpty() && json.charAt(0) == '\uFEFF'
                ? json.substring(1) : json;
        return apply(Json.parsePython(stripped));
    }

    /**
     * Validates a parsed JSON value the way Python's {@code apply_calibration_payload} does,
     * clamps temperatures into {@code [TEMP_MIN, TEMP_MAX]}, and returns the state to install.
     *
     * @throws IllegalArgumentException with Python's {@code ValueError} text when the payload
     *     shape or a binning-map entry is invalid
     */
    public static Payload apply(Object parsed) {
        if (!(parsed instanceof Map<?, ?> root)) {
            throw new IllegalArgumentException(
                    "calibration JSON must be an object, got " + typeName(parsed));
        }

        // Validate version identically to Python. Version-2 checkpoint identity is not compared
        // because laya-java has no equivalent of Python's model_id_or_path string.
        readVersion(root);

        Object rawTemps = root.get("temperature");
        if (!(rawTemps instanceof List<?> temperature) || temperature.size() != 3) {
            throw new IllegalArgumentException(
                    "calibration JSON must contain temperature: [3 floats]");
        }

        // Absent or explicit null both mean "no per-bucket overrides".
        Map<?, ?> rawByOptions = Collections.emptyMap();
        Object byOptionsVal = root.get("temperature_by_options");
        if (byOptionsVal != null) {
            if (!(byOptionsVal instanceof Map<?, ?> map)) {
                throw new IllegalArgumentException(
                        "calibration JSON temperature_by_options must be an object of bucket -> "
                        + "float, got " + typeName(byOptionsVal));
            }
            rawByOptions = map;
        }

        Map<String, BinningEntry> binning = readBinningMap(root);

        List<String> warnings = new ArrayList<>();
        double[] applied = new double[3];
        for (int i = 0; i < 3; i++) {
            applied[i] = clampTemperature(temperature.get(i));
        }
        Map<String, Double> appliedByOptions = new LinkedHashMap<>();
        for (Map.Entry<?, ?> entry : rawByOptions.entrySet()) {
            appliedByOptions.put(String.valueOf(entry.getKey()),
                    clampTemperature(entry.getValue()));
        }

        warnUnreachableBuckets(appliedByOptions.keySet(), warnings);

        List<String> rejected = new ArrayList<>();
        for (int i = 0; i < temperature.size(); i++) {
            Object raw = temperature.get(i);
            if (temperatureRejected(raw, applied[i])) {
                rejected.add("temperature[" + i + "]=" + pyRepr(raw) + " -> "
                        + formatG(applied[i]));
            }
        }
        for (Map.Entry<?, ?> entry : rawByOptions.entrySet()) {
            String key = String.valueOf(entry.getKey());
            Object raw = entry.getValue();
            double app = appliedByOptions.get(key);
            if (temperatureRejected(raw, app)) {
                rejected.add(key + "=" + pyRepr(raw) + " -> " + formatG(app));
            }
        }
        if (!rejected.isEmpty()) {
            warnings.add("laya: calibration temperatures are invalid or outside ["
                    + formatG(AgentConfig.TEMP_MIN) + ", " + formatG(AgentConfig.TEMP_MAX)
                    + "]; using " + String.join(", ", rejected)
                    + ". Treat confidence from the affected entries as uncalibrated.");
        }

        for (String warning : warnings) {
            System.getLogger(CalibrationFile.class.getName())
                    .log(System.Logger.Level.WARNING, warning);
        }

        return new Payload(applied, appliedByOptions, binning, warnings);
    }

    /**
     * Ports Python's {@code apply_binning_map(confidence, bucket, binning_map)}: returns the
     * recalibrated confidence for the bin {@code confidence} falls in, or {@code confidence}
     * itself when {@code binningMap} is null or has no entry for {@code bucket}.
     *
     * @throws IllegalArgumentException for NaN or infinite {@code confidence} when {@code bucket}
     *     is present in {@code binningMap} (matching Python's {@code int(float(confidence) * bins)})
     */
    public static double applyBinning(double confidence, String bucket,
                                      Map<String, BinningEntry> binningMap) {
        if (binningMap == null) {
            return confidence;
        }
        BinningEntry entry = binningMap.get(bucket);
        if (entry == null) {
            return confidence;
        }
        int bins = entry.bins();
        double scaled = confidence * bins;
        if (Double.isNaN(scaled)) {
            throw new IllegalArgumentException("cannot convert float NaN to integer");
        }
        if (Double.isInfinite(scaled)) {
            throw new IllegalArgumentException("cannot convert float infinity to integer");
        }
        int bin;
        if (scaled <= 0.0) {
            bin = 0;
        } else if (scaled >= bins - 1) {
            bin = bins - 1;
        } else {
            bin = (int) scaled;
        }
        return entry.values().get(bin);
    }

    // ------------------------------------------------------------------ version

    private static BigInteger readVersion(Map<?, ?> root) {
        Object raw = root.get("version");
        if (raw == null) {
            return BigInteger.ONE;
        }
        String message = "calibration JSON version must be an integer, got " + pyRepr(raw);
        if (raw instanceof Long l) {
            return BigInteger.valueOf(l);
        }
        if (raw instanceof BigInteger big) {
            return big;
        }
        if (raw instanceof Double d) {
            if (Double.isFinite(d) && d == Math.floor(d)) {
                return new BigDecimal(d).toBigIntegerExact();
            }
            throw new IllegalArgumentException(message);
        }
        if (raw instanceof String s) {
            BigInteger parsed = tryParsePythonInt(s);
            if (parsed != null) {
                return parsed;
            }
            throw new IllegalArgumentException(message);
        }
        throw new IllegalArgumentException(message);
    }

    /** Python's {@code int(str)}: strips Unicode whitespace, maps Unicode Nd digits to ASCII. */
    private static BigInteger tryParsePythonInt(String text) {
        StringBuilder ascii = new StringBuilder(text.length());
        int i = 0;
        while (i < text.length()) {
            int cp = text.codePointAt(i);
            i += Character.charCount(cp);
            if (cp < 128) {
                ascii.append((char) cp);
            } else if (UnicodeTables.isSpace(cp)) {
                ascii.append(' ');
            } else if (Character.getType(cp) == Character.DECIMAL_DIGIT_NUMBER) {
                int digit = Character.digit(cp, 10);
                if (digit < 0) {
                    return null;
                }
                ascii.append((char) ('0' + digit));
            } else {
                return null;
            }
        }
        String s = trimAsciiWhitespace(ascii.toString());
        if (!INT_SHAPE.matcher(s).matches()) {
            return null;
        }
        String unsigned = (s.charAt(0) == '+' || s.charAt(0) == '-')
                ? s.substring(1) : s;
        String digits = unsigned.replace("_", "");
        if (digits.length() > MAX_INT_DIGITS) {
            return null;
        }
        BigInteger value = new BigInteger(digits);
        return s.charAt(0) == '-' ? value.negate() : value;
    }

    // ------------------------------------------------------------------ binning map

    private static Map<String, BinningEntry> readBinningMap(Map<?, ?> root) {
        Object raw = root.get("binning_map");
        if (raw == null) {
            return null;
        }
        if (!(raw instanceof Map<?, ?> map)) {
            throw new IllegalArgumentException(
                    "calibration JSON binning_map must be an object of bucket -> {bins, values}, "
                    + "got " + typeName(raw));
        }
        Map<String, BinningEntry> result = new LinkedHashMap<>();
        for (Map.Entry<?, ?> kv : map.entrySet()) {
            String name = String.valueOf(kv.getKey());
            Object entryRaw = kv.getValue();
            String at = "calibration JSON binning_map[" + PythonJson.repr(name) + "]";
            if (!(entryRaw instanceof Map<?, ?> entry)) {
                throw new IllegalArgumentException(
                        at + " must be an object with \"bins\" and \"values\", got "
                        + typeName(entryRaw));
            }
            Object binsRaw = entry.get("bins");
            Object valuesRaw = entry.get("values");
            BigInteger bins = binsRaw instanceof Long l ? BigInteger.valueOf(l)
                    : binsRaw instanceof BigInteger b ? b : null;
            if (bins == null || bins.compareTo(BigInteger.ONE) < 0) {
                throw new IllegalArgumentException(
                        at + " must have an integer \"bins\" >= 1, got " + pyRepr(binsRaw));
            }
            if (!(valuesRaw instanceof List<?> values)
                    || !BigInteger.valueOf(values.size()).equals(bins)) {
                throw new IllegalArgumentException(
                        at + " must have \"values\" of length \"bins\" (" + bins + ")");
            }
            String numbersMsg = at + " values must be numbers, got " + pyRepr(values);
            // Match Python's `[float(v) for v in values]` running before the isinstance check:
            // an integer too large for a double raises OverflowError -> "values must be numbers".
            List<Double> parsed = new ArrayList<>(values.size());
            for (Object v : values) {
                if (v instanceof BigInteger big && Double.isInfinite(big.doubleValue())) {
                    throw new IllegalArgumentException(numbersMsg);
                }
                Double converted = tryConvertPythonFloat(v);
                if (converted == null) {
                    throw new IllegalArgumentException(numbersMsg);
                }
                parsed.add(converted);
            }
            for (Object v : values) {
                if (v instanceof Boolean
                        || !(v instanceof Long || v instanceof BigInteger || v instanceof Double)) {
                    throw new IllegalArgumentException(numbersMsg);
                }
            }
            for (double v : parsed) {
                if (!Double.isFinite(v)) {
                    throw new IllegalArgumentException(
                            at + " values must be finite, got " + pyRepr(values));
                }
                if (!(0.0 <= v && v <= 1.0)) {
                    throw new IllegalArgumentException(
                            at + " values must be in [0, 1], got " + pyRepr(values));
                }
            }
            result.put(name, new BinningEntry(bins.intValueExact(), parsed));
        }
        return result;
    }

    // ------------------------------------------------------------------ temperatures & warnings

    private static double clampTemperature(Object raw) {
        if (raw instanceof Boolean) {
            return 1.0;
        }
        Double value = tryConvertPythonFloat(raw);
        if (value == null || !Double.isFinite(value)) {
            return 1.0;
        }
        return Math.min(AgentConfig.TEMP_MAX, Math.max(AgentConfig.TEMP_MIN, value));
    }

    private static boolean temperatureRejected(Object raw, double applied) {
        if (raw instanceof Boolean) {
            return true;
        }
        if (raw instanceof BigInteger big && Double.isInfinite(big.doubleValue())) {
            return true;
        }
        Double value = tryConvertPythonFloat(raw);
        return value == null || value != applied;
    }

    private static void warnUnreachableBuckets(Set<String> keys, List<String> warnings) {
        TreeSet<String> unknown = new TreeSet<>();
        for (String key : keys) {
            if (!TEMP_BUCKETS.contains(key)) {
                unknown.add(key);
            }
        }
        if (!unknown.isEmpty()) {
            StringBuilder joined = new StringBuilder();
            boolean first = true;
            for (String key : unknown) {
                if (!first) {
                    joined.append(", ");
                }
                first = false;
                joined.append(PythonJson.repr(key));
            }
            warnings.add("laya: this calibration JSON has temperature_by_options key(s) no "
                    + "question can ask for: " + joined + "; these entries never apply. A bucket "
                    + "is '<choice|score|noul>:<2|3-5|6-10|11+>' (see common.temp_bucket).");
        }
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

    // ------------------------------------------------------------------ Python conversions & repr

    private static Double tryConvertPythonFloat(Object raw) {
        if (raw instanceof Boolean b) {
            return b ? 1.0 : 0.0;
        }
        if (raw instanceof Double d) {
            return d;
        }
        if (raw instanceof Long l) {
            return l.doubleValue();
        }
        if (raw instanceof BigInteger big) {
            return big.doubleValue();
        }
        if (raw instanceof Number n) {
            return n.doubleValue();
        }
        if (raw instanceof String s) {
            return tryParsePythonFloat(s);
        }
        return null;
    }

    private static Double tryParsePythonFloat(String text) {
        StringBuilder ascii = new StringBuilder(text.length());
        int i = 0;
        while (i < text.length()) {
            int cp = text.codePointAt(i);
            i += Character.charCount(cp);
            if (cp < 128) {
                ascii.append((char) cp);
            } else if (UnicodeTables.isSpace(cp)) {
                ascii.append(' ');
            } else if (Character.getType(cp) == Character.DECIMAL_DIGIT_NUMBER) {
                int digit = Character.digit(cp, 10);
                if (digit < 0) {
                    return null;
                }
                ascii.append((char) ('0' + digit));
            } else {
                return null;
            }
        }
        String s = trimAsciiWhitespace(ascii.toString());
        if (s.isEmpty()) {
            return null;
        }
        boolean negative = s.charAt(0) == '-';
        String body = (s.charAt(0) == '+' || s.charAt(0) == '-') ? s.substring(1) : s;
        if (body.equalsIgnoreCase("inf") || body.equalsIgnoreCase("infinity")) {
            return negative ? Double.NEGATIVE_INFINITY : Double.POSITIVE_INFINITY;
        }
        if (body.equalsIgnoreCase("nan")) {
            return Double.NaN;
        }
        if (!FLOAT_SHAPE.matcher(s).matches()) {
            return null;
        }
        try {
            return Double.valueOf(s.replace("_", ""));
        } catch (NumberFormatException e) {
            return null;
        }
    }

    private static String trimAsciiWhitespace(String s) {
        int start = 0;
        int end = s.length();
        while (start < end && isAsciiWhitespace(s.charAt(start))) {
            start++;
        }
        while (end > start && isAsciiWhitespace(s.charAt(end - 1))) {
            end--;
        }
        return s.substring(start, end);
    }

    private static boolean isAsciiWhitespace(char c) {
        return c == ' ' || c == '\t' || c == '\n' || c == '\u000B' || c == '\f' || c == '\r';
    }

    private static String pyRepr(Object value) {
        if (value == null) {
            return "None";
        }
        if (value instanceof Boolean b) {
            return b ? "True" : "False";
        }
        if (value instanceof Long || value instanceof BigInteger) {
            return value.toString();
        }
        if (value instanceof Double d) {
            if (Double.isNaN(d)) {
                return "nan";
            }
            if (Double.isInfinite(d)) {
                return d > 0 ? "inf" : "-inf";
            }
            return PythonJson.repr(d);
        }
        if (value instanceof String s) {
            return PythonJson.repr(s);
        }
        if (value instanceof List<?> list) {
            StringBuilder sb = new StringBuilder("[");
            for (int i = 0; i < list.size(); i++) {
                if (i > 0) {
                    sb.append(", ");
                }
                sb.append(pyRepr(list.get(i)));
            }
            return sb.append(']').toString();
        }
        if (value instanceof Map<?, ?> map) {
            StringBuilder sb = new StringBuilder("{");
            boolean first = true;
            for (Map.Entry<?, ?> entry : map.entrySet()) {
                if (!first) {
                    sb.append(", ");
                }
                first = false;
                sb.append(pyRepr(entry.getKey())).append(": ").append(pyRepr(entry.getValue()));
            }
            return sb.append('}').toString();
        }
        return String.valueOf(value);
    }

    private static String typeName(Object value) {
        if (value == null) {
            return "NoneType";
        }
        if (value instanceof Boolean) {
            return "bool";
        }
        if (value instanceof Long || value instanceof BigInteger) {
            return "int";
        }
        if (value instanceof Double) {
            return "float";
        }
        if (value instanceof String) {
            return "str";
        }
        if (value instanceof List<?>) {
            return "list";
        }
        return "dict";
    }

    /** Python's {@code "%g"} for a finite double (temperatures clamped into {@code [0.5, 5.0]}). */
    private static String formatG(double value) {
        String scientific = String.format(Locale.ROOT, "%.5e", value);
        int marker = scientific.indexOf('e');
        if (marker < 0) {
            return scientific;
        }
        int exponent = Integer.parseInt(scientific.substring(marker + 1));
        if (exponent < -4 || exponent >= 6) {
            return trimTrailingZeros(scientific.substring(0, marker))
                    + String.format(Locale.ROOT, "e%s%02d", exponent < 0 ? "-" : "+",
                            Math.abs(exponent));
        }
        return trimTrailingZeros(String.format(Locale.ROOT, "%." + (5 - exponent) + "f", value));
    }

    private static String trimTrailingZeros(String decimal) {
        if (decimal.indexOf('.') < 0) {
            return decimal;
        }
        int end = decimal.length();
        while (end > 0 && decimal.charAt(end - 1) == '0') {
            end--;
        }
        if (end > 0 && decimal.charAt(end - 1) == '.') {
            end--;
        }
        return decimal.substring(0, end);
    }
}
