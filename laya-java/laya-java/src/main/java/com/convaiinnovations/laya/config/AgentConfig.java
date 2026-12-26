package com.convaiinnovations.laya.config;

import com.convaiinnovations.laya.Question;
import com.convaiinnovations.laya.json.Json;
import com.convaiinnovations.laya.json.PythonJson;
import java.io.BufferedReader;
import java.io.IOException;
import java.io.Reader;
import java.io.StringReader;
import java.math.BigDecimal;
import java.math.BigInteger;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Collection;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.Set;

/**
 * A checkpoint's {@code rl_agent_config.json}: sequence budgets and the fitted temperatures.
 *
 * <p>A {@code lang_temperatures} key in the file is ignored, as in the reference: per-language
 * overrides come only from the {@code langTemperatures} argument of
 * {@link #fromModelDirectory(Path, Map)} and {@code Agent.open}.
 *
 * <p>These must be read from the checkpoint and never defaulted. The three shipped checkpoints
 * disagree on every one of them: english is {@code max_len 512 / head_max_len 192} with fitted
 * per-bucket temperatures, multilingual is {@code 1024/256} with none at all, and typed-decisions
 * is {@code 1024/256} with a fitted table of its own. A port that hard-coded the library's own
 * defaults would halve a multilingual state's budget.
 */
public final class AgentConfig {

    /**
     * A fitted temperature below 1 sharpens logits instead of softening them, and is refused.
     *
     * <p>Not a hypothetical: the english checkpoint ships {@code choice:11+} at <b>0.1006</b>, a
     * ~10x sharpener that publishes a 0.24 top probability as 0.99, and typed-decisions carries
     * the same value through from the checkpoint it was fine-tuned from. A caller gating on
     * confidence would be told a coin flip is a certainty, so the runtime confines every
     * temperature to {@code [0.5, 5.0]}. {@code TypedDecisionsParityTest} asserts the clamp
     * end to end on a 14-option question, where skipping it sharpens the recorded 0.3035 top
     * probability by roughly 5x without changing the argmax.
     */
    public static final double TEMP_MIN = 0.5;
    public static final double TEMP_MAX = 5.0;

    /**
     * One language's override table.
     *
     * <p>Copied at construction because both components are mutable: a {@code double[]} is an
     * array, and a {@code Map} is only as immutable as the instance behind it. Without the copy a
     * caller holding the array it passed in could retune a loaded checkpoint after the fact, and
     * every later prediction would quietly use the edited temperature.
     */
    public record LangTemperatures(double[] temperature, Map<String, Double> byOptions) {
        public LangTemperatures {
            temperature = temperature.clone();
            byOptions = Map.copyOf(byOptions);
        }
    }

    private final int maxLen;
    private final int headMaxLen;
    private final double[] temperature;
    private final Map<String, Double> temperatureByOptions;
    private final Map<String, LangTemperatures> langTemperatures;
    private final String encoder;
    private final Map<String, CalibrationFile.BinningEntry> binningMap;
    private final String optionLayout;

    private AgentConfig(int maxLen, int headMaxLen, double[] temperature,
                        Map<String, Double> temperatureByOptions,
                        Map<String, LangTemperatures> langTemperatures, String encoder,
                        Map<String, CalibrationFile.BinningEntry> binningMap,
                        String optionLayout) {
        this.maxLen = maxLen;
        this.headMaxLen = headMaxLen;
        // Copied rather than aliased. Both parsers already pass immutable maps, and `Map.copyOf`
        // returns such a map unchanged, so the load path pays nothing; what it buys is that a
        // caller who keeps the map (or array) it passed cannot retune a loaded checkpoint after
        // the fact. `temperature()` clones on the way out for the same reason.
        this.temperature = temperature.clone();
        this.temperatureByOptions = Map.copyOf(temperatureByOptions);
        this.langTemperatures = Map.copyOf(langTemperatures);
        this.encoder = encoder;
        this.binningMap = binningMap == null ? null
                : Collections.unmodifiableMap(new LinkedHashMap<>(binningMap));
        this.optionLayout = optionLayout;
    }

    /**
     * Loads {@code <modelDir>/rl_agent_config.json}.
     *
     * <p>This is loading a checkpoint to run its exported graph, so it refuses what the
     * reference's {@code ONNXAgent} refuses. {@link #fromReader} and {@link #fromJson} only parse.
     *
     * @throws IllegalArgumentException if {@code option_layout} is present and is not
     *     {@code "sequential"}
     */
    public static AgentConfig fromModelDirectory(Path modelDirectory) throws IOException {
        return fromModelDirectory(modelDirectory, null);
    }

    /**
     * {@link #fromModelDirectory(Path)} with the reference's {@code lang_temperatures} argument.
     * The argument is the only source of overrides: the file's own {@code lang_temperatures} is
     * never read. See {@link #resolveLangTemperatures}.
     *
     * @param langTemperatures the overrides, or null for none
     * @throws IllegalArgumentException also for a malformed override
     */
    public static AgentConfig fromModelDirectory(Path modelDirectory,
            Map<String, ?> langTemperatures) throws IOException {
        try (Reader reader = new BufferedReader(Files.newBufferedReader(
                modelDirectory.resolve("rl_agent_config.json"), StandardCharsets.UTF_8))) {
            Map<String, Object> document = document(reader);
            refuseUnsupportedLayout(document);
            return of(document, langTemperatures);
        }
    }

    /** Loads a config document from a reader. */
    public static AgentConfig fromReader(Reader reader) throws IOException {
        return of(document(reader), null);
    }

    private static Map<String, Object> document(Reader reader) throws IOException {
        Object parsed = Json.parse(reader);
        if (!(parsed instanceof Map)) {
            throw new Json.JsonException("an rl_agent_config.json must be a JSON object");
        }
        @SuppressWarnings("unchecked")
        Map<String, Object> document = (Map<String, Object>) parsed;
        return document;
    }

    /**
     * The exported graph takes the sequential-layout inputs only, so it would run a parallel
     * checkpoint without the masks it was trained with. An absent key means sequential; a present
     * one, {@code null} included, has to spell a layout.
     */
    private static void refuseUnsupportedLayout(Map<String, Object> document) {
        if (!document.containsKey("option_layout")) {
            return;
        }
        Object layout = document.get("option_layout");
        if ("sequential".equals(layout)) {
            return;
        }
        if ("parallel".equals(layout)) {
            throw new IllegalArgumentException(
                    "option_layout='parallel' is not supported by the ONNX runtime; load this "
                    + "checkpoint with laya.Agent");
        }
        throw new IllegalArgumentException(
                "option_layout must be one of sequential, parallel, got " + PythonJson.repr(layout));
    }

    /** Loads a config document from a string. For tests. */
    public static AgentConfig fromJson(String json) {
        try {
            return fromReader(new StringReader(json));
        } catch (IOException impossible) {
            throw new IllegalStateException("StringReader cannot fail", impossible);
        }
    }

    private static AgentConfig of(Map<String, Object> document, Map<String, ?> langTemperatures) {
        double[] temperature = {1.0, 1.0, 1.0};
        Object raw = document.get("temperature");
        if (raw != null && !(raw instanceof List)) {
            // Refused, not defaulted. The reference raises "Incompatible model" for a
            // non-list temperature; defaulting it to 1.0 let a corrupt or hand-edited checkpoint
            // load and then answer with an UNCALIBRATED temperature while reporting confidence as
            // though it were fitted. The wrong length was already refused here; only the wrong
            // type slipped through.
            throw new Json.JsonException(
                    "temperature must be a list of three values, one per question type, got "
                    + raw.getClass().getSimpleName());
        }
        // `raw != null`, not `instanceof List` again: the throw above means any non-null value
        // here is already a List, so a second type test reads as though it could fail on type
        // when the only thing it can distinguish is absence. A static analyser flagged it as
        // always-true, which it is.
        if (raw != null) {
            List<?> values = (List<?>) raw;
            if (values.size() != 3) {
                throw new Json.JsonException(
                        "temperature must be three values, one per question type, got "
                        + values.size());
            }
            for (int i = 0; i < 3; i++) {
                temperature[i] = clampTemperature(values.get(i));
            }
        }
        Map<String, Double> byOptions = new LinkedHashMap<>();
        Object tbo = document.get("temperature_by_options");
        if (tbo != null && !(tbo instanceof Map)) {
            // The reference calls .items() on it, so a non-mapping raises there too.
            throw new Json.JsonException(
                    "temperature_by_options must be a mapping, got "
                    + tbo.getClass().getSimpleName());
        }
        // Same here: absence is the only case left, so test for it directly.
        if (tbo != null) {
            for (Map.Entry<?, ?> entry : ((Map<?, ?>) tbo).entrySet()) {
                byOptions.put(String.valueOf(entry.getKey()), clampTemperature(entry.getValue()));
            }
        }
        warnUnreachableBuckets(byOptions.keySet(), "this checkpoint");
        Map<String, LangTemperatures> languages =
                resolveLangTemperatures(langTemperatures, temperature);
        Object rawLayout = document.get("option_layout");
        String optionLayout = rawLayout instanceof String ? (String) rawLayout : null;
        return new AgentConfig(
                Json.integer(document, "max_len", 512),
                Json.integer(document, "head_max_len", 192),
                temperature, Map.copyOf(byOptions), languages,
                Json.string(document, "encoder", null),
                null, optionLayout);
    }

    /**
     * Parses the {@code lang_temperatures} option into {@code language -> table}.
     *
     * <p>A {@code null} entry or a {@code null} temperature both mean "inherit the checkpoint's
     * own", which is how the Python resolver and the {@code laya-ts} port read the same option.
     * Keys are normalised to the part before a {@code -}, lower-cased, so {@code zh-Hans} and
     * {@code ZH} reach the same table.
     */
    public static Map<String, LangTemperatures> resolveLangTemperatures(
            Object raw, double[] baseTemperature) {
        Map<String, LangTemperatures> resolved = new LinkedHashMap<>();
        if (!(raw instanceof Map)) {
            return Map.copyOf(resolved);
        }
        for (Map.Entry<?, ?> entry : ((Map<?, ?>) raw).entrySet()) {
            if (!(entry.getKey() instanceof String)) {
                throw new IllegalArgumentException(
                        "Language override keys must be strings, got "
                        + PythonJson.repr((Object) entry.getKey()));
            }
            String language = normaliseLanguage((String) entry.getKey());
            Object value = entry.getValue();
            Map<?, ?> table = value == null ? Map.of()
                    : value instanceof Map ? (Map<?, ?>) value : null;
            if (table == null) {
                throw new IllegalArgumentException(
                        "Language override " + PythonJson.repr((String) entry.getKey())
                        + " must be a mapping, got " + pythonType(value));
            }
            Object temperatureRaw = table.get("temperature");
            String name = PythonJson.repr((String) entry.getKey());
            boolean inherited = temperatureRaw == null;
            double[] temperature = new double[3];
            if (inherited) {
                System.arraycopy(baseTemperature, 0, temperature, 0, 3);
            } else if (temperatureRaw instanceof List && ((List<?>) temperatureRaw).size() == 3) {
                List<?> values = (List<?>) temperatureRaw;
                for (int i = 0; i < 3; i++) {
                    temperature[i] = clampTemperature(values.get(i));
                }
            } else {
                throw new IllegalArgumentException("Language override " + name
                        + " temperature must be a list of 3 floats, got "
                        + PythonJson.repr(temperatureRaw));
            }
            Map<String, Double> byOptions = new LinkedHashMap<>();
            Map<?, ?> rawByOptions = Map.of();
            Object tbo = table.get("temperature_by_options");
            if (tbo instanceof Map) {
                rawByOptions = (Map<?, ?>) tbo;
                for (Map.Entry<?, ?> option : rawByOptions.entrySet()) {
                    byOptions.put(String.valueOf(option.getKey()),
                            clampTemperature(option.getValue()));
                }
            } else if (truthy(tbo)) {
                throw new IllegalArgumentException("Language override " + name
                        + " temperature_by_options must be a mapping of bucket -> float, got "
                        + pythonType(tbo));
            }
            warnUnreachableBuckets(byOptions.keySet(), "language override " + name);
            List<String> rejected = new ArrayList<>();
            if (!inherited) {
                List<?> values = (List<?>) temperatureRaw;
                for (int i = 0; i < 3; i++) {
                    reject(rejected, "temperature[" + i + "]", values.get(i), temperature[i]);
                }
            }
            for (Map.Entry<?, ?> option : rawByOptions.entrySet()) {
                String bucket = String.valueOf(option.getKey());
                reject(rejected, bucket, option.getValue(), byOptions.get(bucket));
            }
            if (!rejected.isEmpty()) {
                System.getLogger(AgentConfig.class.getName()).log(System.Logger.Level.WARNING,
                        "laya: language override " + name + " ships invalid temperatures or "
                        + "values outside [0.5, 5]; using " + String.join(", ", rejected)
                        + ". Treat confidence from the affected entries as uncalibrated.");
            }
            resolved.put(language, new LangTemperatures(temperature, Map.copyOf(byOptions)));
        }
        return Map.copyOf(resolved);
    }

    /** The reference's {@code temperature_rejected}, and its spelling of a replaced entry. */
    private static void reject(List<String> rejected, String name, Object raw, double applied) {
        Double value = raw instanceof Boolean ? null
                : raw instanceof Number ? Double.valueOf(((Number) raw).doubleValue())
                : raw instanceof String ? CalibrationFile.tryParsePythonFloat((String) raw)
                : null;
        if (value != null && value == applied) {
            return;
        }
        // A replaced entry is applied as 0.5, 1 or 5, which this spells as Python's %g does.
        String shown = applied == Math.rint(applied)
                ? Long.toString((long) applied) : Double.toString(applied);
        rejected.add(name + "=" + PythonJson.repr(raw) + " -> " + shown);
    }

    /** {@code type(value).__name__} for a parsed-JSON value. */
    private static String pythonType(Object value) {
        if (value == null) {
            return "NoneType";
        }
        if (value instanceof Boolean) {
            return "bool";
        }
        if (value instanceof String) {
            return "str";
        }
        if (value instanceof Double || value instanceof Float || value instanceof BigDecimal) {
            return "float";
        }
        if (value instanceof Number) {
            return "int";
        }
        if (value instanceof Collection) {
            return "list";
        }
        return value instanceof Map ? "dict" : value.getClass().getSimpleName();
    }

    private static void warnUnreachableBuckets(Set<String> keys, String where) {
        String warning = TemperatureBuckets.unreachableWarning(keys, where);
        if (warning != null) {
            System.getLogger(AgentConfig.class.getName()).log(System.Logger.Level.WARNING, warning);
        }
    }

    /** Python's truth value of a parsed-JSON value ({@code cfg.get("temperature_by_options") or {}}). */
    private static boolean truthy(Object value) {
        if (value == null) {
            return false;
        }
        if (value instanceof Boolean) {
            return (Boolean) value;
        }
        if (value instanceof String) {
            return !((String) value).isEmpty();
        }
        if (value instanceof Collection) {
            return !((Collection<?>) value).isEmpty();
        }
        if (value instanceof Map) {
            return !((Map<?, ?>) value).isEmpty();
        }
        if (value instanceof BigInteger) {
            return ((BigInteger) value).signum() != 0;
        }
        if (value instanceof BigDecimal) {
            return ((BigDecimal) value).signum() != 0;
        }
        if (value instanceof Number) {
            // `0.0`, `-0.0` and `0` are all falsy; NaN is truthy, as every non-zero float is.
            return ((Number) value).doubleValue() != 0.0;
        }
        return true;
    }

    /**
     * A usable temperature: confined to {@code [TEMP_MIN, TEMP_MAX]}, falling back to 1.0.
     *
     * <p>A boolean is not a number either. {@code true}/{@code false} used to float to 1.0/0.0 in
     * Python and read as fitted and sharpening temperatures, so both are refused here.
     */
    public static double clampTemperature(Object value) {
        if (value instanceof Boolean) {
            return 1.0;
        }
        double t;
        if (value instanceof Number) {
            t = ((Number) value).doubleValue();
        } else if (value instanceof String) {
            // The reference does `float(t)` in a try/except, so "2.5" IS 2.5. Discarding it
            // silently defaulted the temperature to 1.0 and overstated the published
            // answer_confidence -- by 19 points on the case that found this -- while the class's
            // whole stated purpose is that these are never defaulted.
            Double parsed = CalibrationFile.tryParsePythonFloat((String) value);
            if (parsed == null) {
                return 1.0;
            }
            t = parsed;
        } else {
            return 1.0;
        }
        if (Double.isNaN(t) || Double.isInfinite(t)) {
            return 1.0;
        }
        return Math.min(TEMP_MAX, Math.max(TEMP_MIN, t));
    }

    /** The bucket a question of this type and option count keys its temperature by. */
    public static String temperatureBucket(Question.Type type, int options) {
        String size = options <= 2 ? "2" : options <= 5 ? "3-5" : options <= 10 ? "6-10" : "11+";
        return type.wireName() + ":" + size;
    }

    /**
     * The temperature to divide a question's logits by.
     *
     * <p>The bucket table wins over the per-type default, and a language override wins over both --
     * but only when that language has a table, and only by its prefix before a {@code -}.
     */
    public double temperatureFor(Question.Type type, int options, String language) {
        String bucket = temperatureBucket(type, options);
        Double bucketed = temperatureByOptions.get(bucket);
        double resolved = bucketed != null ? bucketed : temperature[type.code()];
        if (language != null && !language.isEmpty()) {
            LangTemperatures table = langTemperatures.get(normaliseLanguage(language));
            if (table != null) {
                Double override = table.byOptions().get(bucket);
                resolved = override != null ? override : table.temperature()[type.code()];
            }
        }
        return resolved;
    }

    /** Whether a language override applies, which also suppresses a fitted binning map. */
    public boolean hasLanguageOverride(String language) {
        return language != null && !language.isEmpty()
                && langTemperatures.containsKey(normaliseLanguage(language));
    }

    private static String normaliseLanguage(String language) {
        int dash = language.indexOf('-');
        return (dash < 0 ? language : language.substring(0, dash)).toLowerCase(Locale.ROOT);
    }

    public int maxLen() {
        return maxLen;
    }

    public int headMaxLen() {
        return headMaxLen;
    }

    /** A copy: the live array would let a caller retune a loaded checkpoint. */
    public double[] temperature() {
        return temperature.clone();
    }

    /** The bucket table itself. Immutable, so it cannot be used to retune the checkpoint. */
    public Map<String, Double> temperatureByOptions() {
        return temperatureByOptions;
    }

    /** The language tables themselves. Immutable, as {@link #temperatureByOptions()}. */
    public Map<String, LangTemperatures> langTemperatures() {
        return langTemperatures;
    }

    public String encoder() {
        return encoder;
    }

    /**
     * The installed histogram-binning map, or {@code null} when none is installed. Immutable when
     * present.
     */
    public Map<String, CalibrationFile.BinningEntry> binningMap() {
        return binningMap;
    }

    /**
     * Returns a copy of this config with {@code temperature}, {@code temperatureByOptions} and
     * {@code binningMap} replaced by {@code calibration}. A payload with a {@code null} binning
     * map clears any previously installed map, matching Python's {@code apply_calibration_payload}.
     */
    public AgentConfig withCalibration(CalibrationFile.Payload calibration) {
        Objects.requireNonNull(calibration, "calibration must not be null");
        return new AgentConfig(maxLen, headMaxLen, calibration.temperature(),
                calibration.temperatureByOptions(), langTemperatures, encoder,
                calibration.binningMap(), optionLayout);
    }

    /** Loads a calibration file from {@code path} and returns a copy of this config with it. */
    public AgentConfig withCalibration(Path path) throws IOException {
        return withCalibration(CalibrationFile.load(path));
    }

    /**
     * The checkpoint's {@code option_layout} value, or null when absent (or non-string).
     *
     * <p>Current ONNX checkpoints omit this field; {@link com.convaiinnovations.laya.hooks.OptionStabilityHook}
     * treats an absent layout as {@code "sequential"}, matching the Python reference.
     */
    public String optionLayout() {
        return optionLayout;
    }
}
