package com.convaiinnovations.laya.hooks;

import com.convaiinnovations.laya.Agent;
import com.convaiinnovations.laya.Answer;
import com.convaiinnovations.laya.Prediction;
import com.convaiinnovations.laya.Predictor;
import com.convaiinnovations.laya.Question;
import com.convaiinnovations.laya.Usage;
import com.convaiinnovations.laya.config.AgentConfig;
import com.convaiinnovations.laya.decode.PythonSum;
import com.convaiinnovations.laya.decode.Rounding;
import com.convaiinnovations.laya.json.PythonJson;
import com.convaiinnovations.laya.lang.UnicodeTables;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import java.util.TreeSet;
import java.util.concurrent.ConcurrentHashMap;

/**
 * Opt-in reliability signal via metamorphic option reordering and renaming, ported from
 * {@code laya.hooks.OptionStabilityHook}.
 *
 * <p>Generates variant permutations of choice options at {@link #onPredictStart}, scores them in
 * the same batch forward pass, strips the internal variant questions at {@link #onPredictEnd}, and
 * attaches an {@link OptionStabilityReport} to {@link Prediction#reliability()} for each choice
 * question.
 *
 * <p>Thresholds {@code accept} and {@code escalate} are required arguments (never silently
 * defaulted). Pass {@code null} for both to compute continuous stability metrics without
 * categorical triage decisions ({@link OptionStabilityReport#decision()} is {@code null}).
 *
 * <p><b>Layout detection.</b> When {@link PredictContext#predictor()} is an {@link Agent} whose
 * {@link AgentConfig#optionLayout()} is {@code "parallel"}, reorder probes are skipped by default
 * (under auto probe selection) because parallel option layouts are order-invariant by construction.
 * When {@link AgentConfig#optionLayout()} is absent (as on current ONNX checkpoints) or when the
 * predictor is not an {@link Agent}, layout defaults to {@code "sequential"}, matching Python's
 * {@code OptionStabilityHook._detect_layout}. An unrecognised string logs a warning and defaults to
 * {@code "sequential"}.
 *
 * <p><b>Seed parity.</b> String states, JSON-shaped non-string states (seeded via
 * {@link PythonJson#repr(Object)}, matching Python's {@code repr(state)}), multi-state batches
 * ({@code "batch"}), and explicit seeds reproduce Python's CRC32 + MT19937 shuffles bit for bit.
 * Non-JSON Java objects fall back to {@link String#valueOf(Object)}; pass an explicit
 * {@link Builder#seed(String)} if cross-language parity is needed on custom object types.
 */
public final class OptionStabilityHook implements Hook {

    private static final System.Logger LOG =
            System.getLogger(OptionStabilityHook.class.getPackage().getName());

    /** Internal separator appended to synthetic variant question ids. */
    static final String SEP = "::rel";

    /** All named non-original variants that {@link #makeVariants} can generate. */
    public static final List<String> ALL_VARIANTS = List.of(
            "reversed",
            "shuffle1",
            "shuffle2",
            "shuffle3",
            "letters",
            "letters_reversed",
            "letters_shuffle");

    private static final Set<String> ALL_VARIANTS_SET = Set.copyOf(ALL_VARIANTS);
    private static final List<String> FAST_VARIANTS = List.of("reversed", "letters_reversed");
    private static final Set<String> VALID_PROBES = Set.of("reorder", "rename");

    /** One generated option-permutation variant. */
    public record Variant(String name, List<String> order, boolean relabel) {
        public Variant {
            Objects.requireNonNull(name, "name");
            order = List.copyOf(order);
        }
    }

    /** Fitted {@code (accept, escalate)} thresholds returned by {@link #calibrateReliability}. */
    public record Thresholds(double accept, double escalate) {
    }

    private record VariantKey(List<String> order, boolean relabel) {
    }

    private record PlannedVariant(String name, String key, Map<String, String> back,
                                  boolean relabel) {
    }

    private record QuestionPlan(String layout, List<PlannedVariant> variants,
                                List<String> probesRan) {
    }

    private record SeenVariant(String name, String choice, double support, boolean relabel) {
    }

    private final Double accept;
    private final Double escalate;
    private final List<String> probes;          // null means "auto"
    private final int nShuffles;
    private final boolean relabel;
    private final int renameMaxOptions;
    private final List<String> include;         // null means "full"
    private final String seed;

    private final ConcurrentHashMap<String, Map<String, QuestionPlan>> plans =
            new ConcurrentHashMap<>();

    /**
     * Creates a hook with explicit thresholds and default options ({@code probes="auto"},
     * {@code nShuffles=3}, {@code relabel=true}, {@code renameMaxOptions=20},
     * {@code variants="full"}, {@code seed=null}).
     *
     * <p>Pass {@code null, null} for uncalibrated continuous metrics.
     */
    public OptionStabilityHook(Double accept, Double escalate) {
        this(builder(accept, escalate));
    }

    private OptionStabilityHook(Builder builder) {
        validateThresholds(builder.accept, builder.escalate);
        if (builder.nShuffles < 0) {
            throw new IllegalArgumentException(
                    "n_shuffles must be a non-negative integer, got " + builder.nShuffles);
        }
        if (builder.renameMaxOptions < 2) {
            throw new IllegalArgumentException(
                    "rename_max_options must be an integer >= 2, got " + builder.renameMaxOptions);
        }
        this.accept = builder.accept;
        this.escalate = builder.escalate;
        this.probes = builder.probes;
        this.nShuffles = builder.nShuffles;
        this.relabel = builder.relabel;
        this.renameMaxOptions = builder.renameMaxOptions;
        this.include = builder.include;
        this.seed = builder.seed;
    }

    /**
     * Starts a builder with required {@code accept} and {@code escalate} thresholds.
     *
     * <p>Pass {@code null, null} for uncalibrated continuous stability metrics.
     */
    public static Builder builder(Double accept, Double escalate) {
        return new Builder(accept, escalate);
    }

    /** Fluent builder for {@link OptionStabilityHook}. */
    public static final class Builder {

        private final Double accept;
        private final Double escalate;
        private List<String> probes;
        private int nShuffles = 3;
        private boolean relabel = true;
        private int renameMaxOptions = 20;
        private List<String> include;
        private String seed;

        private Builder(Double accept, Double escalate) {
            this.accept = accept;
            this.escalate = escalate;
        }

        /** Sets probe selection by preset name: {@code "auto"}, {@code "all"}, {@code "reorder"}, {@code "rename"}, or {@code null}. */
        public Builder probes(String preset) {
            this.probes = resolveProbes(preset);
            return this;
        }

        /** Sets explicit probe families: a non-empty list of {@code "reorder"} and/or {@code "rename"}. */
        public Builder probes(List<String> probes) {
            this.probes = resolveProbes(probes);
            return this;
        }

        /** Number of random shuffle variants (default {@code 3}, must be {@code >= 0}). */
        public Builder nShuffles(int nShuffles) {
            this.nShuffles = nShuffles;
            return this;
        }

        /** Whether letter-renaming probes are enabled (default {@code true}). */
        public Builder relabel(boolean relabel) {
            this.relabel = relabel;
            return this;
        }

        /** Maximum number of options eligible for letter renaming (default {@code 20}, must be {@code >= 2}). */
        public Builder renameMaxOptions(int renameMaxOptions) {
            this.renameMaxOptions = renameMaxOptions;
            return this;
        }

        /** Sets variant preset: {@code "full"}, {@code "fast"}, or {@code null}. */
        public Builder variants(String preset) {
            this.include = resolveVariants(preset);
            return this;
        }

        /** Sets an explicit non-empty list of variant names from {@link #ALL_VARIANTS}. */
        public Builder variants(List<String> variants) {
            this.include = resolveVariants(variants);
            return this;
        }

        /** Sets an explicit seed for deterministic variant shuffles, or {@code null} to derive from state. */
        public Builder seed(String seed) {
            this.seed = seed;
            return this;
        }

        /** Validates options and constructs the hook. */
        public OptionStabilityHook build() {
            return new OptionStabilityHook(this);
        }
    }

    /**
     * Generates deterministic option-permutation variants, matching {@code laya.hooks.make_variants}.
     *
     * <p>Uses default parameters: {@code nShuffles=3, relabel=true, include=null, reorder=true}.
     */
    public static List<Variant> makeVariants(List<String> labels, String seedKey) {
        return makeVariants(labels, seedKey, 3, true, null, true);
    }

    /**
     * Generates deterministic option-permutation variants, matching {@code laya.hooks.make_variants}.
     *
     * <p>The first variant is always {@code "original"}. Shuffles use CPython's CRC32-seeded
     * MT19937 sequence. Filtering by {@code include} runs after shuffling and before deduplication
     * so a named subset retains the full preset's permutations.
     */
    public static List<Variant> makeVariants(List<String> labels, String seedKey, int nShuffles,
                                             boolean relabel, List<String> include,
                                             boolean reorder) {
        if (labels == null) {
            throw new IllegalArgumentException("labels must not be null");
        }
        if (seedKey == null) {
            throw new IllegalArgumentException("seedKey must not be null");
        }
        if (nShuffles < 0) {
            throw new IllegalArgumentException(
                    "n_shuffles must be a non-negative integer, got " + nShuffles);
        }

        List<String> labelsList = List.copyOf(labels);
        StabilityRandom rng = new StabilityRandom(seedKey);
        List<Variant> cands = new ArrayList<>();
        cands.add(new Variant("original", labelsList, false));

        if (reorder) {
            cands.add(new Variant("reversed", reversedCopy(labelsList), false));
            for (int i = 0; i < nShuffles; i++) {
                List<String> order = new ArrayList<>(labelsList);
                rng.shuffle(order);
                cands.add(new Variant("shuffle" + (i + 1), order, false));
            }
        }
        if (relabel && labelsList.size() <= 26) {
            cands.add(new Variant("letters", labelsList, true));
            cands.add(new Variant("letters_reversed", reversedCopy(labelsList), true));
            List<String> order = new ArrayList<>(labelsList);
            rng.shuffle(order);
            cands.add(new Variant("letters_shuffle", order, true));
        }

        if (include != null) {
            Set<String> wanted = new HashSet<>(include);
            List<Variant> filtered = new ArrayList<>(cands.size());
            for (Variant v : cands) {
                if ("original".equals(v.name()) || wanted.contains(v.name())) {
                    filtered.add(v);
                }
            }
            cands = filtered;
        }

        Set<VariantKey> seen = new HashSet<>();
        List<Variant> out = new ArrayList<>(cands.size());
        for (Variant v : cands) {
            VariantKey key = new VariantKey(v.order(), v.relabel());
            if (seen.add(key)) {
                out.add(v);
            }
        }
        return List.copyOf(out);
    }

    /**
     * Classifies {@code softStability} into {@code "ACCEPT"}, {@code "VERIFY"}, or {@code null}
     * (when {@code accept} is {@code null}).
     */
    public static String decideReliability(double softStability, Double accept) {
        return decideReliability(softStability, accept, null);
    }

    /**
     * Classifies {@code softStability} into {@code "ACCEPT"}, {@code "VERIFY"}, or
     * {@code "ESCALATE"}, matching {@code laya.hooks.decide_reliability}.
     *
     * <p>Returns {@code null} when {@code accept} is {@code null} (fail-closed uncalibrated signal).
     */
    public static String decideReliability(double softStability, Double accept, Double escalate) {
        validateProbability(softStability, "soft_stability");
        validateThresholds(accept, escalate);
        if (accept == null) {
            return null;
        }
        if (softStability >= accept) {
            return "ACCEPT";
        }
        if (escalate != null && softStability < escalate) {
            return "ESCALATE";
        }
        return "VERIFY";
    }

    /**
     * Fits {@code (accept, escalate)} thresholds on labelled evaluation examples using default
     * targets ({@code targetAccuracy = 0.90}, {@code maxEscalateAccuracy = 1.0 / 3.0}).
     */
    public static Thresholds calibrateReliability(List<Double> softScores, List<Boolean> correct) {
        return calibrateReliability(softScores, correct, 0.90, 1.0 / 3.0);
    }

    /**
     * Fits {@code (accept, escalate)} thresholds on labelled evaluation examples, matching
     * {@code laya.hooks.calibrate_reliability}.
     */
    public static Thresholds calibrateReliability(List<Double> softScores, List<Boolean> correct,
                                                  double targetAccuracy,
                                                  double maxEscalateAccuracy) {
        if (softScores == null || correct == null) {
            throw new IllegalArgumentException("softScores and correct must not be null");
        }
        if (softScores.size() != correct.size()) {
            throw new IllegalArgumentException("soft_scores and correct must have the same length");
        }
        if (softScores.isEmpty()) {
            throw new IllegalArgumentException(
                    "cannot calibrate reliability on empty scores/correct pairs");
        }
        double[] scores = new double[softScores.size()];
        boolean[] labels = new boolean[correct.size()];
        for (int i = 0; i < softScores.size(); i++) {
            Double s = softScores.get(i);
            if (s == null) {
                throw new IllegalArgumentException(
                        "soft_scores[" + i + "] must be a finite number in [0, 1], got null");
            }
            Boolean c = correct.get(i);
            if (c == null) {
                throw new IllegalArgumentException(
                        "correct[" + i + "] must be a bool, got null");
            }
            scores[i] = s;
            labels[i] = c;
        }
        return calibrateReliability(scores, labels, targetAccuracy, maxEscalateAccuracy);
    }

    /**
     * Primitive-array overload of {@link #calibrateReliability(List, List)} with default targets.
     */
    public static Thresholds calibrateReliability(double[] softScores, boolean[] correct) {
        return calibrateReliability(softScores, correct, 0.90, 1.0 / 3.0);
    }

    /**
     * Primitive-array overload of {@link #calibrateReliability(List, List, double, double)}.
     */
    public static Thresholds calibrateReliability(double[] softScores, boolean[] correct,
                                                  double targetAccuracy,
                                                  double maxEscalateAccuracy) {
        if (softScores == null || correct == null) {
            throw new IllegalArgumentException("softScores and correct must not be null");
        }
        if (softScores.length != correct.length) {
            throw new IllegalArgumentException("soft_scores and correct must have the same length");
        }
        if (softScores.length == 0) {
            throw new IllegalArgumentException(
                    "cannot calibrate reliability on empty scores/correct pairs");
        }
        validateProbability(targetAccuracy, "target_accuracy");
        validateProbability(maxEscalateAccuracy, "max_escalate_accuracy");
        TreeSet<Double> cuts = new TreeSet<>();
        for (int i = 0; i < softScores.length; i++) {
            double s = softScores[i];
            validateProbability(s, "soft_scores[" + i + "]");
            // Normalise -0.0 to +0.0 so distinct-cut deduplication matches Python's set().
            cuts.add(s == 0.0 ? 0.0 : s);
        }

        double accept = 1.01;
        for (double t : cuts) {
            int kept = 0;
            int keptCorrect = 0;
            for (int i = 0; i < softScores.length; i++) {
                if (softScores[i] >= t) {
                    kept++;
                    if (correct[i]) {
                        keptCorrect++;
                    }
                }
            }
            if (kept > 0 && ((double) keptCorrect / kept) >= targetAccuracy) {
                accept = t;
                break;
            }
        }

        double escalate = 0.0;
        for (double t : cuts) {
            if (t >= accept) {
                break;
            }
            int below = 0;
            int belowCorrect = 0;
            for (int i = 0; i < softScores.length; i++) {
                if (softScores[i] < t) {
                    below++;
                    if (correct[i]) {
                        belowCorrect++;
                    }
                }
            }
            if (below > 0 && ((double) belowCorrect / below) <= maxEscalateAccuracy) {
                escalate = t;
            }
        }

        return new Thresholds(accept, escalate);
    }

    @Override
    public void onPredictStart(PredictContext ctx) {
        plans.remove(ctx.runId());
        Map<String, Question> originalQuestions = ctx.questions();
        if (originalQuestions.isEmpty()) {
            return;
        }

        for (String qid : originalQuestions.keySet()) {
            if (qid.contains(SEP)) {
                throw new IllegalArgumentException(
                        "question id '" + qid + "' must not contain '" + SEP + "'");
            }
        }

        String layout = detectLayout(ctx);
        Set<String> configuredProbes;
        if (this.probes != null) {
            configuredProbes = new LinkedHashSet<>(this.probes);
        } else if ("parallel".equals(layout)) {
            configuredProbes = this.relabel ? Set.of("rename") : Set.of();
        } else {
            configuredProbes = this.relabel ? Set.of("reorder", "rename") : Set.of("reorder");
        }

        String baseSeed;
        if (this.seed != null) {
            baseSeed = this.seed;
        } else if (ctx.states().size() == 1) {
            baseSeed = seedOf(ctx.states().get(0));
        } else {
            baseSeed = "batch";
        }

        Map<String, QuestionPlan> plan = new LinkedHashMap<>();
        Map<String, Question> newQuestions = new LinkedHashMap<>(originalQuestions);

        for (Map.Entry<String, Question> entry : originalQuestions.entrySet()) {
            String qid = entry.getKey();
            Question q = entry.getValue();
            if (q == null || q.type() != Question.Type.CHOICE) {
                continue;
            }

            Map<String, Object> criteriaMap = choiceCriteria(q);
            List<String> labels = new ArrayList<>(criteriaMap.keySet());
            Map<String, String> identityBack = identityMap(labels);
            PlannedVariant originalVariant =
                    new PlannedVariant("original", qid, identityBack, false);

            if (labels.size() < 2) {
                plan.put(qid, new QuestionPlan(layout, List.of(originalVariant), List.of()));
                continue;
            }

            boolean canReorder = configuredProbes.contains("reorder");
            boolean canRename = configuredProbes.contains("rename")
                    && labels.size() <= this.renameMaxOptions;

            if (!canReorder && !canRename) {
                plan.put(qid, new QuestionPlan(layout, List.of(originalVariant), List.of()));
                continue;
            }

            String seedKey = baseSeed + "|" + qid;
            List<Variant> variants = makeVariants(
                    labels, seedKey, this.nShuffles, canRename, this.include, canReorder);

            List<PlannedVariant> qVariants = new ArrayList<>();
            qVariants.add(originalVariant);
            List<List<Map.Entry<String, Object>>> rendered = new ArrayList<>();
            rendered.add(renderedOptions(criteriaMap));

            for (int i = 1; i < variants.size(); i++) {
                Variant v = variants.get(i);
                VariantQuestion vq = variantQuestion(q, criteriaMap, v.order(), v.relabel());
                // Match Python #1493: drop any variant whose rendered criteria duplicate one
                // already scheduled (e.g. letter-renaming options already keyed A, B, ...).
                List<Map.Entry<String, Object>> options = renderedOptions(vq.criteria());
                if (rendered.contains(options)) {
                    continue;
                }
                rendered.add(options);
                String key = qid + SEP + i;
                newQuestions.put(key, vq.question());
                qVariants.add(new PlannedVariant(v.name(), key, vq.back(), v.relabel()));
            }

            List<String> probesRan = new ArrayList<>(2);
            boolean hasReorder = false;
            boolean hasRename = false;
            for (int i = 1; i < qVariants.size(); i++) {
                if (qVariants.get(i).relabel()) {
                    hasRename = true;
                } else {
                    hasReorder = true;
                }
            }
            if (hasReorder) {
                probesRan.add("reorder");
            }
            if (hasRename) {
                probesRan.add("rename");
            }

            plan.put(qid, new QuestionPlan(layout, List.copyOf(qVariants), List.copyOf(probesRan)));
        }

        if (!plan.isEmpty()) {
            ctx.questions(newQuestions);
            plans.put(ctx.runId(), plan);
        }
    }

    @Override
    public void onPredictEnd(PredictContext ctx) {
        Map<String, QuestionPlan> plan = plans.remove(ctx.runId());
        if (plan == null || ctx.results() == null) {
            return;
        }

        Set<String> allVariantKeys = new HashSet<>();
        for (QuestionPlan qPlan : plan.values()) {
            for (int i = 1; i < qPlan.variants().size(); i++) {
                allVariantKeys.add(qPlan.variants().get(i).key());
            }
        }

        List<Prediction> updated = new ArrayList<>(ctx.results().size());
        for (Prediction res : ctx.results()) {
            if (res == null) {
                updated.add(null);
                continue;
            }
            Map<String, Answer> answers = res.answers();
            Map<String, OptionStabilityReport> reliability = new LinkedHashMap<>(res.reliability());

            if (answers != null) {
                for (Map.Entry<String, QuestionPlan> entry : plan.entrySet()) {
                    String qid = entry.getKey();
                    QuestionPlan qPlan = entry.getValue();
                    Answer primary = answers.get(qid);
                    if (!(primary instanceof Answer.Choice primaryChoice)) {
                        continue;
                    }
                    String choice = primaryChoice.choice();
                    List<SeenVariant> seen = collectSeen(answers, qPlan.variants(), choice);
                    if (seen == null) {
                        continue;
                    }
                    OptionStabilityReport report = buildReport(qPlan, choice, seen);
                    reliability.put(qid, report);
                }
            }

            Map<String, Answer> cleanedAnswers;
            if (answers == null) {
                cleanedAnswers = null;
            } else {
                Map<String, Answer> filtered = new LinkedHashMap<>(answers.size());
                for (Map.Entry<String, Answer> e : answers.entrySet()) {
                    if (!allVariantKeys.contains(e.getKey())) {
                        filtered.put(e.getKey(), e.getValue());
                    }
                }
                cleanedAnswers = Collections.unmodifiableMap(filtered);
            }

            Usage cleanedUsage = cleanUsage(res.usage());
            updated.add(new Prediction(res.model(), cleanedAnswers, cleanedUsage, reliability,
                    res.gate(), res.routing()));
        }
        ctx.results(updated);
    }

    @Override
    public void onError(PredictContext ctx) {
        plans.remove(ctx.runId());
    }

    private List<SeenVariant> collectSeen(Map<String, Answer> answers,
                                          List<PlannedVariant> variants, String primaryChoice) {
        List<SeenVariant> seen = new ArrayList<>(variants.size());
        for (PlannedVariant variant : variants) {
            Answer raw = answers.get(variant.key());
            if (!(raw instanceof Answer.Choice choiceAns)) {
                return null;
            }
            Map<String, Double> rawProbs = choiceAns.probabilities();
            if (rawProbs == null) {
                return null;
            }
            Map<String, Double> mappedProbs = new LinkedHashMap<>(rawProbs.size());
            for (Map.Entry<String, Double> e : rawProbs.entrySet()) {
                Double p = e.getValue();
                if (p == null || !Double.isFinite(p) || p < 0.0 || p > 1.0) {
                    return null;
                }
                String mappedKey = variant.back().getOrDefault(e.getKey(), e.getKey());
                mappedProbs.put(mappedKey, p);
            }
            String vChoice = choiceAns.choice();
            String mappedChoice = vChoice == null
                    ? null
                    : variant.back().getOrDefault(vChoice, vChoice);
            double support = primaryChoice != null
                    ? mappedProbs.getOrDefault(primaryChoice, 0.0)
                    : 0.0;
            seen.add(new SeenVariant(variant.name(), mappedChoice, support, variant.relabel()));
        }
        return seen;
    }

    private OptionStabilityReport buildReport(QuestionPlan qPlan, String primaryChoice,
                                              List<SeenVariant> seen) {
        List<SeenVariant> others = seen.subList(1, seen.size());
        boolean probed = !others.isEmpty() && !qPlan.probesRan().isEmpty();

        Set<String> distinctSet = new LinkedHashSet<>();
        Map<String, String> variantChoices = new LinkedHashMap<>(seen.size());
        Map<String, Double> variantSupport = new LinkedHashMap<>(seen.size());
        for (SeenVariant v : seen) {
            if (v.choice() != null) {
                distinctSet.add(v.choice());
            }
            variantChoices.put(v.name(), v.choice());
            variantSupport.put(v.name(), Rounding.round4(v.support()));
        }
        List<String> distinctChoices = new ArrayList<>(distinctSet);
        distinctChoices.sort(OptionStabilityHook::compareCodePoints);

        if (!probed) {
            return new OptionStabilityReport(
                    List.of(),
                    qPlan.layout(),
                    null,
                    null,
                    null,
                    null,
                    null,
                    seen.size(),
                    distinctChoices,
                    variantChoices,
                    variantSupport);
        }

        double[] supports = new double[seen.size()];
        for (int i = 0; i < seen.size(); i++) {
            supports[i] = seen.get(i).support();
        }
        double soft = PythonSum.sum(supports) / seen.size();

        int agreeAll = 0;
        int reorderCount = 0;
        int reorderAgree = 0;
        int renameCount = 0;
        int renameAgree = 0;
        for (SeenVariant v : others) {
            boolean matches = Objects.equals(v.choice(), primaryChoice);
            if (matches) {
                agreeAll++;
            }
            if (v.relabel()) {
                renameCount++;
                if (matches) {
                    renameAgree++;
                }
            } else {
                reorderCount++;
                if (matches) {
                    reorderAgree++;
                }
            }
        }

        Double stability = Rounding.round4((double) agreeAll / others.size());
        Double reorderStability = reorderCount > 0
                ? Rounding.round4((double) reorderAgree / reorderCount)
                : null;
        Double renameStability = renameCount > 0
                ? Rounding.round4((double) renameAgree / renameCount)
                : null;
        String decision = decideReliability(soft, this.accept, this.escalate);

        return new OptionStabilityReport(
                qPlan.probesRan(),
                qPlan.layout(),
                decision,
                soft,
                stability,
                renameStability,
                reorderStability,
                seen.size(),
                distinctChoices,
                variantChoices,
                variantSupport);
    }

    private static Usage cleanUsage(Usage usage) {
        if (usage == null) {
            return null;
        }
        List<String> truncated = usage.truncatedQuestions();
        List<String> cleanedTruncated = new ArrayList<>();
        if (truncated != null) {
            for (String q : truncated) {
                if (q != null && !q.contains(SEP)) {
                    cleanedTruncated.add(q);
                }
            }
        }
        Map<String, Usage.CollapsedOptions> collapsed = usage.collapsedOptions();
        Map<String, Usage.CollapsedOptions> cleanedCollapsed = new LinkedHashMap<>();
        if (collapsed != null) {
            for (Map.Entry<String, Usage.CollapsedOptions> e : collapsed.entrySet()) {
                if (e.getKey() != null && !e.getKey().contains(SEP)) {
                    cleanedCollapsed.put(e.getKey(), e.getValue());
                }
            }
        }
        return new Usage(
                usage.inputTokens(),
                usage.outputTokens(),
                usage.stateTokens(),
                usage.stateTokensDropped(),
                usage.truncated(),
                List.copyOf(cleanedTruncated),
                Collections.unmodifiableMap(cleanedCollapsed));
    }

    static String detectLayout(PredictContext ctx) {
        Predictor predictor = ctx.predictor();
        if (predictor instanceof Agent agent) {
            AgentConfig config = agent.config();
            if (config != null) {
                String raw = config.optionLayout();
                if (raw != null) {
                    String val = UnicodeTables.strip(raw).toLowerCase(Locale.ROOT);
                    if ("parallel".equals(val) || "sequential".equals(val)) {
                        return val;
                    }
                    LOG.log(System.Logger.Level.WARNING,
                            "laya: unknown option_layout " + PythonJson.repr(raw)
                                    + " in agent config; defaulting to 'sequential'");
                }
            }
        }
        return "sequential";
    }

    private record VariantQuestion(Question question, Map<String, Object> criteria,
                                   Map<String, String> back) {
    }

    private static VariantQuestion variantQuestion(Question q, Map<String, Object> criteriaMap,
                                                   List<String> order, boolean relabel) {
        List<String> shown = new ArrayList<>(order.size());
        if (relabel) {
            for (int i = 0; i < order.size(); i++) {
                shown.add(String.valueOf((char) ('A' + i)));
            }
        } else {
            shown.addAll(order);
        }

        Map<String, Object> newCriteria = new LinkedHashMap<>(order.size());
        Map<String, String> back = new LinkedHashMap<>(order.size());
        for (int i = 0; i < order.size(); i++) {
            String s = shown.get(i);
            String orig = order.get(i);
            Object rawDesc = criteriaMap.get(orig);
            Object desc = relabel && !hasSemanticDescription(rawDesc) ? orig : rawDesc;
            newCriteria.put(s, desc);
            back.put(s, orig);
        }
        Question variant = Question.choice(q.instructions(), newCriteria);
        // The reference copies the whole definition and replaces the criteria, so an
        // option_order stays and applies to the variant's own option list.
        if (q.optionOrder() != null) {
            variant = variant.withOptionOrder(
                    q.optionOrder().stream().mapToInt(Integer::intValue).toArray());
        }
        return new VariantQuestion(variant, newCriteria, Collections.unmodifiableMap(back));
    }

    @SuppressWarnings("unchecked")
    private static Map<String, Object> choiceCriteria(Question q) {
        return (Map<String, Object>) q.spec().get("criteria");
    }

    private static List<Map.Entry<String, Object>> renderedOptions(Map<String, Object> criteria) {
        List<Map.Entry<String, Object>> out = new ArrayList<>(criteria.size());
        for (Map.Entry<String, Object> e : criteria.entrySet()) {
            out.add(new java.util.AbstractMap.SimpleImmutableEntry<>(e.getKey(), e.getValue()));
        }
        return out;
    }

    private static boolean hasSemanticDescription(Object val) {
        if (val == null) {
            return false;
        }
        if (val instanceof String s) {
            return !UnicodeTables.isBlank(s);
        }
        return true;
    }

    private static String seedOf(Object state) {
        if (state instanceof String s) {
            return s;
        }
        return PythonJson.repr(state);
    }

    private static Map<String, String> identityMap(List<String> labels) {
        Map<String, String> out = new LinkedHashMap<>(labels.size());
        for (String label : labels) {
            out.put(label, label);
        }
        return Collections.unmodifiableMap(out);
    }

    private static List<String> reversedCopy(List<String> list) {
        List<String> copy = new ArrayList<>(list);
        Collections.reverse(copy);
        return copy;
    }

    private static List<String> resolveProbes(String preset) {
        if (preset == null || "auto".equals(preset)) {
            return null;
        }
        if ("reorder".equals(preset) || "rename".equals(preset)) {
            return List.of(preset);
        }
        if ("all".equals(preset)) {
            return List.of("reorder", "rename");
        }
        throw new IllegalArgumentException(
                "unknown probe type '" + preset
                        + "'; choose from 'auto', 'reorder', 'rename', 'all'");
    }

    private static List<String> resolveProbes(List<String> probes) {
        if (probes == null) {
            return null;
        }
        if (probes.isEmpty()) {
            throw new IllegalArgumentException(
                    "probes list must not be empty; choose from 'reorder', 'rename'");
        }
        Set<String> dedup = new LinkedHashSet<>();
        for (String p : probes) {
            if (p == null || !VALID_PROBES.contains(p)) {
                throw new IllegalArgumentException(
                        "unknown probe types [" + p + "]; choose from 'reorder', 'rename'");
            }
            dedup.add(p);
        }
        return List.copyOf(dedup);
    }

    private static List<String> resolveVariants(String preset) {
        if (preset == null || "full".equals(preset)) {
            return null;
        }
        if ("fast".equals(preset)) {
            return FAST_VARIANTS;
        }
        throw new IllegalArgumentException(
                "unknown variants preset '" + preset + "'; use 'full', 'fast', or a sequence from "
                        + ALL_VARIANTS);
    }

    private static List<String> resolveVariants(List<String> variants) {
        if (variants == null) {
            return null;
        }
        if (variants.isEmpty()) {
            throw new IllegalArgumentException(
                    "variants list is empty: nothing to compare the original against");
        }
        for (String name : variants) {
            if (name == null || !ALL_VARIANTS_SET.contains(name)) {
                throw new IllegalArgumentException(
                        "unknown variant names [" + name + "]; choose from " + ALL_VARIANTS);
            }
        }
        return List.copyOf(variants);
    }

    private static void validateProbability(double value, String name) {
        if (!Double.isFinite(value) || value < 0.0 || value > 1.0) {
            throw new IllegalArgumentException(
                    name + " must be a finite number in [0, 1], got " + value);
        }
    }

    private static void validateThresholds(Double accept, Double escalate) {
        if (accept != null && (!Double.isFinite(accept) || accept < 0.0 || accept > 1.01)) {
            throw new IllegalArgumentException(
                    "accept must be a float in [0.0, 1.01], got " + accept);
        }
        if (escalate != null && (!Double.isFinite(escalate) || escalate < 0.0 || escalate > 1.0)) {
            throw new IllegalArgumentException(
                    "escalate must be a float in [0.0, 1.0], got " + escalate);
        }
        if (accept != null && escalate != null && escalate > accept) {
            throw new IllegalArgumentException(
                    "escalate (" + escalate + ") must not be greater than accept (" + accept + ")");
        }
    }

    /** Unicode code-point comparison matching Python's {@code sorted(strings)}. */
    private static int compareCodePoints(String a, String b) {
        int i = 0;
        int j = 0;
        while (i < a.length() && j < b.length()) {
            int cpA = a.codePointAt(i);
            int cpB = b.codePointAt(j);
            if (cpA != cpB) {
                return Integer.compare(cpA, cpB);
            }
            i += Character.charCount(cpA);
            j += Character.charCount(cpB);
        }
        return Integer.compare(a.length() - i, b.length() - j);
    }
}
