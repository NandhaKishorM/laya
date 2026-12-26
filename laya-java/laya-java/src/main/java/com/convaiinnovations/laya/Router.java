package com.convaiinnovations.laya;

import com.convaiinnovations.laya.hooks.Hook;
import com.convaiinnovations.laya.hooks.HookCall;
import com.convaiinnovations.laya.hooks.HookRegistry;
import com.convaiinnovations.laya.hooks.Hooks;
import com.convaiinnovations.laya.hooks.PredictContext;
import com.convaiinnovations.laya.json.PythonJson;
import com.convaiinnovations.laya.lang.LanguageDetection;
import com.convaiinnovations.laya.lang.UnicodeTables;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collection;
import java.util.Collections;
import java.util.IdentityHashMap;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Optional;
import java.util.Objects;
import java.util.Set;
import java.util.TreeSet;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.atomic.AtomicReference;
import java.util.concurrent.locks.ReentrantLock;
import java.util.function.Function;
import java.util.function.Supplier;
import java.util.function.UnaryOperator;
import java.util.regex.Pattern;

/**
 * Decides which laya checkpoint a request should go to. A port of {@code laya.router}.
 *
 * <p>Three checkpoints, and the choice between them is not a tuning question. The English
 * checkpoint does not degrade gently off English, it collapses: on 20-option MASSIVE intent it
 * scores 0.100 on Hindi and 0.103 on Korean against 0.050 for random guessing, and it reports high
 * confidence while doing so (ECE 0.855 on Hindi). The multilingual checkpoint gains 21 points on
 * non-English XNLI and loses about 6 on English suites. So script is the primary signal, and a
 * wrong route is a wrong answer delivered confidently.
 *
 * <p>{@code typed-decisions} is never chosen automatically unless you ask for it, with
 * {@link Builder#autoTaskDetection} or an explicit task: it is fine-tuned on four specific
 * workflows and should not be a silent default.
 *
 * <p>A router also serves checkpoints of the caller's own, added with {@link #register}. Those have
 * no {@link Checkpoint} constant, so they are identified by name: {@link RouteDecision#modelName},
 * {@link Lease#modelName} and {@link #loadedNames}.
 *
 * <p><b>Precedence</b>, highest first: an explicit model, an explicit task, a detected
 * typed-decisions workflow (opt-in), an explicit language, a caller's language hint, the built-in
 * script and language detection, and finally the configured default.
 *
 * <p>This class decides; it does not load. {@link #route} runs no model and touches no disk, so it
 * is safe to call on every request and to test without a checkpoint.
 */
public final class Router implements AutoCloseable, Predictor, BatchPredictor {

    /** The hub repository that bundles all three checkpoints. */
    public static final String BUNDLE_REPO = "convaiinnovations/laya";

    /** One of the three checkpoints laya ships. */
    public enum Checkpoint {
        /** ModernBERT-large, 512 tokens, English only. */
        ENGLISH("english"),
        /** mmBERT-base, 1024 tokens, 100+ languages. */
        MULTILINGUAL("multilingual"),
        /** ModernBERT-large fine-tuned on the four typed-decisions workflows. */
        TYPED_DECISIONS("typed-decisions");

        private final String wire;

        Checkpoint(String wire) {
            this.wire = wire;
        }

        /** The name the reference uses, which is what appears in a reason string. */
        public String wireName() {
            return wire;
        }

        @Override
        public String toString() {
            return wire;
        }
    }

    /** Where a checkpoint lives: a repository, and a subfolder within it when it has one. */
    public record ModelSpec(String repo, String subfolder) {

        /** The readable id: {@code repo}, or {@code repo/subfolder} when there is one. */
        public String repoString() {
            return subfolder == null || subfolder.isEmpty()
                    ? repo : (repo == null ? "None" : repo) + "/" + subfolder;
        }
    }

    /**
     * The routing outcome: which checkpoint, why, and what was detected.
     *
     * @param model      the built-in checkpoint to use, or null when a registered one was named
     * @param repo       its readable repository id, or null when the checkpoint has no source
     * @param reason     why, in the reference's words; this reaches API responses
     * @param detection  what the detector saw, or null when an explicit argument decided
     * @param workflow   the typed-decisions workflow the question ids match, or null
     * @param modelName  the name of the checkpoint to use, built-in or registered; this is what the
     *                   router loads, and null means {@code model}'s wire name
     */
    public record RouteDecision(Checkpoint model, String repo, String reason,
                                LanguageDetection.Analysis detection, String workflow,
                                String modelName) {

        /** Fills {@code modelName} in from {@code model} when it is null. */
        public RouteDecision {
            if (modelName == null && model != null) {
                modelName = model.wireName();
            }
        }

        /** A decision for a built-in checkpoint. */
        public RouteDecision(Checkpoint model, String repo, String reason,
                             LanguageDetection.Analysis detection, String workflow) {
            this(model, repo, reason, detection, workflow, null);
        }
    }

    /**
     * One entry of {@link #registered()}.
     *
     * @param source      {@code repo}, {@code repo/subfolder} or a path; null for a name that has
     *                    no source, such as one {@link #attach} added
     * @param description the free text given to {@link #register}, or null
     */
    public record RegisteredCheckpoint(String source, String description) {
    }

    /**
     * A caller's hint about whether the English checkpoint can read a state.
     *
     * <p>The reference accepts either a language code or a callable taking the state; this one
     * interface covers both -- {@link #of} for a fixed code, a lambda for anything that has to
     * look at the state, such as a language-identification model.
     *
     * <p>Returning null abstains, and abstaining is a real answer: it falls through to detection
     * rather than pinning a checkpoint on no evidence. So does a code that names no language,
     * which is what {@code LANG=C} in a minimal container gives.
     */
    @FunctionalInterface
    public interface LanguageHint {

        /** The language code for this state, or null to abstain. */
        String codeFor(Object state);

        /** A hint that always reports the same code. */
        static LanguageHint of(String code) {
            return state -> code;
        }
    }

    /** Per-call routing arguments. Every field may be null, which means "not specified". */
    public record RouteOptions(String model, String task, String lang, LanguageHint langGuess) {

        /** No per-call arguments: route on the questions and the state alone. */
        public static RouteOptions none() {
            return new RouteOptions(null, null, null, null);
        }

        /** Pin the checkpoint by name or alias. Beats everything else. */
        public RouteOptions model(String value) {
            return new RouteOptions(value, task, lang, langGuess);
        }

        /** Pin by task name. Beats everything but an explicit model. */
        public RouteOptions task(String value) {
            return new RouteOptions(model, value, lang, langGuess);
        }

        /** The language of the state, if the caller knows it. */
        public RouteOptions lang(String value) {
            return new RouteOptions(model, task, value, langGuess);
        }

        /** A hint consulted after an explicit language and before detection. */
        public RouteOptions langGuess(LanguageHint value) {
            return new RouteOptions(model, task, lang, value);
        }
    }

    /**
     * One request of a {@link #predictBatch(List)}: a state, its questions, and the routing and
     * token-budget overrides the reference reads off each request dict.
     *
     * @param options    routing for this request alone; null means {@link RouteOptions#none()}
     * @param maxLen     a token budget for this request alone, or null for the checkpoint's
     * @param headMaxLen a head budget for this request alone, or null for the checkpoint's
     */
    public record Request(Object state, Map<String, Question> questions, RouteOptions options,
                          Integer maxLen, Integer headMaxLen) {

        /** @throws IllegalArgumentException for a null state or null questions */
        public Request {
            requireNonNull(state, "state");
            requireNonNull(questions, "questions");
            options = options == null ? RouteOptions.none() : options;
        }

        /** A request routed on its state and questions alone, at the checkpoint's budgets. */
        public static Request of(Object state, Map<String, Question> questions) {
            return new Request(state, questions, null, null, null);
        }

        /** This request with these routing options. */
        public Request options(RouteOptions value) {
            return new Request(state, questions, value, maxLen, headMaxLen);
        }

        /** This request with this token budget. */
        public Request maxLen(Integer value) {
            return new Request(state, questions, options, value, headMaxLen);
        }

        /** This request with this head budget. */
        public Request headMaxLen(Integer value) {
            return new Request(state, questions, options, maxLen, value);
        }
    }

    /**
     * What {@link #predictBatch(List, int, boolean, MinConfidence, HookCall, BatchDiagnostics)}
     * reports about its run, the reference's {@code diagnostics} dict. A call writes only what it
     * has to say, so a reused instance keeps what an earlier one wrote.
     */
    public static final class BatchDiagnostics {

        private SortByLengthReport sortByLength;

        /**
         * What the last call did with {@code sortByLength}, or null: no call asked for it, or
         * none finished.
         */
        public SortByLengthReport sortByLength() {
            return sortByLength;
        }
    }

    /**
     * How one batch's forward-pass groups took {@code sortByLength}, which reorders a group only
     * when {@code 1 < batchSize < } its size.
     *
     * @param groups    the groups that reached an agent; 0 when start hooks answered everything
     * @param reordered how many of those were large enough to reorder
     * @param smallest  the size of the smallest group, or null with no groups
     * @param largest   the size of the largest group, or null with no groups
     */
    public record SortByLengthReport(int groups, int reordered, Integer smallest,
                                     Integer largest) {
    }

    /**
     * Builds the agent for a checkpoint.
     *
     * <p>The reference downloads from the hub. This port takes local paths, so the mapping from a
     * checkpoint to an {@link Agent} belongs to the caller -- see
     * {@link Builder#checkpointsRoot(Path)} for the common layout.
     */
    @FunctionalInterface
    public interface AgentFactory {

        /** Build the agent for {@code checkpoint}. */
        Agent create(Checkpoint checkpoint) throws IOException;

        /**
         * Build the agent for {@code checkpoint}, checking its files against
         * {@code expectedSha256} before anything is loaded. The router calls this form.
         *
         * <p>{@code expectedSha256} is what {@link Agent#open(Path, Path, int, Map)} takes: null
         * when the router has no entry for the checkpoint, and empty to check nothing, not even
         * {@code LAYA_SHA256_DIGESTS}. A factory that uses digests overrides this and passes the
         * map on. The default calls {@link #create(Checkpoint)} and refuses a non-empty map,
         * which it has no way to check.
         *
         * @throws IllegalStateException from the default, for a non-empty map
         */
        default Agent create(Checkpoint checkpoint, Map<String, String> expectedSha256)
                throws IOException {
            refuseUnchecked(checkpoint.wireName(), expectedSha256);
            return create(checkpoint);
        }
    }

    /**
     * Builds the agent for a checkpoint that {@link #register} gave a source: a registered name, or
     * a built-in re-pointed somewhere else.
     *
     * <p>The default opens a local directory holding the checkpoint and its graphs. It downloads
     * nothing, so a hub repository id needs a factory of the caller's own.
     */
    @FunctionalInterface
    public interface RegisteredAgentFactory {

        /** Build the agent registered as {@code name}, from {@code source}. */
        Agent create(String name, ModelSpec source) throws IOException;

        /**
         * {@link #create(String, ModelSpec)} with the digests to check, on the terms of
         * {@link AgentFactory#create(Checkpoint, Map)}.
         *
         * @throws IllegalStateException from the default, for a non-empty map
         */
        default Agent create(String name, ModelSpec source, Map<String, String> expectedSha256)
                throws IOException {
            refuseUnchecked(name, expectedSha256);
            return create(name, source);
        }
    }

    private static void refuseUnchecked(String name, Map<String, String> expectedSha256) {
        if (expectedSha256 != null && !expectedSha256.isEmpty()) {
            throw new IllegalStateException("the agent factory for " + name + " does not check"
                    + " SHA-256 digests; override create(..., expectedSha256) to pass them to"
                    + " Agent.open, or remove this checkpoint's digests");
        }
    }

    /** The default {@link RegisteredAgentFactory}: a local directory, its digests checked. */
    private static final class LocalDirectory implements RegisteredAgentFactory {

        @Override
        public Agent create(String name, ModelSpec source) throws IOException {
            return create(name, source, null);
        }

        @Override
        public Agent create(String name, ModelSpec source, Map<String, String> expectedSha256)
                throws IOException {
            return openLocal(source, expectedSha256);
        }
    }

    private static Agent openLocal(ModelSpec source, Map<String, String> expectedSha256)
            throws IOException {
        Path directory = source.repo() == null ? null : Path.of(source.repo());
        if (directory != null && source.subfolder() != null) {
            directory = directory.resolve(source.subfolder());
        }
        if (directory == null || !Files.isDirectory(directory)) {
            throw new IOException(source.repoString() + " is not a local directory. This port does"
                    + " not download from the hub; give Router.builder().registeredAgents(factory)"
                    + " a factory that does.");
        }
        return Agent.open(directory, directory, 0, expectedSha256);
    }

    /**
     * A borrowed agent, held open for as long as the lease is.
     *
     * <p>This exists because of a difference between the languages, not as ceremony. In the
     * reference an evicted agent stays alive as long as a caller still refers to it: dropping the
     * router's reference is all eviction does, and CPython's refcounting takes care of the rest.
     * A JVM has no equivalent for a native ONNX session -- the garbage collector will not free it,
     * so the router has to close it, and closing one that a caller is mid-prediction with would
     * crash that prediction.
     *
     * <p>So eviction marks a slot retired and closes it when the last lease is released.
     * {@link #predict} leases internally, which makes the ordinary path safe without a caller
     * thinking about it; this is for code that needs the agent directly.
     *
     * <pre>{@code
     * try (Router.Lease lease = router.lease("multilingual")) {
     *     Prediction answer = lease.agent().predict(state, questions);
     * }
     * }</pre>
     */
    public final class Lease implements AutoCloseable {

        private final String name;
        private final Slot slot;
        /** Guarded by {@link Router#lock}: see {@link #close()} for why a plain flag is not enough. */
        private boolean released;

        private Lease(String name, Slot slot) {
            this.name = name;
            this.slot = slot;
        }

        /** The agent, valid until this lease is closed. */
        public Agent agent() {
            lock.lock();
            try {
                if (released) {
                    throw new IllegalStateException("this lease on " + name
                            + " has been released");
                }
                return slot.agent;
            } finally {
                lock.unlock();
            }
        }

        /** Which built-in checkpoint this is, or null for a registered one. */
        public Checkpoint checkpoint() {
            return builtIn(name);
        }

        /** The name of the checkpoint, built-in or registered. */
        public String modelName() {
            return name;
        }

        /**
         * Release it. Idempotent, so a try-with-resources around an early return is safe.
         *
         * <p>The flag and the lease count move together under {@link Router#lock}. A plain
         * check-then-set is not enough: two threads closing the SAME lease both read
         * {@code released == false}, both decrement, and the count reaches zero while another
         * lease is still open -- so the agent is closed under a caller that is still using it,
         * which is the single failure this whole mechanism exists to prevent.
         */
        @Override
        public void close() {
            Agent toClose = null;
            lock.lock();
            try {
                if (released) {
                    return;
                }
                released = true;
                slot.leases--;
                if (slot.leases <= 0 && slot.retired && slot.ownsClosing) {
                    toClose = slot.agent;
                }
            } finally {
                lock.unlock();
            }
            if (toClose != null) {
                toClose.close();
            }
        }
    }

    /** One resident agent and what the router is allowed to do with it. */
    private static final class Slot {

        private final Agent agent;
        /**
         * False for an agent handed in through {@link Router#attach}: the caller kept ownership,
         * so the router must never close it. Eviction still drops it, which is what the reference
         * does too.
         */
        private final boolean ownsClosing;
        private int leases;
        private boolean retired;
        /** Built for a registration that was replaced or removed meanwhile, so never resident. */
        private boolean unpublished;

        private Slot(Agent agent, boolean ownsClosing) {
            this.agent = agent;
            this.ownsClosing = ownsClosing;
        }
    }

    /**
     * One build in progress, which every other caller for that checkpoint waits on.
     *
     * <p>Worth being precise about what this earns, because {@link Router#buildLock} looks like it
     * covers the same ground. On the SUCCESS path it does: a caller that takes the build lock and
     * then finds the checkpoint resident returns it instead of building a second copy, so one
     * build per checkpoint holds with or without this latch.
     *
     * <p>The failure path is where they differ, and it is the expensive one. A build that fails
     * leaves nothing resident, so without this latch each waiter in turn takes the build lock,
     * finds no checkpoint, and re-enters the factory to discover the same failure for itself. For
     * a load that fails by timing out a download, that is six slow failures instead of one.
     * With it, the builder's error is handed to everyone waiting. Measured both ways: a mutant
     * that removes the latch leaves one build on success and six attempts on failure.
     *
     * <p>A build is {@code retired} when its name is replaced or unregistered while it runs. It
     * still answers the callers already waiting on it, through {@code slot}, but is never cached.
     * Fields other than {@code error} and {@code retired} are guarded by {@link Router#lock}.
     */
    private static final class InFlight {

        private final CountDownLatch done = new CountDownLatch(1);
        private volatile RuntimeException error;
        private volatile boolean retired;
        /** The registration as it was when this build was queued. */
        private final Source source;
        /** The digest entry at that time, or null. */
        private final Map<String, String> expectedSha256;
        /** The retired build of the same name this one runs after, or null. */
        private InFlight previous;
        private Slot slot;
        private int joiners;
        /** Joiners that came through {@link Router#load}, which never gives a lease back. */
        private int handOuts;

        private InFlight(Source source, Map<String, String> expectedSha256) {
            this.source = source;
            this.expectedSha256 = expectedSha256;
        }
    }

    /**
     * A registered source. {@code pair} keeps the reference's inequality of a {@code "repo"} string
     * and a {@code (repo, None)} tuple, which decides whether registering again unloads.
     */
    private record Source(ModelSpec spec, boolean pair) {
    }

    /** What {@link #register} accepts as a name, after trimming, lowercasing and aliasing. */
    private static final Pattern NAME = Pattern.compile("[a-z0-9][a-z0-9._-]*");

    // Names people are likely to type. Insertion order is not significant here, but the sorted
    // order is: an unknown name's error message lists these, and that message is recorded.
    private static final Map<String, Checkpoint> ALIASES;

    static {
        Map<String, Checkpoint> aliases = new LinkedHashMap<>();
        aliases.put("en", Checkpoint.ENGLISH);
        aliases.put("laya", Checkpoint.ENGLISH);
        aliases.put("default", Checkpoint.ENGLISH);
        aliases.put("multi", Checkpoint.MULTILINGUAL);
        aliases.put("ml", Checkpoint.MULTILINGUAL);
        aliases.put("laya-multilingual", Checkpoint.MULTILINGUAL);
        aliases.put("typed", Checkpoint.TYPED_DECISIONS);
        aliases.put("typed_decisions", Checkpoint.TYPED_DECISIONS);
        aliases.put("laya-typed-decisions", Checkpoint.TYPED_DECISIONS);
        aliases.put("decisions", Checkpoint.TYPED_DECISIONS);
        ALIASES = Collections.unmodifiableMap(aliases);
    }

    /** The bundle: one repository, the checkpoint in a subfolder. Only that subfolder downloads. */
    private static final Map<Checkpoint, ModelSpec> BUNDLED;

    /** The same checkpoints in their own repositories, for anyone who prefers them. */
    private static final Map<Checkpoint, ModelSpec> STANDALONE;

    static {
        Map<Checkpoint, ModelSpec> bundled = new LinkedHashMap<>();
        bundled.put(Checkpoint.ENGLISH, new ModelSpec(BUNDLE_REPO, null));
        bundled.put(Checkpoint.MULTILINGUAL, new ModelSpec(BUNDLE_REPO, "multilingual"));
        bundled.put(Checkpoint.TYPED_DECISIONS, new ModelSpec(BUNDLE_REPO, "typed-decisions"));
        BUNDLED = Collections.unmodifiableMap(bundled);

        Map<Checkpoint, ModelSpec> standalone = new LinkedHashMap<>();
        standalone.put(Checkpoint.ENGLISH, new ModelSpec("convaiinnovations/laya", null));
        standalone.put(Checkpoint.MULTILINGUAL,
                new ModelSpec("convaiinnovations/laya-multilingual", null));
        standalone.put(Checkpoint.TYPED_DECISIONS,
                new ModelSpec("convaiinnovations/laya-typed-decisions", null));
        STANDALONE = Collections.unmodifiableMap(standalone);
    }

    /**
     * The question-id signatures of the four typed-decisions workflows.
     *
     * <p>Matched exactly, never as a subset, so an unrelated schema that happens to contain
     * {@code urgency} is not captured.
     */
    private static final Map<String, Set<String>> TYPED_DECISION_WORKFLOWS;

    static {
        Map<String, Set<String>> workflows = new LinkedHashMap<>();
        workflows.put("agent_trace_observability",
                Set.of("action", "needs_review", "outcome", "risk", "urgency"));
        workflows.put("customer_service",
                Set.of("action", "category", "churn_risk", "needs_human", "urgency"));
        workflows.put("invoice_processing", Set.of("discrepancy_severity", "disposition",
                "duplicate", "matches_order", "urgency"));
        workflows.put("security_incidents", Set.of("credential_compromise", "disposition",
                "severity", "true_positive", "urgency"));
        TYPED_DECISION_WORKFLOWS = Collections.unmodifiableMap(workflows);
    }

    /** Subtags that mean "the English checkpoint can read this". */
    private static final Set<String> ENGLISH_SUBTAGS = Set.of("en", "eng", "english");

    /**
     * Codes that are valid {@code $LANG} values but name no language, so they answer nothing.
     *
     * <p>{@code C}, {@code POSIX} and {@code C.UTF-8} are what minimal images ship --
     * {@code C.UTF-8} is the default in the official Python image -- and the ISO 639-2 special
     * codes say the same thing in the standard's own vocabulary: {@code und} undetermined,
     * {@code zxx} no linguistic content, {@code mul} multiple languages. They abstain rather than
     * forcing the multilingual checkpoint on English text.
     */
    private static final Set<String> LANGUAGE_AGNOSTIC_CODES =
            Set.of("c", "posix", "und", "zxx", "mul");

    /** How many checkpoints stay resident unless asked otherwise, as in the reference. */
    public static final int DEFAULT_MAX_LOADED = 2;

    /** Name to source, built-ins first; a null value is a name with no source. Guarded by lock. */
    private final Map<String, Source> models = new LinkedHashMap<>();
    /** Guarded by lock. */
    private final Map<String, String> descriptions = new LinkedHashMap<>();
    /** Each checkpoint's own digest map; no entry leaves the environment's. Guarded by lock. */
    private final Map<String, Map<String, String>> digests = new LinkedHashMap<>();
    private final Function<String, String> environment;
    /** The built-ins as constructed: these go to {@link #agents}, anything else is registered. */
    private final Map<Checkpoint, ModelSpec> builtInSpecs;
    private final RegisteredAgentFactory registeredAgents;
    private final String defaultName;
    private final boolean autoTaskDetection;
    private final LanguageHint langGuess;
    private final AgentFactory agents;

    /**
     * This router's hooks, separate from any agent's: these see {@code on_route}, {@code on_load}
     * and {@code on_evict}, and one predict pair for the whole route-and-answer call.
     */
    private final HookRegistry hooks = new HookRegistry();

    private final ReentrantLock lock = new ReentrantLock();
    /** Serialises builds, so two cold loads do not hold two checkpoints in flight at once. */
    private final ReentrantLock buildLock = new ReentrantLock();
    private final Map<String, Slot> slots = new LinkedHashMap<>();
    /** Retired builds {@link #load} returned, one lease each, closed by {@link #unloadAll}. */
    private final List<Slot> handedOut = new ArrayList<>();
    /** This router's hooks: install, remove, and set the error, timeout and concurrency policy. */
    public HookRegistry hooks() {
        return hooks;
    }

    /** Least recently used first, which is the end eviction takes from. */
    private final List<String> order = new ArrayList<>();
    private final Map<String, InFlight> loading = new LinkedHashMap<>();
    private int maxLoaded;
    private boolean closed;

    private Router(Builder builder) {
        Map<Checkpoint, ModelSpec> resolved =
                new LinkedHashMap<>(builder.standaloneRepos ? STANDALONE : BUNDLED);
        resolved.putAll(builder.overrides);
        this.builtInSpecs = Collections.unmodifiableMap(resolved);
        resolved.forEach((checkpoint, spec) -> models.put(checkpoint.wireName(),
                new Source(spec, !builder.standaloneRepos
                        || builder.overrides.containsKey(checkpoint))));
        builder.registrations.forEach(this::add);
        this.environment = builder.environment;
        digests.putAll(Digests.perModel(environment, models.keySet(), this::resolve));
        Map<String, Map<String, String>> given = new LinkedHashMap<>();
        builder.sha256Digests.forEach((name, files) -> given.put(resolve(name), files));
        digests.putAll(given);
        this.registeredAgents = builder.registeredAgents;
        this.defaultName = resolve(builder.defaultName);
        this.autoTaskDetection = builder.autoTaskDetection;
        this.langGuess = builder.langGuess;
        this.agents = builder.agents;
        this.maxLoaded = builder.maxLoaded;
    }

    /** A router with the reference's defaults: the bundle, multilingual as default, no auto-detection. */
    public static Router withDefaults() {
        return builder().build();
    }

    /** A router to configure. */
    public static Builder builder() {
        return new Builder();
    }

    /** Configures a {@link Router}. */
    public static final class Builder {

        private final Map<Checkpoint, ModelSpec> overrides = new LinkedHashMap<>();
        /** In the order given; validated by {@link #build}. */
        private final Map<String, Source> registrations = new LinkedHashMap<>();
        private RegisteredAgentFactory registeredAgents = new LocalDirectory();
        // Follows the reference, which moved this to multilingual: undecided Latin text is no
        // evidence of English, and multilingual leads on 50 of the 51 languages swept.
        private String defaultName = Checkpoint.MULTILINGUAL.wireName();
        private boolean autoTaskDetection;
        private boolean standaloneRepos;
        private LanguageHint langGuess;
        private AgentFactory agents;
        private int maxLoaded = DEFAULT_MAX_LOADED;
        private final Map<String, Map<String, String>> sha256Digests = new LinkedHashMap<>();
        private Function<String, String> environment = System::getenv;

        private Builder() {
        }

        /**
         * Where to send a state nothing identifies.
         *
         * <p>Multilingual by default, which is the reference's choice: an unidentified
         * Latin-script state is no evidence of English. A deployment whose traffic is known to be
         * English can set {@link Checkpoint#ENGLISH} here.
         */
        public Builder defaultCheckpoint(Checkpoint value) {
            this.defaultName = requireNonNull(value, "defaultCheckpoint").wireName();
            return this;
        }

        /**
         * {@link #defaultCheckpoint(Checkpoint)} by name, which may be an alias or a name given to
         * {@link #register(String, String)}.
         */
        public Builder defaultModel(String name) {
            this.defaultName = requireNonNull(name, "name");
            return this;
        }

        /** Register a checkpoint at construction; see {@link Router#register(String, String)}. */
        public Builder register(String name, String source) {
            this.registrations.put(name, stringSource(source));
            return this;
        }

        /** {@link #register(String, String)} with a repository and a subfolder. */
        public Builder register(String name, ModelSpec source) {
            this.registrations.put(name, new Source(source, true));
            return this;
        }

        /** How to build a registered checkpoint; by default, from a local directory. */
        public Builder registeredAgents(RegisteredAgentFactory factory) {
            this.registeredAgents = requireNonNull(factory, "factory");
            return this;
        }

        /**
         * Allow question ids alone to select {@code typed-decisions}. Off by default.
         *
         * <p>Off because that checkpoint is fine-tuned on four specific synthetic workflows, and
         * a schema whose ids happen to match one of them should not silently change model.
         */
        public Builder autoTaskDetection(boolean value) {
            this.autoTaskDetection = value;
            return this;
        }

        /** Use the standalone repositories instead of the bundle. */
        public Builder standaloneRepos(boolean value) {
            this.standaloneRepos = value;
            return this;
        }

        /** A hint applied to every request, consulted after a per-call one. */
        public Builder langGuess(LanguageHint value) {
            this.langGuess = value;
            return this;
        }

        /**
         * How many checkpoints may be resident at once. Two by default, as in the reference.
         *
         * <p>Each is hundreds of megabytes, so this is a memory ceiling and not a cache size
         * hint. The least recently used is evicted past it.
         */
        public Builder maxLoaded(int value) {
            if (value < 1) {
                throw new IllegalArgumentException("maxLoaded must be at least 1, got " + value);
            }
            this.maxLoaded = value;
            return this;
        }

        /**
         * How to build an agent for a checkpoint.
         *
         * <p>The reference downloads from the hub; this port takes local paths, so the mapping
         * from a checkpoint to an {@link Agent} is the caller's. A seam rather than a hard-coded
         * directory layout, for the same reason {@code InferenceSession} is one: it makes the
         * eviction order, the lease counting and the attach-versus-build distinction testable in
         * milliseconds, where a real checkpoint is hundreds of megabytes and would keep all of it
         * out of any CI that does not download one.
         */
        public Builder agents(AgentFactory factory) {
            this.agents = requireNonNull(factory, "factory");
            return this;
        }

        /**
         * SHA-256 digests per checkpoint (Python's {@code sha256_digests}): checkpoint name or
         * alias to the map {@link Agent#open(Path, Path, int, Map)} takes, checked each time the
         * router loads that checkpoint. A null or empty map checks nothing for it, not even
         * {@code LAYA_SHA256_DIGESTS}. The maps are copied, and a second call replaces the first.
         *
         * <p>A checkpoint not named here takes its entry from a per-checkpoint
         * {@code LAYA_SHA256_DIGESTS} ({@code {model: {path: digest}}}), read when the router is
         * built and when a name is registered; an entry given here replaces that one whole. The
         * flat {@code {path: digest}} form applies to every checkpoint with no entry at all.
         * {@link Router#unregister} removes a name's entry, one given here included.
         *
         * <p>{@link #checkpointsRoot(Path)} and the default registered factory check these. A
         * factory of your own has to override the {@code create} that takes the map.
         *
         * <p>{@link #build} throws {@link IllegalArgumentException} for an unknown name, or an
         * environment value that mixes the two forms.
         */
        public Builder sha256Digests(Map<String, ? extends Map<String, String>> value) {
            requireNonNull(value, "sha256Digests");
            this.sha256Digests.clear();
            value.forEach((name, files) -> this.sha256Digests.put(name, files == null ? Map.of()
                    : Collections.unmodifiableMap(new LinkedHashMap<>(files))));
            return this;
        }

        /** Where {@code LAYA_SHA256_DIGESTS} is read, for tests. */
        Builder environment(Function<String, String> value) {
            this.environment = value;
            return this;
        }

        /**
         * Load each checkpoint from {@code <root>/<name>}, graph included.
         *
         * <p>The layout {@code Agent.open} expects, with the subdirectory named as the reference
         * names the checkpoint: {@code english}, {@code multilingual}, {@code typed-decisions}.
         */
        public Builder checkpointsRoot(Path root) {
            return checkpointsRoot(root, root);
        }

        /** As {@link #checkpointsRoot(Path)}, with the ONNX graphs under a separate root. */
        public Builder checkpointsRoot(Path models, Path graphs) {
            requireNonNull(models, "models");
            requireNonNull(graphs, "graphs");
            return agents(new AgentFactory() {
                @Override
                public Agent create(Checkpoint checkpoint) throws IOException {
                    return create(checkpoint, null);
                }

                @Override
                public Agent create(Checkpoint checkpoint, Map<String, String> expectedSha256)
                        throws IOException {
                    return Agent.open(models.resolve(checkpoint.wireName()),
                            graphs.resolve(checkpoint.wireName()), 0, expectedSha256);
                }
            });
        }

        /** Point one checkpoint somewhere else -- a mirror, or a local export. */
        public Builder model(Checkpoint checkpoint, String repo, String subfolder) {
            requireNonNull(checkpoint, "checkpoint");
            this.overrides.put(checkpoint, new ModelSpec(requireNonNull(repo, "repo"), subfolder));
            return this;
        }

        /** Build it. */
        public Router build() {
            return new Router(this);
        }
    }

    /**
     * Where this router expects each built-in checkpoint to live, as it is now. The value is null
     * for one re-pointed at no source; {@link #registered} lists the others.
     */
    public Map<Checkpoint, ModelSpec> models() {
        lock.lock();
        try {
            Map<Checkpoint, ModelSpec> current = new LinkedHashMap<>();
            for (Checkpoint checkpoint : builtInSpecs.keySet()) {
                current.put(checkpoint, specOf(checkpoint.wireName()));
            }
            return Collections.unmodifiableMap(current);
        } finally {
            lock.unlock();
        }
    }

    /** Where a state nothing identifies goes, or null when that is a registered checkpoint. */
    public Checkpoint defaultCheckpoint() {
        return builtIn(defaultName);
    }

    /** The name of the checkpoint a state nothing identifies goes to. */
    public String defaultModel() {
        return defaultName;
    }

    /** Whether question ids alone may select {@code typed-decisions}. */
    public boolean autoTaskDetection() {
        return autoTaskDetection;
    }

    // ------------------------------------------------------------------ the registry

    /**
     * The canonical name of a checkpoint this router knows: a built-in, an alias, or a registered
     * name. Everything on the router that takes a name goes through here; {@link #normaliseName}
     * knows the built-ins alone.
     *
     * @throws IllegalArgumentException for a name the router does not know, listing those it does
     */
    public String resolve(String name) {
        String key = name == null ? null : canonicalName(name);
        lock.lock();
        try {
            if (key != null && models.containsKey(key)) {
                return key;
            }
            throw unknownModel(name, new TreeSet<>(models.keySet()));
        } finally {
            lock.unlock();
        }
    }

    /**
     * Add a checkpoint under {@code name}, to be served beside the built-in ones. Nothing is
     * downloaded or built here: it loads on first use, is evicted and unloaded like the built-ins,
     * and counts toward {@code maxLoaded}.
     *
     * <p>A built-in name or alias re-points that checkpoint. A name one edit from a built-in is
     * registered, with a warning, and leaves the built-in unchanged. Registering a name again
     * replaces its source, and a different source unloads the resident agent; a build of the old
     * source still in flight is waited for, answers only the callers already waiting for it, and is
     * never cached.
     *
     * <p>A name keeps the digest entry it has; one with none takes its entry from a
     * per-checkpoint {@code LAYA_SHA256_DIGESTS}, on the terms of {@link Builder#sha256Digests}.
     *
     * @param name   letters, digits, {@code .}, {@code _} and {@code -}, starting with a letter or
     *               digit; trimmed and lowercased. {@code auto} and {@code vega} are reserved
     * @param source a local directory or a hub repository id, built by
     *               {@link Builder#registeredAgents}; a leading {@code ~} is the home directory;
     *               null for a name that can only be attached
     * @return the canonical name
     * @throws IllegalArgumentException for a refused name, leaving the router as it was
     */
    public String register(String name, String source) {
        return register(name, stringSource(source), null);
    }

    /** {@link #register(String, String)} with free text that {@link #registered} reports. */
    public String register(String name, String source, String description) {
        return register(name, stringSource(source), description);
    }

    /** {@link #register(String, String)} with a repository and a subfolder. */
    public String register(String name, ModelSpec source) {
        return register(name, new Source(source, true), null);
    }

    /** {@link #register(String, ModelSpec)} with free text that {@link #registered} reports. */
    public String register(String name, ModelSpec source, String description) {
        return register(name, new Source(source, true), description);
    }

    private String register(String name, Source source, String description) {
        String key;
        Retirement retired;
        lock.lock();
        try {
            requireOpen();
            key = name == null ? "none" : canonicalName(name);
            boolean existed = models.containsKey(key);
            Source before = models.get(key);
            key = add(name, source);
            if (!digests.containsKey(key)) {
                Map<String, String> fromEnvironment;
                try {
                    fromEnvironment = Digests.perModel(environment, List.of(key),
                            Router::canonicalName).get(key);
                } catch (RuntimeException refused) {    // leave the router as it was
                    if (existed) {
                        models.put(key, before);
                    } else {
                        models.remove(key);
                    }
                    throw refused;
                }
                if (fromEnvironment != null) {
                    digests.put(key, fromEnvironment);
                }
            }
            if (description != null) {
                descriptions.put(key, description);
            }
            if (!existed || Objects.equals(before, models.get(key))) {
                return key;
            }
            retired = retireName(key);
        } finally {
            lock.unlock();
        }
        finishRetirement(retired);
        return key;
    }

    /**
     * Remove a registered checkpoint: its source, description, digests and resident agent. A build
     * of it in flight is waited for; its callers get the agent they asked for, which is never cached.
     *
     * @throws IllegalArgumentException for an unknown name, a built-in, or this router's default
     */
    public void unregister(String name) {
        Retirement retired;
        lock.lock();
        try {
            String key = resolve(name);
            if (builtIn(key) != null) {
                throw new IllegalArgumentException(PythonJson.repr(key)
                        + " is a built-in checkpoint and cannot be unregistered");
            }
            if (key.equals(defaultName)) {
                throw new IllegalArgumentException(PythonJson.repr(key) + " is this Router's default"
                        + " checkpoint; set another default before unregistering it");
            }
            requireOpen();
            models.remove(key);
            descriptions.remove(key);
            digests.remove(key);
            retired = retireName(key);
        } finally {
            lock.unlock();
        }
        finishRetirement(retired);
    }

    /** The checkpoints registered beside the built-ins, in the order added: name to source. */
    public Map<String, RegisteredCheckpoint> registered() {
        lock.lock();
        try {
            Map<String, RegisteredCheckpoint> out = new LinkedHashMap<>();
            for (Map.Entry<String, Source> entry : models.entrySet()) {
                String name = entry.getKey();
                if (builtIn(name) == null) {
                    out.put(name, new RegisteredCheckpoint(repoOf(name), descriptions.get(name)));
                }
            }
            return Collections.unmodifiableMap(out);
        } finally {
            lock.unlock();
        }
    }

    /** The reference's {@code _add}: every check, then the write. Caller holds the lock. */
    private String add(String name, Source source) {
        String key = name == null ? "none" : canonicalName(name);
        if (builtIn(key) == null) {
            if (name == null || !NAME.matcher(key).matches()) {
                throw invalidName(name, "use lowercase letters, digits, '.', '_' or '-', starting"
                        + " with a letter or digit");
            }
            if ("auto".equals(key)) {
                throw invalidName(name, "'auto' means automatic routing in every model= argument");
            }
            if ("vega".equals(key)) {
                throw invalidName(name,
                        "it names the vega lane; pass Router(vega=...) to configure it");
            }
        }
        ModelSpec spec = source == null ? null : source.spec();
        if (spec != null && spec.repo() == null && spec.subfolder() == null) {
            throw new IllegalArgumentException("checkpoint source for " + PythonJson.repr(name)
                    + " must be a repo id, a local path or a (repo, subfolder) pair of strings,"
                    + " got (None, None)");
        }
        if (builtIn(key) == null) {
            for (Checkpoint near : Checkpoint.values()) {
                if (editDistance(key, near.wireName()) == 1) {
                    System.getLogger(Router.class.getName()).log(System.Logger.Level.WARNING,
                            "laya: checkpoint name " + PythonJson.repr(key) + " is one edit from the"
                            + " built-in " + PythonJson.repr(near.wireName()) + "; it is registered"
                            + " as a separate checkpoint and " + PythonJson.repr(near.wireName())
                            + " is unchanged.");
                    break;
                }
            }
        }
        models.put(key, spec == null ? null : source);
        return key;
    }

    private static IllegalArgumentException invalidName(String name, String why) {
        return new IllegalArgumentException(
                "invalid checkpoint name " + PythonJson.repr(name) + ": " + why);
    }

    /** Edits from {@code left} to {@code right}: insert, delete, substitute, adjacent swap. */
    private static int editDistance(String left, String right) {
        int[][] rows = new int[left.length() + 1][right.length() + 1];
        for (int i = 0; i <= left.length(); i++) {
            for (int j = 0; j <= right.length(); j++) {
                if (i == 0 || j == 0) {
                    rows[i][j] = i + j;
                    continue;
                }
                int cost = left.charAt(i - 1) == right.charAt(j - 1) ? 0 : 1;
                int best = Math.min(Math.min(rows[i][j - 1], rows[i - 1][j]) + 1,
                        rows[i - 1][j - 1] + cost);
                if (i > 1 && j > 1 && left.charAt(i - 1) == right.charAt(j - 2)
                        && left.charAt(i - 2) == right.charAt(j - 1)) {
                    best = Math.min(best, rows[i - 2][j - 2] + 1);
                }
                rows[i][j] = best;
            }
        }
        return rows[left.length()][right.length()];
    }

    /** A string source, with the reference's {@code expanduser} on a leading {@code ~}. */
    private static Source stringSource(String source) {
        if (source == null) {
            return null;
        }
        String path = source;
        if (path.equals("~") || path.startsWith("~/")
                || path.startsWith("~" + java.io.File.separator)) {
            boolean windows = java.io.File.separatorChar == '\\';
            String home = System.getenv(windows ? "USERPROFILE" : "HOME");
            path = (home == null ? System.getProperty("user.home") : home) + path.substring(1);
        }
        return new Source(new ModelSpec(path, null), false);
    }

    /** Caller holds the lock. */
    private ModelSpec specOf(String key) {
        Source source = models.get(key);
        return source == null ? null : source.spec();
    }

    /** The readable source of a name, or null when it has none. */
    private String repoOf(String key) {
        lock.lock();
        try {
            ModelSpec spec = specOf(key);
            return spec == null ? null : spec.repoString();
        } finally {
            lock.unlock();
        }
    }

    /** The built-in with this canonical name, or null. */
    private static Checkpoint builtIn(String key) {
        for (Checkpoint candidate : Checkpoint.values()) {
            if (candidate.wireName().equals(key)) {
                return candidate;
            }
        }
        return null;
    }

    private static IllegalArgumentException unknownModel(String name, Collection<String> known) {
        return new IllegalArgumentException(String.format(
                "unknown model %s; choose one of %s (or an alias: %s)",
                PythonJson.repr(name), pythonList(known),
                pythonList(new TreeSet<>(ALIASES.keySet()))));
    }

    /** What taking a name out of the cache leaves to do once the lock is released. */
    private static final class Retirement {

        private final List<Agent> toClose = new ArrayList<>();
        private final List<String> freed = new ArrayList<>();
        private InFlight pending;
    }

    /**
     * The reference's {@code _retire_locked}: detach the resident agent before the name can be
     * reused, and stop a pending build from publishing into the replacement's cache. The build
     * stays in {@link #loading} for {@link #unloadAll} to see. Caller holds the lock.
     */
    private Retirement retireName(String key) {
        Retirement out = new Retirement();
        InFlight build = loading.get(key);
        if (build != null && !build.retired) {
            build.retired = true;
            out.pending = build;
        }
        Slot slot = slots.remove(key);
        order.remove(key);
        if (slot != null) {
            out.freed.add(key);
            retire(slot, out.toClose);
        }
        return out;
    }

    private void finishRetirement(Retirement retired) {
        RuntimeException failure = null;
        try {
            closeAll(retired.toClose);
        } catch (RuntimeException closeFailure) {
            failure = closeFailure;
        }
        if (retired.pending != null) {
            // Its failure belongs to the callers of the old source.
            awaitUninterruptibly(retired.pending);
        }
        for (String freed : retired.freed) {
            try {
                dispatchLifecycle(Hooks.Event.EVICT, freed);
            } catch (RuntimeException | Error hookFailure) {
                if (failure == null) {
                    throw hookFailure;
                }
                attachHookFailure(failure, hookFailure);
            }
        }
        if (failure != null) {
            throw failure;
        }
    }

    /**
     * The checkpoint a name or alias means.
     *
     * <p>Case and surrounding whitespace are ignored, because these names are typed by hand and
     * read out of configuration files.
     *
     * @throws IllegalArgumentException for anything that is not a checkpoint or an alias, with the
     *     reference's message listing both sets
     */
    public static Checkpoint normaliseName(String name) {
        Checkpoint resolved = lookupName(name);
        if (resolved == null) {
            throw unknownModel(name, checkpointNames());
        }
        return resolved;
    }

    /**
     * The registry spec for a checkpoint name or alias, or null when it is not one.
     *
     * <p>The non-throwing sibling of {@link #normaliseName}, for a caller that also accepts things
     * the registry knows nothing about -- a hub repository id, a local directory, an ONNX export.
     * Those are not errors there; they simply are not registry names.
     */
    public static ModelSpec resolveModelSpec(String name) {
        Checkpoint resolved = lookupName(name);
        return resolved == null ? null : BUNDLED.get(resolved);
    }

    private static Checkpoint lookupName(String name) {
        return name == null ? null : builtIn(canonicalName(name));
    }

    /** Trim, lowercase and resolve an alias, without asking whether the result is a checkpoint. */
    private static String canonicalName(String name) {
        // UnicodeTables.strip, not String.trim: trim only removes code points at or below
        // U+0020, so a name padded with a no-break space or an ideographic space -- which a
        // config file pasted from a browser or produced by a CJK input method carries routinely
        // -- would fail to resolve where the reference resolves it.
        String key = UnicodeTables.pythonLower(UnicodeTables.strip(name));
        Checkpoint alias = ALIASES.get(key);
        return alias == null ? key : alias.wireName();
    }

    private static List<String> checkpointNames() {
        List<String> names = new ArrayList<>();
        for (Checkpoint candidate : Checkpoint.values()) {
            names.add(candidate.wireName());
        }
        Collections.sort(names);
        return names;
    }

    /** Python's {@code repr} of a list of strings, which is what its error message interpolates. */
    private static String pythonList(Collection<String> values) {
        StringBuilder out = new StringBuilder("[");
        boolean first = true;
        for (String value : values) {
            if (!first) {
                out.append(", ");
            }
            out.append(PythonJson.repr(value));
            first = false;
        }
        return out.append(']').toString();
    }

    /**
     * The typed-decisions workflow whose question ids these are, or null.
     *
     * <p>An exact id-set match. A superset is not a match either: a support schema that adds one
     * field of its own is not the synthetic workflow the checkpoint was tuned on, and capturing it
     * would silently change model.
     */
    public static String matchTypedDecisionsWorkflow(Map<String, ?> questions) {
        if (questions == null || questions.isEmpty()) {
            return null;
        }
        // Copied into a set that tolerates null, and tested member by member. `Set.of(...)`
        // throws on a null argument to `containsAll`, so a question map with a null id -- which
        // a HashMap allows -- would abort the whole route where the reference merely fails to
        // match and carries on to detection.
        Set<String> ids = new LinkedHashSet<>(questions.keySet());
        for (Map.Entry<String, Set<String>> entry : TYPED_DECISION_WORKFLOWS.entrySet()) {
            Set<String> signature = entry.getValue();
            if (signature.size() != ids.size()) {
                continue;
            }
            boolean matches = true;
            for (String id : ids) {
                if (id == null || !signature.contains(id)) {
                    matches = false;
                    break;
                }
            }
            if (matches) {
                return entry.getKey();
            }
        }
        return null;
    }

    /** The four workflow signatures, by name. */
    public static Map<String, Set<String>> typedDecisionWorkflows() {
        return TYPED_DECISION_WORKFLOWS;
    }

    /**
     * An order-sensitive signature for a question schema, so states asking the same thing can
     * share a forward pass.
     *
     * <p>Order-sensitive at every level, because option order is positional: a choice between
     * {@code {a, b}} and one between {@code {b, a}} are different questions whose answers mean
     * different things, and they must not be grouped. See {@link Question#spec()} for what a
     * typed question can and cannot carry into this.
     */
    public static String questionSchema(Map<String, Question> questions) {
        Map<String, Object> specs = new LinkedHashMap<>();
        if (questions != null) {
            for (Map.Entry<String, Question> entry : questions.entrySet()) {
                specs.put(entry.getKey(),
                        entry.getValue() == null ? null : entry.getValue().spec());
            }
        }
        return PythonJson.dumps(specs);
    }

    /**
     * True or false for a language code, or null when the code identifies nothing.
     *
     * <p>Accepts the forms a caller has to hand: {@code en}, {@code EN}, {@code en-US}, the POSIX
     * {@code en_US} that {@code $LANG} holds, and {@code en_US.UTF-8}.
     *
     * <p>Null means "no usable hint", which is what lets a language-identification model abstain
     * -- and it is also what a code naming no language returns, so {@code LANG=C} falls through to
     * detection instead of pinning every request to one checkpoint.
     *
     * <p>Routing needs one bit, not a language id: is this English Latin text, or something the
     * English checkpoint cannot read. So every code that names some other language answers false.
     */
    public static Boolean englishFromCode(Object value) {
        if (value == null) {
            return null;
        }
        // Python's strip and Python's lower, for the reason given on normaliseName. Getting this
        // wrong is worse here than there: a `lang` of "en" with a trailing ideographic space
        // would route to the multilingual checkpoint while the reason string still reported that
        // the caller asked for English, and a padded "C " would pin every request to
        // multilingual instead of falling through to detection.
        String code = UnicodeTables.pythonLower(UnicodeTables.strip(String.valueOf(value)));
        if (code.isEmpty()) {
            return null;
        }
        int dot = code.indexOf('.');
        if (dot >= 0) {
            code = code.substring(0, dot);                 // en_US.UTF-8 -> en_US
        }
        String primary = code.replace('_', '-');
        int dash = primary.indexOf('-');
        if (dash >= 0) {
            primary = primary.substring(0, dash);          // en_US -> en
        }
        if (primary.isEmpty() || LANGUAGE_AGNOSTIC_CODES.contains(primary)) {
            return null;
        }
        return ENGLISH_SUBTAGS.contains(primary);
    }

    // ------------------------------------------------------------------ routing

    /** Decide where this state goes. */
    public RouteDecision route(Object state) {
        return route(state, null, RouteOptions.none());
    }

    /** Decide where this state goes, with the questions available for workflow detection. */
    public RouteDecision route(Object state, Map<String, Question> questions) {
        return route(state, questions, RouteOptions.none());
    }

    /**
     * Decide where this state goes.
     *
     * <p>Runs no model and reads no disk. Precedence, highest first: an explicit model, an
     * explicit task, a detected workflow when {@link Builder#autoTaskDetection} is on, an explicit
     * language, a per-call hint, the router's installed hint, detection, then the default.
     */
    public RouteDecision route(Object state, Map<String, Question> questions,
            RouteOptions options) {
        return route(state, questions, options, HookCall.none());
    }

    /**
     * {@link #route(Object, Map, RouteOptions)} with hooks and policy for this call only: its
     * hooks run {@code onRoute} after the installed ones, under its {@code raiseErrors} and
     * {@code timeout} when set.
     *
     * @param call per-call hooks and overrides; null is {@link HookCall#none()}
     */
    public RouteDecision route(Object state, Map<String, Question> questions,
            RouteOptions options, HookCall call) {
        return route(state, questions, options, call, false);
    }

    /**
     * {@link #route(Object, Map, RouteOptions, HookCall)} with the reference's {@code explain}:
     * when built-in detection decides, the decision's {@link RouteDecision#detection} carries a
     * {@link LanguageDetection.Diagnostic}. A model, task, language or hint that decides first
     * leaves no detection to explain.
     *
     * @param call per-call hooks and overrides; null is {@link HookCall#none()}
     */
    public RouteDecision route(Object state, Map<String, Question> questions,
            RouteOptions options, HookCall call, boolean explain) {
        RouteDecision decision = decide(state, questions, options, explain);
        // After routing, as in the reference: a routing error is the one reported.
        Hooks.validateTimeout(call == null ? null : call.timeout());
        List<Hook> composed = hooks.composeFor(call);
        if (composed.isEmpty()) {
            return decision;
        }
        // One dispatch point: `decide` returns from six branches, and a hook that fired from five
        // of them would be worse than none.
        return onRoute(composed, hooks.policyFor(call), decision, state, questions);
    }

    /** Lets {@code onRoute} hooks see and replace the decision, and returns what they left. */
    private RouteDecision onRoute(List<Hook> composed, Hooks.Policy policy,
            RouteDecision decision, Object state, Map<String, Question> questions) {
        // No model, as in the reference: the checkpoint is on the decision, which a hook may swap.
        PredictContext ctx = new PredictContext(Collections.singletonList(state),
                questions == null ? Map.of() : questions, null, this);
        ctx.decision(decision);
        Hooks.dispatch(composed, Hooks.Event.ROUTE, ctx, policy);
        return ctx.decision();
    }

    /** {@link #routeBatch(List, HookCall, boolean)} with no per-call hooks or diagnostics. */
    public List<RouteDecision> routeBatch(List<Request> requests) {
        return routeBatch(requests, HookCall.none(), false);
    }

    /** {@link #routeBatch(List, HookCall, boolean)} without diagnostics. */
    public List<RouteDecision> routeBatch(List<Request> requests, HookCall call) {
        return routeBatch(requests, call, false);
    }

    /**
     * Route every request without loading any checkpoint, as the reference's
     * {@code route_batch}. Each request is routed on its own options; its token budgets play no
     * part. {@code onRoute} runs once per request, in order, before the next one is routed. The
     * hooks and policy are the ones in force when the call starts, for every request.
     *
     * @param call    per-call hooks and overrides for the whole batch; null is
     *                {@link HookCall#none()}
     * @param explain as on {@link #route(Object, Map, RouteOptions, HookCall, boolean)}, for every
     *                request
     * @return one decision per request, in the order the requests were given
     * @throws IllegalArgumentException for a null request, after the ones before it were routed
     */
    public List<RouteDecision> routeBatch(List<Request> requests, HookCall call,
            boolean explain) {
        requireNonNull(requests, "requests");
        if (requests.isEmpty()) {
            return List.of();
        }
        Hooks.validateTimeout(call == null ? null : call.timeout());
        List<Hook> composed = hooks.composeFor(call);
        Hooks.Policy policy = composed.isEmpty() ? null : hooks.policyFor(call);
        List<RouteDecision> decisions = new ArrayList<>(requests.size());
        for (int i = 0; i < requests.size(); i++) {
            Request request = requests.get(i);
            if (request == null) {
                throw new IllegalArgumentException("request " + i + " is null");
            }
            RouteDecision decision = decide(request.state(), request.questions(),
                    request.options(), explain);
            if (!composed.isEmpty()) {
                decision = onRoute(composed, policy, decision, request.state(),
                        request.questions());
            }
            decisions.add(decision);
        }
        return Collections.unmodifiableList(decisions);
    }

    /** The routing itself, with no hooks, so {@link #route} has a single place to dispatch from. */
    private RouteDecision decide(Object state, Map<String, Question> questions,
            RouteOptions options, boolean explain) {
        RouteOptions settings = options == null ? RouteOptions.none() : options;

        if (settings.model() != null) {
            String key = resolve(settings.model());
            return decision(key, "explicit model=" + PythonJson.repr(settings.model()), null,
                    null);
        }

        if (settings.task() != null) {
            String task = settings.task();
            // The reference accepts the task under either spelling, and reports back whichever
            // the caller wrote.
            String key = "typed_decisions".equals(
                    task.toLowerCase(Locale.ROOT).replace('-', '_'))
                    ? Checkpoint.TYPED_DECISIONS.wireName()
                    : resolve(task);
            return decision(key, "explicit task=" + PythonJson.repr(task), null, null);
        }

        // Computed here, and reported from here on even when a later branch decides: a caller
        // that pinned a language still wants to know its schema was a known workflow.
        String workflow = matchTypedDecisionsWorkflow(questions);
        if (workflow != null && autoTaskDetection) {
            return decision(Checkpoint.TYPED_DECISIONS.wireName(),
                    "question ids match the " + PythonJson.repr(workflow)
                    + " typed-decisions workflow", null, workflow);
        }

        if (settings.lang() != null) {
            // Decisive only when the code names a language. Blank or whitespace is no usable
            // hint, so it falls through exactly as an abstaining hint does; a real code routes.
            Boolean resolved = englishFromCode(settings.lang());
            if (resolved != null) {
                String key = (resolved ? Checkpoint.ENGLISH : Checkpoint.MULTILINGUAL).wireName();
                return decision(key, "explicit lang=" + PythonJson.repr(settings.lang()), null,
                        workflow);
            }
        }

        // The caller's hint: the per-call one first, then the one installed on the router. Only a
        // hint that actually answers routes here; anything else falls through to detection.
        RouteDecision hinted = fromHint("lang_guess", settings.langGuess(), state, workflow);
        if (hinted != null) {
            return hinted;
        }
        hinted = fromHint("Router(lang_guess=...)", langGuess, state, workflow);
        if (hinted != null) {
            return hinted;
        }

        LanguageDetection.Analysis detection = explain
                ? LanguageDetection.analyseExplained(state)
                : LanguageDetection.analyse(state);
        String key;
        String reason;
        if ("unknown".equals(detection.script())) {
            key = defaultName;
            reason = "no letters detected in state; using default (" + key + ")";
        } else if (!"latin".equals(detection.script())) {
            key = Checkpoint.MULTILINGUAL.wireName();
            reason = "non-Latin script (" + detection.script() + ", "
                    + PythonJson.percent0(detection.nonLatinFraction())
                    + "% of letters); the English checkpoint cannot read it";
        } else if (!detection.english()) {
            key = Checkpoint.MULTILINGUAL.wireName();
            if (detection.mixedSegment() != null && !detection.mixedSegment().isEmpty()) {
                reason = "Latin script, mostly English, but a line or field reads as "
                        + PythonJson.repr(detection.language()) + " ("
                        + PythonJson.repr(headCodePoints(detection.mixedSegment(), 60))
                        + "); the English checkpoint cannot read it";
            } else if (detection.language() != null) {
                reason = "Latin script but language looks like "
                        + PythonJson.repr(detection.language()) + ", not English";
            } else {
                // An unidentified Latin-script language, routed on the non-English letters alone,
                // because no stopword list here covers it.
                reason = "Latin script, language not identified but "
                        + PythonJson.percent0(detection.diacriticRate())
                        + "% non-English letters; not safe for the English checkpoint";
            }
        } else if (detection.languageUndecided()) {
            // Nothing identifies the language: too short, or only content words. That is no
            // evidence of English either, so it takes the same default as a state with no letters.
            key = defaultName;
            reason = "Latin script, language not identified and no non-English letters; "
                    + "using default (" + key + ")";
        } else {
            key = Checkpoint.ENGLISH.wireName();
            reason = "English Latin text";
        }
        return decision(key, reason, detection, workflow);
    }

    private RouteDecision fromHint(String source, LanguageHint hint, Object state,
            String workflow) {
        if (hint == null) {
            return null;
        }
        Boolean resolved = englishFromCode(hint.codeFor(state));
        if (resolved == null) {
            return null;
        }
        String key = (resolved ? Checkpoint.ENGLISH : Checkpoint.MULTILINGUAL).wireName();
        return decision(key, source + ": the caller identified this as "
                + (resolved ? "English" : "non-English") + " text", null, workflow);
    }

    private RouteDecision decision(String key, String reason,
            LanguageDetection.Analysis detection, String workflow) {
        return new RouteDecision(builtIn(key), repoOf(key), reason, detection, workflow, key);
    }

    // ------------------------------------------------------------------ the lifecycle

    /**
     * Borrow the agent for a checkpoint, building it on first use.
     *
     * <p>Concurrent callers asking for the same checkpoint share one build rather than each
     * paying for a copy. The lease keeps the agent open; see {@link Lease} for why that matters
     * here and not in the reference.
     */
    public Lease lease(String name) {
        Outcome outcome = new Outcome();
        Slot slot;
        try {
            slot = acquire(name, outcome, false);
        } catch (RuntimeException | Error failure) {
            // A build that published and then failed to close the evicted agent still loaded and
            // evicted, so both events are owed even though no lease is handed back.
            dispatchOwed(outcome, failure);
            throw failure;
        }
        // Before the Lease is handed over, so on_load precedes any use of the agent -- but the
        // lease is this method's until the Lease exists, so a throwing hook must not strand it.
        // `build` guards the same shape at the `release(built); throw` below.
        try {
            dispatchOutcome(outcome);
        } catch (RuntimeException | Error failure) {
            release(slot);
            throw failure;
        }
        return new Lease(outcome.name, slot);
    }

    /** Borrow the agent for a checkpoint. */
    public Lease lease(Checkpoint checkpoint) {
        requireNonNull(checkpoint, "checkpoint");
        return lease(checkpoint.wireName());
    }

    /**
     * The agent for a checkpoint, building it on first use.
     *
     * <p><b>Valid only while it stays resident.</b> Eviction and {@link #unload} close an agent
     * the router built, so a reference held across either is a closed session. That is the price
     * of a native resource on a JVM -- the reference can rely on refcounting here and this cannot.
     * Prefer {@link #lease} or {@link #predict}, which hold the agent open for exactly as long as
     * they use it; this exists for a caller doing its own lifetime management, and for
     * {@link #preload}.
     *
     * <p>If the name is replaced or unregistered while its agent is being built, the agent returned
     * is the old registration's. It was never resident, and stays open until {@link #unloadAll} or
     * {@link #close}.
     */
    public Agent load(String name) {
        Outcome outcome = new Outcome();
        Slot slot;
        try {
            slot = acquire(name, outcome, true);
            // An unpublished slot keeps the lease: it now belongs to `handedOut`.
            if (!slot.unpublished) {
                release(slot);
            }
        } catch (RuntimeException | Error failure) {
            // A build that published and then threw while closing the evicted agent still loaded
            // and still evicted, so both events are owed.
            dispatchOwed(outcome, failure);
            throw failure;
        }
        // After `release`, so a hook calling back in does not find this call holding a lease.
        dispatchOutcome(outcome);
        return slot.agent;
    }

    /**
     * What one {@link #acquire} did, so its hooks fire after the lock is released. Dispatching
     * under {@code lock} would let a blocking hook park every other caller.
     */
    private static final class Outcome {

        /** The resolved name of the checkpoint acquired. */
        private String name;
        private boolean built;
        private final List<String> evicted = new ArrayList<>();
    }

    /**
     * Dispatch one router lifecycle event. MUST be called with no router lock held -- see
     * {@link Outcome}.
     */
    private void dispatchLifecycle(Hooks.Event event, String name) {
        // Load and evict take the router's hooks and policy only, as in the reference.
        HookCall call = HookCall.none();
        List<Hook> composed = hooks.composeFor(call);
        if (composed.isEmpty()) {
            return;                        // no hooks: build no context, resolve no policy
        }
        PredictContext ctx = new PredictContext(List.of(), Map.of(), name, this);
        Hooks.dispatch(composed, event, ctx, hooks.policyFor(call));
    }

    /** The evict and load events one acquire owes, evictions first, as the reference fires them. */
    private void dispatchOutcome(Outcome outcome) {
        for (String evicted : outcome.evicted) {
            dispatchLifecycle(Hooks.Event.EVICT, evicted);
        }
        if (outcome.built) {
            dispatchLifecycle(Hooks.Event.LOAD, outcome.name);
        }
    }

    /**
     * {@code addSuppressed}, unless the hook rethrew {@code failure} itself: a throwable cannot
     * suppress itself.
     */
    private static void attachHookFailure(Throwable failure, Throwable hookFailure) {
        if (hookFailure != failure) {
            failure.addSuppressed(hookFailure);
        }
    }

    /** {@link #dispatchOutcome} on a failing path: a hook failure is attached, not substituted. */
    private void dispatchOwed(Outcome outcome, Throwable failure) {
        try {
            dispatchOutcome(outcome);
        } catch (RuntimeException | Error hookFailure) {
            attachHookFailure(failure, hookFailure);
        }
    }

    /**
     * The slot for a checkpoint, with one lease taken, recording into {@code outcome} what it had to
     * do to get it. {@code handOut} is {@link #load}'s, which keeps the lease of an unpublished slot.
     */
    private Slot acquire(String name, Outcome outcome, boolean handOut) {
        InFlight previous;
        InFlight mine = null;
        String key;
        // Resolved, joined and queued under one lock, so a registry change cannot fall between.
        lock.lock();
        try {
            requireOpen();
            key = resolve(name);
            outcome.name = key;
            // The fast path, and not merely an optimisation: it returns a resident checkpoint
            // without touching `buildLock`, so a request for a loaded model is not stalled
            // behind a cold load of a different one. Remove it and every cached call queues
            // on the build lock, which in a server means one checkpoint loading blocks all
            // the traffic the other checkpoints could have served.
            Slot resident = slots.get(key);
            if (resident != null) {
                touch(key);
                resident.leases++;
                return resident;
            }
            previous = loading.get(key);
            if (previous == null || previous.retired) {
                // The registration is captured now, so a later replacement cannot change the
                // source or digests of a request already queued for this one.
                mine = new InFlight(models.get(key), digests.get(key));
                mine.previous = previous;
                loading.put(key, mine);
            } else {
                previous.joiners++;
                if (handOut) {
                    previous.handOuts++;
                }
            }
        } finally {
            lock.unlock();
        }
        if (mine != null) {
            // This caller owns the build, and `mine` is the handle the others are waiting on.
            // It has to be the one registered above: creating a second one here would leave
            // every waiter blocked on a latch nobody ever counts down.
            return build(key, mine, outcome, handOut);
        }
        // Someone else is building this one. Wait for them rather than build a second copy.
        try {
            await(previous);
        } catch (IllegalStateException interrupted) {
            leave(previous, handOut);
            throw interrupted;
        }
        RuntimeException failure = previous.error;
        if (failure != null) {
            // Wrapped per waiter, with the builder's error as the cause. Rethrowing the one
            // instance gave every waiter a stack trace of frames it never executed -- the
            // builder's -- and let concurrent handlers mutate one Throwable's suppressed
            // list, which Throwable does not support.
            throw new IllegalStateException("loading the " + key
                    + " checkpoint failed on the thread that was building it", failure);
        }
        return previous.slot;                    // `finish` counted this caller's lease
    }

    /** An interrupted waiter takes itself off a build, or gives back the lease already counted. */
    private void leave(InFlight inflight, boolean handOut) {
        Slot finished;
        lock.lock();
        try {
            finished = inflight.slot;
            if (finished == null) {
                inflight.joiners--;
                if (handOut) {
                    inflight.handOuts--;
                }
            }
        } finally {
            lock.unlock();
        }
        if (finished != null && !(handOut && finished.unpublished)) {
            release(finished);
        }
    }

    private Slot build(String key, InFlight inflight, Outcome outcome, boolean handOut) {
        List<Agent> toClose = new ArrayList<>();
        Slot built;
        try {
            if (inflight.previous != null) {
                // Keeps a waiter on this build waiting for the whole chain, without sharing the
                // retired result.
                awaitUninterruptibly(inflight.previous);
                inflight.previous = null;
            }
            // The build itself runs outside `lock`, so routing and eviction are not stalled for
            // the seconds a cold checkpoint takes, and serialised by `buildLock` so two cold
            // loads do not hold two checkpoints in flight at once.
            //
            // Acquired INSIDE the outer try deliberately, which reads like the anti-pattern and
            // is not: the handler below is what records the failure on `inflight` and counts its
            // latch down, so a throw from the acquisition itself must still reach it or every
            // waiter on this checkpoint parks forever. `buildLock` is not held on that path, so
            // the finally that releases it is never reached with nothing to release.
            buildLock.lock();
            try {
                lock.lock();
                try {
                    Slot resident = inflight.retired ? null : slots.get(key);
                    if (resident != null) {
                        // Built or attached while this caller waited for the build lock.
                        touch(key);
                        finish(key, inflight, resident, handOut);
                        return resident;
                    }
                } finally {
                    lock.unlock();
                }
                Agent agent = create(key, inflight.source, inflight.expectedSha256);
                boolean duplicate = false;
                lock.lock();
                try {
                    Slot attached = slots.get(key);
                    if (inflight.retired) {
                        // Its callers get it. Not cached, so it evicts nothing and fires no
                        // on_load, and it closes when the last of them is done.
                        built = new Slot(agent, true);
                        built.retired = true;
                        built.unpublished = true;
                        finish(key, inflight, built, handOut);
                    } else if (attached != null) {
                        // Attached while it was building: keep that one and close the duplicate,
                        // which the reference leaves to refcounting. The reference returns here,
                        // so no on_load fires.
                        touch(key);
                        built = attached;
                        duplicate = true;
                        finish(key, inflight, built, handOut);
                    } else {
                        built = new Slot(agent, true);
                        slots.put(key, built);
                        order.add(key);
                        // Leases are counted before evicting, and `finish` comes first so a
                        // throw from eviction cannot strand the waiters.
                        finish(key, inflight, built, handOut);
                        outcome.built = true;
                        outcome.evicted.addAll(evictLocked(toClose));
                    }
                } finally {
                    // In a finally of its own: a throw above must not leave `lock` held with no
                    // owner able to release it.
                    lock.unlock();
                }
                if (duplicate) {
                    toClose.add(agent);
                }
            } finally {
                buildLock.unlock();
            }
        } catch (RuntimeException | Error failure) {
            lock.lock();
            try {
                if (inflight.slot == null) {     // a published build stays as its waiters see it
                    inflight.error = failure instanceof RuntimeException
                            ? (RuntimeException) failure
                            : new IllegalStateException("building " + key + " failed", failure);
                    loading.remove(key, inflight);
                    inflight.done.countDown();
                }
            } finally {
                lock.unlock();
            }
            throw failure;
        }
        // Outside every lock. Closing a native session can be slow, and doing it under `lock`
        // stalled callers asking for an ALREADY-RESIDENT checkpoint -- which is the one thing the
        // fast path in `acquire` exists to keep fast. Measured at 1.3 s for an unrelated lease
        // behind one slow close.
        try {
            closeAll(toClose);
        } catch (RuntimeException | Error failure) {
            // The new slot is already published and holds the lease this call took. Throwing
            // without releasing it would strand that lease forever: nothing else can reach it,
            // so the agent could never be retired or closed -- an unreachable, unclosable native
            // session. The caller is about to get an exception instead of the lease, so giving it
            // back here is exactly right.
            release(built);
            throw failure;
        }
        return built;
    }

    private Agent create(String key, Source source, Map<String, String> expectedSha256) {
        ModelSpec spec = source == null ? null : source.spec();
        if (spec == null) {
            throw new IllegalArgumentException("checkpoint " + PythonJson.repr(key) + " has no"
                    + " source to load from: it was attached as a built Agent and is no longer"
                    + " resident; attach it again, or register a path or repo");
        }
        Checkpoint checkpoint = builtIn(key);
        boolean stock = checkpoint != null && spec.equals(builtInSpecs.get(checkpoint));
        if (stock && agents == null) {
            throw new IllegalStateException(
                    "this Router can route but not load: no agent factory was configured. Use"
                    + " Router.builder().checkpointsRoot(path) or .agents(factory) to give it one,"
                    + " or call route(...) and load the checkpoint yourself.");
        }
        try {
            Agent agent = stock ? agents.create(checkpoint, expectedSha256)
                    : registeredAgents.create(key, spec, expectedSha256);
            if (agent == null) {
                throw new IllegalStateException("the agent factory returned null for " + key);
            }
            return agent;
        } catch (IOException failure) {
            throw new UncheckedIOException("cannot load the " + key + " checkpoint from "
                    + spec.repoString(), failure);
        }
    }

    /**
     * Hand a built slot to the builder and everyone waiting, one lease each, all counted before any
     * of them can give one back. Caller holds the lock.
     */
    private void finish(String key, InFlight inflight, Slot slot, boolean handOut) {
        slot.leases += 1 + inflight.joiners;
        if (slot.unpublished) {
            for (int i = inflight.handOuts + (handOut ? 1 : 0); i > 0; i--) {
                handedOut.add(slot);
            }
        }
        inflight.slot = slot;
        loading.remove(key, inflight);
        inflight.done.countDown();
    }

    private static void await(InFlight inflight) {
        try {
            inflight.done.await();
        } catch (InterruptedException interrupted) {
            Thread.currentThread().interrupt();
            throw new IllegalStateException("interrupted while waiting for a checkpoint to load",
                    interrupted);
        }
    }

    private static void awaitUninterruptibly(InFlight inflight) {
        boolean interrupted = false;
        while (true) {
            try {
                inflight.done.await();
                break;
            } catch (InterruptedException ignored) {
                interrupted = true;
            }
        }
        if (interrupted) {
            Thread.currentThread().interrupt();
        }
    }

    /** Release one lease, closing the agent when it was retired and this was the last one. */
    private void release(Slot slot) {
        Agent toClose = null;
        lock.lock();
        try {
            slot.leases--;
            if (slot.leases <= 0 && slot.retired && slot.ownsClosing) {
                toClose = slot.agent;
            }
        } finally {
            lock.unlock();
        }
        if (toClose != null) {
            toClose.close();
        }
    }

    /** Move a checkpoint to the most-recently-used end. Caller holds {@link #lock}. */
    private void touch(String name) {
        order.remove(name);
        order.add(name);
    }

    /**
     * Drop least-recently-used agents until {@link #maxLoaded} holds. Caller holds the lock.
     *
     * @return the checkpoints that left
     */
    private List<String> evictLocked(List<Agent> toClose) {
        List<String> evicted = new ArrayList<>();
        while (order.size() > maxLoaded) {
            String victim = order.remove(0);
            Slot slot = slots.remove(victim);
            if (slot != null) {
                evicted.add(victim);
                retire(slot, toClose);
            }
        }
        // Keep the two views consistent, as the reference does: a slot with no place in the order
        // is not reachable and would otherwise be held for the life of the router.
        if (order.size() < slots.size()) {
            for (String stray : new ArrayList<>(slots.keySet())) {
                if (!order.contains(stray)) {
                    Slot slot = slots.remove(stray);
                    if (slot != null) {
                        evicted.add(stray);
                        retire(slot, toClose);
                    }
                }
            }
        }
        return evicted;
    }

    /** Mark a slot gone, and collect its agent for closing when nothing is using it. */
    private void retire(Slot slot, List<Agent> toClose) {
        slot.retired = true;
        if (slot.leases <= 0 && slot.ownsClosing) {
            toClose.add(slot.agent);
        }
    }

    /**
     * Register an already-built agent instead of loading a second copy.
     *
     * <p>Useful when the process holds a checkpoint for other reasons: a service that already
     * built the English one can hand it over rather than pay for -- and keep resident -- a
     * duplicate 421M parameters.
     *
     * <p>A name the router does not know yet is registered on the spot with no source: the agent
     * serves under it while resident, and loading it after an unload needs {@link #register} first.
     *
     * <p>The router never closes an attached agent: the caller keeps ownership. It also raises
     * {@link #maxLoaded} to fit whatever is now resident, so attaching never immediately evicts
     * what it just attached.
     */
    public Agent attach(String name, Agent agent) {
        requireNonNull(agent, "agent");
        List<Agent> toClose = new ArrayList<>();
        lock.lock();
        try {
            requireOpen();
            String key = name == null ? "none" : canonicalName(name);
            if (!models.containsKey(key)) {
                key = add(name, null);
            }
            Slot previous = slots.put(key, new Slot(agent, false));
            // Not when it is the SAME agent. `attach`ing the instance `load` just returned is
            // exactly what the javadoc invites, and retiring the previous slot would close the
            // very agent the caller is being told the router will never close -- leaving a live
            // slot holding a closed session that nothing can ever replace.
            if (previous != null && previous.agent != agent) {
                retire(previous, toClose);
            }
            touch(key);
            maxLoaded = Math.max(maxLoaded, slots.size());
        } finally {
            lock.unlock();
        }
        closeAll(toClose);
        return agent;
    }

    /** Build every checkpoint up front, so no request pays a cold load. */
    public Router preload() {
        return preload(null);
    }

    /**
     * Build these checkpoints up front, so no request pays a cold load.
     *
     * <p>A cold load costs seconds; routing costs microseconds. With the checkpoints resident,
     * routing is effectively free, which is what a server wants. {@link #maxLoaded} is raised to
     * fit both what is asked for and whatever is already resident, so preloading in stages does
     * not evict either.
     *
     * @param names checkpoint names or aliases, or null for every one that has a source
     */
    public Router preload(Collection<String> names) {
        List<String> wanted = new ArrayList<>();
        if (names == null) {
            lock.lock();
            try {
                models.forEach((name, source) -> {
                    if (source != null) {
                        wanted.add(name);
                    }
                });
            } finally {
                lock.unlock();
            }
        } else {
            for (String name : names) {
                wanted.add(resolve(name));
            }
        }
        lock.lock();
        try {
            requireOpen();
            Set<String> union = new LinkedHashSet<>(wanted);
            union.addAll(slots.keySet());
            maxLoaded = Math.max(maxLoaded, union.size());
        } finally {
            lock.unlock();
        }
        for (String name : wanted) {
            boolean already;
            lock.lock();
            try {
                already = slots.containsKey(name);
            } finally {
                lock.unlock();
            }
            if (!already) {
                Outcome preloaded = new Outcome();
                try {
                    release(acquire(name, preloaded, false));
                } catch (RuntimeException | Error failure) {
                    // maxLoaded was raised above, so only another load in flight -- another
                    // thread's, or one an on_load hook starts -- can make this evict.
                    dispatchOwed(preloaded, failure);
                    throw failure;
                }
                dispatchOutcome(preloaded);
            }
        }
        return this;
    }

    /**
     * Free one checkpoint.
     *
     * <p>Waits for an in-flight build of that checkpoint only, so an unrelated cold load does not
     * stall this call. A build that {@link #register} or {@link #unregister} has already replaced is
     * not waited for.
     *
     * @return the built-in checkpoints this router let go of, which is empty when it was not
     *     resident, and empty for a registered name. "Let go of" and "closed" are not the same thing
     *     when a lease is outstanding: the slot is dropped immediately and its agent closes when the
     *     last lease is released.
     */
    public List<Checkpoint> unload(String name) {
        String key = resolve(name);
        while (true) {
            InFlight inflight;
            List<Agent> toClose = new ArrayList<>();
            List<String> freed = new ArrayList<>();
            lock.lock();
            try {
                inflight = loading.get(key);
                if (inflight == null || inflight.retired) {
                    inflight = null;
                    Slot slot = slots.remove(key);
                    order.remove(key);
                    if (slot != null) {
                        freed.add(key);
                        retire(slot, toClose);
                    }
                }
            } finally {
                lock.unlock();
            }
            if (inflight == null) {
                return closeAndAnnounce(toClose, freed);
            }
            await(inflight);
            if (inflight.retired) {
                return List.of();
            }
        }
    }

    /**
     * Free every checkpoint, waiting for any in-flight build first.
     *
     * @return the built-in checkpoints freed
     */
    public List<Checkpoint> unloadAll() {
        while (true) {
            List<InFlight> inflights;
            List<Agent> toClose = new ArrayList<>();
            List<String> freed = new ArrayList<>();
            lock.lock();
            try {
                inflights = new ArrayList<>(loading.values());
                if (inflights.isEmpty()) {
                    freed.addAll(order);
                    for (Slot slot : slots.values()) {
                        retire(slot, toClose);
                    }
                    slots.clear();
                    order.clear();
                    for (Slot slot : handedOut) {
                        if (--slot.leases <= 0) {
                            toClose.add(slot.agent);
                        }
                    }
                    handedOut.clear();
                }
            } finally {
                lock.unlock();
            }
            if (inflights.isEmpty()) {
                return closeAndAnnounce(toClose, freed);
            }
            for (InFlight inflight : inflights) {
                await(inflight);
            }
        }
    }

    private List<Checkpoint> closeAndAnnounce(List<Agent> toClose, List<String> freed) {
        try {
            closeAll(toClose);
        } catch (RuntimeException | Error failure) {
            // The evictions happened whether or not a close threw, so every event is
            // owed, and a hook failure is attached to the close failure, not swapped.
            for (String evicted : freed) {
                try {
                    dispatchLifecycle(Hooks.Event.EVICT, evicted);
                } catch (RuntimeException | Error hookFailure) {
                    attachHookFailure(failure, hookFailure);
                }
            }
            throw failure;
        }
        for (String evicted : freed) {
            dispatchLifecycle(Hooks.Event.EVICT, evicted);
        }
        return builtIns(freed);
    }

    private static List<Checkpoint> builtIns(List<String> names) {
        List<Checkpoint> out = new ArrayList<>(names.size());
        for (String name : names) {
            Checkpoint checkpoint = builtIn(name);
            if (checkpoint != null) {
                out.add(checkpoint);
            }
        }
        return out;
    }

    /** Which built-in checkpoints are resident, least recently used first. */
    public List<Checkpoint> loaded() {
        return List.copyOf(builtIns(loadedNames()));
    }

    /** Every resident checkpoint by name, registered ones included, least recently used first. */
    public List<String> loadedNames() {
        lock.lock();
        try {
            return List.copyOf(order);
        } finally {
            lock.unlock();
        }
    }

    /**
     * How many checkpoints may be resident at once.
     *
     * <p>A high-water mark, not a window: {@link #attach} and {@link #preload} raise it to fit
     * what they make resident and nothing lowers it again, so detaching later leaves the raised
     * ceiling in place. That is the reference's behaviour and is kept deliberately; a caller who
     * needs the original ceiling back should build a new router.
     */
    public int maxLoaded() {
        lock.lock();
        try {
            return maxLoaded;
        } finally {
            lock.unlock();
        }
    }

    /** Route this state and answer its questions on whichever checkpoint wins. */
    @Override
    public Prediction predict(Object state, Map<String, Question> questions) {
        return predict(state, questions, RouteOptions.none());
    }

    /** Route this state and answer its questions, with per-call routing arguments. */
    public Prediction predict(Object state, Map<String, Question> questions,
            RouteOptions options) {
        return predictRouted(() -> route(state, questions, options), state, questions,
                options == null ? null : options.lang(), ONE_PASS, null, HookCall.none(), null,
                null);
    }

    /**
     * {@link #predict(Object, Map, RouteOptions)} with an abstention threshold; the verdicts are
     * on {@link Prediction#gate()}. End hooks see the gated result.
     *
     * @param minConfidence the threshold, or null for no gate
     * @throws IllegalArgumentException for a threshold {@link ConfidenceGate} refuses, before any
     *     routing, hook or forward pass
     */
    public Prediction predict(Object state, Map<String, Question> questions,
            RouteOptions options, MinConfidence minConfidence) {
        return predict(state, questions, options, minConfidence, HookCall.none());
    }

    /**
     * {@link #predict(Object, Map, RouteOptions, MinConfidence)} with hooks and policy for this
     * call only. They cover the whole call, {@code onRoute} included, and are appended after the
     * installed hooks. {@code onLoad} and {@code onEvict} stay with the installed ones.
     *
     * @param minConfidence the threshold, or null for no gate
     * @param call          per-call hooks and overrides; null is {@link HookCall#none()}
     */
    public Prediction predict(Object state, Map<String, Question> questions,
            RouteOptions options, MinConfidence minConfidence, HookCall call) {
        return predict(state, questions, options, minConfidence, call, null, null);
    }

    /**
     * {@link #predict(Object, Map, RouteOptions, MinConfidence, HookCall)} with token budgets for
     * this call only, the reference's {@code max_len} and {@code head_max_len}. They reach the
     * routed agent, and a start hook can replace them.
     *
     * @param maxLen     the token budget, or null for the checkpoint's
     * @param headMaxLen the head budget, or null for the checkpoint's
     */
    public Prediction predict(Object state, Map<String, Question> questions,
            RouteOptions options, MinConfidence minConfidence, HookCall call, Integer maxLen,
            Integer headMaxLen) {
        return predictRouted(() -> route(state, questions, options, call), state, questions,
                options == null ? null : options.lang(), ONE_PASS, minConfidence, call, maxLen,
                headMaxLen);
    }

    /** {@link Decisions#decide} on this router, with per-call routing arguments. */
    public Decisions.Decision decide(Object state, Map<String, Object> schema,
            RouteOptions options) {
        return decide(state, schema, null, null, options, HookCall.none(), null, null);
    }

    /**
     * The reference's {@code Router.decide}: pass exactly one of {@code schema} or
     * {@code questions}; the other arguments are the ones {@link #predict(Object, Map,
     * RouteOptions, MinConfidence, HookCall, Integer, Integer)} takes.
     */
    public Decisions.Decision decide(Object state, Map<String, Object> schema,
            Map<String, Question> questions, MinConfidence minConfidence, RouteOptions options,
            HookCall call, Integer maxLen, Integer headMaxLen) {
        return Decisions.decideWith(schema, questions, minConfidence,
                asked -> predict(state, asked, options, minConfidence, call, maxLen,
                        headMaxLen));
    }

    /** {@link Decisions#decideBatch} on this router, with per-call routing arguments. */
    public List<Decisions.Decision> decideBatch(List<?> states, Map<String, Object> schema,
            RouteOptions options) {
        return decideBatch(states, schema, null, null, options, 0, false, HookCall.none(), null,
                null);
    }

    /**
     * The reference's {@code Router.decide_batch}: the routing arguments and token budgets ride
     * on every state's request, the rest is per call.
     */
    public List<Decisions.Decision> decideBatch(List<?> states, Map<String, Object> schema,
            Map<String, Question> questions, MinConfidence minConfidence, RouteOptions options,
            int batchSize, boolean sortByLength, HookCall call, Integer maxLen,
            Integer headMaxLen) {
        return Decisions.decideBatchWith(schema, questions, minConfidence, asked -> {
            requireNonNull(states, "states");
            List<Request> requests = new ArrayList<>(states.size());
            for (Object state : states) {
                requests.add(new Request(state, asked, options, maxLen, headMaxLen));
            }
            return predictBatch(requests, batchSize, sortByLength, null, call);
        });
    }

    /** {@link #predict(RouteDecision, Object, Map)} with an abstention threshold. */
    public Prediction predict(RouteDecision decision, Object state,
            Map<String, Question> questions, MinConfidence minConfidence) {
        return predict(decision, state, questions, minConfidence, HookCall.none());
    }

    /**
     * {@link #predict(RouteDecision, Object, Map, MinConfidence)} with hooks and policy for this
     * call only. The decision is already made, so no {@code onRoute} runs.
     *
     * @param minConfidence the threshold, or null for no gate
     * @param call          per-call hooks and overrides; null is {@link HookCall#none()}
     */
    public Prediction predict(RouteDecision decision, Object state,
            Map<String, Question> questions, MinConfidence minConfidence, HookCall call) {
        requireNonNull(decision, "decision");
        return predictRouted(() -> decision, state, questions, null, ONE_PASS,
                minConfidence, call, null, null);
    }

    /**
     * Answer these questions on an already-made decision.
     *
     * <p>For a caller that wants the reason as well as the answer: route once, show or log the
     * decision, then predict with it, rather than routing twice.
     */
    public Prediction predict(RouteDecision decision, Object state,
            Map<String, Question> questions) {
        requireNonNull(decision, "decision");
        return predictRouted(() -> decision, state, questions, null, ONE_PASS, null,
                HookCall.none(), null, null);
    }

    /**
     * Route this state, then scan every window of it on whichever checkpoint wins, instead of
     * only the first one {@link #predict(Object, Map)} would read.
     */
    public LongPrediction predictLong(Object state, Map<String, Question> questions) {
        return predictLong(state, questions, RouteOptions.none());
    }

    /** {@link #predictLong(Object, Map)} with per-call routing arguments. */
    public LongPrediction predictLong(Object state, Map<String, Question> questions,
            RouteOptions options) {
        return predictLong(state, questions, options, null, null, "auto", 0);
    }

    /**
     * Route exactly as {@link #predict(Object, Map, RouteOptions)} does, then run the routed
     * agent's {@link Agent#predictLong} in place of its single pass. The language is the
     * caller's, else the detected one.
     *
     * <p>Router hooks wrap the whole route and scan, once. A start hook that answers with
     * {@code ctx.skip(...)} or rewrites the state or questions wins; {@code ctx.maxLen} and
     * {@code ctx.headMaxLen} do not reach the scan, which is sized by {@code window}. An error
     * from the scan always propagates, whatever {@code raiseErrors} says. The routed agent's own
     * hooks run inside the scan, as in {@link Agent#predictLong}; the process-wide ones run once,
     * around the route and the scan.
     *
     * <p><b>What a hook sees.</b> Hooks are typed for {@link Prediction}, so an end hook is
     * handed the scan's answers and usage without the windows: {@link Usage#truncated} is true
     * when any window truncated, and the window count is not visible. In the result, an answer
     * the hooks left as the same instance keeps its window, and reliability reports a hook
     * attached are on {@link LongPrediction#reliability()}. Token counts are the hooks'.
     * {@code windows} is the scan's, and {@code truncatedWindows} too unless a hook changed
     * {@code truncated}. A call a start hook answered, the router's or the agent's, has no
     * windows and {@code windows} 0.
     *
     * @param window    state tokens per window, or null for the routed checkpoint's budget
     * @param stride    token step between windows, or null for half the effective window
     * @param aggregate {@code "auto"}, the only mode
     * @param batchSize windows per graph call, or 0 for no explicit cap
     * @throws IllegalArgumentException for a null state or questions, before routing; and, from
     *     the scan, for another {@code aggregate} or a window or stride the agent refuses
     */
    public LongPrediction predictLong(Object state, Map<String, Question> questions,
            RouteOptions options, Integer window, Integer stride, String aggregate,
            int batchSize) {
        return predictLong(state, questions, options, window, stride, aggregate, batchSize,
                HookCall.none());
    }

    /**
     * The window-sizing {@code predictLong} with hooks and policy for this call only, covering
     * the route and the scan as they do on
     * {@link #predict(Object, Map, RouteOptions, MinConfidence, HookCall)}.
     *
     * @param call per-call hooks and overrides; null is {@link HookCall#none()}
     */
    public LongPrediction predictLong(Object state, Map<String, Question> questions,
            RouteOptions options, Integer window, Integer stride, String aggregate,
            int batchSize, HookCall call) {
        return scanRouted(() -> route(state, questions, options, call), state, questions,
                options == null ? null : options.lang(), window, stride, aggregate, batchSize,
                call);
    }

    /** {@link #predictLong(Object, Map)} on an already-made decision. */
    public LongPrediction predictLong(RouteDecision decision, Object state,
            Map<String, Question> questions) {
        return predictLong(decision, state, questions, null, null, "auto", 0);
    }

    /** The window-sizing {@code predictLong} on an already-made decision. */
    public LongPrediction predictLong(RouteDecision decision, Object state,
            Map<String, Question> questions, Integer window, Integer stride, String aggregate,
            int batchSize) {
        return predictLong(decision, state, questions, window, stride, aggregate, batchSize,
                HookCall.none());
    }

    /**
     * The window-sizing {@code predictLong} on an already-made decision, with hooks and policy
     * for this call only.
     *
     * @param call per-call hooks and overrides; null is {@link HookCall#none()}
     */
    public LongPrediction predictLong(RouteDecision decision, Object state,
            Map<String, Question> questions, Integer window, Integer stride, String aggregate,
            int batchSize, HookCall call) {
        requireNonNull(decision, "decision");
        return scanRouted(() -> decision, state, questions, null, window, stride, aggregate,
                batchSize, call);
    }

    /** {@link #predictRouted} with a scan as its pass, and the windows put back afterwards. */
    private LongPrediction scanRouted(Supplier<RouteDecision> decide, Object state,
            Map<String, Question> questions, String lang, Integer window, Integer stride,
            String aggregate, int batchSize, HookCall call) {
        // What the scan returned; stays null when a start hook answered the call.
        AtomicReference<LongPrediction> scanned = new AtomicReference<>();
        Prediction left = predictRouted(decide, state, questions, lang,
                (agent, text, asked, language, maxLen, headMaxLen) -> {
                    // Checked here, not before routing: it is the agent's refusal in the
                    // reference, so hooks see it and a hook that answers never reaches it.
                    if (!"auto".equals(aggregate)) {
                        throw new IllegalArgumentException(
                                "predictLong: only aggregate='auto' is supported");
                    }
                    LongPrediction scan = agent.predictLong(text, asked, window, stride,
                            language, batchSize);
                    scanned.set(scan);
                    return hookView(scan, asked.keySet());
                }, null, call, null, null);
        return fromHooks(left, scanned.get());
    }

    /** A scan as hooks typed for {@link Prediction} can see it, in the order asked. */
    private static Prediction hookView(LongPrediction scan, Set<String> asked) {
        Map<String, Answer> answers = new LinkedHashMap<>();
        for (String id : asked) {
            if (scan.answer(id) != null) {
                answers.put(id, scan.answer(id));
            }
        }
        // The agent's hooks may have left other questions than were asked.
        scan.answers().forEach((id, one) -> answers.putIfAbsent(id, one.answer()));
        LongPrediction.LongUsage usage = scan.usage();
        return new Prediction(scan.model(), answers,
                new Usage(usage.inputTokens(), usage.outputTokens(), usage.stateTokens(),
                        usage.stateTokensDropped(), usage.truncatedWindows() > 0,
                        usage.truncatedQuestions(), usage.collapsedOptions()),
                scan.reliability(), Optional.empty(), scan.routing());
    }

    /**
     * What the hooks left, as a scan result. Answer windows follow the instances the scan
     * produced. The window count is the scan's whatever usage the hooks left, and 0 only when no
     * scan ran. The truncation count is the scan's unless a hook changed {@code truncated}.
     */
    private static LongPrediction fromHooks(Prediction left, LongPrediction scan) {
        Map<Answer, LongPrediction.Window> windows = new IdentityHashMap<>();
        if (scan != null) {
            scan.answers().values()
                    .forEach(one -> windows.put(one.answer(), one.window()));
        }
        Map<String, LongPrediction.Windowed> answers = new LinkedHashMap<>();
        left.answers().forEach((id, answer) ->
                answers.put(id, new LongPrediction.Windowed(answer, windows.get(answer))));
        Usage usage = left.usage();
        int truncated = usage.truncated() ? 1 : 0;
        if (scan != null && usage.truncated() == (scan.usage().truncatedWindows() > 0)) {
            truncated = scan.usage().truncatedWindows();
        }
        return new LongPrediction(left.model(), answers,
                new LongPrediction.LongUsage(usage.inputTokens(), usage.outputTokens(),
                        usage.stateTokens(), usage.stateTokensDropped(), truncated,
                        usage.truncatedQuestions(), usage.collapsedOptions(),
                        scan == null ? 0 : scan.usage().windows()),
                left.reliability(), left.routing());
    }

    /** {@link #predict}'s pass, with the token budgets a start hook may have set. */
    private static Prediction onePass(Agent agent, Object state, Map<String, Question> questions,
            String lang, Integer maxLen, Integer headMaxLen) {
        return agent.predictBatch(Collections.singletonList(state), questions, lang, 0, false,
                HookCall.none(), null, maxLen, headMaxLen).get(0);
    }

    private static final Pass ONE_PASS = Router::onePass;

    /**
     * The reference's {@code routing} block for results that carry none: a start hook's answer,
     * or a scan's. One that already has its own keeps it.
     */
    private static List<Prediction> withRouting(List<Prediction> results, RouteDecision decision) {
        List<Prediction> routed = new ArrayList<>(results.size());
        for (Prediction result : results) {
            routed.add(result == null || result.routing().isPresent()
                    ? result : result.withRouting(decision));
        }
        return Collections.unmodifiableList(routed);
    }

    /** The inference a routed call runs: one pass, or a scan. */
    @FunctionalInterface
    private interface Pass {

        Prediction run(Agent agent, Object state, Map<String, Question> questions, String lang,
                Integer maxLen, Integer headMaxLen);
    }

    /**
     * Route, load, then answer -- in the reference's order: {@code on_route}, then any
     * {@code on_evict}/{@code on_load}, then the predict pair, with {@code elapsedMs} starting
     * after the load. A routing or loading failure reaches {@code on_error} and
     * {@code on_predict_end}, as it does inside the reference's {@code try}.
     */
    private Prediction predictRouted(Supplier<RouteDecision> decide, Object state,
            Map<String, Question> questions, String lang, Pass pass, MinConfidence minConfidence,
            HookCall call, Integer maxLen, Integer headMaxLen) {
        // Before routing, as the reference does: a malformed call must not cold-load a
        // checkpoint, fire on_load or evict a resident one before it is refused.
        if (state == null) {
            throw new IllegalArgumentException(
                    "state must not be null; pass a string, a map or a list");
        }
        if (questions == null) {
            throw new IllegalArgumentException("questions must not be null");
        }
        UnaryOperator<List<Prediction>> gate = MinConfidence.gating(minConfidence);
        Hooks.validateTimeout(call == null ? null : call.timeout());
        List<Hook> composed = hooks.composeFor(call);
        if (composed.isEmpty()) {
            RouteDecision decision = decide.get();
            try (Lease lease = lease(decision.modelName())) {      // unchanged fast path
                Prediction answer = pass.run(lease.agent(), state, questions,
                        languageFor(decision, lang), maxLen, headMaxLen);
                // A pass's routing is the router's own; a scan's own, if any, stands.
                if (pass == ONE_PASS) {
                    answer = answer.withRouting(decision);
                }
                return withRouting(gate.apply(Collections.singletonList(answer)), decision).get(0);
            }
        }
        Hooks.Policy policy = hooks.policyFor(call);
        long startedAt = System.nanoTime();           // a failure's elapsedMs covers route + load
        RouteDecision decision = null;
        Lease lease;
        try {
            decision = decide.get();
            lease = lease(decision.modelName());
        } catch (RuntimeException | Error failure) {
            PredictContext failed = new PredictContext(Collections.singletonList(state), questions,
                    decision == null ? null : decision.modelName(), this, maxLen, headMaxLen);
            // A failed load keeps the decision, as the reference sets it before loading.
            failed.decision(decision);
            Hooks.failedBeforeStart(composed, failed, policy, failure, startedAt);
            throw failure;
        }
        // `Hooks.around` so ctx.skip, the error-before-end order, failure suppression and
        // elapsed/usage all behave as they do on an Agent.
        List<Prediction> answered;
        try (Lease held = lease) {
            // Resolved inside the try, not above it: a statement between the acquisition and this
            // block is a statement whose throw leaks the lease, and this file has already shipped
            // an unreleased lock to CodeQL once.
            String resolved = languageFor(decision, lang);
            PredictContext ctx = new PredictContext(Collections.singletonList(state), questions,
                    decision.modelName(), this, maxLen, headMaxLen);
            ctx.decision(decision);
            RouteDecision routed = decision;
            // The token budgets a Router-level start hook sets reach the single pass, as they do
            // for predictBatch. A scan is sized by its window and leaves them out.
            answered = Hooks.around(composed, ctx, policy,
                    (states, asked, tokens, headTokens) -> withoutDefaultHooks(() -> {
                        Prediction answer = pass.run(held.agent(), states.get(0), asked, resolved,
                                tokens, headTokens);
                        return List.of(pass == ONE_PASS ? answer.withRouting(routed) : answer);
                    }),
                    results -> ctx.error() == null
                            ? withRouting(gate.apply(results), routed) : gate.apply(results));
        }
        if (answered == null || answered.isEmpty()) {
            // Only a hook can cause this, by skipping with no result. Inventing one would report
            // a decision the model never made.
            throw new IllegalStateException(
                    "a hook left no prediction for this call; ctx.skip(...) needs one result");
        }
        return answered.get(0);
    }

    /**
     * The agent's forward pass without the process-wide defaults, as the reference runs it under
     * {@code _SKIP_DEFAULTS}: a default hook already sees this request's router-level pair.
     */
    @SuppressWarnings("try")
    private static <T> T withoutDefaultHooks(Supplier<T> pass) {
        try (Hooks.DefaultsScope ignored = Hooks.withoutDefaultHooks()) {
            return pass.get();
        }
    }

    /**
     * The language the checkpoint is told: the caller's if they gave one, else whatever routing
     * detected -- the reference's rule, and it matters, because the multilingual checkpoint takes
     * a language and the detected one is the best available answer.
     */
    private static String languageFor(RouteDecision decision, String lang) {
        if (lang == null && decision.detection() != null) {
            return decision.detection().language();
        }
        return lang;
    }

    /**
     * Route every state and answer the shared questions, sharing forward passes per checkpoint.
     *
     * <p>{@link BatchPredictor}'s form, so {@link Decisions#decideBatch} takes a router. To pin
     * one, pass {@code (states, asked) -> router.predictBatch(states, asked, options)}.
     */
    @Override
    public List<Prediction> predictBatch(List<?> states, Map<String, Question> questions) {
        return predictBatch(states, questions, RouteOptions.none());
    }

    /** {@link #predictBatch(List, Map)} with the same routing options on every state. */
    public List<Prediction> predictBatch(List<?> states, Map<String, Question> questions,
            RouteOptions options) {
        return predictBatch(states, questions, options, null);
    }

    /**
     * {@link #predictBatch(List, Map, RouteOptions)} with an abstention threshold.
     *
     * @param minConfidence the threshold, or null for no gate
     */
    public List<Prediction> predictBatch(List<?> states, Map<String, Question> questions,
            RouteOptions options, MinConfidence minConfidence) {
        return predictBatch(states, questions, options, minConfidence, HookCall.none());
    }

    /**
     * {@link #predictBatch(List, Map, RouteOptions, MinConfidence)} with hooks and policy for
     * this call only, as on {@link #predictBatch(List, int, boolean, MinConfidence, HookCall)}.
     *
     * @param minConfidence the threshold, or null for no gate
     * @param call          per-call hooks and overrides; null is {@link HookCall#none()}
     */
    public List<Prediction> predictBatch(List<?> states, Map<String, Question> questions,
            RouteOptions options, MinConfidence minConfidence, HookCall call) {
        // First, as in the reference's predict_batch: a bad threshold is the error reported.
        MinConfidence.gating(minConfidence);
        requireNonNull(states, "states");
        List<Request> requests = new ArrayList<>(states.size());
        for (Object state : states) {
            requests.add(new Request(state, questions, options, null, null));
        }
        return predictBatch(requests, 0, false, minConfidence, call);
    }

    /** {@link #predictBatch(List, int, boolean)} with every state at once and no sorting. */
    public List<Prediction> predictBatch(List<Request> requests) {
        return predictBatch(requests, 0, false);
    }

    /**
     * Route each request and answer it, with one checkpoint load per checkpoint used.
     *
     * <p>Every request is routed first, then grouped by checkpoint in order of first appearance.
     * Within a checkpoint, requests that share a question schema, a token budget and (when the
     * checkpoint has per-language temperatures) a language share {@link Agent#predictBatch}
     * calls. Each answer matches {@link #predict(Object, Map, RouteOptions)} within padding noise
     * (1e-4 measured on real checkpoints).
     *
     * <p>Router hooks run per request, as {@link #predict} runs them, and in the reference's
     * order: every {@code on_route} first, then per checkpoint any {@code on_evict}/{@code on_load},
     * then that checkpoint's start events in request order, so a start hook can rewrite or skip a
     * request before it joins a forward pass, then its end events in reverse. If its inference
     * fails, every started request of that checkpoint gets the error and its end before the
     * failure propagates; checkpoints already answered have ended normally. A routing or loading
     * failure reaches no {@code on_error} or {@code on_predict_end}, unlike {@link #predict}, as
     * in the reference.
     *
     * @param batchSize    states per graph call, or 0 for each group at once
     * @param sortByLength forwarded to {@link Agent#predictBatch}; changes no answer
     * @return one prediction per request, in the order the requests were given
     */
    public List<Prediction> predictBatch(List<Request> requests, int batchSize,
            boolean sortByLength) {
        return predictBatch(requests, batchSize, sortByLength, null);
    }

    /**
     * {@link #predictBatch(List, int, boolean)} with one abstention threshold for every request;
     * the verdicts are on each {@link Prediction#gate()}. End hooks see gated results, and so
     * does {@code on_error} for the requests of a failed checkpoint that already had one.
     *
     * @param minConfidence the threshold, or null for no gate
     * @throws IllegalArgumentException for a threshold {@link ConfidenceGate} refuses, before any
     *     routing, hook or forward pass
     */
    public List<Prediction> predictBatch(List<Request> requests, int batchSize,
            boolean sortByLength, MinConfidence minConfidence) {
        return predictBatch(requests, batchSize, sortByLength, minConfidence, HookCall.none());
    }

    /**
     * {@link #predictBatch(List, int, boolean, MinConfidence)} with hooks and policy for this
     * call only, appended after the installed hooks. They see each request as the installed ones
     * do, {@code onRoute} included; {@code onLoad} and {@code onEvict} stay with the installed
     * ones.
     *
     * @param minConfidence the threshold, or null for no gate
     * @param call          per-call hooks and overrides; null is {@link HookCall#none()}
     */
    public List<Prediction> predictBatch(List<Request> requests, int batchSize,
            boolean sortByLength, MinConfidence minConfidence, HookCall call) {
        return predictBatch(requests, batchSize, sortByLength, minConfidence, call, null);
    }

    /**
     * {@link #predictBatch(List, int, boolean, MinConfidence, HookCall)} that also says what
     * {@code sortByLength} did. {@code diagnostics} is written once every checkpoint has answered,
     * and left untouched for an empty batch, a false {@code sortByLength} or a failed call.
     *
     * @param diagnostics receives the report, or null to ask for none
     */
    public List<Prediction> predictBatch(List<Request> requests, int batchSize,
            boolean sortByLength, MinConfidence minConfidence, HookCall call,
            BatchDiagnostics diagnostics) {
        // First, as in the reference's predict_batch: a bad threshold is the error reported.
        UnaryOperator<List<Prediction>> gate = MinConfidence.gating(minConfidence);
        requireNonNull(requests, "requests");
        if (batchSize < 0) {
            throw new IllegalArgumentException("batchSize must be 0 or positive, got " + batchSize);
        }
        // As the reference: every request is routed first, outside the predict hooks' reach, so
        // a routing failure reaches no onError or onPredictEnd.
        List<RouteDecision> decisions = routeBatch(requests, call);
        if (decisions.isEmpty()) {
            return List.of();
        }
        // Composed after routing, as the reference composes it.
        List<Hook> composed = hooks.composeFor(call);
        Hooks.Policy policy = hooks.policyFor(call);
        Map<String, List<Integer>> groups = new LinkedHashMap<>();
        for (int i = 0; i < decisions.size(); i++) {
            RouteDecision decision = decisions.get(i);
            if (decision == null) {
                throw new IllegalStateException(
                        "an onRoute hook left no decision for request " + i);
            }
            // Resolved, so a hook's alias shares its checkpoint's forward pass.
            groups.computeIfAbsent(resolve(decision.modelName()), key -> new ArrayList<>()).add(i);
        }

        Prediction[] out = new Prediction[requests.size()];
        // The size of every forward-pass group that reached an agent, kept only when asked for.
        List<Integer> groupSizes = sortByLength && diagnostics != null && !requests.isEmpty()
                ? new ArrayList<>() : null;
        for (Map.Entry<String, List<Integer>> group : groups.entrySet()) {
            String checkpoint = group.getKey();
            // Declared before the acquisition, so that nothing allocates between the lease being
            // taken and the block that releases it: an OutOfMemoryError from one of these two
            // would otherwise leave the lease held with no owner able to release it.
            List<PredictContext> contexts = new ArrayList<>(group.getValue().size());
            Map<PredictContext, Integer> indexOf = new IdentityHashMap<>();
            // Loaded before the starts, as the reference loads, so elapsedMs excludes a cold load
            // and a load failure reaches no predict hook.
            Lease lease = lease(checkpoint);
            try (Lease held = lease) {
                for (int i : group.getValue()) {
                    Request request = requests.get(i);
                    PredictContext ctx = new PredictContext(
                            Collections.singletonList(request.state()), request.questions(),
                            checkpoint, this, request.maxLen(), request.headMaxLen());
                    ctx.decision(decisions.get(i));
                    contexts.add(ctx);
                    indexOf.put(ctx, i);
                }
                Hooks.aroundGroup(composed, contexts, policy, pending -> answer(held.agent(),
                        pending, indexOf, requests, decisions, batchSize, sortByLength,
                        groupSizes), gate, ctx -> ctx.results(withRouting(ctx.results(),
                        decisions.get(indexOf.get(ctx)))));
            }
            for (PredictContext ctx : contexts) {
                int i = indexOf.get(ctx);
                if (ctx.results() == null || ctx.results().isEmpty()) {
                    // As in predict: only a hook can cause this, and inventing an answer would
                    // report a decision the model never made.
                    throw new IllegalStateException("a hook left no prediction for request " + i
                            + "; ctx.skip(...) needs one result");
                }
                out[i] = ctx.results().get(0);
            }
        }
        if (groupSizes != null) {
            int reordered = 0;
            for (int size : groupSizes) {
                if (batchSize > 1 && batchSize < size) {
                    reordered++;
                }
            }
            diagnostics.sortByLength = new SortByLengthReport(groupSizes.size(), reordered,
                    groupSizes.stream().min(Integer::compare).orElse(null),
                    groupSizes.stream().max(Integer::compare).orElse(null));
        }
        // Not List.of: an end hook may leave a null result, which predict returns as it is.
        return Collections.unmodifiableList(Arrays.asList(out));
    }

    /** Answers one checkpoint's pending requests, one agent call per compatible group. */
    private static void answer(Agent agent, List<PredictContext> pending,
            Map<PredictContext, Integer> indexOf, List<Request> requests,
            List<RouteDecision> decisions, int batchSize, boolean sortByLength,
            List<Integer> groupSizes) {
        // The language only selects a temperature, so it splits a group only when the
        // checkpoint has per-language temperatures; otherwise it would cost forward passes.
        boolean tempered = !agent.config().langTemperatures().isEmpty();
        // Grouped on what the start hooks left, so a rewritten question set or budget applies to
        // its own request only. The schema is order-sensitive, as option order is positional.
        record Key(String schema, Integer maxLen, Integer headMaxLen, String language) {
        }
        Map<Key, List<PredictContext>> forwardPasses = new LinkedHashMap<>();
        for (PredictContext ctx : pending) {
            String language = null;
            if (tempered) {
                int i = indexOf.get(ctx);
                language = requests.get(i).options().lang();
                if (language == null && decisions.get(i).detection() != null) {
                    language = decisions.get(i).detection().language();
                }
            }
            Key key = new Key(questionSchema(ctx.questions()), ctx.maxLen(), ctx.headMaxLen(),
                    language);
            forwardPasses.computeIfAbsent(key, k -> new ArrayList<>()).add(ctx);
        }
        for (Map.Entry<Key, List<PredictContext>> pass : forwardPasses.entrySet()) {
            List<PredictContext> members = pass.getValue();
            List<Object> states = new ArrayList<>(members.size());
            for (PredictContext ctx : members) {
                states.add(ctx.states().get(0));
            }
            Key key = pass.getKey();
            List<Prediction> answered = withoutDefaultHooks(() -> agent.predictBatch(states,
                    members.get(0).questions(), key.language(), batchSize, sortByLength,
                    HookCall.none(), null, key.maxLen(), key.headMaxLen()));
            if (answered.size() != members.size()) {
                throw new IllegalStateException("internal error: Agent.predictBatch returned "
                        + answered.size() + " results for " + members.size() + " states");
            }
            if (groupSizes != null) {
                groupSizes.add(members.size());
            }
            for (int m = 0; m < members.size(); m++) {
                RouteDecision decision = decisions.get(indexOf.get(members.get(m)));
                members.get(m).results(List.of(answered.get(m).withRouting(decision)));
            }
        }
    }

    /**
     * Close the router, freeing every checkpoint it built.
     *
     * <p>An attached agent is left alone: its owner is the caller. An agent still under lease is
     * closed when that lease is released, so closing the router does not break a prediction
     * already in flight.
     */
    @Override
    public void close() {
        lock.lock();
        try {
            closed = true;
        } finally {
            lock.unlock();
        }
        unloadAll();
    }

    private void requireOpen() {
        if (closed) {
            throw new IllegalStateException("this Router is closed");
        }
    }

    private static void closeAll(List<Agent> agents) {
        RuntimeException first = null;
        for (Agent agent : agents) {
            try {
                agent.close();
            } catch (RuntimeException failure) {
                if (first == null) {
                    first = failure;
                } else if (failure != first) {
                    first.addSuppressed(failure);
                }
            }
        }
        if (first != null) {
            throw first;
        }
    }

    /** The first {@code count} code points, which is what the reference's slice takes. */
    private static String headCodePoints(String text, int count) {
        if (text.codePointCount(0, text.length()) <= count) {
            return text;
        }
        return text.substring(0, text.offsetByCodePoints(0, count));
    }

    /** The checkpoints this router knows, in declaration order. */
    public static List<Checkpoint> checkpoints() {
        return List.of(Checkpoint.values());
    }

    /** The alias table, for a caller that wants to show the accepted names. */
    public static Set<String> aliases() {
        return new LinkedHashSet<>(ALIASES.keySet());
    }

    private static <T> T requireNonNull(T value, String what) {
        if (value == null) {
            throw new IllegalArgumentException(what + " must not be null");
        }
        return value;
    }
}
