package com.convaiinnovations.laya.shield;

import com.convaiinnovations.laya.decode.PythonSum;
import com.convaiinnovations.laya.shield.ShieldMemory.Account;
import com.convaiinnovations.laya.shield.ShieldMemory.Box;
import com.convaiinnovations.laya.shield.ShieldMemory.Checked;
import com.convaiinnovations.laya.shield.ShieldMemory.Fresh;
import com.convaiinnovations.laya.shield.ShieldMemory.Owner;
import com.convaiinnovations.laya.shield.ShieldMemory.Payee;
import com.convaiinnovations.laya.shield.ShieldMemory.Payer;
import com.convaiinnovations.laya.shield.ShieldMemory.Seen;
import com.convaiinnovations.laya.shield.ShieldMemory.Session;
import com.convaiinnovations.laya.shield.ShieldMemory.Source;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.ByteBuffer;
import java.nio.CharBuffer;
import java.nio.charset.CharacterCodingException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.GeneralSecurityException;
import java.security.SecureRandom;
import java.time.Instant;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Collection;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.NoSuchElementException;
import java.util.Set;
import java.util.TreeSet;
import java.util.function.ToDoubleFunction;
import javax.crypto.Mac;
import javax.crypto.spec.SecretKeySpec;

/**
 * A firewall against attacks by AI agents on your own site and API, ported from Python
 * {@code laya.shield.Shield}. It remembers what every account, device, address and payee did before and
 * answers {@code allow_now} (go on), {@code require_approval} (ask for a second step, then call
 * {@link #confirm}) or {@code block} (stop). Fixed rules and memory: no model and no checkpoint. Safe to
 * share between threads. Keep one instance per process and send an account always to the same one.
 *
 * <pre>{@code
 * Shield shield = Shield.builder().statePath(Path.of("shield.json")).build();
 * Answer answer = shield.check(
 *         Event.of("payment").account("4471").device("d-19").to("5501928831").amount(480).build());
 * }</pre>
 */
public final class Shield {

    /** The actions an event can have (Python {@code ACTIONS}). */
    public static final List<String> ACTIONS = List.of("login", "read", "payment", "add_payee",
            "change_contact", "change_password", "change_limit", "other");

    private static final double MINUTE = 60.0;
    private static final double HOUR = 3600.0;
    private static final double DAY = 86400.0;
    private static final double ASK = 3.0;              // points for a second step
    private static final double HOLD = 7.0;             // and for not even that
    private static final double REMEMBER = 3 * DAY;     // how long a changed phone number or limit matters
    private static final double OLD_CONTACT = 30 * DAY; // how long a code must not go to a new phone alone

    private static final Set<String> CHANGES =
            Set.of("payment", "add_payee", "change_contact", "change_password", "change_limit");
    // Signs that it may not be the customer who is acting. Amounts alone say nothing about that.
    private static final Set<String> WHO = Set.of("new_device", "session_used_from_another_device",
            "session_in_two_places", "source_was_reported", "right_after_many_wrong_passwords",
            "account_was_reported", "contact_changed_lately", "password_changed_lately", "faster_than_a_person",
            "many_strange_logins_right_now");

    private static final SecureRandom RANDOM = new SecureRandom();

    private final boolean askNewDevice;
    private final Set<String> traps = new HashSet<>();
    private final Path statePath;
    final Box<Account> accounts;
    final Box<Source> sources;
    final Box<Session> sessions;
    final Box<Payee> payees;
    final Box<Owner> owners;                                  // record -> account that opened it first
    private final Box<Checked> checks = new Box<>(50_000);
    private final ArrayDeque<Double> strange = new ArrayDeque<>(); // wrong passwords from unknown devices
    double usual;                                             // how many of those a quiet ten minutes has
    boolean usualIsWhole;                                     // Python holds an int then, and saves it as one
    double usualAt;
    final Object lock = new Object();
    private final Object saving = new Object();
    private byte[] key;
    private Mac mac;

    private Shield(Builder builder) {
        askNewDevice = builder.askNewDevice;
        for (String trap : builder.traps) {
            if (trap != null && !trap.isEmpty()) {
                traps.add(trap);
            }
        }
        accounts = new Box<>(builder.maxAccounts);
        sources = new Box<>(builder.maxAccounts);
        sessions = new Box<>(builder.maxAccounts);
        payees = new Box<>(builder.maxAccounts);
        owners = new Box<>(2L * builder.maxAccounts);
        statePath = builder.statePath;
        byte[] fresh = new byte[32];
        RANDOM.nextBytes(fresh);
        useKey(fresh);
        if (present(statePath) && Files.exists(statePath)) {
            try {
                ShieldState.load(this, statePath);
            } catch (IOException failure) {
                throw new UncheckedIOException("cannot load the shield's state from " + statePath, failure);
            }
        }
    }

    /**
     * @return a builder with Python's defaults
     */
    public static Builder builder() {
        return new Builder();
    }

    /** Builds a {@link Shield}. */
    public static final class Builder {
        private final List<String> traps = new ArrayList<>();
        private Path statePath;
        private int maxAccounts = 200_000;
        private boolean askNewDevice = true;

        private Builder() {
        }

        /**
         * @param values decoys that no customer ever opens: whoever touches one is stopped
         * @return this
         */
        public Builder traps(Collection<String> values) {
            traps.addAll(values);
            return this;
        }

        /**
         * @param path the file {@link Shield#save()} writes and that is read again at the start; Python
         *             reads and writes the same files
         * @return this
         */
        public Builder statePath(Path path) {
            statePath = path;
            return this;
        }

        /**
         * @param most how many accounts, sources, sessions and payees are kept
         * @return this
         */
        public Builder maxAccounts(int most) {
            maxAccounts = most;
            return this;
        }

        /**
         * @param ask false stops the second step at a first login from an unknown device; changes and
         *            payments from there are still looked at
         * @return this
         */
        public Builder askNewDevice(boolean ask) {
            askNewDevice = ask;
            return this;
        }

        /**
         * @return the shield, with what the state file holds if it exists
         * @throws UncheckedIOException if the state or its key file cannot be read
         * @throws IllegalArgumentException if they do not hold a shield's state
         */
        public Shield build() {
            return new Shield(this);
        }
    }

    private static boolean present(Path path) {
        return path != null && !path.toString().isEmpty();
    }

    void useKey(byte[] value) {
        key = value.clone();
        try {
            mac = Mac.getInstance("HmacSHA256");
            // Python allows an empty key; HMAC pads a key with zeros, so one zero byte is the same.
            mac.init(new SecretKeySpec(key.length == 0 ? new byte[1] : key, "HmacSHA256"));
        } catch (GeneralSecurityException impossible) {
            throw new IllegalStateException("HmacSHA256 is part of every JDK", impossible);
        }
    }

    byte[] key() {
        return key.clone();
    }

    void forgetChecks() {
        synchronized (lock) {
            checks.map.clear();
        }
    }

    /** Names, numbers and addresses are only kept as keyed fingerprints. The caller holds the lock. */
    String id(String kind, String value) {
        String normal = kind.equals("payee") ? ShieldText.payee(value) : value;
        if (normal.isEmpty()) {
            return "";
        }
        ByteBuffer bytes;
        try {
            // Python refuses a lone surrogate instead of replacing it.
            bytes = StandardCharsets.UTF_8.newEncoder().encode(CharBuffer.wrap(kind + ":" + normal));
        } catch (CharacterCodingException failure) {
            throw new IllegalArgumentException(kind + " holds a lone surrogate, which UTF-8 cannot encode",
                    failure);
        }
        mac.update(bytes);
        return hex(mac.doFinal(), 12);
    }

    static String hex(byte[] bytes, int length) {
        StringBuilder out = new StringBuilder(2 * length);
        for (int i = 0; i < length; i++) {
            out.append(Character.forDigit((bytes[i] >> 4) & 0xF, 16)).append(Character.forDigit(bytes[i] & 0xF, 16));
        }
        return out.toString();
    }

    private static String newCheckId() {
        byte[] bytes = new byte[12];
        RANDOM.nextBytes(bytes);
        return "chk_" + hex(bytes, bytes.length);
    }

    private static double clock() {
        Instant now = Instant.now();
        return now.getEpochSecond() + now.getNano() / 1e9;
    }

    // Python's max and min of two keep the first unless the second is strictly beyond it, NaN included.
    private static double pyMax(double a, double b) {
        return b > a ? b : a;
    }

    private static double pyMin(double a, double b) {
        return b < a ? b : a;
    }

    // Python's min(d, key=...): the first of the smallest.
    private static String oldest(Map<String, double[]> entries, ToDoubleFunction<double[]> age) {
        String oldest = null;
        double least = 0.0;
        for (Map.Entry<String, double[]> entry : entries.entrySet()) {
            double t = age.applyAsDouble(entry.getValue());
            if (oldest == null || t < least) {
                oldest = entry.getKey();
                least = t;
            }
        }
        return oldest;
    }

    private static <T> void add(List<T> items, T item, int most) {
        items.add(item);
        if (items.size() > most) {
            items.remove(0);
        }
    }

    private static int recent(Iterable<Double> times, double now, double window) {
        int count = 0;
        for (double t : times) {
            if (now - t <= window) {
                count++;
            }
        }
        return count;
    }

    /** The neighbourhood of an address. Phones change addresses all day, but rarely the first half. */
    static String net(String ip) {
        boolean colon = ip.indexOf(':') >= 0;
        String[] parts = ip.split(colon ? ":" : "\\.", -1);
        int keep = Math.min(parts.length, colon ? 3 : 2);
        return String.join(colon ? ":" : ".", List.of(parts).subList(0, keep));
    }

    // ------------------------------------------------------------------ the check

    /**
     * {@link #check(Event, double)} at the present time.
     *
     * @param event what the caller wants to do
     * @return the verdict
     */
    public Answer check(Event event) {
        return check(event, clock());
    }

    /**
     * Ask before you carry a step out. Send only what your own server knows, never what the caller claims.
     *
     * @param event what the caller wants to do
     * @param now seconds since 1970
     * @return the verdict
     * @throws IllegalArgumentException if the action is not one of {@link #ACTIONS}, or a name holds a lone
     *                                  surrogate
     */
    public Answer check(Event event, double now) {
        if (!ACTIONS.contains(event.action())) {
            throw new IllegalArgumentException("action must be one of " + String.join(", ", ACTIONS));
        }
        synchronized (lock) {
            Verdict verdict = judge(event, now);
            String checkId = newCheckId();
            boolean risky = verdict.reasons.stream().anyMatch(WHO::contains);
            checks.set(checkId, new Checked(event, now, risky, verdict.name));
            Account acc = event.account().isEmpty() ? null : accounts.get(id("account", event.account()));
            boolean changed = acc != null && now - acc.marks.getOrDefault("contact", -1e18) <= OLD_CONTACT;
            return new Answer(checkId, verdict.name, verdict.name.equals("allow_now"), verdict.reasons,
                    verdict.score, verdict.name.equals("require_approval") && changed);
        }
    }

    private record Verdict(String name, List<String> reasons, double score) {
    }

    private static Verdict allow(double score) {
        return new Verdict("allow_now", List.of(), score);
    }

    private static Verdict approve(double score, List<String> reasons) {
        return new Verdict("require_approval", reasons, score);
    }

    private static Verdict block(double score, List<String> reasons) {
        return new Verdict("block", reasons, score);
    }

    private static Verdict stop(String reason) {
        return block(10.0, List.of(reason));
    }

    private static List<String> sorted(Collection<String> reasons) {
        return new ArrayList<>(new TreeSet<>(reasons));
    }

    private static double total(Map<String, Double> points) {
        double total = 0.0;
        for (double value : points.values()) {
            total += value;
        }
        return total;
    }

    private Verdict judge(Event e, double now) {
        Source ip = e.ip().isEmpty() ? null : sources.of(id("ip", e.ip()), Source::new);
        Source dev = e.device().isEmpty() ? null : sources.of(id("device", e.device()), Source::new);
        Account acc = e.account().isEmpty() ? null : accounts.of(id("account", e.account()), Account::new);
        Session ses = e.session().isEmpty() ? null : sessions.of(id("session", e.session()), Session::new);
        boolean known = knownDevice(acc, e.device(), now);
        Source[] both = {ip, dev};

        // What is plainly wrong, whoever does it.
        if (trapped(e)) {
            for (Source s : both) {
                if (s != null) {
                    s.blockedUntil = pyMax(s.blockedUntil, now + DAY);
                }
            }
            if (ses != null) {
                ses.blocked = true;
            }
            return stop("touched_a_trap");
        }
        if (!e.text().isEmpty() && ShieldText.looksForHoles(e.text())) {
            for (Source s : both) {
                if (s != null) {
                    add(s.probes, now, 20);
                    if (recent(s.probes, now, HOUR) >= 3) {
                        s.blockedUntil = pyMax(s.blockedUntil, now + HOUR);
                    }
                }
            }
            return stop("looks_for_holes");
        }
        if (ses != null && ses.blocked) {
            return stop("session_was_stopped");
        }
        // A shared address must not lock out the customers whose devices are known.
        if ((dev != null && dev.blockedUntil > now) || (ip != null && ip.blockedUntil > now && !known)) {
            return stop("source_was_stopped");
        }

        if (e.action().equals("login")) {
            return login(e, acc, ip, dev, known, now);
        }
        if (ses != null) {
            follow(ses, e, now);
        }
        if (e.action().equals("read")) {
            return read(e, acc, ses, now);
        }
        if (e.action().equals("change_password") && Boolean.FALSE.equals(e.ok())) {
            return login(e, acc, ip, dev, known, now);
        }
        if (CHANGES.contains(e.action())) {
            return change(e, acc, ses, ip, dev, known, now);
        }
        return allow(0);
    }

    private boolean trapped(Event e) {
        for (String t : traps) {
            if (t.equals(e.resource()) || t.equals(e.to()) || t.equals(e.account())
                    || (t.codePointCount(0, t.length()) >= 6 && e.text().contains(t))) {
                return true;
            }
        }
        return false;
    }

    private boolean knownDevice(Account acc, String device, double now) {
        double[] seen = acc != null && !device.isEmpty() ? acc.devices.get(id("device", device)) : null;
        return seen != null && (seen[2] > 0 || now - seen[0] >= DAY || seen[0] == acc.since);
    }

    private static boolean hasHistory(Account acc, double now) {
        return acc != null && acc.since > 0 && now - acc.since >= 3 * DAY;
    }

    // ------------------------------------------------------------------ logging in

    private Verdict login(Event e, Account acc, Source ip, Source dev, boolean known, double now) {
        String who = id("account", e.account());
        boolean storm = storm(now);
        Source[] both = {ip, dev};
        if (Boolean.FALSE.equals(e.ok())) {
            if (acc != null) {
                add(acc.fails, now, 60);
            }
            if (!known) {
                strange.add(now);
                if (strange.size() > 2000) {
                    strange.remove();
                }
            }
            for (Source s : both) {
                if (s != null) {
                    add(s.fails, new Seen(now, who), 200);
                }
            }
            List<String> reasons = new ArrayList<>();
            if (dev != null && sprays(dev, now, 10, 4)) {
                dev.blockedUntil = now + HOUR;
                reasons.add("tries_many_accounts");
            }
            if (ip != null && sprays(ip, now, 20, 8)) {
                ip.blockedUntil = now + HOUR;
                reasons.add("tries_many_accounts");
            }
            if (acc != null && !known && recent(acc.fails, now, 15 * MINUTE) >= 10) {
                reasons.add("too_many_wrong_passwords");
            }
            return reasons.isEmpty() ? allow(0) : block(8.0, sorted(reasons));
        }

        // The password was right. Is it the right person?
        Map<String, Double> points = new LinkedHashMap<>();
        if (acc != null) {
            acc.login = now;
        }
        if (acc != null && !known) {
            if (askNewDevice && hasHistory(acc, now)) {
                points.put("new_device", 3.0);
            }
            if (recent(acc.fails, now, HOUR) >= 5 || recent(acc.fails, now, DAY) >= 12) {
                points.put("right_after_many_wrong_passwords", 3.0);
                acc.marks.put("guessed", now);
            }
            if (storm) {
                points.put("many_strange_logins_right_now", 3.0);
            }
            tried(points, dev, 3, who, now);
            tried(points, ip, 6, who, now);
            if (dev != null && others(dev.good, who, now) >= 3) {
                points.put("one_device_many_accounts", 3.0);
            }
        }
        double score = total(points);
        if (score >= ASK) {
            return approve(score, sorted(points.keySet()));
        }
        letIn(acc, e, now);
        for (Source s : both) {
            if (s != null) {
                add(s.good, new Seen(now, who), 200);
            }
        }
        return allow(score);
    }

    private static void tried(Map<String, Double> points, Source s, int many, String who, double now) {
        if (s == null) {
            return;
        }
        if (others(s.fails, who, now) >= many) {
            points.put("tried_other_accounts_before", 3.0);
        }
        if (s.reported != 0 && now - s.reported <= 30 * DAY) {
            points.put("source_was_reported", 3.0);
        }
    }

    // How many other accounts the source tried in the last day.
    private static int others(List<Seen> seen, String who, double now) {
        Set<String> accounts = new HashSet<>();
        for (Seen s : seen) {
            if (now - s.time() <= DAY && !s.account().equals(who)) {
                accounts.add(s.account());
            }
        }
        return accounts.size();
    }

    private static boolean sprays(Source s, double now, int tries, int accounts) {
        int fails = 0;
        Set<String> tried = new HashSet<>();
        for (Seen fail : s.fails) {
            if (now - fail.time() <= HOUR) {
                fails++;
                tried.add(fail.account());
            }
        }
        int good = 0;
        for (Seen g : s.good) {
            if (now - g.time() <= HOUR) {
                good++;
            }
        }
        return fails >= tries && tried.size() >= accounts && fails > 1.5 * good;
    }

    /** Far more wrong passwords from strangers than usual, however many addresses they come from. */
    private boolean storm(double now) {
        int burst = recent(strange, now, 10 * MINUTE);
        int slow = recent(strange, now, HOUR);
        if (now - usualAt >= 10 * MINUTE) {
            usualIsWhole = usualAt == 0;
            usual = usualIsWhole ? burst : 0.9 * usual + 0.1 * pyMin(burst, 3 * usual + 5);
            usualAt = now;
        }
        return burst >= 25 + 5 * usual || slow >= 40 + 20 * usual;
    }

    private void letIn(Account acc, Event e, double now) {
        if (acc == null) {
            return;
        }
        if (acc.since == 0) {
            acc.since = now;
        }
        if (!e.device().isEmpty()) {
            double[] seen = acc.devices.computeIfAbsent(id("device", e.device()), k -> new double[] {now, now, 0});
            seen[1] = now;
            if (acc.devices.size() > 20) {
                acc.devices.remove(oldest(acc.devices, v -> v[1]));
            }
        }
    }

    // ------------------------------------------------------------------ a session

    private void follow(Session ses, Event e, double now) {
        String dev = id("device", e.device());
        String net = net(e.ip());
        if (ses.start == 0) {
            ses.start = now;
            ses.device = dev;
            ses.net = net;
            ses.account = id("account", e.account());
        } else if ((!dev.isEmpty() && !ses.device.isEmpty() && !dev.equals(ses.device))
                || (!e.account().isEmpty() && !ses.account.isEmpty()
                        && !id("account", e.account()).equals(ses.account))) {
            ses.moved = true;
        }
        // Walking out of the door changes the network once. Two people in one session change it again and again.
        if (!net.isEmpty() && !ses.net.isEmpty() && !net.equals(ses.net)) {
            add(ses.hops, now, 12);
        }
        if (!net.isEmpty()) {
            ses.net = net;
        }
    }

    private Verdict read(Event e, Account acc, Session ses, double now) {
        if (acc == null) {
            return allow(0);
        }
        boolean staff = e.role().equals("staff");
        String me = id("account", e.account());
        if (!e.owner().isEmpty() && !e.owner().equals(e.account()) && !staff) {
            return block(8.0, List.of("not_their_record"));
        }
        String number = ShieldText.record(e.resource());
        if (number.codePointCount(0, number.length()) < 3) {
            return allow(0);
        }
        if (now - acc.day >= DAY) {
            acc.busiest = pyMax(0.98 * acc.busiest, pyMin(acc.reads.size(), 2 * acc.busiest + 20));
            acc.day = now;
            acc.reads = new LinkedHashMap<>();
        }
        String whose = id("record", number);
        if (Boolean.FALSE.equals(e.ok())) {
            Map<String, Double> denied = new LinkedHashMap<>();
            acc.denied.forEach((record, t) -> {
                if (now - t <= HOUR) {
                    denied.put(record, t);
                }
            });
            denied.put(whose, now);
            acc.denied = denied;
            int wrong = denied.size();
            if (wrong >= (staff ? 30 : 10)) {
                return block(8.0, List.of("guesses_record_numbers"));
            }
            if (wrong >= (staff ? 15 : 5)) {
                return approve(4.0, List.of("guesses_record_numbers"));
            }
            return allow(0);
        }
        boolean isNew = false;
        if (!acc.records.containsKey(whose)) {
            isNew = hasHistory(acc, now) || acc.records.size() >= 4;
            if (acc.records.size() < 3000) {
                acc.records.put(whose, now);
            }
        }
        if (acc.reads.size() < 5000) {
            acc.reads.put(whose, isNew ? now : acc.reads.getOrDefault(whose, 0.0));
        }
        int many = acc.reads.size();
        int strangers = 0;
        for (double t : acc.reads.values()) {
            if (t != 0) {
                strangers++;
            }
        }
        if (owners.get(whose) == null) {
            owners.set(whose, new Owner(me, now));
        }
        int others = 0;
        for (Map.Entry<String, Double> opened : acc.reads.entrySet()) {
            Owner owner = opened.getValue() != 0 ? owners.get(opened.getKey()) : null;
            if (owner != null && !owner.account().equals(me)) {
                others++;
            }
        }
        // Every second step they pass doubles what they may open, so an honest person is asked, not blocked.
        double passed = ses != null && now - ses.confirmed <= HOUR ? Math.pow(2.0, Math.min(ses.passes, 8)) : 1.0;
        double limit = passed * pyMax(staff ? 120.0 : 5.0, 2.0 * acc.busiest);
        int opened = staff ? many : strangers;
        if (!staff && others >= 3 * passed) {
            return approve(4.0, List.of("opens_records_of_others"));
        }
        if (passed == 1.0 && opened > 3 * limit) {
            return block(8.0, List.of("opens_far_too_many_records"));
        }
        if (opened > limit) {
            return approve(4.0, List.of("opens_too_many_records"));
        }
        return allow(0);
    }

    // ------------------------------------------------------------------ changes and payments

    private Verdict change(Event e, Account account, Session ses, Source ip, Source dev, boolean known,
                           double now) {
        Map<String, Double> points = new LinkedHashMap<>();
        Account acc = account != null ? account : new Account();
        boolean old = hasHistory(acc, now);
        boolean freshOk = ses != null && ses.confirmed != 0 && now - ses.confirmed <= 30 * MINUTE;
        String action = e.action();

        // Who is doing this?
        if (!known && old && !freshOk) {
            points.put("new_device", 2.0);
        }
        if (ses != null && ses.moved && !freshOk) {
            points.put("session_used_from_another_device", 3.0);
        }
        for (Source s : new Source[] {dev, known ? null : ip}) {
            if (s != null && s.reported != 0 && now - s.reported <= 30 * DAY) {
                points.put("source_was_reported", 3.0);
            }
        }
        ToDoubleFunction<String> since = mark -> now - acc.marks.getOrDefault(mark, -1e18);
        if (since.applyAsDouble("guessed") <= DAY) {
            points.put("right_after_many_wrong_passwords", 2.0);
        }
        if (since.applyAsDouble("reported") <= 7 * DAY) {
            points.put("account_was_reported", 2.0);
        }
        if (!action.equals("change_contact") && since.applyAsDouble("contact") <= REMEMBER) {
            points.put("contact_changed_lately", 2.0);
        }
        if (!action.equals("change_password") && since.applyAsDouble("password") <= REMEMBER) {
            points.put("password_changed_lately", 1.0);
        }
        if (ses != null) {
            if (recent(ses.hops, now, 10 * MINUTE) >= 3) {
                points.put("session_in_two_places", 3.0);
            }
            if (now - pyMax(acc.login, 0.0) < 3 && e.role().equals("customer")
                    && (action.equals("payment") || action.equals("add_payee") || action.equals("change_limit"))) {
                points.put("faster_than_a_person", 1.0);
            }
        }

        if (action.equals("payment")) {
            String reason = payment(e, acc, points, old, now);
            if (reason != null) {
                return stop(reason);
            }
        } else if (action.equals("add_payee")) {
            Payee payee = payees.get(id("payee", e.to()));
            if (payee != null && payee.reported != 0) {
                return stop("payee_was_reported");
            }
            points.put("new_payee", 1.0);
        } else if (action.equals("change_contact") || action.equals("change_password")) {
            points.put("changes_how_to_get_in", 1.0);
            if (!known && storm(now)) {
                points.put("many_strange_logins_right_now", 3.0);
            }
        } else if (action.equals("change_limit")) {
            double biggest = largest(acc.amounts.stream().mapToDouble(a -> a[1]).toArray());
            if (old && biggest != 0 && e.amount() > 10 * biggest) {
                points.put("much_higher_limit", 1.0);
            }
        }

        double score = total(points);
        if (freshOk && !points.containsKey("session_in_two_places")
                && !points.containsKey("session_used_from_another_device")
                && !points.containsKey("collects_from_many_accounts")) {
            score = pyMax(0.0, score - 2);   // they passed a second step minutes ago
        }
        // A code sent to a phone number that was changed yesterday proves nothing.
        if (score >= HOLD
                && (points.containsKey("contact_changed_lately") || points.containsKey("account_was_reported"))) {
            return block(score, sorted(points.keySet()));
        }
        if (score >= ASK) {
            return approve(score, sorted(points.keySet()));
        }
        accept(e, acc, now, points.keySet().stream().anyMatch(WHO::contains), false);
        return allow(score);
    }

    // Python's max(values, default=0.0): a later value wins only if strictly larger.
    private static double largest(double[] values) {
        double largest = values.length == 0 ? 0.0 : values[0];
        for (double value : values) {
            if (value > largest) {
                largest = value;
            }
        }
        return largest;
    }

    // The reason to stop the payment outright, or null after adding its points.
    private String payment(Event e, Account acc, Map<String, Double> points, boolean old, double now) {
        String to = id("payee", e.to());
        Payee payee = to.isEmpty() ? new Payee() : payees.of(to, Payee::new);
        if (payee.reported != 0) {
            return "payee_was_reported";
        }
        double[] mine = acc.payees.get(to);
        boolean trusted = mine != null && (mine[3] > 0 || (mine[2] > 0 && now - mine[0] >= 2 * DAY))
                && e.amount() <= pyMax(3 * mine[2], 50.0);
        if (trusted) {
            // An old friend. Only a clearly stolen session is worth a question.
            for (String small : new String[] {"new_device", "password_changed_lately", "faster_than_a_person"}) {
                points.computeIfPresent(small, (name, p) -> pyMin(p, 1.0));
            }
            return null;
        }
        points.put("new_payee", 1.0);
        String me = id("account", e.account());
        int risky = 0;
        for (Map.Entry<String, Payer> payer : payee.payers.entrySet()) {
            if (!payer.getKey().equals(me) && now - payer.getValue().time() <= 14 * DAY && payer.getValue().risky()) {
                risky++;
            }
        }
        if (risky >= 2) {
            points.put("collects_from_many_accounts", 3.0);
        }
        double usually = largest(acc.amounts.stream().filter(a -> now - a[0] >= HOUR).mapToDouble(a -> a[1])
                .toArray());
        double[] lately = acc.fresh.stream().filter(f -> now - f.time() <= DAY).mapToDouble(Fresh::amount).toArray();
        double today = e.amount() + PythonSum.sum(lately);
        if (old && usually != 0) {
            if (today > 8 * usually) {
                points.put("far_more_than_usual", 2.0);
            } else if (today > 3 * usually) {
                points.put("more_than_usual", 1.0);
            }
        }
        if (old && !e.role().equals("customer") && usually != 0 && e.amount() >= 0.25 * usually) {
            points.put("large_first_payment", 2.0);
        }
        Double balance = e.balance();
        if (balance != null && balance != 0 && today >= 0.7 * (balance + today - e.amount())) {
            points.put("empties_the_account", 1.0);
        }
        Set<String> newPayees = new HashSet<>();
        for (Fresh f : acc.fresh) {
            if (now - f.time() <= DAY) {
                newPayees.add(f.payee());
            }
        }
        newPayees.add(to);
        if (newPayees.size() >= 4) {
            points.put("many_new_payees", 1.0);
        }
        if (now - acc.marks.getOrDefault("limit", -1e18) <= REMEMBER) {
            points.put("limit_raised_then_used", e.role().equals("staff") ? 3.0 : 1.0);
        }
        return null;
    }

    /** The step goes through, so it becomes part of what is normal here. */
    private void accept(Event e, Account acc, double now, boolean risky, boolean confirmed) {
        if (acc.since == 0) {
            acc.since = now;
        }
        String to = id("payee", e.to());
        String action = e.action();
        if ((action.equals("payment") || action.equals("add_payee")) && !to.isEmpty()) {
            double[] mine = acc.payees.computeIfAbsent(to, k -> new double[] {now, 0, 0, 0});
            if (confirmed) {
                mine[3] = now;
            }
            if (action.equals("payment")) {
                if (mine[1] == 0 || now - mine[0] < 2 * DAY) {
                    add(acc.fresh, new Fresh(now, e.amount(), to), 60);
                }
                mine[1] = now;
                mine[2] = pyMax(mine[2], e.amount());
                add(acc.amounts, new double[] {now, e.amount()}, 60);
                Map<String, Payer> payers = payees.of(to, Payee::new).payers;
                if (payers.size() < 500) {
                    payers.putIfAbsent(id("account", e.account()), new Payer(now, risky));
                }
            }
            if (acc.payees.size() > 500) {
                acc.payees.remove(oldest(acc.payees, v -> pyMax(v[0], v[1])));
            }
        }
        String mark = switch (action) {
            case "change_contact" -> "contact";
            case "change_password" -> "password";
            case "change_limit" -> "limit";
            default -> null;
        };
        if (mark != null && !(confirmed && !mark.equals("contact"))) {
            acc.marks.put(mark, now);
        }
    }

    // ------------------------------------------------------------------ people

    /**
     * {@link #confirm(String, double)} at the present time.
     *
     * @param checkId {@link Answer#checkId()}
     * @return whether the step was carried out
     */
    public boolean confirm(String checkId) {
        return confirm(checkId, clock());
    }

    /**
     * The second step worked, so carry it out. Never call this for the caller's own word.
     *
     * @param checkId {@link Answer#checkId()}
     * @param now seconds since 1970
     * @return false for an unknown, used or blocked check, or one older than an hour
     */
    public boolean confirm(String checkId, double now) {
        synchronized (lock) {
            Checked found = checks.get(checkId);
            if (found == null || now - found.time() > HOUR || found.verdict().equals("block")) {
                return false;
            }
            checks.map.remove(checkId);
            Event e = found.event();
            Account acc = accounts.of(id("account", e.account()), Account::new);
            if (e.action().equals("login")) {
                acc.fails.clear();
            }
            letIn(acc, e, now);
            if (!e.device().isEmpty()) {
                double[] seen = acc.devices.get(id("device", e.device()));
                if (seen == null) {
                    // Python's KeyError: with the clock set back, the device just added is the oldest of 21.
                    throw new NoSuchElementException("the device was forgotten as soon as it was added");
                }
                seen[2] = now;
            }
            acc.marks.remove("guessed");
            if (!e.session().isEmpty()) {
                Session ses = sessions.of(id("session", e.session()), Session::new);
                ses.confirmed = now;
                ses.moved = false;
                ses.passes++;
                String device = id("device", e.device());
                if (!device.isEmpty()) {
                    ses.device = device;
                }
            }
            if (CHANGES.contains(e.action())) {
                accept(e, acc, now, found.risky(), true);
            }
            return true;
        }
    }

    /**
     * {@link #report(String, String, double)} at the present time.
     *
     * @param checkId {@link Answer#checkId()}
     * @param label {@code attack} or {@code safe}
     * @return false if the check is not (or no longer) known
     */
    public boolean report(String checkId, String label) {
        return report(checkId, label, clock());
    }

    /**
     * Your team says what a check was. One {@code attack} protects every account from that payee, device and
     * session; {@code safe} takes an {@code attack} back and makes the step normal for that account.
     *
     * @param checkId {@link Answer#checkId()}
     * @param label {@code attack} or {@code safe}
     * @param now seconds since 1970
     * @return false if the check is not (or no longer) known
     * @throws IllegalArgumentException if the label is neither
     */
    public boolean report(String checkId, String label, double now) {
        checkLabel(label);
        synchronized (lock) {
            Checked found = checks.get(checkId);
            if (found == null) {
                return false;
            }
            apply(found.event(), checkId, label, now);
            return true;
        }
    }

    /**
     * {@link #report(Event, String, double)} at the present time.
     *
     * @param event what happened
     * @param label {@code attack} or {@code safe}
     * @return true
     */
    public boolean report(Event event, String label) {
        return report(event, label, clock());
    }

    /**
     * {@link #report(String, String, double)} for something older, given as an event.
     *
     * @param event what happened, such as {@code Event.of("payment").account(..).to(..)}
     * @param label {@code attack} or {@code safe}
     * @param now seconds since 1970
     * @return true
     * @throws IllegalArgumentException if the label is neither
     */
    public boolean report(Event event, String label, double now) {
        checkLabel(label);
        synchronized (lock) {
            apply(event, null, label, now);
            return true;
        }
    }

    private static void checkLabel(String label) {
        if (!"attack".equals(label) && !"safe".equals(label)) {
            throw new IllegalArgumentException("label must be attack or safe");
        }
    }

    private void apply(Event e, String checkId, String label, double now) {
        Account acc = e.account().isEmpty() ? new Account() : accounts.of(id("account", e.account()), Account::new);
        String to = id("payee", e.to());
        String dev = id("device", e.device());
        if (label.equals("safe")) {
            if (!to.isEmpty()) {
                payees.of(to, Payee::new).reported = 0;
            }
            List<Source> named = new ArrayList<>();
            if (!e.device().isEmpty()) {
                named.add(sources.of(id("device", e.device()), Source::new));
            }
            if (!e.ip().isEmpty()) {
                named.add(sources.of(id("ip", e.ip()), Source::new));
            }
            for (Source s : named) {
                s.reported = 0;
                s.blockedUntil = 0;
            }
            acc.marks.remove("reported");
            if (!e.session().isEmpty()) {
                sessions.of(id("session", e.session()), Session::new).blocked = false;
            }
            if (!e.account().isEmpty()) {
                String again = checkId != null ? checkId : newCheckId();
                // Python stores it without the cap, so that no live check is dropped; confirm takes it out.
                checks.map.put(again, new Checked(e, now, false, ""));
                confirm(again, now);
            }
            return;
        }
        if (!to.isEmpty() && (e.action().equals("payment") || e.action().equals("add_payee"))) {
            payees.of(to, Payee::new).reported = now;
            acc.payees.remove(to);
        }
        boolean known = knownDevice(acc, e.device(), now);
        List<Source> reported = new ArrayList<>();
        if (!dev.isEmpty() && !known) {
            reported.add(sources.of(dev, Source::new));
        }
        if (!e.ip().isEmpty() && !known) {
            reported.add(sources.of(id("ip", e.ip()), Source::new));
        }
        for (Source s : reported) {
            s.reported = now;
        }
        if (!known) {
            acc.devices.remove(dev);
        }
        acc.marks.put("reported", now);
        if (!e.session().isEmpty()) {
            sessions.of(id("session", e.session()), Session::new).blocked = true;
        }
    }

    // ------------------------------------------------------------------ keeping it

    /**
     * Saves to the builder's {@code statePath}; does nothing without one.
     *
     * @throws UncheckedIOException if a file cannot be written
     */
    public void save() {
        save(null);
    }

    /**
     * Accounts, devices and payees as fingerprints, with amounts and times, in Python's format. The key is
     * kept in a file of its own, {@code path + ".key"}.
     *
     * @param path the state file; the builder's {@code statePath} when null or empty
     * @throws UncheckedIOException if a file cannot be written
     */
    public void save(Path path) {
        Path target = present(path) ? path : statePath;
        if (!present(target)) {
            return;
        }
        synchronized (saving) {
            try {
                ShieldState.save(this, target);
            } catch (IOException failure) {
                throw new UncheckedIOException("cannot save the shield's state to " + target, failure);
            }
        }
    }
}
