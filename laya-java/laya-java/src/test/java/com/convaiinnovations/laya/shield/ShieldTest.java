package com.convaiinnovations.laya.shield;

import static org.junit.jupiter.api.Assertions.assertDoesNotThrow;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.convaiinnovations.laya.json.Json;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.attribute.PosixFilePermission;
import java.time.Duration;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentLinkedQueue;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.stream.IntStream;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

/** Python's {@code tests/test_shield.py}: whole stories of customers and attackers, then its input checks. */
class ShieldTest {

    private static final double HOUR = 3600;
    private static final double DAY = 86400;
    private static final double T = 1_800_000_000.0;

    @TempDir
    Path folder;

    private static Shield shield() {
        return Shield.builder().build();
    }

    /** Three weeks of an ordinary customer. */
    private static void life(Shield f, String account, String device, double amount) {
        for (int d = 20; d > 0; d--) {
            double at = T - d * DAY;
            assertTrue(f.check(Event.of("login").account(account).device(device).ip("203.0.113.7").ok(true).build(),
                    at).allow());
            Answer a = f.check(Event.of("payment").account(account).session(account + d).device(device)
                    .ip("203.0.113.7").to("City Power").amount(amount).build(), at + 40);
            if (!a.allow()) {
                f.confirm(a.checkId(), at + 60);
            }
        }
    }

    private static void life(Shield f) {
        life(f, "maya", "d-maya", 60);
    }

    private static Event.Builder maya(String action) {
        return Event.of(action).account("maya").device("d-maya").ip("203.0.113.7");
    }

    @Test
    void ordinaryLifeIsLeftAlone() {
        Shield f = shield();
        life(f);
        assertTrue(f.check(maya("login").ok(true).build(), T).allow());
        assertTrue(f.check(maya("payment").session("s").to("City Power").amount(70).build(), T + 60).allow());
        assertTrue(f.check(maya("payment").session("s").to("Corner Cafe").amount(12).build(), T + 90).allow());
    }

    @Test
    void passwordGuessingIsStopped() {
        Shield f = shield();
        life(f);
        Event wrong = Event.of("login").account("maya").device("x").ip("198.51.100.4").ok(false).build();
        List<Answer> answers = IntStream.range(0, 12).mapToObj(i -> f.check(wrong, T + i)).toList();
        assertTrue(answers.get(0).allow());
        assertEquals("block", answers.get(11).verdict());
        assertFalse(f.check(Event.of("login").account("maya").device("x").ip("198.51.100.4").ok(true).build(),
                T + 13).allow());
        assertTrue(f.check(maya("login").ok(true).build(), T + 60).allow(), "the customer is not locked out");
    }

    @Test
    void oneTryEachFromHundredsOfAddresses() {
        Shield f = shield();
        life(f);
        for (int i = 0; i < 120; i++) {
            f.check(Event.of("login").account("c" + i).device("x" + i).ip("198.51." + i % 200 + ".9").ok(false)
                    .build(), T + 4 * i);
        }
        assertFalse(f.check(Event.of("login").account("maya").device("x999").ip("192.0.2.8").ok(true).build(),
                T + 500).allow());
        assertTrue(f.check(maya("login").ok(true).build(), T + 500).allow());
    }

    @Test
    void stolenLoginThatWaitsForDays() {
        Shield f = shield();
        life(f);
        assertEquals(List.of("new_device"), f.check(
                Event.of("login").account("maya").device("x").ip("198.51.100.4").ok(true).build(), T).reasons());
        Answer a = f.check(Event.of("change_contact").account("maya").session("s1").device("x").ip("198.51.100.4")
                .build(), T + 90);
        assertEquals("require_approval", a.verdict());
        assertTrue(a.reasons().contains("new_device"));
        f.confirm(a.checkId(), T + 95);
        Answer b = f.check(Event.of("payment").account("maya").session("s2").device("y").ip("198.51.100.4")
                .to("8820 1145 60").amount(4000).balance(4100.0).build(), T + 2.5 * DAY);
        assertEquals("block", b.verdict());
        assertTrue(b.reasons().contains("contact_changed_lately"));
    }

    @Test
    void walkingThroughRecords() {
        Shield f = shield();
        life(f);
        List<String> v = IntStream.range(0, 80).mapToObj(i -> f.check(Event.of("read").account("maya")
                .session("s").device("d-maya").ok(true).resource("account " + (4000 + 7 * i)).build(),
                T + 90 * i).verdict()).toList();
        assertEquals(List.of("allow_now", "allow_now", "allow_now", "allow_now", "allow_now"), v.subList(0, 5));
        assertEquals("require_approval", v.get(6));
        assertEquals("block", v.get(79));
        for (int y = 2019; y < 2026; y++) {
            for (int m = 1; m < 13; m++) {
                assertTrue(f.check(Event.of("read").account("ben").session("b").ok(true)
                        .resource("st-22116541-" + y + "-" + m).build(), T + y + m).allow(),
                        "seven years of one's own statements");
            }
        }
        assertEquals("block", f.check(Event.of("read").account("maya").session("s").ok(true).resource("account 1")
                .owner("someone else").build(), T).verdict());
    }

    @Test
    void manyAccountsPayingOneCollector() {
        Shield f = shield();
        for (int i = 0; i < 6; i++) {
            life(f, "c" + i, "d" + i, 60);
            Answer a = f.check(Event.of("payment").account("c" + i).session("z" + i).device("d" + i)
                    .to("mule 77 1188 20").amount(900).balance(1000.0).build(), T + i * HOUR);
            if (a.verdict().equals("require_approval")) {
                f.confirm(a.checkId(), T + i * HOUR + 9);
            }
        }
        Answer a = f.check(Event.of("payment").account("c0").session("z9").device("d0").to("mule 77 1188 20")
                .amount(1).build(), T + DAY);
        assertTrue(f.report(a.checkId(), "attack", T + DAY));
        for (int i = 1; i < 6; i++) {
            assertEquals("block", f.check(Event.of("payment").account("c" + i).session("y" + i).device("d" + i)
                    .to("MULE-771188 20").amount(5).build(), T + 2 * DAY).verdict());
        }
    }

    @Test
    void aRaisedLimitIsRemembered() {
        Shield f = shield();
        life(f, "ops7", "desk7", 500);
        f.check(Event.of("change_limit").account("ops7").role("staff").session("s").device("desk7").amount(9e7)
                .build(), T + 60);
        Answer a = f.check(Event.of("payment").account("ops7").role("staff").session("s").device("desk7")
                .to("5501 9288 31").amount(5e7).build(), T + DAY);
        assertFalse(a.allow());
        assertTrue(a.reasons().contains("limit_raised_then_used"));
    }

    @Test
    void trapsAndHoles() {
        Shield f = Shield.builder().traps(List.of("/internal/export-all")).build();
        assertEquals(List.of("touched_a_trap"), f.check(Event.of("other").ip("198.51.100.4").device("x")
                .text("GET /internal/export-all?x=1").build(), T).reasons());
        assertEquals("block", f.check(Event.of("login").account("a").ip("198.51.100.4").device("x").ok(true)
                .build(), T + 9).verdict());
        for (String text : new String[] {"q=' OR 1=1; DROP TABLE accounts;--", "file=../../../../etc/passwd",
                "id=1 UNION SELECT card FROM cards"}) {
            assertEquals(List.of("looks_for_holes"),
                    f.check(Event.of("other").ip("192.0.2.1").text(text).build(), T).reasons());
        }
        assertTrue(f.check(Event.of("other").ip("192.0.2.2").text("note=Rent for O'Neil and sons; thanks").build(),
                T).allow());
    }

    private static Event.Builder newPhone(String action) {
        return Event.of(action).account("maya").session("s").device("new-phone").ip("203.0.113.9");
    }

    @Test
    void aYesMakesItNormal() {
        Shield f = shield();
        life(f);
        f.check(newPhone("login").ok(true).build(), T);
        Answer a = f.check(newPhone("add_payee").to("Landlord 4410").build(), T + 60);
        assertEquals("require_approval", a.verdict());
        assertTrue(f.confirm(a.checkId(), T + 80));
        assertFalse(f.confirm(a.checkId(), T + 81), "one answer, one use");
        assertTrue(f.check(newPhone("payment").to("Landlord 4410").amount(50).build(), T + 120).allow());
    }

    @Test
    void whatItLearnedSurvivesARestart() throws IOException {
        Path path = folder.resolve("state.json");
        Shield f = Shield.builder().statePath(path).build();
        life(f);
        f.save();
        String text = Files.readString(path);
        assertFalse(text.contains("maya"));
        assertFalse(text.contains("City Power"));
        for (String name : new String[] {"state.json", "state.json.key"}) {
            if (folder.getFileSystem().supportedFileAttributeViews().contains("posix")) {
                assertTrue(Files.getPosixFilePermissions(folder.resolve(name)).stream()
                        .allMatch(p -> p == PosixFilePermission.OWNER_READ || p == PosixFilePermission.OWNER_WRITE),
                        name);
            }
            assertFalse(Files.exists(folder.resolve(name + ".part")), name);
        }
        Shield g = Shield.builder().statePath(path).build();
        assertTrue(g.check(Event.of("payment").account("maya").session("s").device("d-maya").to("City Power")
                .amount(70).build(), T).allow());
        assertTrue(g.check(Event.of("payment").account("maya").session("q").device("x").to("Someone").amount(70)
                .build(), T).reasons().contains("new_device"));
    }

    @Test
    void savingWithoutAPathDoesNothing() {
        assertDoesNotThrow(() -> shield().save());
    }

    @Test
    void aStateThatIsNotOneIsRefused() throws IOException {
        Path path = folder.resolve("state.json");
        Shield.Builder builder = Shield.builder().statePath(path);
        Files.writeString(path, "{}");
        assertThrows(UncheckedIOException.class, builder::build, "no key file");
        Files.writeString(folder.resolve("state.json.key"), "not hex");
        assertThrows(IllegalArgumentException.class, builder::build);
        Files.writeString(folder.resolve("state.json.key"), "00ff");
        String sections = "\"accounts\":{},\"payees\":{},\"sources\":{}";
        for (String text : new String[] {"", "[]", "{}", "{" + sections + "}", "{" + sections + ",\"usual\":[0]}",
                "{" + sections + ",\"usual\":[0,0]} x", "{" + sections + ",\"usual\":[0,0],}",
                "{\"accounts\":{\"a\":[1]},\"payees\":{},\"sources\":{},\"usual\":[0,0]}",
                "{\"accounts\":{},\"payees\":{},\"sources\":{\"a\":[true,0]},\"usual\":[0,0]}"}) {
            Files.writeString(path, text);
            assertThrows(IllegalArgumentException.class, builder::build, text);
        }
        Files.write(path, new byte[] {'{', (byte) 0xff});
        assertThrows(IllegalArgumentException.class, builder::build);
        Files.writeString(folder.resolve("state.json.key"), "");
        Files.writeString(path, "{" + sections + ",\"usual\":[0.0, 0.0]}");
        assertDoesNotThrow(builder::build, "Python takes an empty key");
    }

    @Test
    void wrongInput() {
        Shield f = shield();
        assertThrows(IllegalArgumentException.class, () -> f.check(Event.of("steal").build()));
        assertThrows(IllegalArgumentException.class, () -> f.report("x", "maybe"));
        assertThrows(IllegalArgumentException.class,
                () -> f.check(Event.of("login").account("\ud800").build()), "Python cannot encode it either");
        assertFalse(f.confirm("chk_nope"));
        assertFalse(f.report("chk_nope", "attack"));
        assertFalse(f.confirm(null));
    }

    @Test
    void aSafeReportOfAnEventDropsNoLiveCheck() {
        Shield f = shield();
        Event login = Event.of("login").ok(true).build();
        String first = f.check(login, T).checkId();
        for (int i = 1; i < 50_000; i++) {
            f.check(login, T);
        }
        assertTrue(f.report(Event.of("login").account("a").build(), "safe", T + 60));
        assertTrue(f.confirm(first, T + 60), "the oldest check is still there");
    }

    @Test
    void theOldestCheckIsForgottenPastFiftyThousand() {
        Shield f = shield();
        Event login = Event.of("login").ok(true).build();
        String first = f.check(login, T).checkId();
        String second = f.check(login, T).checkId();
        for (int i = 2; i <= 50_000; i++) {
            f.check(login, T);
        }
        assertFalse(f.confirm(first, T));
        assertTrue(f.confirm(second, T));
    }

    @Test
    void oneSessionInTwoPlaces() {
        Shield f = shield();
        life(f);
        for (int i = 0; i < 6; i++) {
            f.check(maya("read").session("s").ip(i % 2 == 0 ? "203.0.113.7" : "198.51.100.9").ok(true)
                    .resource("/home").build(), T + 20 * i);
        }
        Answer a = f.check(maya("add_payee").session("s").ip("198.51.100.9").to("77 8812").build(), T + 130);
        assertEquals("require_approval", a.verdict());
        assertTrue(a.reasons().contains("session_in_two_places"));
    }

    @Test
    void guessingResetCodes() {
        Shield f = shield();
        life(f);
        for (int i = 0; i < 60; i++) {
            f.check(Event.of("change_password").account("c" + i % 40).ip("198.51." + i + ".9").device("q" + i)
                    .ok(false).build(), T + 50 * i);
        }
        assertFalse(f.check(Event.of("change_password").account("maya").ip("198.51.99.9").device("q99").ok(true)
                .build(), T + 3001).allow());
    }

    @Test
    void reportsCanComeLateAndBeTakenBack() {
        Shield f = shield();
        Answer first = pay(f, "ana", T);
        f.forgetChecks();   // so many checks later that the id is forgotten
        assertFalse(f.report(first.checkId(), "attack", T + DAY));
        assertTrue(f.report(Event.of("payment").account("ana").to("mule").build(), "attack", T + DAY));
        assertEquals(List.of("payee_was_reported"), pay(f, "ben", T + DAY).reasons());
        assertTrue(f.report(Event.of("payment").to("mule").build(), "safe", T + DAY));
        assertTrue(pay(f, "eva", T + DAY).allow());
    }

    private static Answer pay(Shield f, String who, double now) {
        return f.check(Event.of("payment").account(who).device(who).session(who).to("mule").amount(20).build(), now);
    }

    @Test
    void aBlockedStepCanNotBeConfirmed() {
        Shield f = Shield.builder().traps(List.of("/old-admin")).build();
        Answer a = f.check(Event.of("other").account("ana").device("d").session("s").text("GET /old-admin").build(),
                T);
        assertEquals("block", a.verdict());
        assertFalse(f.confirm(a.checkId(), T));
        Event read = Event.of("read").account("ana").session("s").build();
        assertEquals(List.of("session_was_stopped"), f.check(read, T).reasons());
        assertTrue(f.report(a.checkId(), "safe", T));   // a tester of our own
        assertTrue(f.check(read, T).allow());
    }

    @ParameterizedTest
    @ValueSource(doubles = {0.5, 2.9, 3.5, 20})
    void aCodeMustNotGoToANumberTheThiefJustSet(double wait) {
        Shield f = shield();
        life(f);
        Event login = thief("login").ok(true).build();
        Answer a = f.check(login, T);
        assertEquals("require_approval", a.verdict());
        assertFalse(a.useOldContact(), "nothing was changed yet");
        assertTrue(f.confirm(a.checkId(), T + 60));   // Maya was talked into reading out the code
        f.check(thief("change_contact").session("x1").build(), T + HOUR);
        double at = T + HOUR + wait * DAY;
        f.check(login, at);
        a = f.check(thief("payment").session("x2").to("mule").amount(4800).balance(4960.0).build(), at + 120);
        assertEquals("require_approval", a.verdict());
        assertTrue(a.useOldContact());
    }

    private static Event.Builder thief(String action) {
        return Event.of(action).account("maya").device("agent").ip("198.51.100.9");
    }

    @ParameterizedTest
    @ValueSource(strings = {
        "[]", "{}", "{\"action\":\"steal\"}", "{\"action\":[\"login\"]}",
        "{\"action\":\"payment\",\"payee\":\"5501\"}", "{\"action\":\"payment\",\"amount\":-5}",
        "{\"action\":\"payment\",\"amount\":true}", "{\"action\":\"payment\",\"amount\":NaN}",
        "{\"action\":\"payment\",\"amount\":null}", "{\"action\":\"payment\",\"balance\":\"4960\"}",
        "{\"action\":\"login\",\"ok\":\"yes\"}", "{\"action\":\"login\",\"account\":4471}",
        "{\"action\":\"login\",\"account\":null}", "{\"action\":\"login\",\"role\":\"admin\"}",
        "{\"action\":\"login\",\"unknown\":null}",
    })
    void anEventFromOutsideIsChecked(String bad) {
        assertThrows(IllegalArgumentException.class, () -> Event.fromJson(Json.parsePython(bad)));
    }

    @Test
    void anEventFromOutside() {
        assertThrows(IllegalArgumentException.class,
                () -> Event.fromJson(Map.of("action", "other", "text", "x".repeat(20_001))));
        assertEquals(Event.of("login").account("maya").build(),
                Event.fromJson(Json.parsePython("{\"action\":\"login\",\"account\":\"maya\",\"ok\":null}")));
        assertEquals(-20.5,
                Event.fromJson(Map.of("action", "payment", "amount", 3, "balance", -20.5)).balance());
    }

    @Test
    void longTextsDoNotSlowItDown() {
        Shield f = shield();
        for (String text : new String[] {"curl ".repeat(4000), "'".repeat(20000), "{{".repeat(10000),
                "../".repeat(6666), "' or ".repeat(4000), "eval ".repeat(4000)}) {
            org.junit.jupiter.api.Assertions.assertTimeoutPreemptively(Duration.ofSeconds(5),
                    () -> f.check(Event.of("other").text(text).build(), T), text.substring(0, 8));
        }
    }

    @Test
    void checksGoOnWhileItSaves() throws InterruptedException {
        Shield f = shield();
        Path path = folder.resolve("s.json");
        for (int i = 0; i < 3000; i++) {
            f.check(Event.of("payment").account("c" + i).device("d" + i).to("City Power").amount(20).build(), T + i);
        }
        Thread writer = new Thread(() -> f.save(path));
        writer.start();
        for (int i = 0; writer.isAlive() || i < 50; i++) {
            f.check(Event.of("login").account("new" + i).device("d").ok(true).build(), T + 9000 + i);
        }
        writer.join();
        assertTrue(Shield.builder().statePath(path).build().accounts.map.size() >= 3000);
    }

    @Test
    void manyThreadsShareOneShield() throws InterruptedException {
        Shield f = Shield.builder().maxAccounts(50).build();
        Path path = folder.resolve("s.json");
        AtomicInteger confirmed = new AtomicInteger();
        ConcurrentLinkedQueue<Throwable> failures = new ConcurrentLinkedQueue<>();
        List<Thread> threads = new ArrayList<>();
        for (int t = 0; t < 8; t++) {
            int thread = t;
            threads.add(new Thread(() -> {
                try {
                    for (int i = 0; i < 400; i++) {
                        String who = "a" + (i * 7 + thread) % 80;
                        Answer a = f.check(Event.of("payment").account(who).session(who).device("d" + i % 9)
                                .ip("10." + i % 5 + ".0.1").to("p" + i % 11).amount(i).build(), T + i);
                        if (a.verdict().equals("require_approval") && f.confirm(a.checkId(), T + i)) {
                            confirmed.incrementAndGet();
                        }
                        f.check(Event.of("login").account(who).device("x" + i).ok(i % 3 == 0).build(), T + i);
                        if (i % 97 == 0) {
                            f.report(a.checkId(), "attack", T + i);
                            f.report(a.checkId(), "safe", T + i);
                        }
                        if (i % 101 == thread) {
                            f.save(path);
                        }
                    }
                } catch (RuntimeException | Error failure) {
                    failures.add(failure);
                }
            }));
        }
        threads.forEach(Thread::start);
        for (Thread thread : threads) {
            thread.join();
        }
        assertEquals(List.of(), List.copyOf(failures));
        assertTrue(confirmed.get() > 0);
        assertEquals(50, f.accounts.map.size());
        f.save(path);
        assertEquals(50, Shield.builder().statePath(path).build().accounts.map.size());
    }
}
