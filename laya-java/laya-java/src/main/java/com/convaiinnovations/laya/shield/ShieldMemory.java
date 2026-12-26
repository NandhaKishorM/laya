package com.convaiinnovations.laya.shield;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Supplier;

/** What the shield remembers, as Python's dataclasses hold it. Every map keeps insertion order. */
final class ShieldMemory {

    private ShieldMemory() {
    }

    /** Python's {@code _Box}: an ordered dictionary that forgets the oldest entry once it is full. */
    static final class Box<V> {
        final LinkedHashMap<String, V> map = new LinkedHashMap<>();
        private final long limit;

        Box(long limit) {
            this.limit = Math.max(limit, 0);
        }

        /** Looks up without counting it as a use. */
        V get(String key) {
            return map.get(key);
        }

        /** The entry, made if absent, and now the most recently used. */
        V of(String key, Supplier<V> make) {
            V found = map.remove(key);
            if (found != null) {
                map.put(key, found);
                return found;
            }
            V made = make.get();
            set(key, made);
            return made;
        }

        /** A new key goes last and may push the first out; a known one keeps its place. */
        void set(String key, V value) {
            map.put(key, value);
            trim();
        }

        void trim() {
            var oldest = map.keySet().iterator();
            while (map.size() > limit) {
                oldest.next();
                oldest.remove();
            }
        }
    }

    /** An address or a device. */
    static final class Source {
        final List<Seen> fails = new ArrayList<>();
        final List<Seen> good = new ArrayList<>();
        final List<Double> probes = new ArrayList<>();
        double blockedUntil;
        double reported;
    }

    /** When an account was tried from a source. */
    record Seen(double time, String account) {
    }

    static final class Account {
        double since;
        Map<String, double[]> devices = new LinkedHashMap<>();   // id -> [first, last, confirmed]
        Map<String, double[]> payees = new LinkedHashMap<>();    // id -> [first, last paid, largest, confirmed]
        final List<double[]> amounts = new ArrayList<>();        // [time, amount]
        final List<Fresh> fresh = new ArrayList<>();             // payments to new payees
        final List<Double> fails = new ArrayList<>();
        Map<String, Double> marks = new LinkedHashMap<>();       // contact, password, limit, reported, guessed
        Map<String, Double> records = new LinkedHashMap<>();     // whose records it opens -> first time
        Map<String, Double> reads = new LinkedHashMap<>();       // records opened in the last day
        Map<String, Double> denied = new LinkedHashMap<>();      // record numbers refused in the last day
        double busiest;
        double day;
        double login;
    }

    record Fresh(double time, double amount, String payee) {
    }

    static final class Session {
        String account = "";
        String device = "";
        String net = "";
        double start;
        double confirmed;
        int passes;
        boolean moved;
        final List<Double> hops = new ArrayList<>();
        boolean blocked;
    }

    static final class Payee {
        Map<String, Payer> payers = new LinkedHashMap<>();
        double reported;
    }

    /** When an account first paid a payee, and whether that was a risky payment. */
    record Payer(double time, boolean risky) {
    }

    record Owner(String account, double time) {
    }

    record Checked(Event event, double time, boolean risky, String verdict) {
    }
}
