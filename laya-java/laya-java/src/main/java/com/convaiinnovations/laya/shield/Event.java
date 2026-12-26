package com.convaiinnovations.laya.shield;

import com.convaiinnovations.laya.json.PythonJson;
import java.math.BigDecimal;
import java.math.BigInteger;
import java.util.List;
import java.util.Map;

/**
 * One thing a caller wants to do (Python {@code laya.shield.Event}). Leave out what you do not know.
 * A null text is read as {@code ""}.
 *
 * <pre>{@code
 * Event.of("payment").account("4471").device("d-19").to("5501928831").amount(480).build()
 * }</pre>
 *
 * @param action one of {@link Shield#ACTIONS}
 * @param account the login that acts
 * @param role {@code customer}, {@code business} or {@code staff}
 * @param session your own session id, set after login
 * @param ip the caller's address
 * @param device a long-lived cookie or app id that you set yourself
 * @param ok login: was the password right? read: was the record found and allowed? null when unknown
 * @param resource what is opened: an account number, a statement id, a path
 * @param owner whose record that is, if you know
 * @param amount of a payment, or the new limit
 * @param to account that is paid or added
 * @param balance the balance before the payment, or null
 * @param text path, query and body as they arrived
 */
public record Event(String action, String account, String role, String session, String ip, String device,
                    Boolean ok, String resource, String owner, double amount, String to, Double balance,
                    String text) {

    private static final List<String> FIELDS = List.of("action", "account", "role", "session", "ip",
            "device", "ok", "resource", "owner", "amount", "to", "balance", "text");

    // Longest text per field, in code points, in the order Python checks them.
    private static final String[] TEXT_FIELDS =
            {"account", "session", "ip", "device", "resource", "owner", "to", "text"};
    private static final int[] TEXT_LIMITS = {256, 256, 64, 256, 2048, 256, 256, 20_000};

    /** Reads a null text as {@code ""}. */
    public Event {
        action = orEmpty(action);
        account = orEmpty(account);
        role = orEmpty(role);
        session = orEmpty(session);
        ip = orEmpty(ip);
        device = orEmpty(device);
        resource = orEmpty(resource);
        owner = orEmpty(owner);
        to = orEmpty(to);
        text = orEmpty(text);
    }

    private static String orEmpty(String value) {
        return value == null ? "" : value;
    }

    /**
     * A builder for an event of this action, every other field left at its default.
     *
     * @param action one of {@link Shield#ACTIONS}
     * @return the builder
     */
    public static Builder of(String action) {
        return new Builder(action);
    }

    /**
     * An event from a decoded JSON object (Python {@code event_from_json}), such as
     * {@code Json.parsePython} returns. A field it does not know is refused, because a misspelt
     * {@code payee} would otherwise be a payment to nobody.
     *
     * @param data a map of field name to value
     * @return the event
     * @throws IllegalArgumentException with Python's sentence, which a caller can act on
     */
    public static Event fromJson(Object data) {
        if (!(data instanceof Map<?, ?> map)) {
            throw new IllegalArgumentException("an event must be a JSON object");
        }
        String unknown = null;
        for (Object key : map.keySet()) {
            String name = String.valueOf(key);
            if (!(key instanceof String && FIELDS.contains(name))
                    && (unknown == null || compareByCodePoint(name, unknown) < 0)) {
                unknown = name;
            }
        }
        if (unknown != null) {
            String shown = unknown.codePointCount(0, unknown.length()) > 40
                    ? unknown.substring(0, unknown.offsetByCodePoints(0, 40)) : unknown;
            throw new IllegalArgumentException(
                    "unknown field " + PythonJson.repr(shown) + "; use " + String.join(", ", FIELDS));
        }
        Object action = map.get("action");
        if (!(action instanceof String name && Shield.ACTIONS.contains(name))) {
            throw new IllegalArgumentException("action must be one of " + String.join(", ", Shield.ACTIONS));
        }
        Object role = map.containsKey("role") ? map.get("role") : "customer";
        if (!("customer".equals(role) || "business".equals(role) || "staff".equals(role))) {
            throw new IllegalArgumentException("role must be customer, business or staff");
        }
        String[] texts = new String[TEXT_FIELDS.length];
        for (int i = 0; i < TEXT_FIELDS.length; i++) {
            Object value = map.containsKey(TEXT_FIELDS[i]) ? map.get(TEXT_FIELDS[i]) : "";
            if (!(value instanceof String s && s.codePointCount(0, s.length()) <= TEXT_LIMITS[i])) {
                throw new IllegalArgumentException(
                        TEXT_FIELDS[i] + " must be a text of at most " + TEXT_LIMITS[i] + " characters");
            }
            texts[i] = s;
        }
        Object ok = map.get("ok");
        if (ok != null && !(ok instanceof Boolean)) {
            throw new IllegalArgumentException("ok must be true, false or left out");
        }
        double amount = 0.0;
        Double balance = null;
        for (String field : new String[] {"amount", "balance"}) {
            Object value = map.get(field);
            boolean isBalance = field.equals("balance");
            if (value == null && (isBalance || !map.containsKey(field))) {
                continue;
            }
            double number = isNumber(value) ? ((Number) value).doubleValue() : Double.NaN;
            if (!Double.isFinite(number) || (!isBalance && number < 0)) {
                throw new IllegalArgumentException(field + " must be a number" + (isBalance ? "" : ", 0 or more"));
            }
            if (isBalance) {
                balance = number;
            } else {
                amount = number;
            }
        }
        return new Event(name, texts[0], (String) role, texts[1], texts[2], texts[3], (Boolean) ok, texts[4],
                texts[5], amount, texts[6], balance, texts[7]);
    }

    private static boolean isNumber(Object value) {
        return value instanceof Integer || value instanceof Long || value instanceof Double
                || value instanceof Float || value instanceof Short || value instanceof Byte
                || value instanceof BigInteger || value instanceof BigDecimal;
    }

    // Python orders strings by code point; String.compareTo orders them by UTF-16 unit.
    private static int compareByCodePoint(String a, String b) {
        int i = 0;
        while (i < a.length() && i < b.length()) {
            int x = a.codePointAt(i);
            int y = b.codePointAt(i);
            if (x != y) {
                return Integer.compare(x, y);
            }
            i += Character.charCount(x);
        }
        return Integer.compare(a.length(), b.length());
    }

    /** Builds an {@link Event}. */
    public static final class Builder {
        private final String action;
        private String account = "";
        private String role = "customer";
        private String session = "";
        private String ip = "";
        private String device = "";
        private Boolean ok;
        private String resource = "";
        private String owner = "";
        private double amount;
        private String to = "";
        private Double balance;
        private String text = "";

        private Builder(String action) {
            this.action = action;
        }

        /**
         * @param value the login that acts
         * @return this
         */
        public Builder account(String value) {
            account = value;
            return this;
        }

        /**
         * @param value {@code customer}, {@code business} or {@code staff}
         * @return this
         */
        public Builder role(String value) {
            role = value;
            return this;
        }

        /**
         * @param value your own session id
         * @return this
         */
        public Builder session(String value) {
            session = value;
            return this;
        }

        /**
         * @param value the caller's address
         * @return this
         */
        public Builder ip(String value) {
            ip = value;
            return this;
        }

        /**
         * @param value your own device id
         * @return this
         */
        public Builder device(String value) {
            device = value;
            return this;
        }

        /**
         * @param value whether the password was right, or the record found and allowed
         * @return this
         */
        public Builder ok(Boolean value) {
            ok = value;
            return this;
        }

        /**
         * @param value what is opened
         * @return this
         */
        public Builder resource(String value) {
            resource = value;
            return this;
        }

        /**
         * @param value whose record that is
         * @return this
         */
        public Builder owner(String value) {
            owner = value;
            return this;
        }

        /**
         * @param value of a payment, or the new limit
         * @return this
         */
        public Builder amount(double value) {
            amount = value;
            return this;
        }

        /**
         * @param value account that is paid or added
         * @return this
         */
        public Builder to(String value) {
            to = value;
            return this;
        }

        /**
         * @param value the balance before the payment
         * @return this
         */
        public Builder balance(Double value) {
            balance = value;
            return this;
        }

        /**
         * @param value path, query and body as they arrived
         * @return this
         */
        public Builder text(String value) {
            text = value;
            return this;
        }

        /**
         * @return the event
         */
        public Event build() {
            return new Event(action, account, role, session, ip, device, ok, resource, owner, amount, to,
                    balance, text);
        }
    }
}
