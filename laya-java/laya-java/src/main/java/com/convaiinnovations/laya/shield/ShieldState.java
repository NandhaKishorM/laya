package com.convaiinnovations.laya.shield;

import com.convaiinnovations.laya.json.Json;
import com.convaiinnovations.laya.json.PythonJson;
import com.convaiinnovations.laya.lang.UnicodeTables;
import com.convaiinnovations.laya.shield.ShieldMemory.Account;
import com.convaiinnovations.laya.shield.ShieldMemory.Box;
import com.convaiinnovations.laya.shield.ShieldMemory.Fresh;
import com.convaiinnovations.laya.shield.ShieldMemory.Payee;
import com.convaiinnovations.laya.shield.ShieldMemory.Payer;
import com.convaiinnovations.laya.shield.ShieldMemory.Source;
import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.IOException;
import java.io.OutputStreamWriter;
import java.io.Reader;
import java.io.Writer;
import java.math.BigInteger;
import java.nio.charset.CharacterCodingException;
import java.nio.charset.StandardCharsets;
import java.nio.file.AtomicMoveNotSupportedException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.nio.file.StandardOpenOption;
import java.nio.file.attribute.PosixFilePermissions;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.function.BiPredicate;
import java.util.function.Function;
import java.util.function.Supplier;

/**
 * Keeping it: Python's state file, byte for byte, and its key file beside it. Both ways go one row at a
 * time, because the whole file as one String has a size limit that a full memory passes.
 */
final class ShieldState {

    private ShieldState() {
    }

    // ------------------------------------------------------------------ writing

    private interface Body {
        void write(Writer out) throws IOException;
    }

    static void save(Shield shield, Path path) throws IOException {
        Path keyPath = keyOf(path);
        // Both files are written whole before either takes the place of the old one.
        Path keyPart = part(keyPath, out -> out.write(Shield.hex(shield.key(), shield.key().length)));
        Path statePart = part(path, out -> {
            out.write("{\"v\":1,\"accounts\":");
            rows(shield, out, shield.accounts, ShieldState::account);
            out.write(",\"payees\":");
            rows(shield, out, shield.payees, ShieldState::payee);
            out.write(",\"sources\":");
            rows(shield, out, shield.sources, ShieldState::source);
            String usual;
            synchronized (shield.lock) {
                usual = "[" + (shield.usualIsWhole ? Long.toString((long) shield.usual) : number(shield.usual))
                        + ", " + number(shield.usualAt) + "]";
            }
            out.write(",\"usual\":" + usual + "}");
        });
        replace(keyPart, keyPath);
        replace(statePart, path);
    }

    private static Path keyOf(Path path) {
        return path.resolveSibling(path.getFileName() + ".key");
    }

    private static Path part(Path target, Body body) throws IOException {
        Path part = target.resolveSibling(target.getFileName() + ".part");
        Files.deleteIfExists(part);
        if (part.getFileSystem().supportedFileAttributeViews().contains("posix")) {
            Files.createFile(part, PosixFilePermissions.asFileAttribute(PosixFilePermissions.fromString("rw-------")));
        }
        try (Writer out = new BufferedWriter(new OutputStreamWriter(
                Files.newOutputStream(part, StandardOpenOption.CREATE, StandardOpenOption.TRUNCATE_EXISTING),
                StandardCharsets.US_ASCII), 1 << 16)) {
            body.write(out);
        }
        return part;
    }

    private static void replace(Path part, Path target) throws IOException {
        try {
            Files.move(part, target, StandardCopyOption.ATOMIC_MOVE);
        } catch (AtomicMoveNotSupportedException unsupported) {
            Files.move(part, target, StandardCopyOption.REPLACE_EXISTING);
        }
    }

    // In small steps, so that a check never waits for the whole file: rows are formatted under the lock and
    // written outside it. Each entry is whole in itself. The row writer returns false for an entry that holds
    // nothing worth keeping.
    private static <V> void rows(Shield shield, Writer out, Box<V> box, BiPredicate<StringBuilder, V> row)
            throws IOException {
        List<String> names;
        synchronized (shield.lock) {
            names = new ArrayList<>(box.map.keySet());
        }
        StringBuilder text = new StringBuilder();
        boolean any = false;
        out.write('{');
        int next = 0;
        while (next < names.size()) {
            text.setLength(0);
            synchronized (shield.lock) {
                for (int taken = 0; next < names.size() && taken < 200 && text.length() < 1 << 16; taken++) {
                    String name = names.get(next++);
                    V entry = box.get(name);
                    if (entry == null) {
                        continue;
                    }
                    int before = text.length();
                    if (any) {
                        text.append(',');
                    }
                    quote(text, name);
                    text.append(':');
                    if (row.test(text, entry)) {
                        any = true;
                    } else {
                        text.setLength(before);
                    }
                }
            }
            out.append(text);
        }
        out.write('}');
    }

    // json.dumps of a str with ensure_ascii, which is the default.
    private static void quote(StringBuilder out, String value) {
        out.append('"');
        for (int i = 0; i < value.length(); i++) {
            char c = value.charAt(i);
            switch (c) {
                case '"' -> out.append("\\\"");
                case '\\' -> out.append("\\\\");
                case '\n' -> out.append("\\n");
                case '\r' -> out.append("\\r");
                case '\t' -> out.append("\\t");
                case '\b' -> out.append("\\b");
                case '\f' -> out.append("\\f");
                default -> {
                    if (c >= ' ' && c <= '~') {
                        out.append(c);
                    } else {
                        out.append("\\u");
                        for (int shift = 12; shift >= 0; shift -= 4) {
                            out.append(Character.forDigit((c >> shift) & 0xF, 16));
                        }
                    }
                }
            }
        }
        out.append('"');
    }

    private static String number(double value) {
        // Whole numbers need no search for the shortest digits.
        if (value != 0 && Math.abs(value) < 1e16 && value == Math.rint(value)) {
            return (long) value + ".0";
        }
        return PythonJson.repr(value);
    }

    private static void numbers(StringBuilder out, double[] values) {
        out.append('[');
        for (int i = 0; i < values.length; i++) {
            if (i > 0) {
                out.append(',');
            }
            out.append(number(values[i]));
        }
        out.append(']');
    }

    private interface Item<T> {
        void write(StringBuilder out, T item);
    }

    private static <T> void list(StringBuilder out, List<T> items, Item<T> write) {
        out.append('[');
        for (int i = 0; i < items.size(); i++) {
            if (i > 0) {
                out.append(',');
            }
            write.write(out, items.get(i));
        }
        out.append(']');
    }

    private static <T> void map(StringBuilder out, Map<String, T> items, Item<T> write) {
        out.append('{');
        boolean first = true;
        for (Map.Entry<String, T> item : items.entrySet()) {
            if (!first) {
                out.append(',');
            }
            first = false;
            quote(out, item.getKey());
            out.append(':');
            write.write(out, item.getValue());
        }
        out.append('}');
    }

    private static boolean account(StringBuilder out, Account a) {
        if (a.since == 0) {
            return false;
        }
        Item<Double> scalar = (b, v) -> b.append(number(v));
        out.append('[').append(number(a.since)).append(',');
        map(out, a.devices, ShieldState::numbers);
        out.append(',');
        map(out, a.payees, ShieldState::numbers);
        out.append(',');
        list(out, a.amounts, ShieldState::numbers);
        out.append(',');
        list(out, a.fresh, (b, f) -> {
            b.append('[').append(number(f.time())).append(',').append(number(f.amount())).append(',');
            quote(b, f.payee());
            b.append(']');
        });
        out.append(',');
        list(out, a.fails, scalar);
        out.append(',');
        map(out, a.marks, scalar);
        out.append(',').append(number(a.busiest)).append(',');
        map(out, a.records, scalar);
        out.append(']');
        return true;
    }

    private static boolean payee(StringBuilder out, Payee p) {
        out.append('[');
        map(out, p.payers, (b, v) -> b.append('[').append(number(v.time())).append(v.risky() ? ",true]" : ",false]"));
        out.append(',').append(number(p.reported)).append(']');
        return true;
    }

    private static boolean source(StringBuilder out, Source s) {
        if (s.blockedUntil == 0 && s.reported == 0) {
            return false;
        }
        numbers(out, new double[] {s.blockedUntil, s.reported});
        return true;
    }

    // ------------------------------------------------------------------ reading

    // What json.load would have made of the file is kept: a repeated key or section has its first place and
    // its last value, only the value that remains has to be a row, and the limits apply to what is left.
    static void load(Shield shield, Path path) throws IOException {
        shield.useKey(fromHex(UnicodeTables.strip(
                new String(Files.readAllBytes(keyOf(path)), StandardCharsets.UTF_8))));
        Boolean accounts = null;   // null: absent; false: not rows
        Boolean payees = null;
        Boolean sources = null;
        Object usual = null;
        try (Reader file = new BufferedReader(Files.newBufferedReader(path, StandardCharsets.UTF_8))) {
            Scanner in = new Scanner(file);
            if (in.peek() != '{') {
                in.value();
                in.end();
                throw new NotARow();
            }
            in.open();
            for (String section = in.member(true); section != null; section = in.member(false)) {
                switch (section) {
                    case "accounts" -> accounts = section(in, shield.accounts, ShieldState::account, Account::new);
                    case "payees" -> payees = section(in, shield.payees, ShieldState::payee, Payee::new);
                    case "sources" -> sources = section(in, shield.sources, ShieldState::source, Source::new);
                    case "usual" -> usual = in.value();
                    default -> in.value();
                }
            }
            in.end();
        } catch (CharacterCodingException failure) {
            throw new IllegalArgumentException(path + " is not valid UTF-8", failure);
        } catch (Json.JsonException failure) {
            throw new IllegalArgumentException(path + " is not valid JSON: " + failure.getMessage(), failure);
        }
        if (!Boolean.TRUE.equals(accounts) || !Boolean.TRUE.equals(payees) || !Boolean.TRUE.equals(sources)) {
            throw new NotARow();
        }
        List<Object> pair = row(usual, 2);
        shield.usual = real(pair.get(0));
        shield.usualIsWhole = pair.get(0) instanceof Long || pair.get(0) instanceof BigInteger;
        shield.usualAt = real(pair.get(1));
        shield.accounts.trim();
        shield.payees.trim();
        shield.sources.trim();
    }

    // Loads past the limit on purpose: it is applied once every section is in.
    private static <V> boolean section(Scanner in, Box<V> box, Function<Object, V> read, Supplier<V> empty)
            throws IOException {
        box.map.clear();
        if (in.peek() != '{') {
            in.value();
            return false;
        }
        Set<String> bad = new HashSet<>();
        in.open();
        for (String name = in.member(true); name != null; name = in.member(false)) {
            Object value = in.value();
            try {
                box.map.put(name, read.apply(value));
                bad.remove(name);
            } catch (NotARow failure) {
                bad.add(name);            // an error only if no later value replaces it
                box.map.put(name, empty.get());
            }
        }
        return bad.isEmpty();
    }

    private static Account account(Object value) {
        List<Object> f = row(value, 9);
        Account a = new Account();
        a.since = real(f.get(0));
        a.devices = table(f.get(1), v -> reals(v, 3));
        a.payees = table(f.get(2), v -> reals(v, 4));
        for (Object item : array(f.get(3))) {
            a.amounts.add(reals(item, 2));
        }
        for (Object item : array(f.get(4))) {
            List<Object> fresh = row(item, 3);
            if (!(fresh.get(2) instanceof String payee)) {
                throw new NotARow();
            }
            a.fresh.add(new Fresh(real(fresh.get(0)), real(fresh.get(1)), payee));
        }
        for (Object item : array(f.get(5))) {
            a.fails.add(real(item));
        }
        a.marks = table(f.get(6), ShieldState::real);
        a.busiest = real(f.get(7));
        a.records = table(f.get(8), ShieldState::real);
        return a;
    }

    private static Payee payee(Object value) {
        List<Object> f = row(value, 2);
        Payee p = new Payee();
        p.payers = table(f.get(0), v -> {
            List<Object> payer = row(v, 2);
            if (!(payer.get(1) instanceof Boolean risky)) {
                throw new NotARow();
            }
            return new Payer(real(payer.get(0)), risky);
        });
        p.reported = real(f.get(1));
        return p;
    }

    private static Source source(Object value) {
        double[] f = reals(value, 2);
        Source s = new Source();
        s.blockedUntil = f[0];
        s.reported = f[1];
        return s;
    }

    /** A value that is not the row its section holds. */
    private static final class NotARow extends IllegalArgumentException {
        private static final long serialVersionUID = 1L;

        NotARow() {
            super("this is not a shield state file");
        }
    }

    private static List<Object> array(Object value) {
        if (!(value instanceof List<?> list)) {
            throw new NotARow();
        }
        return new ArrayList<>(list);
    }

    private static List<Object> row(Object value, int length) {
        List<Object> row = array(value);
        if (row.size() != length) {
            throw new NotARow();
        }
        return row;
    }

    private static double real(Object value) {
        if (value instanceof Long || value instanceof Double || value instanceof BigInteger) {
            return ((Number) value).doubleValue();
        }
        throw new NotARow();
    }

    private static double[] reals(Object value, int length) {
        return row(value, length).stream().mapToDouble(ShieldState::real).toArray();
    }

    private static <T> Map<String, T> table(Object value, Function<Object, T> read) {
        if (!(value instanceof Map<?, ?> map)) {
            throw new NotARow();
        }
        Map<String, T> table = new LinkedHashMap<>();
        map.forEach((name, item) -> table.put((String) name, read.apply(item)));
        return table;
    }

    // bytes.fromhex: pairs of digits, with ASCII whitespace allowed between them.
    private static byte[] fromHex(String text) {
        byte[] bytes = new byte[text.length() / 2];
        int length = 0;
        for (int i = 0; i < text.length(); ) {
            char c = text.charAt(i);
            if (c == ' ' || (c >= '\t' && c <= '\r')) {
                i++;
                continue;
            }
            int high = hexDigit(c);
            int low = i + 1 < text.length() ? hexDigit(text.charAt(i + 1)) : -1;
            if (high < 0 || low < 0) {
                throw new IllegalArgumentException("the shield's key file is not hexadecimal");
            }
            bytes[length++] = (byte) (high << 4 | low);
            i += 2;
        }
        return Arrays.copyOf(bytes, length);
    }

    private static int hexDigit(char c) {
        return c < 0x80 ? Character.digit(c, 16) : -1;
    }

    /**
     * A JSON object read member by member, so that no more than one row is held as text. It only finds where
     * each value ends; {@link Json} reads the value.
     */
    private static final class Scanner {
        private final Reader source;
        private final char[] buffer = new char[8192];
        private final StringBuilder token = new StringBuilder();
        private int at;
        private int length;

        Scanner(Reader source) {
            this.source = source;
        }

        // The next character without taking it, or -1 at the end.
        private int next() throws IOException {
            while (at == length) {
                length = source.read(buffer, 0, buffer.length);
                at = 0;
                if (length < 0) {
                    length = 0;
                    return -1;
                }
            }
            return buffer[at];
        }

        private static boolean isSpace(int c) {
            return c == ' ' || c == '\t' || c == '\n' || c == '\r';
        }

        /** The next character after any whitespace, not taken; -1 at the end. */
        int peek() throws IOException {
            while (isSpace(next())) {
                at++;
            }
            return next();
        }

        private boolean take(char c) throws IOException {
            if (peek() != c) {
                return false;
            }
            at++;
            return true;
        }

        Object value() throws IOException {
            token.setLength(0);
            int first = peek();
            int depth = 0;
            boolean quoted = false;
            boolean escaped = false;
            boolean scalar = first != '{' && first != '[' && first != '"';
            for (int c = first; c >= 0; c = next()) {
                if (scalar && (isSpace(c) || c == ',' || c == '}' || c == ']')) {
                    break;
                }
                at++;
                if (quoted) {
                    token.append((char) c);
                    if (escaped) {
                        escaped = false;
                    } else if (c == '\\') {
                        escaped = true;
                    } else if (c == '"') {
                        quoted = false;
                    }
                } else if (isSpace(c)) {
                    if (token.charAt(token.length() - 1) != ' ') {
                        token.append(' ');   // a run of any length says the same
                    }
                    continue;
                } else {
                    token.append((char) c);
                    if (c == '"') {
                        quoted = true;
                    } else if (c == '{' || c == '[') {
                        depth++;
                    } else if (c == '}' || c == ']') {
                        depth--;
                    }
                }
                if (!scalar && !quoted && depth <= 0) {
                    break;
                }
            }
            return Json.parsePython(token.toString());
        }

        /** Takes the brace that {@link #peek} saw. */
        void open() {
            at++;
        }

        /** The next key of the open object, or null at its end. Read its value before asking for the next. */
        String member(boolean first) throws IOException {
            if (take('}')) {
                return null;
            }
            if (!first && !take(',')) {
                throw new IllegalArgumentException("Expecting ',' delimiter");
            }
            if (peek() != '"') {
                throw new IllegalArgumentException("Expecting property name enclosed in double quotes");
            }
            String name = (String) value();
            if (!take(':')) {
                throw new IllegalArgumentException("Expecting ':' delimiter");
            }
            return name;
        }

        void end() throws IOException {
            if (peek() >= 0) {
                throw new IllegalArgumentException("Extra data");
            }
        }
    }
}
