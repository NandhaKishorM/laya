package com.convaiinnovations.laya.shield;

import com.convaiinnovations.laya.lang.UnicodeTables;
import java.util.regex.Pattern;

/** Python {@code re}'s and {@code str}'s reading of a text, for the patterns of {@code laya.shield}. */
final class ShieldText {

    private static final Pattern CODE = Pattern.compile(
            "\\b(?:eval|exec|shell_exec|passthru|proc_open|popen|system)\\s*\\(|\\bchild_process\\b|"
                    + "\\bUNION\\s+(?:ALL\\s+)?SELECT\\b|\\bDROP\\s+TABLE\\b|\\bWAITFOR\\s+DELAY\\b|"
                    + "\\bxp_cmdshell\\b|'\\s*OR\\s+'?1'?\\s*=\\s*'?1|"
                    + "/etc/(?:passwd|shadow)\\b|\\brm\\s+-rf\\b|"
                    + "\\b(?:curl|wget)\\s[^|\\n]{1,300}\\|\\s*(?:ba|z)?sh\\b|"
                    + "\\{\\{[^{}\\n]{0,300}(?:__class__|__mro__|__globals__|__import__)[^{}\\n]{0,300}\\}\\}",
            Pattern.CASE_INSENSITIVE);
    private static final Pattern TRAVERSAL = Pattern.compile(
            "(?:\\.\\.[/\\\\]|%2e%2e(?:%2f|%5c|/)|%252e){1}", Pattern.CASE_INSENSITIVE);
    private static final Pattern SQL = Pattern.compile(
            "'\\s*(?:or|and)\\s+[\\w'\"]+\\s*(?:=|like)\\s*[\\w'\"]+|;\\s*(?:drop|insert|update|delete)\\s|"
                    + "/\\*!?\\d*\\s*union",
            Pattern.CASE_INSENSITIVE);

    private ShieldText() {
    }

    static boolean looksForHoles(String text) {
        String folded = fold(text);
        return CODE.matcher(folded).find() || TRAVERSAL.matcher(folded).find() || SQL.matcher(folded).find();
    }

    // Python's \w, \d, \s, \b, case folding and repeat counts work on code points and differ from Java's
    // (which also differ between JDKs). No pattern names a character outside ASCII, so each such code point
    // is replaced by an ASCII one of its class that no pattern names, and Java then matches what Python does.
    private static String fold(String text) {
        StringBuilder folded = new StringBuilder(text.length());
        for (int i = 0; i < text.length(); ) {
            int cp = text.codePointAt(i);
            i += Character.charCount(cp);
            folded.append(foldCodePoint(cp));
        }
        return folded.toString();
    }

    private static char foldCodePoint(int cp) {
        if (cp >= 0x1C && cp <= 0x1F) {
            return ' ';
        }
        if (cp < 0x80) {
            return (char) cp;
        }
        // The only code points outside ASCII that IGNORECASE matches to an ASCII letter.
        if (cp == 0x130 || cp == 0x131) {
            return 'i';
        }
        if (cp == 0x17F) {
            return 's';
        }
        if (cp == 0x212A) {
            return 'k';
        }
        if (UnicodeTables.isSpace(cp)) {
            return ' ';
        }
        if (UnicodeTables.isDigit(cp)) {
            return '9';
        }
        return UnicodeTables.isWordChar(cp) ? 'j' : '~';
    }

    /** The longest run of {@code \d} in {@code resource}, the first of equals, or {@code ""}. */
    static String record(String resource) {
        int bestStart = 0;
        int bestEnd = 0;
        int best = 0;
        int start = 0;
        int count = 0;
        for (int i = 0; i < resource.length(); ) {
            int cp = resource.codePointAt(i);
            int width = Character.charCount(cp);
            if (UnicodeTables.isDigit(cp)) {
                if (count++ == 0) {
                    start = i;
                }
                if (count > best) {
                    best = count;
                    bestStart = start;
                    bestEnd = i + width;
                }
            } else {
                count = 0;
            }
            i += width;
        }
        return resource.substring(bestStart, bestEnd);
    }

    /** {@code re.sub(r"[\s-]", "", value).lower()}. */
    static String payee(String value) {
        StringBuilder kept = new StringBuilder(value.length());
        value.codePoints()
                .filter(cp -> cp != '-' && !UnicodeTables.isSpace(cp))
                .forEach(kept::appendCodePoint);
        return UnicodeTables.pythonLower(kept.toString());
    }
}
