using System.Globalization;
using System.Text;
using System.Text.RegularExpressions;

namespace Laya;

/// <summary>Python <c>re</c>'s reading of a text for the patterns of <c>laya.shield</c>.</summary>
internal static partial class ShieldText
{
    [GeneratedRegex(
        @"\b(?:eval|exec|shell_exec|passthru|proc_open|popen|system)\s*\(|\bchild_process\b|"
        + @"\bUNION\s+(?:ALL\s+)?SELECT\b|\bDROP\s+TABLE\b|\bWAITFOR\s+DELAY\b|\bxp_cmdshell\b|'\s*OR\s+'?1'?\s*=\s*'?1|"
        + @"/etc/(?:passwd|shadow)\b|\brm\s+-rf\b|\b(?:curl|wget)\s[^|\n]{1,300}\|\s*(?:ba|z)?sh\b|"
        + @"\{\{[^{}\n]{0,300}(?:__class__|__mro__|__globals__|__import__)[^{}\n]{0,300}\}\}",
        RegexOptions.IgnoreCase | RegexOptions.CultureInvariant)]
    private static partial Regex Code();

    [GeneratedRegex(@"(?:\.\.[/\\]|%2e%2e(?:%2f|%5c|/)|%252e){1}", RegexOptions.IgnoreCase | RegexOptions.CultureInvariant)]
    private static partial Regex Traversal();

    [GeneratedRegex(
        "'\\s*(?:or|and)\\s+[\\w'\"]+\\s*(?:=|like)\\s*[\\w'\"]+|;\\s*(?:drop|insert|update|delete)\\s|/\\*!?\\d*\\s*union",
        RegexOptions.IgnoreCase | RegexOptions.CultureInvariant)]
    private static partial Regex Sql();

    internal static bool LooksForHoles(string text)
    {
        var folded = Fold(text);
        return Code().IsMatch(folded) || Traversal().IsMatch(folded) || Sql().IsMatch(folded);
    }

    // Python's \w, \d, \s, case folding and repeat counts work on code points and differ from .NET's. Outside
    // ASCII no pattern names a character, so each code point is replaced by one of its class and .NET then
    // matches what Python matches.
    private static string Fold(string text)
    {
        var i = 0;
        while (i < text.Length && text[i] < 128 && text[i] is < '\u001C' or > '\u001F') i++;
        if (i == text.Length) return text;

        var folded = new StringBuilder(text.Length);
        folded.Append(text, 0, i);
        for (; i < text.Length; i++)
        {
            int cp = text[i];
            if (char.IsHighSurrogate(text[i]) && i + 1 < text.Length && char.IsLowSurrogate(text[i + 1]))
                cp = char.ConvertToUtf32(text[i], text[++i]);
            folded.Append(cp switch
            {
                >= 0x1C and <= 0x1F => ' ',
                < 128 => (char)cp,
                0x130 or 0x131 => 'i',   // the only characters outside ASCII that IGNORECASE matches to an ASCII letter
                0x17F => 's',
                0x212A => 'k',
                _ => Class(cp),
            });
        }
        return folded.ToString();
    }

    private static char Class(int cp)
    {
        if (PythonStr.IsSpace(cp)) return ' ';
        if (cp is >= 0xD800 and <= 0xDFFF) return '\u00A7';
        return CharUnicodeInfo.GetUnicodeCategory(cp) switch
        {
            UnicodeCategory.DecimalDigitNumber => '9',   // a digit no pattern names
            UnicodeCategory.UppercaseLetter or UnicodeCategory.LowercaseLetter or UnicodeCategory.TitlecaseLetter
                or UnicodeCategory.ModifierLetter or UnicodeCategory.OtherLetter or UnicodeCategory.LetterNumber
                or UnicodeCategory.OtherNumber => '\u00E9',   // a word character
            _ => '\u00A7',   // neither a word character, a digit nor a space
        };
    }

    /// <summary>The longest run of <c>\d</c> in <paramref name="resource"/>, the first of equals, or <c>""</c>.</summary>
    internal static string Record(string resource)
    {
        int bestStart = 0, bestEnd = 0, bestCount = 0, start = 0, count = 0;
        for (var i = 0; i < resource.Length;)
        {
            var width = char.IsHighSurrogate(resource[i]) && i + 1 < resource.Length && char.IsLowSurrogate(resource[i + 1]) ? 2 : 1;
            var cp = width == 2 ? char.ConvertToUtf32(resource[i], resource[i + 1]) : resource[i];
            if (cp is not (>= 0xD800 and <= 0xDFFF) && CharUnicodeInfo.GetUnicodeCategory(cp) == UnicodeCategory.DecimalDigitNumber)
            {
                if (count++ == 0) start = i;
                if (count > bestCount) (bestStart, bestEnd, bestCount) = (start, i + width, count);
            }
            else count = 0;
            i += width;
        }
        return resource[bestStart..bestEnd];
    }

    /// <summary><c>re.sub(r"[\s-]", "", value).lower()</c>.</summary>
    internal static string Payee(string value)
    {
        var kept = new StringBuilder(value.Length);
        foreach (var c in value)
            if (c != '-' && !PythonStr.IsSpace(c)) kept.Append(c);
        return PythonStr.Lower(kept.ToString());
    }
}
