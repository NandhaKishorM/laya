using System.Collections.Generic;
using System.Text;
using System.Text.Json;

namespace Laya;

/// <summary>
/// A JSON object read member by member, so that no more than one row of a state file is held as text. It only
/// finds where each value ends; <see cref="PythonJsonReader"/> reads the value.
/// </summary>
internal sealed class ShieldStateReader(TextReader source)
{
    private readonly char[] _buffer = new char[4096];
    private readonly StringBuilder _token = new();
    private int _at;
    private int _length;

    // The next character without taking it, or -1 at the end.
    private int Next()
    {
        if (_at == _length)
        {
            (_at, _length) = (0, source.Read(_buffer, 0, _buffer.Length));
            if (_length == 0) return -1;
        }
        return _buffer[_at];
    }

    private static bool IsSpace(int c) => c is ' ' or '\t' or '\n' or '\r';

    /// <summary>The next character after any whitespace, not taken; -1 at the end.</summary>
    internal int Peek()
    {
        while (IsSpace(Next())) _at++;
        return Next();
    }

    private bool Take(char c)
    {
        if (Peek() != c) return false;
        _at++;
        return true;
    }

    /// <summary>The next value, as Python would hold it.</summary>
    internal object? Value()
    {
        _token.Clear();
        var first = Peek();
        var depth = 0;
        var quoted = false;
        var escaped = false;
        var scalar = first is not ('{' or '[' or '"');
        for (var c = first; c >= 0; c = Next())
        {
            if (scalar && (IsSpace(c) || c is ',' or '}' or ']')) break;
            _at++;
            if (quoted)
            {
                _token.Append((char)c);
                if (escaped) escaped = false;
                else if (c == '\\') escaped = true;
                else if (c == '"') quoted = false;
            }
            else if (IsSpace(c))
            {
                if (_token[^1] != ' ') _token.Append(' ');   // a run of any length says the same
                continue;
            }
            else
            {
                _token.Append((char)c);
                if (c == '"') quoted = true;
                else if (c is '{' or '[') depth++;
                else if (c is '}' or ']') depth--;
            }
            if (!scalar && !quoted && depth <= 0) break;
        }
        return PythonJsonReader.Parse(_token.ToString());
    }

    /// <summary>The keys of the object that starts here. Read each one's value before asking for the next.</summary>
    internal IEnumerable<string> Members()
    {
        if (!Take('{')) throw new JsonException("Expecting value");
        if (Take('}')) yield break;
        do
        {
            if (Peek() != '"') throw new JsonException("Expecting property name enclosed in double quotes");
            var key = (string)Value()!;
            if (!Take(':')) throw new JsonException("Expecting ':' delimiter");
            yield return key;
        }
        while (Take(','));
        if (!Take('}')) throw new JsonException("Expecting ',' delimiter");
    }

    internal void End()
    {
        if (Peek() >= 0) throw new JsonException("Extra data");
    }
}
