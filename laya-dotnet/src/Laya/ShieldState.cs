using System.Collections.Generic;
using System.Numerics;
using System.Text;
using System.Text.Json;

namespace Laya;

// Keeping it: Python's state file, byte for byte, and its key file beside it.
public sealed partial class Shield
{
    /// <summary>
    /// Accounts, devices and payees as fingerprints, with amounts and times. The key is kept in a file of its
    /// own, <c>path + ".key"</c>. Does nothing without a path.
    /// </summary>
    /// <param name="path">The state file; the constructor's <c>statePath</c> when left out.</param>
    public void Save(string? path = null)
    {
        if (string.IsNullOrEmpty(path)) path = _path;
        if (string.IsNullOrEmpty(path)) return;
        lock (_saving)
        {
            Replace(path + ".key", writer => writer.Write(Convert.ToHexStringLower(_key)));
            Replace(path, writer =>
            {
                // Written as it goes: the whole file as one string has a size limit a full memory passes.
                writer.Write("{\"v\":1,\"accounts\":");
                Rows(writer, _accounts, WriteAccount);
                writer.Write(",\"payees\":");
                Rows(writer, _payees, WritePayee);
                writer.Write(",\"sources\":");
                Rows(writer, _sources, WriteSource);
                string usual;
                lock (_lock)
                {
                    var value = _usualIsWhole ? ((long)_usual).ToString(System.Globalization.CultureInfo.InvariantCulture) : PythonJson.Repr(_usual);
                    usual = $"[{value}, {PythonJson.Repr(_usualAt)}]";
                }
                writer.Write($",\"usual\":{usual}}}");
            });
        }
    }

    private static void Replace(string name, Action<TextWriter> write)
    {
        var options = new FileStreamOptions { Mode = FileMode.Create, Access = FileAccess.Write };
        if (!OperatingSystem.IsWindows()) options.UnixCreateMode = UnixFileMode.UserRead | UnixFileMode.UserWrite;
        var part = name + ".part";
        using (var writer = new StreamWriter(new FileStream(part, options), Encoding.ASCII))
            write(writer);
        File.Move(part, name, overwrite: true);
    }

    // In small steps, so that a check never waits for the whole file: a chunk is formatted under the lock and
    // written outside it. Each entry is whole in itself. The row writer returns false for an entry that holds
    // nothing worth keeping.
    private void Rows<T>(TextWriter writer, ShieldBox<T> box, Func<StringBuilder, T, bool> write)
    {
        List<string> names;
        lock (_lock) names = [.. box.Keys];
        var sb = new StringBuilder();
        var any = false;
        writer.Write('{');
        foreach (var chunk in names.Chunk(200))
        {
            sb.Clear();
            lock (_lock)
            {
                foreach (var name in chunk)
                {
                    if (!box.TryGet(name, out var entry)) continue;
                    var before = sb.Length;
                    if (any) sb.Append(',');
                    Quote(sb, name);
                    sb.Append(':');
                    if (write(sb, entry)) any = true;
                    else sb.Length = before;
                }
            }
            writer.Write(sb);
        }
        writer.Write('}');
    }

    private static void Quote(StringBuilder sb, string s)
    {
        // Every id the shield makes needs no escaping.
        if (s.AsSpan().IndexOfAnyExceptInRange(' ', '~') < 0 && !s.Contains('"') && !s.Contains('\\')) sb.Append('"').Append(s).Append('"');
        else sb.Append(PythonJson.Dumps(s, escapeNonAscii: true));
    }

    private static void Number(StringBuilder sb, double value) => sb.Append(PythonJson.Repr(value));

    private static void Items<T>(StringBuilder sb, IEnumerable<T> items, Action<StringBuilder, T> write)
    {
        sb.Append('[');
        var first = true;
        foreach (var item in items)
        {
            if (!first) sb.Append(',');
            first = false;
            write(sb, item);
        }
        sb.Append(']');
    }

    private static void Map<T>(StringBuilder sb, OrderedDictionary<string, T> map, Action<StringBuilder, T> write)
    {
        sb.Append('{');
        var first = true;
        foreach (var (key, value) in map)
        {
            if (!first) sb.Append(',');
            first = false;
            Quote(sb, key);
            sb.Append(':');
            write(sb, value);
        }
        sb.Append('}');
    }

    private static bool WriteAccount(StringBuilder sb, ShieldAccount a)
    {
        if (!Truthy(a.Since)) return false;
        sb.Append('[');
        Number(sb, a.Since);
        sb.Append(',');
        Map(sb, a.Devices, (b, v) => Items(b, v, Number));
        sb.Append(',');
        Map(sb, a.Payees, (b, v) => Items(b, v, Number));
        sb.Append(',');
        Items(sb, a.Amounts, (b, v) => Items(b, [v.Time, v.Amount], Number));
        sb.Append(',');
        Items(sb, a.Fresh, (b, v) =>
        {
            b.Append('[');
            Number(b, v.Time);
            b.Append(',');
            Number(b, v.Amount);
            b.Append(',');
            Quote(b, v.Payee);
            b.Append(']');
        });
        sb.Append(',');
        Items(sb, a.Fails, Number);
        sb.Append(',');
        Map(sb, a.Marks, Number);
        sb.Append(',');
        Number(sb, a.Busiest);
        sb.Append(',');
        Map(sb, a.Records, Number);
        sb.Append(']');
        return true;
    }

    private static bool WritePayee(StringBuilder sb, ShieldPayee p)
    {
        sb.Append('[');
        Map(sb, p.Payers, (b, v) =>
        {
            b.Append('[');
            Number(b, v.Time);
            b.Append(v.Risky ? ",true]" : ",false]");
        });
        sb.Append(',');
        Number(sb, p.Reported);
        sb.Append(']');
        return true;
    }

    private static bool WriteSource(StringBuilder sb, ShieldSource s)
    {
        if (!Truthy(s.BlockedUntil) && !Truthy(s.Reported)) return false;
        Items(sb, [s.BlockedUntil, s.Reported], Number);
        return true;
    }

    // One row at a time: the whole file as one string has a size limit that a saved state can pass. What
    // json.load would have made of it is kept: a repeated key has its first place and its last value, only the
    // value that remains has to be a row, and the limits are applied to what is left.
    private void Load(string path)
    {
        _key = FromHex(PythonStr.Strip(PythonJsonReader.ReadAllText(path + ".key")));
        using var file = new StreamReader(path, StrictUtf8, detectEncodingFromByteOrderMarks: false);
        var reader = new ShieldStateReader(file);
        bool? accounts = null, payees = null, sources = null;   // null: absent; false: not rows
        object? usualValue = null;
        var hasUsual = false;
        try
        {
            if (reader.Peek() != '{')
            {
                reader.Value();
                reader.End();
                throw NotAState();
            }
            foreach (var section in reader.Members())
            {
                switch (section)
                {
                    case "accounts": accounts = Section(reader, _accounts, ReadAccount); break;
                    case "payees": payees = Section(reader, _payees, ReadPayee); break;
                    case "sources": sources = Section(reader, _sources, ReadSource); break;
                    case "usual": (usualValue, hasUsual) = (reader.Value(), true); break;
                    default: reader.Value(); break;
                }
            }
            reader.End();
        }
        catch (DecoderFallbackException e)
        {
            throw new JsonException($"{path} is not valid UTF-8: {e.Message}", e);
        }
        foreach (var (name, rows) in new[] { ("accounts", accounts), ("payees", payees), ("sources", sources) })
        {
            if (rows is null) throw new KeyNotFoundException($"'{name}'");
            if (rows == false) throw NotAState();
        }
        if (!hasUsual) throw new KeyNotFoundException("'usual'");
        var usual = Row(usualValue, 2);
        (_usual, _usualIsWhole, _usualAt) = (Value(usual[0]), usual[0] is long or BigInteger, Value(usual[1]));
        _accounts.Trim();
        _payees.Trim();
        _sources.Trim();
    }

    private static bool Section<T>(ShieldStateReader reader, ShieldBox<T> box, Func<object?, T> read) where T : new()
    {
        box.Clear();
        if (reader.Peek() != '{')
        {
            reader.Value();
            return false;
        }
        var bad = new HashSet<string>(StringComparer.Ordinal);
        foreach (var name in reader.Members())
        {
            var row = reader.Value();
            try
            {
                box.Put(name, read(row));
                bad.Remove(name);
            }
            catch (JsonException)
            {
                bad.Add(name);          // an error only if no later value replaces it
                box.Put(name, new T());
            }
        }
        return bad.Count == 0;
    }

    private static ShieldAccount ReadAccount(object? row)
    {
        var f = Row(row, 9);
        var a = new ShieldAccount
        {
            Since = Value(f[0]),
            Devices = Table(f[1], v => Row(v, 3).Select(Value).ToArray()),
            Payees = Table(f[2], v => Row(v, 4).Select(Value).ToArray()),
            Marks = Table(f[6], Value),
            Busiest = Value(f[7]),
            Records = Table(f[8], Value),
        };
        a.Amounts.AddRange(List(f[3]).Select(v => Row(v, 2)).Select(v => (Value(v[0]), Value(v[1]))));
        a.Fresh.AddRange(List(f[4]).Select(v => Row(v, 3)).Select(v => (Value(v[0]), Value(v[1]), Str(v[2]))));
        a.Fails.AddRange(List(f[5]).Select(Value));
        return a;
    }

    private static ShieldPayee ReadPayee(object? row)
    {
        var f = Row(row, 2);
        return new ShieldPayee
        {
            Payers = Table(f[0], v =>
            {
                var payer = Row(v, 2);
                return (Value(payer[0]), payer[1] is true);
            }),
            Reported = Value(f[1]),
        };
    }

    private static ShieldSource ReadSource(object? row)
    {
        var f = Row(row, 2);
        return new ShieldSource { BlockedUntil = Value(f[0]), Reported = Value(f[1]) };
    }

    // bytes.fromhex: pairs of digits, with ASCII whitespace allowed between them.
    private static byte[] FromHex(string text)
    {
        var bytes = new List<byte>(text.Length / 2);
        for (var i = 0; i < text.Length;)
        {
            if (text[i] is ' ' or '\t' or '\n' or '\v' or '\f' or '\r')
            {
                i++;
                continue;
            }
            if (i + 1 >= text.Length || !char.IsAsciiHexDigit(text[i]) || !char.IsAsciiHexDigit(text[i + 1]))
                throw new FormatException("the shield's key file is not hexadecimal");
            bytes.Add(Convert.FromHexString(text.AsSpan(i, 2))[0]);
            i += 2;
        }
        return [.. bytes];
    }

    private static JsonException NotAState() => new("this is not a shield state file");

    private static IReadOnlyDictionary<string, object?> Object(object? value) =>
        value as IReadOnlyDictionary<string, object?> ?? throw NotAState();

    private static List<object?> List(object? value) => value as List<object?> ?? throw NotAState();

    private static List<object?> Row(object? value, int length) =>
        value is List<object?> row && row.Count == length ? row : throw NotAState();

    private static double Value(object? value) =>
        value is long or double or BigInteger && PythonFloat.TryConvert(value, out var d) ? d : throw NotAState();

    private static string Str(object? value) => value as string ?? throw NotAState();

    private static OrderedDictionary<string, T> Table<T>(object? value, Func<object?, T> read)
    {
        var table = new OrderedDictionary<string, T>(StringComparer.Ordinal);
        foreach (var (key, item) in Object(value)) table.Add(key, read(item));
        return table;
    }
}
