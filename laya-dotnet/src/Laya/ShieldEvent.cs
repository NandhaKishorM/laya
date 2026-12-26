using System.Collections.Generic;
using System.Numerics;
using System.Text;
using System.Text.Json;

namespace Laya;

/// <summary>
/// One thing a caller wants to do (Python <c>laya.shield.Event</c>). Leave out what you do not know.
/// A <see langword="null"/> text is read as <c>""</c>.
/// </summary>
public sealed record ShieldEvent
{
    private readonly string _action = "other";
    private readonly string _account = "";
    private readonly string _role = "customer";
    private readonly string _session = "";
    private readonly string _ip = "";
    private readonly string _device = "";
    private readonly string _resource = "";
    private readonly string _owner = "";
    private readonly string _to = "";
    private readonly string _text = "";

    /// <summary>An event of the action <c>other</c>.</summary>
    public ShieldEvent() { }

    /// <summary>An event of one of <see cref="Shield.Actions"/>.</summary>
    public ShieldEvent(string action) => Action = action;

    /// <summary>One of <see cref="Shield.Actions"/>.</summary>
    public string Action { get => _action; init => _action = value ?? ""; }

    /// <summary>The login that acts.</summary>
    public string Account { get => _account; init => _account = value ?? ""; }

    /// <summary><c>customer</c>, <c>business</c> or <c>staff</c>.</summary>
    public string Role { get => _role; init => _role = value ?? ""; }

    /// <summary>Your own session id, set after login.</summary>
    public string Session { get => _session; init => _session = value ?? ""; }

    /// <summary>The caller's address.</summary>
    public string Ip { get => _ip; init => _ip = value ?? ""; }

    /// <summary>A long-lived cookie or app id that you set yourself.</summary>
    public string Device { get => _device; init => _device = value ?? ""; }

    /// <summary>Login: was the password right? Read: was the record found and allowed?</summary>
    public bool? Ok { get; init; }

    /// <summary>What is opened: an account number, a statement id, a path.</summary>
    public string Resource { get => _resource; init => _resource = value ?? ""; }

    /// <summary>Whose record that is, if you know.</summary>
    public string Owner { get => _owner; init => _owner = value ?? ""; }

    /// <summary>Of a payment, or the new limit.</summary>
    public double Amount { get; init; }

    /// <summary>Account that is paid or added.</summary>
    public string To { get => _to; init => _to = value ?? ""; }

    /// <summary>The balance before the payment.</summary>
    public double? Balance { get; init; }

    /// <summary>Path, query and body as they arrived.</summary>
    public string Text { get => _text; init => _text = value ?? ""; }

    private static readonly string[] Fields =
        ["action", "account", "role", "session", "ip", "device", "ok", "resource", "owner", "amount", "to", "balance", "text"];

    // Longest text per field, in code points, in the order Python checks them.
    private static readonly (string Name, int Most)[] TextLimits =
        [("account", 256), ("session", 256), ("ip", 64), ("device", 256), ("resource", 2048), ("owner", 256), ("to", 256), ("text", 20_000)];

    /// <summary>
    /// An event from a decoded JSON object (Python <c>event_from_json</c>): a dictionary with string keys, or a
    /// <see cref="JsonElement"/>. A field it does not know is refused, because a misspelt <c>payee</c> would
    /// otherwise be a payment to nobody.
    /// </summary>
    /// <exception cref="ArgumentException">With Python's sentence.</exception>
    public static ShieldEvent FromJson(object? data)
    {
        if (data is JsonElement element) data = PythonJsonReader.Parse(element.GetRawText());
        if (data is not IReadOnlyDictionary<string, object?> map) throw new ArgumentException("an event must be a JSON object");

        string? unknown = null;
        foreach (var key in map.Keys)
            if (!Fields.Contains(key) && (unknown is null || CompareByCodePoint(key, unknown) < 0)) unknown = key;
        if (unknown is not null)
            throw new ArgumentException($"unknown field {PythonStr.Repr(FirstCodePoints(unknown, 40))}; use {string.Join(", ", Fields)}");

        if (!map.TryGetValue("action", out var action) || action is not string name || !Shield.Actions.Contains(name))
            throw new ArgumentException($"action must be one of {string.Join(", ", Shield.Actions)}");
        var role = map.TryGetValue("role", out var r) ? r : "customer";
        if (role is not ("customer" or "business" or "staff")) throw new ArgumentException("role must be customer, business or staff");

        var texts = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach (var (field, most) in TextLimits)
        {
            var value = map.TryGetValue(field, out var v) ? v : "";
            if (value is not string s || CodePoints(s) > most) throw new ArgumentException($"{field} must be a text of at most {most} characters");
            texts[field] = s;
        }

        map.TryGetValue("ok", out var ok);
        if (ok is not (null or bool)) throw new ArgumentException("ok must be true, false or left out");

        double amount = 0;
        double? balance = null;
        foreach (var field in (ReadOnlySpan<string>)["amount", "balance"])
        {
            var given = map.TryGetValue(field, out var value);
            if (value is null && (field == "balance" || !given)) continue;
            var number = value is long or int or double or float or decimal or BigInteger && PythonFloat.TryConvert(value, out var d) ? d : double.NaN;
            if (!double.IsFinite(number) || (field == "amount" && number < 0))
                throw new ArgumentException($"{field} must be a number" + (field == "amount" ? ", 0 or more" : ""));
            if (field == "amount") amount = number;
            else balance = number;
        }

        return new ShieldEvent(name)
        {
            Account = texts["account"],
            Role = (string)role!,
            Session = texts["session"],
            Ip = texts["ip"],
            Device = texts["device"],
            Ok = (bool?)ok,
            Resource = texts["resource"],
            Owner = texts["owner"],
            Amount = amount,
            To = texts["to"],
            Balance = balance,
            Text = texts["text"],
        };
    }

    internal static int CodePoints(string s)
    {
        var count = s.Length;
        for (var i = 1; i < s.Length; i++)
            if (char.IsLowSurrogate(s[i]) && char.IsHighSurrogate(s[i - 1])) count--;
        return count;
    }

    private static string FirstCodePoints(string s, int most)
    {
        var i = 0;
        for (var n = 0; n < most && i < s.Length; n++)
            i += char.IsHighSurrogate(s[i]) && i + 1 < s.Length && char.IsLowSurrogate(s[i + 1]) ? 2 : 1;
        return s[..i];
    }

    // Python orders strings by code point; ordinal order is by UTF-16 unit.
    private static int CompareByCodePoint(string a, string b)
    {
        var i = 0;
        while (i < a.Length && i < b.Length && a[i] == b[i]) i++;
        if (i == a.Length || i == b.Length) return a.Length - b.Length;
        static int Rank(char c) => char.IsSurrogate(c) ? c + 0x10000 : c;
        return Rank(a[i]) - Rank(b[i]);
    }
}

/// <summary>What the shield says about one event (Python <c>laya.shield.Answer</c>).</summary>
/// <param name="CheckId">Hand it to <see cref="Shield.Confirm"/> or <see cref="Shield.Report(string, string, double?)"/>.</param>
/// <param name="Verdict"><c>allow_now</c>, <c>require_approval</c> or <c>block</c>.</param>
/// <param name="Allow">Whether the verdict is <c>allow_now</c>.</param>
/// <param name="Reasons">Why, in Python's order. Do not show them to the caller.</param>
/// <param name="Score">The points.</param>
/// <param name="UseOldContact">The phone number or email is new: ask on the one from before, or call.</param>
public sealed record ShieldAnswer(string CheckId, string Verdict, bool Allow, IReadOnlyList<string> Reasons, double Score, bool UseOldContact = false);
