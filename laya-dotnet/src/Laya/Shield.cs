using System.Collections.Generic;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;

namespace Laya;

/// <summary>
/// A firewall against attacks by AI agents on your own site and API, ported from Python <c>laya.shield.Shield</c>.
/// It remembers what every account, device, address and payee did before and answers <c>allow_now</c>,
/// <c>require_approval</c> or <c>block</c>. Fixed rules and memory: no model and no checkpoint. Safe to share
/// between threads.
/// </summary>
/// <remarks>
/// <para><c>traps</c> are decoys that no customer ever opens: whoever touches one is stopped. <c>statePath</c> is
/// the file that <see cref="Save"/> writes and that is read again at the start; Python reads and writes the same
/// files. <c>askNewDevice: false</c> stops the second step at a first login from an unknown device; changes and
/// payments from there are still looked at.</para>
/// <para>Keep one instance per process and send an account always to the same one.</para>
/// </remarks>
public sealed partial class Shield
{
    /// <summary>The actions an event can have (Python <c>ACTIONS</c>).</summary>
    public static IReadOnlyList<string> Actions { get; } = Array.AsReadOnly(
        new[] { "login", "read", "payment", "add_payee", "change_contact", "change_password", "change_limit", "other" });

    private const double Minute = 60, Hour = 3600, Day = 86400;
    private const double Ask = 3, Hold = 7;          // points for a second step, and for not even that
    private const double Remember = 3 * Day;         // how long a changed phone number, password or limit matters
    private const double OldContact = 30 * Day;      // how long a code must not go to a changed phone number alone

    private static readonly string[] Changes = ["payment", "add_payee", "change_contact", "change_password", "change_limit"];

    // Signs that it may not be the customer who is acting. Amounts alone say nothing about that.
    private static readonly HashSet<string> Who = new(
        [
            "new_device", "session_used_from_another_device", "session_in_two_places", "source_was_reported",
            "right_after_many_wrong_passwords", "account_was_reported", "contact_changed_lately",
            "password_changed_lately", "faster_than_a_person", "many_strange_logins_right_now",
        ],
        StringComparer.Ordinal);

    // Python refuses a lone surrogate (UnicodeEncodeError) instead of replacing it.
    private static readonly UTF8Encoding StrictUtf8 = new(encoderShouldEmitUTF8Identifier: false, throwOnInvalidBytes: true);

    private sealed record Checked(ShieldEvent Event, double Time, bool Risky, string Verdict);

    private readonly bool _askNewDevice;
    private readonly HashSet<string> _traps;
    private readonly ShieldBox<ShieldAccount> _accounts;
    private readonly ShieldBox<ShieldSource> _sources;
    private readonly ShieldBox<ShieldSession> _sessions;
    private readonly ShieldBox<ShieldPayee> _payees;
    private readonly ShieldBox<(string Account, double Time)> _owners;   // record -> account that opened it first
    private readonly ShieldBox<Checked> _checks = new(50_000);
    private readonly Queue<double> _strange = new();                    // wrong passwords from unknown devices
    private readonly Lock _lock = new();
    private readonly Lock _saving = new();
    private readonly string? _path;
    private byte[] _key = RandomNumberGenerator.GetBytes(32);
    private double _usual;                                              // how many of those a quiet ten minutes has
    private bool _usualIsWhole;                                         // Python holds an int then, and saves it as one
    private double _usualAt;

    /// <summary>A shield, with what <paramref name="statePath"/> holds if that file exists.</summary>
    public Shield(IEnumerable<string>? traps = null, string? statePath = null, int maxAccounts = 200_000, bool askNewDevice = true)
    {
        _askNewDevice = askNewDevice;
        _traps = new HashSet<string>((traps ?? []).Where(t => !string.IsNullOrEmpty(t)), StringComparer.Ordinal);
        _accounts = new(maxAccounts);
        _sources = new(maxAccounts);
        _sessions = new(maxAccounts);
        _payees = new(maxAccounts);
        _owners = new((int)Math.Min(int.MaxValue, 2L * maxAccounts));
        _path = statePath;
        if (!string.IsNullOrEmpty(statePath) && (File.Exists(statePath) || Directory.Exists(statePath))) Load(statePath);
    }

    // For tests that replay Python's recorded runs.
    internal int AccountCount { get { lock (_lock) return _accounts.Count; } }
    internal byte[] Key { get => _key; set => _key = value; }
    internal void ForgetChecks() { lock (_lock) _checks.Clear(); }

    /// <summary>Names, numbers and addresses are only kept as keyed fingerprints.</summary>
    internal string Id(string kind, string value)
    {
        var normalised = kind == "payee" ? ShieldText.Payee(value) : value;
        if (normalised.Length == 0) return "";
        var mac = HMACSHA256.HashData(_key, StrictUtf8.GetBytes($"{kind}:{normalised}"));
        return Convert.ToHexStringLower(mac, 0, 12);
    }

    private static double Now() => (DateTime.UtcNow - DateTime.UnixEpoch).TotalSeconds;

    // Python's max and min of two keep the first unless the second is strictly beyond it, NaN included.
    private static double PyMax(double a, double b) => b > a ? b : a;
    private static double PyMin(double a, double b) => b < a ? b : a;
    private static bool Truthy(double value) => value != 0;

    private static void Add<T>(List<T> items, T item, int most)
    {
        items.Add(item);
        if (items.Count > most) items.RemoveAt(0);
    }

    private static int Recent(IEnumerable<double> times, double now, double window) => times.Count(t => now - t <= window);

    /// <summary>The neighbourhood of an address.</summary>
    private static string Net(string ip)
    {
        var colon = ip.Contains(':');
        var separator = colon ? ':' : '.';
        return string.Join(separator, ip.Split(separator).Take(colon ? 3 : 2));
    }

    private static string CheckIdOf() => "chk_" + Convert.ToHexStringLower(RandomNumberGenerator.GetBytes(12));

    // ------------------------------------------------------------------ the check

    /// <summary>Ask before you carry a step out. Send only what your own server knows, never what the caller claims.</summary>
    /// <param name="event">What the caller wants to do.</param>
    /// <param name="now">Seconds since 1970; the clock when left out.</param>
    /// <exception cref="ArgumentException">The action is not one of <see cref="Actions"/>, or a name holds a lone surrogate.</exception>
    public ShieldAnswer Check(ShieldEvent @event, double? now = null)
    {
        ArgumentNullException.ThrowIfNull(@event);
        if (!Actions.Contains(@event.Action)) throw new ArgumentException($"action must be one of {string.Join(", ", Actions)}");
        var at = now ?? Now();
        lock (_lock)
        {
            var (verdict, reasons, score) = Judge(@event, at);
            var checkId = CheckIdOf();
            _checks.Set(checkId, new Checked(@event, at, reasons.Any(Who.Contains), verdict));
            var changed = @event.Account.Length > 0 && _accounts.TryGet(Id("account", @event.Account), out var acc)
                && at - acc.Marks.GetValueOrDefault("contact", -1e18) <= OldContact;
            return new ShieldAnswer(
                checkId,
                verdict,
                verdict == "allow_now",
                reasons,
                Math.Round(score, 2),
                verdict == "require_approval" && changed);
        }
    }

    private readonly record struct Verdict(string Name, IReadOnlyList<string> Reasons, double Score);

    private static Verdict Allow(double score = 0) => new("allow_now", [], score);
    private static Verdict Approve(double score, params string[] reasons) => new("require_approval", reasons, score);
    private static Verdict Block(double score, params string[] reasons) => new("block", reasons, score);

    private static string[] Sorted(IEnumerable<string> reasons) => reasons.Distinct().Order(StringComparer.Ordinal).ToArray();

    private Verdict Judge(ShieldEvent e, double now)
    {
        var ip = e.Ip.Length > 0 ? _sources.Of(Id("ip", e.Ip), () => new ShieldSource()) : null;
        var dev = e.Device.Length > 0 ? _sources.Of(Id("device", e.Device), () => new ShieldSource()) : null;
        var acc = e.Account.Length > 0 ? _accounts.Of(Id("account", e.Account), () => new ShieldAccount()) : null;
        var ses = e.Session.Length > 0 ? _sessions.Of(Id("session", e.Session), () => new ShieldSession()) : null;
        var known = KnownDevice(acc, e.Device, now);

        // What is plainly wrong, whoever does it.
        if (Trapped(e))
        {
            foreach (var s in new[] { ip, dev })
                if (s is not null) s.BlockedUntil = PyMax(s.BlockedUntil, now + Day);
            if (ses is not null) ses.Blocked = true;
            return Block(10, "touched_a_trap");
        }
        if (e.Text.Length > 0 && ShieldText.LooksForHoles(e.Text))
        {
            foreach (var s in new[] { ip, dev })
            {
                if (s is null) continue;
                Add(s.Probes, now, 20);
                if (Recent(s.Probes, now, Hour) >= 3) s.BlockedUntil = PyMax(s.BlockedUntil, now + Hour);
            }
            return Block(10, "looks_for_holes");
        }
        if (ses is { Blocked: true }) return Block(10, "session_was_stopped");
        // A shared address must not lock out the customers whose devices are known.
        if ((dev is not null && dev.BlockedUntil > now) || (ip is not null && ip.BlockedUntil > now && !known))
            return Block(10, "source_was_stopped");

        if (e.Action == "login") return Login(e, acc, ip, dev, known, now);
        if (ses is not null) Follow(ses, e, now);
        if (e.Action == "read") return Read(e, acc, ses, now);
        if (e.Action == "change_password" && e.Ok == false) return Login(e, acc, ip, dev, known, now);
        if (Changes.Contains(e.Action)) return Change(e, acc, ses, ip, dev, known, now);
        return Allow();
    }

    private bool Trapped(ShieldEvent e) =>
        _traps.Count > 0 && _traps.Any(t =>
            t == e.Resource || t == e.To || t == e.Account
            || (ShieldEvent.CodePoints(t) >= 6 && e.Text.Contains(t, StringComparison.Ordinal)));

    private bool KnownDevice(ShieldAccount? acc, string device, double now)
    {
        if (acc is null || device.Length == 0 || !acc.Devices.TryGetValue(Id("device", device), out var seen)) return false;
        return seen[2] > 0 || now - seen[0] >= Day || seen[0] == acc.Since;
    }

    private static bool HasHistory(ShieldAccount? acc, double now) => acc is not null && acc.Since > 0 && now - acc.Since >= 3 * Day;

    // ------------------------------------------------------------------ logging in

    private Verdict Login(ShieldEvent e, ShieldAccount? acc, ShieldSource? ip, ShieldSource? dev, bool known, double now)
    {
        var who = Id("account", e.Account);
        var storm = Storm(now);
        if (e.Ok == false)
        {
            if (acc is not null) Add(acc.Fails, now, 60);
            if (!known)
            {
                _strange.Enqueue(now);
                if (_strange.Count > 2000) _strange.Dequeue();
            }
            foreach (var s in new[] { ip, dev })
                if (s is not null) Add(s.Fails, (now, who), 200);
            var reasons = new List<string>();
            if (dev is not null && Sprays(dev, now, 10, 4))
            {
                dev.BlockedUntil = now + Hour;
                reasons.Add("tries_many_accounts");
            }
            if (ip is not null && Sprays(ip, now, 20, 8))
            {
                ip.BlockedUntil = now + Hour;
                reasons.Add("tries_many_accounts");
            }
            if (acc is not null && !known && Recent(acc.Fails, now, 15 * Minute) >= 10) reasons.Add("too_many_wrong_passwords");
            return reasons.Count > 0 ? Block(8, Sorted(reasons)) : Allow();
        }

        // The password was right. Is it the right person?
        var points = new Dictionary<string, double>(StringComparer.Ordinal);
        if (acc is not null) acc.Login = now;
        if (acc is not null && !known)
        {
            if (_askNewDevice && HasHistory(acc, now)) points["new_device"] = 3;
            if (Recent(acc.Fails, now, Hour) >= 5 || Recent(acc.Fails, now, Day) >= 12)
            {
                points["right_after_many_wrong_passwords"] = 3;
                acc.Marks["guessed"] = now;
            }
            if (storm) points["many_strange_logins_right_now"] = 3;
            foreach (var (s, many) in new[] { (dev, 3), (ip, 6) })
            {
                if (s is not null && s.Fails.Where(f => now - f.Time <= Day && f.Account != who).Select(f => f.Account).Distinct().Count() >= many)
                    points["tried_other_accounts_before"] = 3;
                if (s is not null && Truthy(s.Reported) && now - s.Reported <= 30 * Day) points["source_was_reported"] = 3;
            }
            if (dev is not null && dev.Good.Where(g => now - g.Time <= Day && g.Account != who).Select(g => g.Account).Distinct().Count() >= 3)
                points["one_device_many_accounts"] = 3;
        }
        var score = points.Values.Sum();
        if (score >= Ask) return Approve(score, Sorted(points.Keys));
        LetIn(acc, e, now);
        foreach (var s in new[] { ip, dev })
            if (s is not null) Add(s.Good, (now, who), 200);
        return Allow(score);
    }

    private static bool Sprays(ShieldSource s, double now, int tries, int accounts)
    {
        var fails = s.Fails.Where(f => now - f.Time <= Hour).ToList();
        return fails.Count >= tries
            && fails.Select(f => f.Account).Distinct().Count() >= accounts
            && fails.Count > 1.5 * Recent(s.Good.Select(g => g.Time), now, Hour);
    }

    /// <summary>Far more wrong passwords from strangers than usual, however many addresses they come from.</summary>
    private bool Storm(double now)
    {
        var burst = Recent(_strange, now, 10 * Minute);
        var slow = Recent(_strange, now, Hour);
        if (now - _usualAt >= 10 * Minute)
        {
            _usualIsWhole = !Truthy(_usualAt);
            _usual = _usualIsWhole ? burst : 0.9 * _usual + 0.1 * PyMin(burst, 3 * _usual + 5);
            _usualAt = now;
        }
        return burst >= 25 + 5 * _usual || slow >= 40 + 20 * _usual;
    }

    private void LetIn(ShieldAccount? acc, ShieldEvent e, double now)
    {
        if (acc is null) return;
        if (!Truthy(acc.Since)) acc.Since = now;
        if (e.Device.Length == 0) return;
        var id = Id("device", e.Device);
        if (!acc.Devices.TryGetValue(id, out var seen)) acc.Devices.Add(id, seen = [now, now, 0]);
        seen[1] = now;
        if (acc.Devices.Count > 20) acc.Devices.Remove(Oldest(acc.Devices, v => v[1]));
    }

    // Python's min(d, key=...): the first of the smallest.
    private static string Oldest(OrderedDictionary<string, double[]> entries, Func<double[], double> age)
    {
        string? oldest = null;
        var least = 0.0;
        foreach (var (key, value) in entries)
        {
            var t = age(value);
            if (oldest is null || t < least) (oldest, least) = (key, t);
        }
        return oldest!;
    }

    // ------------------------------------------------------------------ a session

    private void Follow(ShieldSession ses, ShieldEvent e, double now)
    {
        var dev = Id("device", e.Device);
        var net = Net(e.Ip);
        if (!Truthy(ses.Start))
        {
            (ses.Start, ses.Device, ses.Net) = (now, dev, net);
            ses.Account = Id("account", e.Account);
        }
        else if ((dev.Length > 0 && ses.Device.Length > 0 && dev != ses.Device)
            || (e.Account.Length > 0 && ses.Account.Length > 0 && Id("account", e.Account) != ses.Account))
        {
            ses.Moved = true;
        }
        // Walking out of the door changes the network once. Two people in one session change it again and again.
        if (net.Length > 0 && ses.Net.Length > 0 && net != ses.Net) Add(ses.Hops, now, 12);
        if (net.Length > 0) ses.Net = net;
    }

    private Verdict Read(ShieldEvent e, ShieldAccount? acc, ShieldSession? ses, double now)
    {
        if (acc is null) return Allow();
        var staff = e.Role == "staff";
        var me = Id("account", e.Account);
        if (e.Owner.Length > 0 && e.Owner != e.Account && !staff) return Block(8, "not_their_record");
        var number = ShieldText.Record(e.Resource);
        if (ShieldEvent.CodePoints(number) < 3) return Allow();
        if (now - acc.Day >= Day)
        {
            acc.Busiest = PyMax(0.98 * acc.Busiest, PyMin(acc.Reads.Count, 2 * acc.Busiest + 20));
            (acc.Day, acc.Reads) = (now, new(StringComparer.Ordinal));
        }
        var whose = Id("record", number);
        if (e.Ok == false)
        {
            var denied = new OrderedDictionary<string, double>(StringComparer.Ordinal);
            foreach (var (record, t) in acc.Denied)
                if (now - t <= Hour) denied.Add(record, t);
            denied[whose] = now;
            acc.Denied = denied;
            var wrong = denied.Count;
            if (wrong >= (staff ? 30 : 10)) return Block(8, "guesses_record_numbers");
            if (wrong >= (staff ? 15 : 5)) return Approve(4, "guesses_record_numbers");
            return Allow();
        }
        var isNew = false;
        if (!acc.Records.ContainsKey(whose))
        {
            isNew = HasHistory(acc, now) || acc.Records.Count >= 4;
            if (acc.Records.Count < 3000) acc.Records.Add(whose, now);
        }
        if (acc.Reads.Count < 5000) acc.Reads[whose] = isNew ? now : acc.Reads.GetValueOrDefault(whose);
        int many = acc.Reads.Count, strangers = acc.Reads.Values.Count(Truthy);
        if (!_owners.TryGet(whose, out _)) _owners.Set(whose, (me, now));
        var others = 0;
        foreach (var (record, t) in acc.Reads)
            if (Truthy(t) && _owners.TryGet(record, out var owner) && owner.Account != me) others++;
        // Every second step they pass doubles what they may open, so an honest person is asked a few times, not blocked.
        var passed = ses is not null && now - ses.Confirmed <= Hour ? Math.Pow(2, Math.Min(ses.Passes, 8)) : 1.0;
        var limit = passed * PyMax(staff ? 120 : 5, 2 * acc.Busiest);
        var opened = staff ? many : strangers;
        if (!staff && others >= 3 * passed) return Approve(4, "opens_records_of_others");
        if (passed == 1 && opened > 3 * limit) return Block(8, "opens_far_too_many_records");
        if (opened > limit) return Approve(4, "opens_too_many_records");
        return Allow();
    }

    // ------------------------------------------------------------------ changes and payments

    private Verdict Change(ShieldEvent e, ShieldAccount? account, ShieldSession? ses, ShieldSource? ip, ShieldSource? dev, bool known, double now)
    {
        var points = new Dictionary<string, double>(StringComparer.Ordinal);
        var acc = account ?? new ShieldAccount();
        var old = HasHistory(acc, now);
        var freshOk = ses is not null && Truthy(ses.Confirmed) && now - ses.Confirmed <= 30 * Minute;

        // Who is doing this?
        if (!known && old && !freshOk) points["new_device"] = 2;
        if (ses is { Moved: true } && !freshOk) points["session_used_from_another_device"] = 3;
        foreach (var s in new[] { dev, known ? null : ip })
            if (s is not null && Truthy(s.Reported) && now - s.Reported <= 30 * Day) points["source_was_reported"] = 3;
        double Since(string mark) => now - acc.Marks.GetValueOrDefault(mark, -1e18);
        if (Since("guessed") <= Day) points["right_after_many_wrong_passwords"] = 2;
        if (Since("reported") <= 7 * Day) points["account_was_reported"] = 2;
        if (e.Action != "change_contact" && Since("contact") <= Remember) points["contact_changed_lately"] = 2;
        if (e.Action != "change_password" && Since("password") <= Remember) points["password_changed_lately"] = 1;
        if (ses is not null)
        {
            if (Recent(ses.Hops, now, 10 * Minute) >= 3) points["session_in_two_places"] = 3;
            if (now - PyMax(acc.Login, 0) < 3 && e.Action is "payment" or "add_payee" or "change_limit" && e.Role == "customer")
                points["faster_than_a_person"] = 1;
        }

        if (e.Action == "payment")
        {
            var stop = Payment(e, acc, points, old, now);
            if (stop.Length > 0) return Block(10, stop);
        }
        else if (e.Action == "add_payee")
        {
            if (_payees.TryGet(Id("payee", e.To), out var payee) && Truthy(payee.Reported)) return Block(10, "payee_was_reported");
            points["new_payee"] = 1;
        }
        else if (e.Action is "change_contact" or "change_password")
        {
            points["changes_how_to_get_in"] = 1;
            if (!known && Storm(now)) points["many_strange_logins_right_now"] = 3;
        }
        else if (e.Action == "change_limit")
        {
            var biggest = Largest(acc.Amounts.Select(a => a.Amount));
            if (old && Truthy(biggest) && e.Amount > 10 * biggest) points["much_higher_limit"] = 1;
        }

        var score = points.Values.Sum();
        if (freshOk && !points.ContainsKey("session_in_two_places") && !points.ContainsKey("session_used_from_another_device")
            && !points.ContainsKey("collects_from_many_accounts"))
        {
            score = PyMax(0, score - 2);   // they passed a second step minutes ago
        }
        // A code sent to a phone number that was changed yesterday proves nothing.
        if (score >= Hold && (points.ContainsKey("contact_changed_lately") || points.ContainsKey("account_was_reported")))
            return Block(score, Sorted(points.Keys));
        if (score >= Ask) return Approve(score, Sorted(points.Keys));
        Accept(e, acc, now, risky: points.Keys.Any(Who.Contains));
        return Allow(score);
    }

    // Python's max(values, default=0.0): a later value wins only if strictly larger.
    private static double Largest(IEnumerable<double> values)
    {
        double? largest = null;
        foreach (var value in values)
            if (largest is null || value > largest) largest = value;
        return largest ?? 0;
    }

    private string Payment(ShieldEvent e, ShieldAccount acc, Dictionary<string, double> points, bool old, double now)
    {
        var to = Id("payee", e.To);
        var payee = to.Length > 0 ? _payees.Of(to, () => new ShieldPayee()) : new ShieldPayee();
        if (Truthy(payee.Reported)) return "payee_was_reported";
        var trusted = acc.Payees.TryGetValue(to, out var mine)
            && (mine[3] > 0 || (mine[2] > 0 && now - mine[0] >= 2 * Day))
            && e.Amount <= PyMax(3 * mine[2], 50);
        if (trusted)
        {
            // An old friend. Only a clearly stolen session is worth a question.
            foreach (var small in (ReadOnlySpan<string>)["new_device", "password_changed_lately", "faster_than_a_person"])
                if (points.TryGetValue(small, out var p)) points[small] = PyMin(p, 1);
            return "";
        }
        points["new_payee"] = 1;
        var me = Id("account", e.Account);
        var risky = payee.Payers.Count(p => p.Key != me && now - p.Value.Time <= 14 * Day && p.Value.Risky);
        if (risky >= 2) points["collects_from_many_accounts"] = 3;
        var usual = Largest(acc.Amounts.Where(a => now - a.Time >= Hour).Select(a => a.Amount));
        var today = e.Amount + PythonSum.Sum(acc.Fresh.Where(f => now - f.Time <= Day).Select(f => f.Amount));
        if (old && Truthy(usual))
        {
            if (today > 8 * usual) points["far_more_than_usual"] = 2;
            else if (today > 3 * usual) points["more_than_usual"] = 1;
        }
        if (old && e.Role != "customer" && Truthy(usual) && e.Amount >= 0.25 * usual) points["large_first_payment"] = 2;
        if (e.Balance is { } balance && Truthy(balance) && today >= 0.7 * (balance + today - e.Amount)) points["empties_the_account"] = 1;
        var newPayees = acc.Fresh.Where(f => now - f.Time <= Day).Select(f => f.Payee).ToHashSet(StringComparer.Ordinal);
        newPayees.Add(to);
        if (newPayees.Count >= 4) points["many_new_payees"] = 1;
        if (now - acc.Marks.GetValueOrDefault("limit", -1e18) <= Remember) points["limit_raised_then_used"] = e.Role == "staff" ? 3 : 1;
        return "";
    }

    /// <summary>The step goes through, so it becomes part of what is normal here.</summary>
    private void Accept(ShieldEvent e, ShieldAccount acc, double now, bool risky = false, bool confirmed = false)
    {
        if (!Truthy(acc.Since)) acc.Since = now;
        var to = Id("payee", e.To);
        if (e.Action is "payment" or "add_payee" && to.Length > 0)
        {
            if (!acc.Payees.TryGetValue(to, out var mine)) acc.Payees.Add(to, mine = [now, 0, 0, 0]);
            if (confirmed) mine[3] = now;
            if (e.Action == "payment")
            {
                if (!Truthy(mine[1]) || now - mine[0] < 2 * Day) Add(acc.Fresh, (now, e.Amount, to), 60);
                (mine[1], mine[2]) = (now, PyMax(mine[2], e.Amount));
                Add(acc.Amounts, (now, e.Amount), 60);
                var payers = _payees.Of(to, () => new ShieldPayee()).Payers;
                if (payers.Count < 500) payers.TryAdd(Id("account", e.Account), (now, risky));
            }
            if (acc.Payees.Count > 500) acc.Payees.Remove(Oldest(acc.Payees, v => PyMax(v[0], v[1])));
        }
        var mark = e.Action switch { "change_contact" => "contact", "change_password" => "password", "change_limit" => "limit", _ => null };
        if (mark is not null && !(confirmed && mark != "contact")) acc.Marks[mark] = now;
    }

    // ------------------------------------------------------------------ people

    /// <summary>The second step worked, so carry it out. Never call this for the caller's own word.</summary>
    /// <returns><see langword="false"/> for an unknown, used or blocked check, or one older than an hour.</returns>
    public bool Confirm(string checkId, double? now = null)
    {
        var at = now ?? Now();
        lock (_lock)
        {
            if (checkId is null || !_checks.TryGet(checkId, out var found) || at - found.Time > Hour || found.Verdict == "block") return false;
            _checks.Remove(checkId);
            var e = found.Event;
            var acc = _accounts.Of(Id("account", e.Account), () => new ShieldAccount());
            if (e.Action == "login") acc.Fails.Clear();
            LetIn(acc, e, at);
            if (e.Device.Length > 0) acc.Devices[Id("device", e.Device)][2] = at;
            acc.Marks.Remove("guessed");
            if (e.Session.Length > 0)
            {
                var ses = _sessions.Of(Id("session", e.Session), () => new ShieldSession());
                (ses.Confirmed, ses.Moved, ses.Passes) = (at, false, ses.Passes + 1);
                var device = Id("device", e.Device);
                if (device.Length > 0) ses.Device = device;
            }
            if (Changes.Contains(e.Action)) Accept(e, acc, at, risky: found.Risky, confirmed: true);
            return true;
        }
    }

    /// <summary>
    /// Your team says what a check was. One <c>attack</c> protects every account from that payee, device and
    /// session; <c>safe</c> takes an <c>attack</c> back and makes the step normal for that account.
    /// </summary>
    /// <returns><see langword="false"/> if the check is not (or no longer) known.</returns>
    /// <exception cref="ArgumentException">The label is not <c>attack</c> or <c>safe</c>.</exception>
    public bool Report(string checkId, string label, double? now = null)
    {
        CheckLabel(label);
        var at = now ?? Now();
        lock (_lock)
        {
            return checkId is not null && _checks.TryGet(checkId, out var found) && Apply(found.Event, checkId, label, at);
        }
    }

    /// <summary><see cref="Report(string, string, double?)"/> for something older, given as an event.</summary>
    public bool Report(ShieldEvent @event, string label, double? now = null)
    {
        ArgumentNullException.ThrowIfNull(@event);
        CheckLabel(label);
        var at = now ?? Now();
        lock (_lock) return Apply(@event, null, label, at);
    }

    private static void CheckLabel(string label)
    {
        if (label is not ("attack" or "safe")) throw new ArgumentException("label must be attack or safe");
    }

    private bool Apply(ShieldEvent e, string? checkId, string label, double now)
    {
        var acc = e.Account.Length > 0 ? _accounts.Of(Id("account", e.Account), () => new ShieldAccount()) : new ShieldAccount();
        var to = Id("payee", e.To);
        var dev = Id("device", e.Device);
        if (label == "safe")
        {
            if (to.Length > 0) _payees.Of(to, () => new ShieldPayee()).Reported = 0;
            var sources = new List<ShieldSource>();
            foreach (var (kind, value) in new[] { ("device", e.Device), ("ip", e.Ip) })
                if (value.Length > 0) sources.Add(_sources.Of(Id(kind, value), () => new ShieldSource()));
            foreach (var s in sources) s.Reported = s.BlockedUntil = 0;
            acc.Marks.Remove("reported");
            if (e.Session.Length > 0) _sessions.Of(Id("session", e.Session), () => new ShieldSession()).Blocked = false;
            if (e.Account.Length > 0)
            {
                checkId ??= CheckIdOf();
                _checks.Put(checkId, new Checked(e, now, false, ""));   // not Set: confirm takes it out again, so no live check makes room
                Confirm(checkId, now);
            }
            return true;
        }
        if (to.Length > 0 && e.Action is "payment" or "add_payee")
        {
            _payees.Of(to, () => new ShieldPayee()).Reported = now;
            acc.Payees.Remove(to);
        }
        var known = KnownDevice(acc, e.Device, now);
        var reported = new List<ShieldSource>();
        if (dev.Length > 0 && !known) reported.Add(_sources.Of(dev, () => new ShieldSource()));
        if (e.Ip.Length > 0 && !known) reported.Add(_sources.Of(Id("ip", e.Ip), () => new ShieldSource()));
        foreach (var s in reported) s.Reported = now;
        if (!known) acc.Devices.Remove(dev);
        acc.Marks["reported"] = now;
        if (e.Session.Length > 0) _sessions.Of(Id("session", e.Session), () => new ShieldSession()).Blocked = true;
        return true;
    }
}
