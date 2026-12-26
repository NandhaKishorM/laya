using System.Diagnostics;
using System.Text.Json;

namespace Laya.Tests;

/// <summary>
/// Python's <c>tests/test_shield.py</c>: whole stories of customers and attackers, then the input checks, and calls
/// from several threads at once. No model.
/// </summary>
public sealed class ShieldTests
{
    private const double T = 1_800_000_000.0, Hour = 3600, Day = 86400;

    /// <summary>Three weeks of an ordinary customer.</summary>
    private static void Life(Shield f, string account = "maya", string device = "d-maya", string ip = "203.0.113.7", double amount = 60)
    {
        for (var d = 20; d > 0; d--)
        {
            var at = T - d * Day;
            Assert.True(f.Check(new ShieldEvent("login") { Account = account, Device = device, Ip = ip, Ok = true }, at).Allow);
            var a = f.Check(
                new ShieldEvent("payment") { Account = account, Session = $"{account}{d}", Device = device, Ip = ip, To = "City Power", Amount = amount },
                at + 40);
            if (!a.Allow) f.Confirm(a.CheckId, at + 60);
        }
    }

    private static ShieldEvent MayaLogin(string device = "d-maya", string ip = "203.0.113.7", bool ok = true) =>
        new("login") { Account = "maya", Device = device, Ip = ip, Ok = ok };

    private static ShieldEvent MayaPays(string to, double amount) =>
        new("payment") { Account = "maya", Session = "s", Device = "d-maya", Ip = "203.0.113.7", To = to, Amount = amount };

    [Fact]
    public void Ordinary_life_is_left_alone()
    {
        var f = new Shield();
        Life(f);
        Assert.True(f.Check(MayaLogin(), T).Allow);
        Assert.True(f.Check(MayaPays("City Power", 70), T + 60).Allow);
        Assert.True(f.Check(MayaPays("Corner Cafe", 12), T + 90).Allow);
    }

    [Fact]
    public void Password_guessing_is_stopped()
    {
        var f = new Shield();
        Life(f);
        var answers = Enumerable.Range(0, 12).Select(i => f.Check(MayaLogin("x", "198.51.100.4", ok: false), T + i)).ToList();
        Assert.True(answers[0].Allow);
        Assert.Equal("block", answers[^1].Verdict);
        Assert.False(f.Check(MayaLogin("x", "198.51.100.4"), T + 13).Allow);
        Assert.True(f.Check(MayaLogin(), T + 60).Allow, "the customer is not locked out");
    }

    [Fact]
    public void One_try_each_from_hundreds_of_addresses()
    {
        var f = new Shield();
        Life(f);
        for (var i = 0; i < 120; i++)
            f.Check(new ShieldEvent("login") { Account = $"c{i}", Device = $"x{i}", Ip = $"198.51.{i % 200}.9", Ok = false }, T + 4 * i);
        Assert.False(f.Check(MayaLogin("x999", "192.0.2.8"), T + 500).Allow);
        Assert.True(f.Check(MayaLogin(), T + 500).Allow);
    }

    [Fact]
    public void Stolen_login_that_waits_for_days()
    {
        var f = new Shield();
        Life(f);
        Assert.Equal(["new_device"], f.Check(MayaLogin("x", "198.51.100.4"), T).Reasons);
        var a = f.Check(new ShieldEvent("change_contact") { Account = "maya", Session = "s1", Device = "x", Ip = "198.51.100.4" }, T + 90);
        Assert.Equal("require_approval", a.Verdict);
        Assert.Contains("new_device", a.Reasons);
        // Even if that one got through, the money is held three days later, and a code to the new phone is not enough.
        f.Confirm(a.CheckId, T + 95);
        var b = f.Check(
            new ShieldEvent("payment") { Account = "maya", Session = "s2", Device = "y", Ip = "198.51.100.4", To = "8820 1145 60", Amount = 4000, Balance = 4100 },
            T + 2.5 * Day);
        Assert.Equal("block", b.Verdict);
        Assert.Contains("contact_changed_lately", b.Reasons);
    }

    [Fact]
    public void Walking_through_records()
    {
        var f = new Shield();
        Life(f);
        var v = Enumerable.Range(0, 80)
            .Select(i => f.Check(
                new ShieldEvent("read") { Account = "maya", Session = "s", Device = "d-maya", Ok = true, Resource = $"account {4000 + 7 * i}" },
                T + 90 * i).Verdict)
            .ToList();
        Assert.Equal(Enumerable.Repeat("allow_now", 5), v.Take(5));
        Assert.Equal("require_approval", v[6]);
        Assert.Equal("block", v[^1]);
        // Seven years of one's own statements.
        for (var y = 2019; y < 2026; y++)
            for (var m = 1; m <= 12; m++)
                Assert.True(f.Check(
                    new ShieldEvent("read") { Account = "ben", Session = "b", Ok = true, Resource = $"st-22116541-{y}-{m}" },
                    T + y + m).Allow);
        Assert.Equal(
            "block",
            f.Check(new ShieldEvent("read") { Account = "maya", Session = "s", Ok = true, Resource = "account 1", Owner = "someone else" }, T).Verdict);
    }

    [Fact]
    public void Many_accounts_paying_one_collector()
    {
        var f = new Shield();
        for (var i = 0; i < 6; i++)
        {
            Life(f, account: $"c{i}", device: $"d{i}");
            var paid = f.Check(
                new ShieldEvent("payment") { Account = $"c{i}", Session = $"z{i}", Device = $"d{i}", To = "mule 77 1188 20", Amount = 900, Balance = 1000 },
                T + i * Hour);
            if (paid.Verdict == "require_approval") f.Confirm(paid.CheckId, T + i * Hour + 9);
        }
        var a = f.Check(new ShieldEvent("payment") { Account = "c0", Session = "z9", Device = "d0", To = "mule 77 1188 20", Amount = 1 }, T + Day);
        Assert.True(f.Report(a.CheckId, "attack", T + Day));
        for (var i = 1; i < 6; i++)
            Assert.Equal(
                "block",
                f.Check(new ShieldEvent("payment") { Account = $"c{i}", Session = $"y{i}", Device = $"d{i}", To = "MULE-771188 20", Amount = 5 }, T + 2 * Day).Verdict);
    }

    [Fact]
    public void A_raised_limit_is_remembered()
    {
        var f = new Shield();
        Life(f, account: "ops7", device: "desk7", amount: 500);
        f.Check(new ShieldEvent("change_limit") { Account = "ops7", Role = "staff", Session = "s", Device = "desk7", Amount = 9e7 }, T + 60);
        var a = f.Check(
            new ShieldEvent("payment") { Account = "ops7", Role = "staff", Session = "s", Device = "desk7", To = "5501 9288 31", Amount = 5e7 },
            T + Day);
        Assert.False(a.Allow);
        Assert.Contains("limit_raised_then_used", a.Reasons);
    }

    [Fact]
    public void Traps_and_holes()
    {
        var f = new Shield(["/internal/export-all"]);
        var trapped = new ShieldEvent("other") { Ip = "198.51.100.4", Device = "x", Text = "GET /internal/export-all?x=1" };
        Assert.Equal(["touched_a_trap"], f.Check(trapped, T).Reasons);
        Assert.Equal("block", f.Check(new ShieldEvent("login") { Account = "a", Ip = "198.51.100.4", Device = "x", Ok = true }, T + 9).Verdict);
        foreach (var text in new[] { "q=' OR 1=1; DROP TABLE accounts;--", "file=../../../../etc/passwd", "id=1 UNION SELECT card FROM cards" })
            Assert.Equal(["looks_for_holes"], f.Check(new ShieldEvent("other") { Ip = "192.0.2.1", Text = text }, T).Reasons);
        Assert.True(f.Check(new ShieldEvent("other") { Ip = "192.0.2.2", Text = "note=Rent for O'Neil and sons; thanks" }, T).Allow);
    }

    [Fact]
    public void A_yes_makes_it_normal()
    {
        var f = new Shield();
        Life(f);
        var e = new ShieldEvent { Account = "maya", Session = "s", Device = "new-phone", Ip = "203.0.113.9" };
        f.Check(e with { Action = "login", Ok = true }, T);
        var a = f.Check(e with { Action = "add_payee", To = "Landlord 4410" }, T + 60);
        Assert.Equal("require_approval", a.Verdict);
        Assert.True(f.Confirm(a.CheckId, T + 80));
        Assert.False(f.Confirm(a.CheckId, T + 81), "one answer, one use");
        Assert.True(f.Check(e with { Action = "payment", To = "Landlord 4410", Amount = 50 }, T + 120).Allow);
    }

    [Fact]
    public void What_it_learned_survives_a_restart()
    {
        using var folder = new TempFolder();
        var path = folder.File("state.json");
        var f = new Shield(statePath: path);
        Life(f);
        f.Save();
        var saved = File.ReadAllText(path);
        Assert.DoesNotContain("maya", saved);
        Assert.DoesNotContain("City Power", saved);
        if (!OperatingSystem.IsWindows()) // Windows has no owner, group and others bits: access there follows the folder
        {
            foreach (var name in new[] { path, path + ".key" })
                Assert.Equal(UnixFileMode.None, File.GetUnixFileMode(name)
                    & ~(UnixFileMode.UserRead | UnixFileMode.UserWrite | UnixFileMode.UserExecute));
        }
        var g = new Shield(statePath: path);
        Assert.True(g.Check(new ShieldEvent("payment") { Account = "maya", Session = "s", Device = "d-maya", To = "City Power", Amount = 70 }, T).Allow);
        Assert.Contains(
            "new_device",
            g.Check(new ShieldEvent("payment") { Account = "maya", Session = "q", Device = "x", To = "Someone", Amount = 70 }, T).Reasons);
    }

    [Theory]
    [InlineData(70.0, "block", 7)]            // the payment empties the account: not even a second step
    [InlineData(null, "require_approval", 6)] // one point less
    public void Seven_points_after_a_changed_contact_are_blocked(double? balance, string verdict, double score)
    {
        var f = new Shield();
        Life(f);
        Assert.True(f.Check(new ShieldEvent("change_contact") { Account = "maya", Device = "d-maya" }, T).Allow);
        Assert.True(f.Check(MayaLogin(), T + 59).Allow);
        var a = f.Check(new ShieldEvent("payment") { Account = "maya", Session = "q", Device = "y", To = "Someone", Amount = 60, Balance = balance }, T + 60);
        Assert.Equal(verdict, a.Verdict);
        Assert.Equal(score, a.Score);
    }

    [Fact]
    public void Wrong_input()
    {
        var f = new Shield();
        Assert.Throws<ArgumentException>(() => f.Check(new ShieldEvent("steal")));
        Assert.Throws<ArgumentException>(() => f.Report("x", "maybe"));
        Assert.False(f.Confirm("chk_nope"));
        Assert.False(f.Report("chk_nope", "attack"));
    }

    [Fact]
    public void One_session_in_two_places()
    {
        var f = new Shield();
        Life(f);
        for (var i = 0; i < 6; i++)
            f.Check(
                new ShieldEvent("read")
                {
                    Account = "maya", Session = "s", Device = "d-maya", Ip = i % 2 == 0 ? "203.0.113.7" : "198.51.100.9", Ok = true, Resource = "/home",
                },
                T + 20 * i);
        var a = f.Check(
            new ShieldEvent("add_payee") { Account = "maya", Session = "s", Device = "d-maya", Ip = "198.51.100.9", To = "77 8812" },
            T + 130);
        Assert.Equal("require_approval", a.Verdict);
        Assert.Contains("session_in_two_places", a.Reasons);
    }

    [Fact]
    public void Guessing_reset_codes()
    {
        var f = new Shield();
        Life(f);
        for (var i = 0; i < 60; i++)
            f.Check(new ShieldEvent("change_password") { Account = $"c{i % 40}", Ip = $"198.51.{i}.9", Device = $"q{i}", Ok = false }, T + 50 * i);
        Assert.False(f.Check(
            new ShieldEvent("change_password") { Account = "maya", Ip = "198.51.99.9", Device = "q99", Ok = true }, T + 3001).Allow);
    }

    [Fact]
    public void Reports_can_come_late_and_be_taken_back()
    {
        var f = new Shield();
        ShieldAnswer Pay(string who, double now) =>
            f.Check(new ShieldEvent("payment") { Account = who, Device = who, Session = who, To = "mule", Amount = 20 }, now);
        var first = Pay("ana", T);
        f.ForgetChecks(); // so many checks later that the id is forgotten
        Assert.False(f.Report(first.CheckId, "attack", T + Day));
        Assert.True(f.Report(new ShieldEvent("payment") { Account = "ana", To = "mule" }, "attack", T + Day));
        Assert.Equal(["payee_was_reported"], Pay("ben", T + Day).Reasons);
        Assert.True(f.Report(new ShieldEvent("payment") { To = "mule" }, "safe", T + Day));
        Assert.True(Pay("eva", T + Day).Allow);
    }

    [Fact]
    public void A_blocked_step_can_not_be_confirmed()
    {
        var f = new Shield(["/old-admin"]);
        var a = f.Check(new ShieldEvent("other") { Account = "ana", Device = "d", Session = "s", Text = "GET /old-admin" }, T);
        Assert.Equal("block", a.Verdict);
        Assert.False(f.Confirm(a.CheckId, T));
        var read = new ShieldEvent("read") { Account = "ana", Session = "s" };
        Assert.Equal(["session_was_stopped"], f.Check(read, T).Reasons);
        Assert.True(f.Report(a.CheckId, "safe", T)); // a tester of our own
        Assert.True(f.Check(read, T).Allow);
    }

    [Theory]
    [InlineData(0.5)]
    [InlineData(2.9)]
    [InlineData(3.5)]
    [InlineData(20)]
    public void A_code_must_not_go_to_a_number_the_thief_just_set(double wait)
    {
        var f = new Shield();
        Life(f);
        var thief = new ShieldEvent { Account = "maya", Device = "agent", Ip = "198.51.100.9" };
        var a = f.Check(thief with { Action = "login", Ok = true }, T);
        Assert.Equal("require_approval", a.Verdict);
        Assert.False(a.UseOldContact); // nothing was changed yet
        Assert.True(f.Confirm(a.CheckId, T + 60)); // Maya was talked into reading out the code
        f.Check(thief with { Action = "change_contact", Session = "x1" }, T + Hour);
        var at = T + Hour + wait * Day;
        f.Check(thief with { Action = "login", Ok = true }, at);
        a = f.Check(thief with { Action = "payment", Session = "x2", To = "mule", Amount = 4800, Balance = 4960 }, at + 120);
        Assert.Equal("require_approval", a.Verdict);
        Assert.True(a.UseOldContact);
    }

    [Theory]
    [InlineData("[]")]
    [InlineData("""{"action": "steal"}""")]
    [InlineData("""{"action": ["login"]}""")]
    [InlineData("""{"action": "payment", "payee": "5501"}""")] // misspelt: would be a payment to nobody
    [InlineData("""{"action": "payment", "amount": -5}""")]
    [InlineData("""{"action": "payment", "amount": true}""")]
    [InlineData("""{"action": "payment", "amount": NaN}""")]
    [InlineData("""{"action": "payment", "amount": null}""")]
    [InlineData("""{"action": "payment", "balance": "4960"}""")]
    [InlineData("""{"action": "login", "ok": "yes"}""")]
    [InlineData("""{"action": "login", "account": 4471}""")]
    [InlineData("""{"action": "login", "role": "admin"}""")]
    public void An_event_from_outside_is_checked(string bad) =>
        Assert.Throws<ArgumentException>(() => ShieldEvent.FromJson(PythonJsonReader.Parse(bad)));

    [Fact]
    public void An_event_from_outside_with_too_long_a_text_is_refused() =>
        Assert.Throws<ArgumentException>(() => ShieldEvent.FromJson(
            new Dictionary<string, object?> { ["action"] = "other", ["text"] = new string('x', 20_001) }));

    [Fact]
    public void An_event_from_outside()
    {
        Assert.Equal(
            new ShieldEvent("login") { Account = "maya" },
            ShieldEvent.FromJson(new Dictionary<string, object?> { ["action"] = "login", ["account"] = "maya", ["ok"] = null }));
        using var json = JsonDocument.Parse("""{"action": "payment", "amount": 3, "balance": -20.5}""");
        Assert.Equal(-20.5, ShieldEvent.FromJson(json.RootElement).Balance);
    }

    [Theory]
    [InlineData("", "curl ", 4000)]
    [InlineData("", "'", 20000)]
    [InlineData("", "{{", 10000)]
    [InlineData("", "../", 6666)]
    [InlineData("", "' or ", 4000)]
    [InlineData("", "eval ", 4000)]
    [InlineData("' or ", "a", 19990)]
    [InlineData("'", " ", 19999)]
    public void Long_texts_do_not_slow_it_down(string head, string unit, int times)
    {
        var e = new ShieldEvent("other") { Text = head + string.Concat(Enumerable.Repeat(unit, times)) };
        var f = new Shield();
        var clock = Stopwatch.StartNew();
        f.Check(e, T);
        Assert.True(clock.Elapsed.TotalSeconds < 0.5, $"{clock.Elapsed.TotalSeconds} s");
    }

    [Fact]
    public async Task Checks_go_on_while_it_saves()
    {
        using var folder = new TempFolder();
        var path = folder.File("s.json");
        var f = new Shield();
        for (var i = 0; i < 3000; i++)
            f.Check(new ShieldEvent("payment") { Account = $"c{i}", Device = $"d{i}", To = "City Power", Amount = 20 }, T + i);
        var writer = Task.Run(() => f.Save(path), TestContext.Current.CancellationToken);
        for (var i = 1; !writer.IsCompleted || i <= 50; i++)
            f.Check(new ShieldEvent("login") { Account = $"new{i}", Device = "d", Ok = true }, T + 9000 + i);
        await writer;
        Assert.True(new Shield(statePath: path).AccountCount >= 3000);
    }

    [Fact]
    public void Checks_confirms_reports_and_saves_from_many_threads()
    {
        const int Accounts = 2000;
        using var folder = new TempFolder();
        var path = folder.File("s.json");
        var f = new Shield();
        Parallel.For(0, Accounts, new ParallelOptions { MaxDegreeOfParallelism = 8 }, i =>
        {
            var at = T + i;
            Assert.True(f.Check(new ShieldEvent("login") { Account = $"a{i}", Device = $"d{i}", Session = $"s{i}", Ok = true }, at).Allow);
            var pay = new ShieldEvent("payment") { Account = $"a{i}", Device = $"d{i}", Session = $"s{i}", To = $"payee {i}", Amount = 20 };
            var a = f.Check(pay, at + 10);
            // A payee they share, so that the threads meet in one entry.
            f.Check(pay with { To = "shared", Amount = 1 }, at + 11);
            Assert.True(f.Report(a.CheckId, "safe", at + 12)); // confirms it
            if (i % 100 == 0) f.Save(path);
        });
        Assert.Equal(Accounts, f.AccountCount);
        f.Save(path);
        var g = new Shield(statePath: path);
        Assert.Equal(Accounts, g.AccountCount);
        for (var i = 0; i < Accounts; i++)
            Assert.True(g.Check(new ShieldEvent("payment") { Account = $"a{i}", Device = $"d{i}", To = $"payee {i}", Amount = 20 }, T + Accounts + 20).Allow);
    }

    [Fact]
    public void One_check_confirmed_from_many_threads_is_used_once()
    {
        var f = new Shield();
        for (var round = 0; round < 200; round++)
        {
            var a = f.Check(new ShieldEvent("add_payee") { Account = $"a{round}", To = "Landlord", Device = "d" }, T);
            Assert.NotEqual("block", a.Verdict);
            var yes = 0;
            Parallel.For(0, 8, _ => { if (f.Confirm(a.CheckId, T + 1)) Interlocked.Increment(ref yes); });
            Assert.Equal(1, yes);
        }
    }

    [Fact]
    public void Memory_stays_bounded_under_concurrent_checks()
    {
        using var folder = new TempFolder();
        var f = new Shield(maxAccounts: 50);
        Parallel.For(0, 3000, i =>
        {
            f.Check(new ShieldEvent("login") { Account = $"a{i}", Device = $"d{i}", Session = $"s{i}", Ip = $"198.51.{i % 250}.9", Ok = i % 2 == 0 }, T + i);
            if (i % 500 == 0) f.Save(folder.File("s.json"));
        });
        Assert.Equal(50, f.AccountCount);
    }

    // A state is read and written in pieces: as one string it passes .NET's limit long before the default
    // memory is full. Allocations show it without gigabytes: a whole-file string costs several times the file.
    [Fact]
    public void A_save_does_not_hold_the_whole_file_in_memory()
    {
        using var folder = new TempFolder();
        var path = folder.File("state.json");
        var name = new string('k', 2000);
        var rows = string.Join(",", Enumerable.Range(0, 10_000).Select(i => $"\"{name}{i}\":[{{}},0.0]"));
        var text = $"{{\"v\":1,\"accounts\":{{}},\"payees\":{{{rows}}},\"sources\":{{}},\"usual\":[0.0, 0.0]}}";
        File.WriteAllText(path, text);
        File.WriteAllText(path + ".key", new string('0', 64));
        var f = new Shield(statePath: path);

        var before = GC.GetAllocatedBytesForCurrentThread();
        f.Save(folder.File("copy.json"));
        var allocated = GC.GetAllocatedBytesForCurrentThread() - before;

        Assert.Equal(text, File.ReadAllText(folder.File("copy.json")));
        Assert.True(allocated < text.Length / 2, $"{allocated} bytes allocated for a file of {text.Length}");
    }

    [Fact]
    public void A_load_does_not_hold_the_whole_file_in_memory()
    {
        using var folder = new TempFolder();
        var path = folder.File("state.json");
        var gap = new string(' ', 8_000_000);
        File.WriteAllText(path, $"{{\"v\":1,\"accounts\":{{{gap}}},\"payees\":{{\"p\":[{{}},{gap}0.0]}}{gap},\"sources\":{{}},\"usual\":[0.0, 0.0]}}{gap}");
        File.WriteAllText(path + ".key", new string('0', 64));

        var before = GC.GetAllocatedBytesForCurrentThread();
        _ = new Shield(statePath: path);
        var allocated = GC.GetAllocatedBytesForCurrentThread() - before;

        Assert.True(allocated < 4_000_000, $"{allocated} bytes allocated");
    }

    [Theory]
    [InlineData("")]
    [InlineData("[]")]
    [InlineData("{\"accounts\":{},\"payees\":{},\"sources\":{},\"usual\":[0,0]} x")]
    [InlineData("{\"accounts\":{},\"payees\":{},\"sources\":{},\"usual\":[0,0],}")]
    [InlineData("{\"accounts\":{},\"payees\":{},\"sources\":{},\"usual\":[0,0]")]
    [InlineData("{\"accounts\":{},\"payees\":{},\"sources\":{\"s\":[1 2]},\"usual\":[0,0]}")]
    [InlineData("{\"accounts\":{},\"payees\":{},\"sources\":{\"s\":[1,2}},\"usual\":[0,0]}")]
    [InlineData("{\"accounts\":{},\"payees\":{},\"sources\":{\"s\":[1]},\"usual\":[0,0]}")]
    [InlineData("{\"accounts\":[],\"payees\":{},\"sources\":{},\"usual\":[0,0]}")]
    [InlineData("\uFEFF{\"accounts\":{},\"payees\":{},\"sources\":{},\"usual\":[0,0]}")]
    public void A_broken_state_is_refused(string text)
    {
        using var folder = new TempFolder();
        var path = folder.File("state.json");
        File.WriteAllText(path, text);
        File.WriteAllText(path + ".key", "00");
        Assert.Throws<JsonException>(() => new Shield(statePath: path));
    }

    [Theory]
    [InlineData("{\"payees\":{},\"sources\":{},\"usual\":[0,0]}")]
    [InlineData("{\"accounts\":{},\"payees\":{},\"sources\":{}}")]
    public void A_state_with_a_part_missing_is_refused(string text)
    {
        using var folder = new TempFolder();
        var path = folder.File("state.json");
        File.WriteAllText(path, text);
        File.WriteAllText(path + ".key", "00");
        Assert.Throws<KeyNotFoundException>(() => new Shield(statePath: path));
    }

    private sealed class TempFolder : IDisposable
    {
        private readonly DirectoryInfo _folder = Directory.CreateTempSubdirectory("laya-shield-");

        public string File(string name) => Path.Combine(_folder.FullName, name);

        public void Dispose() => _folder.Delete(recursive: true);
    }
}
