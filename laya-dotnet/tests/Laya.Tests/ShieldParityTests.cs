using System.Reflection;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json.Nodes;

namespace Laya.Tests;

/// <summary>
/// Replays <c>golden/routing/shield_probe.json</c>, what Python's <c>laya.shield</c> answered and saved. The format
/// is in <c>laya-dotnet/tools/shield_cases.py</c>. No model.
/// </summary>
public sealed class ShieldParityTests
{
    private static readonly Lazy<IReadOnlyDictionary<string, object?>> Doc = new(() => Obj(PythonJsonReader.Parse(
        File.ReadAllText(Path.Combine(RoutingGoldenData.Directory, "shield_probe.json")))));

    private static byte[] Key => Convert.FromHexString((string)Doc.Value["key"]!);

    public static TheoryData<string> Scenarios() =>
        new(Arr(Doc.Value["scenarios"]).Select(s => (string)Obj(s)["name"]!));

    [Theory]
    [MemberData(nameof(Scenarios))]
    public void A_recorded_story_is_answered_and_saved_as_Python_does(string name)
    {
        var scenario = Arr(Doc.Value["scenarios"]).Select(Obj).Single(s => (string)s["name"]! == name);
        var folder = Directory.CreateTempSubdirectory("laya-shield-");
        try
        {
            Replay(scenario, Path.Combine(folder.FullName, "state.json"));
        }
        finally
        {
            folder.Delete(recursive: true);
        }
    }

    [Fact]
    public void Fingerprints_are_Pythons()
    {
        var shield = new Shield { Key = Key };
        var rows = Rows("ids");
        Assert.All(rows, row => Assert.Equal((string)row[2]!, shield.Id((string)row[0]!, (string)row[1]!)));
    }

    [Fact]
    public void Texts_that_look_for_holes_are_Pythons()
    {
        var rows = Rows("holes");
        var wrong = rows.Where(row =>
                new Shield().Check(new ShieldEvent("other") { Text = (string)row[0]! }, 1_800_000_000)
                    .Reasons.Contains("looks_for_holes") != (bool)row[1]!)
            .Select(row => $"{PythonStr.Repr((string)row[0]!)} expected {row[1]}");
        Assert.Empty(wrong);
    }

    [Fact]
    public void Record_numbers_are_Pythons() =>
        Assert.All(Rows("records"), row => Assert.Equal((string)row[1]!, ShieldText.Record((string)row[0]!)));

    [Fact]
    public void Neighbourhoods_of_addresses_are_Pythons()
    {
        var net = typeof(Shield).GetMethod("Net", BindingFlags.NonPublic | BindingFlags.Static)!;
        Assert.All(Rows("nets"), row => Assert.Equal((string)row[1]!, (string)net.Invoke(null, [row[0]])!));
    }

    [Fact]
    public void Events_from_outside_are_read_and_refused_as_Python_does()
    {
        var rows = Arr(Doc.Value["from_json"]).Select(Obj).ToList();
        Assert.NotEmpty(rows);
        Assert.All(rows, row =>
        {
            var data = PythonJsonReader.Parse((string)row["json"]!);
            if (row.TryGetValue("event", out var expected))
                Assert.Equal(Event(expected), ShieldEvent.FromJson(data));
            else
                Assert.Equal((string)row["error"]!, Assert.Throws<ArgumentException>(() => ShieldEvent.FromJson(data)).Message);
        });
    }

    private static void Replay(IReadOnlyDictionary<string, object?> scenario, string path)
    {
        var key = Key;
        var options = scenario;
        var shield = New(options, null);
        var ids = new Dictionary<int, List<string>>();
        var steps = Arr(scenario["steps"]);
        var failures = new List<string>();
        Assert.NotEmpty(steps);

        Shield New(IReadOnlyDictionary<string, object?> o, string? statePath)
        {
            var made = new Shield(Arr(o["traps"]).Cast<string>(), statePath, (int)(long)o["max_accounts"]!, (bool)o["ask_new_device"]!);
            if (statePath is null) made.Key = key;
            return made;
        }

        for (var index = 0; index < steps.Count; index++)
        {
            var step = Obj(steps[index]);
            var op = (string)step["op"]!;
            var where = $"#{index} {op}";
            void Same(object? expected, object? actual)
            {
                if (!Equals(expected, actual)) failures.Add($"{where}: expected {expected}, got {actual}");
            }
            object Target()
            {
                if (step.TryGetValue("event", out var e)) return Event(e);
                if (step.TryGetValue("id", out var id)) return id!;
                return ids[(int)(long)step["ref"]!][step.TryGetValue("index", out var i) ? (int)(long)i! : 0];
            }

            switch (op)
            {
                case "check":
                    try
                    {
                        var answer = shield.Check(Event(step["event"]), Num(step["now"]));
                        ids[index] = [answer.CheckId];
                        Same(Expected(Arr(step["out"]), 0), Out(answer));
                    }
                    catch (ArgumentException ex) { Same(step.GetValueOrDefault("error"), ex.Message); }
                    break;
                case "bulk":
                {
                    var list = ids[index] = [];
                    var runs = new List<(int N, string Out)>();
                    long confirmed = 0, offset = (long)step["offset"]!, mod = (long)step["mod"]!, count = (long)step["count"]!;
                    for (var i = 0; i < count; i++)
                    {
                        var now = Num(step["start"]) + i * Num(step["step"]);
                        var n = i;
                        var answer = shield.Check(
                            Event(step["event"], v => v.Replace("{i}", $"{n}").Replace("{n}", $"{n + offset}").Replace("{m}", $"{n % mod}")),
                            now);
                        list.Add(answer.CheckId);
                        var o = Out(answer);
                        if (runs.Count > 0 && runs[^1].Out == o) runs[^1] = (runs[^1].N + 1, o);
                        else runs.Add((1, o));
                        if ((bool)step["confirm"]! && answer.Verdict == "require_approval"
                            && shield.Confirm(answer.CheckId, now + Num(step["after"])))
                            confirmed++;
                    }
                    Same(
                        string.Join(";", Arr(step["out"]).Select(r => $"{Arr(r)[0]}x{Expected(Arr(r), 1)}")),
                        string.Join(";", runs.Select(r => $"{r.N}x{r.Out}")));
                    Same(step["confirmed"], confirmed);
                    break;
                }
                case "confirm":
                    Same(step["out"], shield.Confirm((string)Target(), Num(step["now"])));
                    break;
                case "report":
                    try
                    {
                        var target = Target();
                        var label = (string)step["label"]!;
                        var reported = target is ShieldEvent e
                            ? shield.Report(e, label, Num(step["now"]))
                            : shield.Report((string)target, label, Num(step["now"]));
                        Same(step["out"], reported);
                    }
                    catch (ArgumentException ex) { Same(step.GetValueOrDefault("error"), ex.Message); }
                    break;
                case "forget":
                    shield.ForgetChecks();
                    break;
                case "save":
                {
                    shield.Save(path);
                    var text = File.ReadAllText(path);
                    if (step.ContainsKey("numeric"))
                    {
                        if (!JsonNode.DeepEquals(JsonNode.Parse((string)step["state"]!), JsonNode.Parse(text)))
                            failures.Add($"{where}: state differs as JSON: {text}");
                        break;
                    }
                    if (step.TryGetValue("state", out var state)) Same(state, text);
                    Same(step["length"], (long)text.Length);
                    Same(step["sha256"], Convert.ToHexStringLower(SHA256.HashData(Encoding.ASCII.GetBytes(text))));
                    break;
                }
                case "restart":
                    options = step;
                    shield = New(step, path);
                    ids.Clear();
                    break;
                case "load":
                    File.WriteAllText(path, (string)step["state"]!);
                    File.WriteAllText(path + ".key", Convert.ToHexStringLower(key));
                    shield = New(options, path);
                    ids.Clear();
                    break;
                default:
                    Assert.Fail($"{where}: unknown step");
                    break;
            }
        }
        Assert.True(failures.Count == 0, $"{failures.Count} differences from Python:\n{string.Join("\n", failures.Take(10))}");
    }

    private static IReadOnlyDictionary<string, object?> Obj(object? value) => (IReadOnlyDictionary<string, object?>)value!;

    private static List<object?> Arr(object? value) => (List<object?>)value!;

    private static List<List<object?>> Rows(string section)
    {
        var rows = Arr(Doc.Value[section]).Select(Arr).ToList();
        Assert.NotEmpty(rows);
        return rows;
    }

    private static double Num(object? value) => value switch
    {
        long l => l,
        double d => d,
        "nan" => double.NaN,
        "inf" => double.PositiveInfinity,
        "-inf" => double.NegativeInfinity,
        _ => throw new InvalidDataException($"not a number: {value}"),
    };

    private static ShieldEvent Event(object? json) => Event(json, v => v);

    private static ShieldEvent Event(object? json, Func<string, string> fill)
    {
        var map = Obj(json);
        string Text(string name, string missing = "") => map.TryGetValue(name, out var v) ? fill((string)v!) : missing;
        return new ShieldEvent(Text("action", "other"))
        {
            Account = Text("account"),
            Role = Text("role", "customer"),
            Session = Text("session"),
            Ip = Text("ip"),
            Device = Text("device"),
            Ok = map.TryGetValue("ok", out var ok) ? (bool?)ok : null,
            Resource = Text("resource"),
            Owner = Text("owner"),
            Amount = map.TryGetValue("amount", out var amount) ? Num(amount) : 0,
            To = Text("to"),
            Balance = map.TryGetValue("balance", out var balance) && balance is not null ? Num(balance) : null,
            Text = Text("text"),
        };
    }

    private static string Out(ShieldAnswer a) =>
        $"{a.Verdict}|{string.Join(",", a.Reasons)}|{a.Score}|{a.UseOldContact}|{a.Allow}";

    private static string Expected(List<object?> o, int from) =>
        $"{o[from]}|{string.Join(",", Arr(o[from + 1]))}|{Num(o[from + 2])}|{o[from + 3]}|{(string)o[from]! == "allow_now"}";
}
