namespace Laya.Tests;

/// <summary>
/// The load checks of Python's <c>uses_parallel_layout</c> (common.py:312-327) and <c>ONNXAgent.__init__</c>
/// (onnx_agent.py:254-259), with the texts recorded by running <c>ONNXAgent</c> on an export whose config was edited.
/// </summary>
public sealed class ConfigLoadCheckTests : IDisposable
{
    private const string Parallel =
        "ValueError: option_layout='parallel' is not supported by the ONNX runtime; load this checkpoint with laya.Agent";

    private readonly string _dir = Path.Combine(Path.GetTempPath(), "laya-cfgcheck-" + Guid.NewGuid().ToString("N"));

    public ConfigLoadCheckTests() => Directory.CreateDirectory(_dir);

    public void Dispose() => Directory.Delete(_dir, recursive: true);

    private static string Layout(string text) => $"ValueError: option_layout must be one of sequential, parallel, got {text}";

    private static string Shape(string model, string got) =>
        $"ValueError: Incompatible model: {model} temperature must be a list of 3 floats, got {got}";

    public static TheoryData<string, string?> OptionLayouts() => new()
    {
        { "{\"option_layout\": \"sequential\"}", null },
        { "{}", null },
        { "{\"option_layout\": \"parallel\"}", Parallel },
        { "{\"option_layout\": \"paralel\"}", Layout("'paralel'") },
        { "{\"option_layout\": 5}", Layout("5") },
        { "{\"option_layout\": true}", Layout("True") },
        { "{\"option_layout\": []}", Layout("[]") },
        { "{\"option_layout\": null}", Layout("None") },
    };

    public static TheoryData<string, string?> Temperatures() => new()
    {
        { "{\"temperature\": [1, 1, 1]}", null },
        { "{}", null },
        { "{\"temperature\": [1, 1]}", "[1, 1]" },
        { "{\"temperature\": [1, 1, 1, 1]}", "[1, 1, 1, 1]" },
        { "{\"temperature\": \"abc\"}", "'abc'" },
        { "{\"temperature\": {}}", "{}" },
        { "{\"temperature\": {\"a\": 1, \"b\": 2, \"c\": 3}}", "{'a': 1, 'b': 2, 'c': 3}" },
        { "{\"temperature\": 5}", "5" },
        { "{\"temperature\": true}", "True" },
        { "{\"temperature\": null}", "None" },
    };

    private static void Check(string? expected, Action load)
    {
        if (expected is null) { load(); return; }
        Assert.Equal(expected, Assert.Throws<InvalidDataException>(load).Message);
    }

    [Theory]
    [MemberData(nameof(OptionLayouts))]
    public void OptionLayoutThroughParse(string json, string? error)
    {
        Check(error, () => LayaConfig.Parse(json));
        Check(error, () => LayaConfig.Parse(json, "some/model"));
    }

    [Theory]
    [MemberData(nameof(OptionLayouts))]
    public void OptionLayoutThroughLoad(string json, string? error)
    {
        var path = Path.Combine(_dir, "rl_agent_config.json");
        File.WriteAllText(path, json);
        Check(error, () => LayaConfig.Load(path));
    }

    [Theory]
    [MemberData(nameof(Temperatures))]
    public void TemperatureShapeThroughParse(string json, string? got)
    {
        Check(got is null ? null : Shape("None", got), () => LayaConfig.Parse(json));
        Check(got is null ? null : Shape("'some/model'", got), () => LayaConfig.Parse(json, "some/model"));
    }

    [Theory]
    [MemberData(nameof(Temperatures))]
    public void TemperatureShapeThroughLoadNamesTheCheckpointDirectory(string json, string? got)
    {
        var path = Path.Combine(_dir, "rl_agent_config.json");
        File.WriteAllText(path, json);
        Check(got is null ? null : Shape(PythonStr.Repr(_dir), got), () => LayaConfig.Load(path));
    }

    [Fact]
    public void ABrokenOptionLayoutIsReportedBeforeABrokenTemperature()
    {
        const string json = "{\"option_layout\": \"paralel\", \"temperature\": \"abc\"}";
        Assert.Equal(Layout("'paralel'"), Assert.Throws<InvalidDataException>(() => LayaConfig.Parse(json)).Message);
        Assert.Equal(Layout("'paralel'"), Assert.Throws<InvalidDataException>(() => LayaConfig.Parse(json, "m")).Message);
    }

    [Fact]
    public void ABrokenTemperatureIsReportedBeforeABrokenTemperatureByOptions()
    {
        const string json = "{\"temperature\": 5, \"temperature_by_options\": 7}";
        Assert.Equal(Shape("None", "5"), Assert.Throws<InvalidDataException>(() => LayaConfig.Parse(json)).Message);
    }
}
