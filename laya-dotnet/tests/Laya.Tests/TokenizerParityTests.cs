using Laya.Tokenization;

namespace Laya.Tests;

/// <summary>
/// Token-level parity against Python for every checkpoint, needing <c>tokenizer.json</c> but not
/// the weights.
/// </summary>
/// <remarks>
/// This is where a port like this most plausibly goes wrong: a divergence of one token shifts every
/// marker after it, and the model then answers a different question without anything failing. These
/// tests compare against ids recorded from the real HuggingFace tokenizer, so they fail loudly
/// instead. Each test receives the checkpoint under test and loads the tokenizer inline, so missing
/// artifacts for one checkpoint skip only that checkpoint's cases.
/// </remarks>
public sealed class TokenizerParityTests
{
    /// <summary>All checkpoints to test against, one theory case per enum value.</summary>
    public static TheoryData<LayaCheckpoint> Checkpoints => new(TestArtifacts.ParityCheckpoints);

    [Theory]
    [MemberData(nameof(Checkpoints))]
    public void SpecialTokenIdsMatchTheRecordedValues(LayaCheckpoint checkpoint)
    {
        var artifacts = TestArtifacts.For(checkpoint);
        var golden = GoldenData.For(checkpoint);
        if (!golden.Available)
            Assert.Skip($"no golden data for '{checkpoint}'; run laya-dotnet/tools/dump_golden.py");

        using var tok = new HfTokenizer(artifacts.RequireTokenizer());
        var expected = golden.Meta.GetProperty("special_tokens");
        Assert.Equal(expected.GetProperty("pad_id").GetInt32(),   tok.PadId);
        Assert.Equal(expected.GetProperty("cls_id").GetInt32(),   tok.ClsId);
        Assert.Equal(expected.GetProperty("sep_id").GetInt32(),   tok.SepId);
        Assert.Equal(expected.GetProperty("mask_id").GetInt32(),  tok.MaskId);
        Assert.Equal(expected.GetProperty("unk_id").GetInt32(),   tok.UnkId);
        Assert.Equal(expected.GetProperty("mask_token").GetString(), tok.MaskToken);
    }

    [Theory]
    [MemberData(nameof(Checkpoints))]
    public void EncodesEveryProbeStringExactlyAsPythonDoes(LayaCheckpoint checkpoint)
    {
        var artifacts = TestArtifacts.For(checkpoint);
        var golden = GoldenData.For(checkpoint);
        if (!golden.Available)
            Assert.Skip($"no golden data for '{checkpoint}'; run laya-dotnet/tools/dump_golden.py");

        using var tok = new HfTokenizer(artifacts.RequireTokenizer());
        using var doc = golden.Load("tokenizer_probe.json");
        var failures = new List<string>();

        foreach (var probe in doc.RootElement.EnumerateArray())
        {
            var text = probe.GetProperty("text").GetString()!;
            var expected = GoldenData.Ints(probe.GetProperty("input_ids"));
            var actual = tok.Encode(text);
            if (!expected.SequenceEqual(actual))
                failures.Add($"  {System.Text.Json.JsonSerializer.Serialize(text)}\n" +
                             $"    python: [{string.Join(", ", expected)}]\n" +
                             $"    dotnet: [{string.Join(", ", actual)}]");
        }

        Assert.True(failures.Count == 0,
            $"{failures.Count} probe string(s) tokenized differently:\n{string.Join('\n', failures)}");
    }

    [Theory]
    [MemberData(nameof(Checkpoints))]
    public void AddsNoSpecialTokensOfItsOwn(LayaCheckpoint checkpoint)
    {
        // The shipped tokenizer.json has a TemplateProcessing post-processor that wraps every
        // encode. Left in place it would inject the checkpoint's CLS and SEP ids into every
        // fragment, shifting all marker positions. HfTokenizer must strip it.
        var artifacts = TestArtifacts.For(checkpoint);
        using var tok = new HfTokenizer(artifacts.RequireTokenizer());
        var ids = tok.Encode("hello");
        Assert.NotEqual(tok.ClsId, ids[0]);
        Assert.NotEqual(tok.SepId, ids[^1]);
    }

    [Theory]
    [MemberData(nameof(Checkpoints))]
    public void EncodesTheEmptyStringToNothing(LayaCheckpoint checkpoint)
    {
        var artifacts = TestArtifacts.For(checkpoint);
        using var tok = new HfTokenizer(artifacts.RequireTokenizer());
        Assert.Empty(tok.Encode(""));
    }
}
