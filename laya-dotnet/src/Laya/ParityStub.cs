namespace Laya;

/// <summary>One run of the parity stub, as the Python stub logs it (<c>_plan_session</c>, laya-go/scripts/gen_go_fixtures.py).</summary>
/// <param name="Rows">Rows in the batch.</param>
/// <param name="Length">Padded sequence length.</param>
/// <param name="Markers">Padded marker-axis width.</param>
/// <param name="IdSums">Per row, the sum of the input ids where the attention mask is 1.</param>
/// <param name="Tokens">Per row, the number of attended tokens.</param>
/// <param name="MarkerSums">Per row, the sum of the marker positions where the marker mask is set.</param>
/// <param name="QTypes">Per row, the question type.</param>
internal sealed record ParityStubRun(int Rows, int Length, int Markers, long[] IdSums, int[] Tokens,
                                     long[] MarkerSums, int[] QTypes);

/// <summary>
/// The model-free stand-in for the forward pass that the Python, Go, C++ and Rust parity stubs share. Its outputs are a
/// function of the integers it is fed and exact in float32, so what the engine feeds it decides the answers:
/// <c>s</c> is the sum of a row's attended input ids, <c>logits[j] = ((s + 31j) % 97 - 48) / 8</c> for every marker
/// column and <c>act[c] = ((s + 17c) % 97 - 48) / 8</c> for <c>c</c> in 0 and 1.
/// </summary>
internal static class ParityStub
{
    /// <summary>The stub's answer to one row sum, over <paramref name="markers"/> marker columns.</summary>
    internal static (float[] Logits, float[] ActLogits) Outputs(long idSum, int markers)
    {
        var logits = new float[markers];
        for (var j = 0; j < markers; j++) logits[j] = Value(idSum + 31L * j);
        return (logits, [Value(idSum), Value(idSum + 17L)]);
    }

    /// <summary>The stub's outputs for a collated batch and the run it logs.</summary>
    internal static (float[] Logits, float[] ActLogits, ParityStubRun Run) Answer(CollatedBatch batch)
    {
        int rows = batch.Count, length = batch.SequenceLength, markers = batch.MarkerCount;
        var idSums = new long[rows];
        var tokens = new int[rows];
        var markerSums = new long[rows];
        var logits = new float[rows * markers];
        var acts = new float[rows * 2];
        for (var r = 0; r < rows; r++)
        {
            for (var i = 0; i < length; i++)
            {
                if (batch.AttentionMask[r * length + i] != 1) continue;
                idSums[r] += batch.InputIds[r * length + i];
            }
            for (var i = 0; i < length; i++) tokens[r] += (int)batch.AttentionMask[r * length + i];
            for (var j = 0; j < markers; j++)
                if (batch.MarkerMask[r * markers + j]) markerSums[r] += batch.MarkerPos[r * markers + j];
            var (rowLogits, rowActs) = Outputs(idSums[r], markers);
            rowLogits.CopyTo(logits, r * markers);
            rowActs.CopyTo(acts, r * 2);
        }
        var run = new ParityStubRun(rows, length, markers, idSums, tokens, markerSums,
                                    [.. batch.QType.Select(q => (int)q)]);
        return (logits, acts, run);
    }

    private static float Value(long x) => (float)((x % 97) - 48) / 8f;
}
