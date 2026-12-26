using System.Text.Json;

namespace Laya.Tests;

/// <summary>
/// Tier 1: email cleaning and state construction, which needs no artifacts. Named cases mirror
/// <c>tests/test_email.py</c>; <see cref="EveryCleanProbeEntry"/> and
/// <see cref="EveryStateProbeEntry"/> consume every entry of <c>golden/routing/email_probe.json</c>.
/// </summary>
public sealed class LayaEmailTests
{
    private const string Disclaimer = "This email is confidential and intended solely for the named addressee.";

    // ── the request survives the footer (regression: disclaimer used to delete whole paragraphs) ──

    [Fact]
    public void InlineFooterNoBlankLineKeepsTheRequest() =>
        Assert.Equal("My account is locked. Please unlock it.",
            LayaEmail.CleanBody($"My account is locked.\n{Disclaimer}\nPlease unlock it."));

    [Fact]
    public void InlineFooterNoTerminalPunctuationStillRecoversTheRequest() =>
        Assert.Equal("My account is locked Please unlock it.",
            LayaEmail.CleanBody($"My account is locked\n{Disclaimer}\nPlease unlock it."));

    [Fact]
    public void InlineFooterBodyIsNeverEmptied() =>
        Assert.Equal("My account is locked.", LayaEmail.CleanBody($"My account is locked. {Disclaimer}"));

    [Fact]
    public void InlineFooterIsNotEmpty() =>
        Assert.NotEqual("", LayaEmail.CleanBody($"My account is locked. {Disclaimer}").Trim());

    [Fact]
    public void EmailStateBodyKeepsTheRequest() =>
        Assert.Equal("My account is locked.",
            LayaEmail.State("Locked out", $"My account is locked. {Disclaimer}")["body"]);

    // ── a pure footer is still removed ───────────────────────────────────────

    [Fact]
    public void StandaloneFooterParagraphIsStillDropped() =>
        Assert.Equal("My account is locked.", LayaEmail.CleanBody($"My account is locked.\n\n{Disclaimer}"));

    [Fact]
    public void WrappedStandaloneFooterIsStillDropped() =>
        Assert.Equal("My account is locked.", LayaEmail.CleanBody(
            "My account is locked.\n\nThis email and any files transmitted with it are\n"
            + "confidential and intended solely for the named addressee."));

    [Fact]
    public void ReceivedInErrorFooterIsStillDropped() =>
        Assert.Equal("Please reopen ticket 4411.", LayaEmail.CleanBody(
            "Please reopen ticket 4411.\n\nIf you have received this message in error, delete it."));

    // ── unrelated cleaning is unchanged ──────────────────────────────────────

    [Fact]
    public void QuotedHistoryIsStillRemoved() =>
        Assert.Equal("Thanks for the update.",
            LayaEmail.CleanBody("Thanks for the update.\nOn Mon, Sep 20, Bob wrote:\n> original text"));

    [Fact]
    public void SignatureBlockIsStillRemoved() =>
        Assert.Equal("Hi team,\nCan you confirm the refund?",
            LayaEmail.CleanBody("Hi team,\nCan you confirm the refund?\nRegards,\nAlice"));

    // ── French device footers (regression: only matched with two spaces before the device) ──

    [Theory]
    [InlineData("Envoyé depuis mon iPhone")]
    [InlineData("Envoyé de mon iPad.")]
    [InlineData("Envoyé depuis iPhone")]
    [InlineData("Envoyé de iPad")]
    [InlineData("Envoyé depuis Outlook")]
    [InlineData("ENVOYÉ DEPUIS MON IPHONE")]
    public void FrenchDeviceFooterIsCut(string footer) =>
        Assert.Equal("Merci de rembourser la facture.",
            LayaEmail.CleanBody("Merci de rembourser la facture.\n\n" + footer));

    [Theory]
    [InlineData("Envoyé depuis mon iPhone par erreur.")]
    [InlineData("Envoyé de mon iPad hier.")]
    public void FrenchDeviceSentenceIsKept(string sentence)
    {
        var body = $"Bonjour,\n{sentence}\nMerci de rembourser la facture.";
        Assert.Equal(body, LayaEmail.CleanBody(body));
    }

    [Fact]
    public void EmptyBodyStaysEmpty() => Assert.Equal("", LayaEmail.CleanBody(""));

    [Fact]
    public void NullBodyIsTreatedAsEmpty() => Assert.Equal("", LayaEmail.CleanBody(null));

    // ── email_state ───────────────────────────────────────────────────────────

    [Fact]
    public void StateWithSenderAddsFromField()
    {
        var state = LayaEmail.State("Refund request", "Please refund invoice 4411.", sender: "user@example.com");
        Assert.Equal("user@example.com", state["from"]);
        // Insertion order: subject, body, from — matching Python's dict construction order.
        Assert.Equal(["subject", "body", "from"], state.Keys);
    }

    [Fact]
    public void StateSubjectIsWhitespaceStripped() =>
        Assert.Equal("Refund request", LayaEmail.State("   Refund request   ", "Please help.")["subject"]);

    [Fact]
    public void StateCleanFalseKeepsRawBody() =>
        Assert.Equal("My account is locked.\nThis is not cleaned.",
            LayaEmail.State("s", "My account is locked.\nThis is not cleaned.", clean: false)["body"]);

    [Fact]
    public void StateExtraNoneValuesAreDropped()
    {
        var state = LayaEmail.State("Ticket", "Body text.", extra:
        [
            new("nullable", null),
            new("kept", "value"),
        ]);
        Assert.False(state.ContainsKey("nullable"));
        Assert.Equal("value", state["kept"]);
    }

    // ── every recorded probe entry ────────────────────────────────────────────

    public static IEnumerable<object[]> CleanProbeCases() => ProbeLabels("clean");
    public static IEnumerable<object[]> StateProbeCases() => ProbeLabels("state");

    private static IEnumerable<object[]> ProbeLabels(string section)
    {
        using var doc = RoutingGoldenData.Load("email_probe.json");
        return
        [
            .. doc.RootElement.GetProperty(section).EnumerateArray()
                .Select(e => new object[] { e.GetProperty("label").GetString()! }),
        ];
    }

    private static JsonElement FindEntry(string section, string label)
    {
        using var doc = RoutingGoldenData.Load("email_probe.json");
        foreach (var e in doc.RootElement.GetProperty(section).EnumerateArray())
            if (e.GetProperty("label").GetString() == label)
                return JsonDocument.Parse(e.GetRawText()).RootElement;
        throw new InvalidOperationException($"no email_probe.json[{section}] entry labelled '{label}'");
    }

    [Theory]
    [MemberData(nameof(CleanProbeCases))]
    public void EveryCleanProbeEntry(string label)
    {
        var e = FindEntry("clean", label);
        var body = e.GetProperty("body").GetString();
        var maxChars = e.GetProperty("max_chars").GetInt32();
        Assert.Equal(e.GetProperty("result").GetString(), LayaEmail.CleanBody(body, maxChars));
    }

    [Theory]
    [MemberData(nameof(StateProbeCases))]
    public void EveryStateProbeEntry(string label)
    {
        var e = FindEntry("state", label);
        var subject = e.GetProperty("subject").GetString();
        var body = e.GetProperty("body").GetString();
        var sender = e.GetProperty("sender").ValueKind == JsonValueKind.Null ? null : e.GetProperty("sender").GetString();
        var clean = e.GetProperty("clean").GetBoolean();
        // max_chars is a named parameter of Python's email_state, so it is consumed, not an extra field.
        var maxChars = 3000;
        var extra = new List<KeyValuePair<string, object?>>();
        foreach (var p in e.GetProperty("extra").EnumerateObject())
        {
            if (p.Name == "max_chars") maxChars = p.Value.GetInt32();
            else extra.Add(new KeyValuePair<string, object?>(p.Name, RoutingGoldenData.ToClr(p.Value)));
        }

        var got = LayaEmail.State(subject, body, sender, clean, extra, maxChars);
        var want = e.GetProperty("result");

        Assert.Equal(want.EnumerateObject().Select(p => p.Name), got.Keys);
        foreach (var p in want.EnumerateObject())
            Assert.Equal(RoutingGoldenData.ToClr(p.Value), got[p.Name]);
    }

    // ── sign-off tail boundaries (tests/test_email.py) ──

    /// <summary>
    /// The mid-body sign-off cases and the boundaries of the guards <c>IsSignatureTail</c> applies, one value on
    /// each side of every constant, so a guard that is loosened, tightened or dropped fails here by name.
    /// </summary>
    public static TheoryData<string, string, string> SignoffTailCases => new()
    {
        { "mid-body thanks-then-second-request",
          "Hi,\nCan you resend my invoice for March?\nThanks!\n\nAlso, my card ending 4242 was charged twice on the 3rd. Please refund one charge urgently.\nOrder #8841.",
          "Hi,\nCan you resend my invoice for March?\nThanks!\n\nAlso, my card ending 4242 was charged twice on the 3rd. Please refund one charge urgently.\nOrder #8841." },
        { "mid-body short-thanks-then-request",
          "Hi team,\nThanks,\nbut my order #123 never arrived and I want a refund today.\nPlease escalate.",
          "Hi team,\nThanks,\nbut my order #123 never arrived and I want a refund today.\nPlease escalate." },
        { "mid-body regards-then-request",
          "Hello\nRegards,\nthe invoice total is wrong: charged 500 instead of 50.\nPlease fix.",
          "Hello\nRegards,\nthe invoice total is wrong: charged 500 instead of 50.\nPlease fix." },
        { "mid-body device-footer-then-request",
          "Hi\nSent from my iPhone\nPlease unlock my account, I cannot log in at all.",
          "Hi\nSent from my iPhone\nPlease unlock my account, I cannot log in at all." },
        { "a short signature block still goes",
          "Please refund order 8841.\nThanks!\nJohn Smith\nACME Ltd",
          "Please refund order 8841." },
        { "a signature followed by a disclaimer still goes",
          "Please refund order 8841.\nRegards,\nJohn\n\nThis email is confidential and intended solely for the addressee.",
          "Please refund order 8841." },
        { "a later signature is found past a mid-body sign-off",
          "Hi,\nThanks!\nAlso please refund order 8841, it was charged twice this week.\nCheers,\nJohn",
          "Hi,\nThanks!\nAlso please refund order 8841, it was charged twice this week." },
        { "boundary tail of 10 short lines is still a signature",
          "Please refund order 8841.\nDetail 1\nDetail 2\nDetail 3\nDetail 4\nDetail 5\nDetail 6\nDetail 7\nDetail 8\nDetail 9\nDetail 10\nDetail 11\nDetail 12\nDetail 13\nDetail 14\nDetail 15\nDetail 16\nDetail 17\nDetail 18\nDetail 19\nThanks!\nA0\nA1\nA2\nA3\nA4\nA5\nA6\nA7\nA8\nA9",
          "Please refund order 8841.\nDetail 1\nDetail 2\nDetail 3\nDetail 4\nDetail 5\nDetail 6\nDetail 7\nDetail 8\nDetail 9\nDetail 10\nDetail 11\nDetail 12\nDetail 13\nDetail 14\nDetail 15\nDetail 16\nDetail 17\nDetail 18\nDetail 19" },
        { "boundary tail of 11 short lines is text",
          "Please refund order 8841.\nDetail 1\nDetail 2\nDetail 3\nDetail 4\nDetail 5\nDetail 6\nDetail 7\nDetail 8\nDetail 9\nDetail 10\nDetail 11\nDetail 12\nDetail 13\nDetail 14\nDetail 15\nDetail 16\nDetail 17\nDetail 18\nDetail 19\nThanks!\nA0\nA1\nA2\nA3\nA4\nA5\nA6\nA7\nA8\nA9\nA10",
          "Please refund order 8841.\nDetail 1\nDetail 2\nDetail 3\nDetail 4\nDetail 5\nDetail 6\nDetail 7\nDetail 8\nDetail 9\nDetail 10\nDetail 11\nDetail 12\nDetail 13\nDetail 14\nDetail 15\nDetail 16\nDetail 17\nDetail 18\nDetail 19\nThanks!\nA0\nA1\nA2\nA3\nA4\nA5\nA6\nA7\nA8\nA9\nA10" },
        { "boundary a 60-character tail line is still a signature",
          "Please refund order 8841.\n--\nxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx",
          "Please refund order 8841." },
        { "boundary a 61-character tail line is text",
          "Please refund order 8841.\n--\nxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx",
          "Please refund order 8841.\n--\nxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx" },
        { "boundary mid-body '--' followed by a sentence keeps it",
          "Config issue:\n--\nPlease check the server, it crashes on login.",
          "Config issue:\n--\nPlease check the server, it crashes on login." },
        { "boundary a three-word request after the marker is a sentence",
          "Hi,\nThanks!\nPlease refund immediately.",
          "Hi,\nThanks!\nPlease refund immediately." },
        { "boundary a two-word line after the marker is not read as a sentence (known limit)",
          "Please refund order 8841.\nThanks!\nRefund please.",
          "Please refund order 8841." },
        { "boundary a device footer ending in a full stop is still part of a signature",
          "Please refund order 8841.\nBest,\nJohn\nSent from my iPhone using Gmail.",
          "Please refund order 8841." },
        { "boundary a capitalised signature line ending in an abbreviation is not a sentence",
          "Please refund order 8841.\nThanks,\nJohn Smith\nVP Operations, ACME Inc.",
          "Please refund order 8841." },
        { "boundary a lowercase connective in a title does not make it a sentence",
          "Please refund order 8841.\nThanks,\nJohn Smith\nHead of Sales, ACME Inc.",
          "Please refund order 8841." },
        { "boundary a punctuated signature goes",
          "Please refund order 8841.\nBest regards,\nDr. John Smith\nVP Operations, ACME Inc.\n123 Main St., Suite 400\nTel: +1 555 0100",
          "Please refund order 8841." },
        { "boundary a punctuated signature sharing a paragraph with a disclaimer goes",
          "Please refund order 8841.\nBest regards,\nDr. John Smith\nVP Operations, ACME Inc.\n123 Main St., Suite 400\nThis email is confidential and intended solely for the addressee.",
          "Please refund order 8841." },
        { "boundary a lowercase line after the marker in another script is a sentence",
          "Hi,\nThanks!\nПожалуйста верните деньги за заказ.",
          "Hi,\nThanks!\nПожалуйста верните деньги за заказ." },
        { "astral: a 60-code-point tail line is still a signature (width counts code points, not UTF-16 units)",
          "Please refund order 8841.\n--\n😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀",
          "Please refund order 8841." },
        { "astral: a 61-code-point tail line is text",
          "Please refund order 8841.\n--\n😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀",
          "Please refund order 8841.\n--\n😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀" },
    };

    [Theory]
    [MemberData(nameof(SignoffTailCases))]
    public void SignoffTailBoundariesMatchPython(string name, string body, string expected)
    {
        var actual = LayaEmail.CleanBody(body);
        Assert.True(expected == actual, $"{name}: expected \"{expected}\", got \"{actual}\"");
    }
}
